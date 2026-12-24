use crate::cpu::logits;
use crate::error::{Result, TandemError};
use crate::grammar::{Constraint, Mask};

const NUCLEUS_REACH: [f32; 3] = [4.0, 10.0, -logits::MIN_LOG_WEIGHT];

/// Candidates ordered on the first try when `top_k` is off. Nucleus sampling at the usual
/// `top_p` settles well inside this, so the rest of the vocabulary is never sorted.
const NUCLEUS_FIRST_GUESS: usize = 256;

/// Factor the ordered prefix grows by when `top_p` reaches past it.
const NUCLEUS_GROWTH: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

impl SamplerConfig {
    fn penalizes_repeats(&self) -> bool {
        (self.repeat_penalty - 1.0).abs() > 1e-6
    }

    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repeat_penalty: 1.0,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(TandemError::invalid_input(
                "SamplerConfig::validate",
                format!("temperature must be finite and >= 0, got {}", self.temperature),
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(TandemError::invalid_input(
                "SamplerConfig::validate",
                format!("top_p must be in (0.0, 1.0], got {}", self.top_p),
            ));
        }
        if !self.repeat_penalty.is_finite() || self.repeat_penalty <= 0.0 {
            return Err(TandemError::invalid_input(
                "SamplerConfig::validate",
                format!(
                    "repeat_penalty must be finite and > 0, got {}",
                    self.repeat_penalty
                ),
            ));
        }
        Ok(())
    }
}

/// Spreads a seed of any shape over all 64 bits, so seeds 1, 2 and 3 start far apart.
fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic token sampler with single-occurrence repetition penalty.
///
/// Each unique token ID present in `history` is penalized **exactly once**
/// (never compounded as `penalty^count`).
pub struct Sampler {
    config: SamplerConfig,
    rng_state: u64,
    scratch: Vec<f32>,
    peaks: Vec<f32>,
    ranked_peaks: Vec<f32>,
    candidates: Vec<(u32, f32)>,
    probs: Vec<f64>,
    chunk_totals: Vec<f64>,
    seen_stamp: Vec<u32>,
    current_stamp: u32,
    constraint: Option<Constraint>,
    allowed: Vec<f32>,
}

impl Sampler {
    pub fn new(config: SamplerConfig, vocab_size: usize) -> Result<Self> {
        config.validate()?;
        if vocab_size == 0 {
            return Err(TandemError::invalid_input(
                "Sampler::new",
                "vocab_size must be greater than 0",
            ));
        }
        let mixed = splitmix64(config.seed);
        Ok(Self {
            config,
            rng_state: if mixed == 0 { 0x9E37_79B9_7F4A_7C15 } else { mixed },
            scratch: Vec::new(),
            peaks: Vec::new(),
            ranked_peaks: Vec::new(),
            candidates: Vec::with_capacity(vocab_size.min(1024)),
            probs: Vec::with_capacity(vocab_size.min(1024)),
            chunk_totals: Vec::new(),
            seen_stamp: Vec::new(),
            current_stamp: 0,
            constraint: None,
            allowed: Vec::new(),
        })
    }

    pub fn config(&self) -> SamplerConfig {
        self.config
    }

    pub fn constrained_by(self, constraint: Option<Constraint>) -> Self {
        Self { constraint, ..self }
    }

    pub fn constraint(&self) -> Option<&Constraint> {
        self.constraint.as_ref()
    }

    pub fn accept(&mut self, token: u32) -> Result<bool> {
        self.constraint.as_mut().map_or(Ok(true), |constraint| constraint.accept(token))
    }

    pub fn picks_largest_logit(&self) -> bool {
        self.config.temperature <= 0.0 && !self.config.penalizes_repeats() && self.constraint.is_none()
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> Result<u32> {
        if logits.is_empty() {
            return Err(TandemError::invalid_input(
                "Sampler::sample",
                "logits slice must be non-empty",
            ));
        }
        if !self.config.penalizes_repeats() || history.is_empty() {
            return self.pick_allowed(logits);
        }
        let mut penalized = std::mem::take(&mut self.scratch);
        self.apply_repeat_penalty(logits, history, &mut penalized);
        let picked = self.pick_allowed(&penalized);
        self.scratch = penalized;
        picked
    }

    fn pick_allowed(&mut self, logits: &[f32]) -> Result<u32> {
        let Some(mut constraint) = self.constraint.take() else {
            return self.pick(logits);
        };
        let picked = self.pick_constrained(&mut constraint, logits);
        self.constraint = Some(constraint);
        picked
    }

    fn pick_constrained(&mut self, constraint: &mut Constraint, logits: &[f32]) -> Result<u32> {
        if self.config.temperature <= 0.0 {
            let best = self.pick(logits)?;
            if constraint.accept(best)? {
                return Ok(best);
            }
        }
        let mask = constraint.mask()?;
        let mut allowed = std::mem::take(&mut self.allowed);
        let picked = self.pick_masked(constraint, &mask, logits, &mut allowed);
        self.allowed = allowed;
        let picked = picked?;
        match constraint.accept(picked)? {
            true => Ok(picked),
            false => Err(TandemError::invalid_input(
                "Sampler::sample",
                format!("token {picked} breaks the output grammar"),
            )),
        }
    }

    fn pick_masked(
        &mut self,
        constraint: &Constraint,
        mask: &Mask,
        logits: &[f32],
        allowed: &mut Vec<f32>,
    ) -> Result<u32> {
        if mask.is_empty(constraint.vocab()) {
            return Err(TandemError::invalid_input("Sampler::sample", "no token fits the output grammar"));
        }
        if !mask.is_sparse() {
            mask.copy_allowed(constraint.vocab(), logits, allowed);
            return self.pick(allowed);
        }
        let known = mask.tokens().iter().filter(|&&token| (token as usize) < logits.len());
        allowed.clear();
        allowed.extend(known.map(|&token| logits[token as usize]));
        if allowed.is_empty() {
            return Err(TandemError::invalid_input("Sampler::sample", "no allowed token has a logit"));
        }
        let index = self.pick(allowed)? as usize;
        Ok(mask.tokens()[index])
    }

    fn pick(&mut self, logits: &[f32]) -> Result<u32> {
        let invalid = |reason: String| Err(TandemError::invalid_input("Sampler::sample", reason));
        let Some(max) = logits::block_peaks(logits, &mut self.peaks) else {
            let at = logits.iter().position(|v| v.is_nan()).unwrap_or(0);
            return invalid(format!("logit {at} is NaN"));
        };
        if self.config.temperature <= 0.0 {
            return Ok(logits.iter().position(|&v| v == max).unwrap_or(0) as u32);
        }
        if !max.is_finite() {
            return invalid(format!("largest logit must be finite to sample with temperature, got {max}"));
        }
        if self.config.top_k > 0 {
            let total = self.rank_top_k(logits, max);
            return Ok(self.draw_from_nucleus(total));
        }
        logits::chunk_weights(logits, max, self.config.temperature, &mut self.chunk_totals);
        let total = self.chunk_totals.iter().sum();
        if self.config.top_p >= 1.0 {
            return Ok(self.draw_from_all(logits, max, total));
        }
        self.rank_nucleus(logits, max, total);
        Ok(self.draw_from_nucleus(total))
    }

    /// Divides positive logits of tokens in `history` by the penalty and multiplies negative ones,
    /// once per distinct token.
    fn apply_repeat_penalty(&mut self, logits: &[f32], history: &[u32], out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(logits);
        self.seen_stamp.resize(logits.len(), 0);
        self.current_stamp = self.current_stamp.wrapping_add(1);
        if self.current_stamp == 0 {
            self.seen_stamp.fill(0);
            self.current_stamp = 1;
        }
        let penalty = self.config.repeat_penalty;
        for &tok in history {
            let idx = tok as usize;
            if idx < out.len() && self.seen_stamp[idx] != self.current_stamp {
                self.seen_stamp[idx] = self.current_stamp;
                out[idx] = if out[idx] <= 0.0 { out[idx] * penalty } else { out[idx] / penalty };
            }
        }
    }

    /// Weight of one logit relative to the largest, which is always 1.
    fn weight(&self, logit: f32, max: f32) -> f64 {
        f64::from(logits::weight(logit, max, self.config.temperature))
    }

    /// Fills `candidates` and `probs` with the best `top_k` logits and returns their total weight.
    fn rank_top_k(&mut self, logits: &[f32], max: f32) -> f64 {
        let top_k = self.config.top_k;
        let cutoff = self.at_most_the_kth_largest(top_k);
        logits::gather_at_least(logits, &self.peaks, cutoff, &mut self.candidates);
        if top_k < self.candidates.len() {
            self.candidates.select_nth_unstable_by(top_k - 1, rank_order);
            self.candidates.truncate(top_k);
        }
        self.candidates.sort_unstable_by(rank_order);
        self.fill_probs(max)
    }

    fn at_most_the_kth_largest(&mut self, k: usize) -> f32 {
        if k > self.peaks.len() {
            return f32::NEG_INFINITY;
        }
        self.ranked_peaks.clear();
        self.ranked_peaks.extend_from_slice(&self.peaks);
        *self.ranked_peaks.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a)).1
    }

    /// Fills `candidates` and `probs` with as much of the vocabulary as `top_p` of `total` needs.
    fn rank_nucleus(&mut self, logits: &[f32], max: f32, total: f64) {
        let wanted = f64::from(self.config.top_p) * total;
        for reach in NUCLEUS_REACH {
            let cutoff = max - reach * self.config.temperature;
            logits::gather_at_least(logits, &self.peaks, cutoff, &mut self.candidates);
            if self.sum_weights(self.candidates.len(), max) >= wanted {
                break;
            }
        }
        let mut taken = NUCLEUS_FIRST_GUESS.min(self.candidates.len());
        loop {
            if taken < self.candidates.len() {
                self.candidates.select_nth_unstable_by(taken - 1, rank_order);
            }
            self.candidates[..taken].sort_unstable_by(rank_order);
            if self.sum_weights(taken, max) >= wanted || taken == self.candidates.len() {
                break;
            }
            taken = (taken * NUCLEUS_GROWTH).min(self.candidates.len());
        }
        self.candidates.truncate(taken);
        self.fill_probs(max);
    }

    fn draw_from_all(&mut self, logits: &[f32], max: f32, total: f64) -> u32 {
        let mut left = self.next_f64() * total;
        let mut chosen = 0;
        for (chunk, &sum) in self.chunk_totals.iter().enumerate() {
            if sum > 0.0 {
                chosen = chunk;
                if left < sum {
                    break;
                }
                left -= sum;
            }
        }
        let start = chosen * logits::CHUNK;
        let mut last_possible = start;
        for (offset, &logit) in logits[start..].iter().take(logits::CHUNK).enumerate() {
            let weight = self.weight(logit, max);
            if weight > 0.0 {
                last_possible = start + offset;
                left -= weight;
                if left < 0.0 {
                    break;
                }
            }
        }
        last_possible as u32
    }

    fn sum_weights(&self, taken: usize, max: f32) -> f64 {
        self.candidates[..taken].iter().map(|&(_, v)| self.weight(v, max)).sum()
    }

    /// Stores the weight of every candidate and returns their total.
    fn fill_probs(&mut self, max: f32) -> f64 {
        let mut probs = std::mem::take(&mut self.probs);
        probs.clear();
        probs.extend(self.candidates.iter().map(|&(_, logit)| self.weight(logit, max)));
        self.probs = probs;
        self.probs.iter().sum()
    }

    /// Draws one candidate, cut to the smallest prefix holding `top_p` of `total`.
    fn draw_from_nucleus(&mut self, total: f64) -> u32 {
        let wanted = f64::from(self.config.top_p) * total;
        let mut keep = self.probs.len();
        if self.config.top_p < 1.0 {
            let mut cum = 0.0f64;
            for (idx, &p) in self.probs.iter().enumerate() {
                cum += p;
                if cum >= wanted {
                    keep = idx + 1;
                    break;
                }
            }
        }
        let kept_sum: f64 = self.probs[..keep].iter().sum();

        let draw = self.next_f64() * kept_sum;
        let mut running = 0.0f64;
        for (idx, &p) in self.probs[..keep].iter().enumerate() {
            running += p;
            if draw <= running {
                return self.candidates[idx].0;
            }
        }
        self.candidates[keep - 1].0
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) using top 53 bits.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Descending by logit, lowest token ID first on a tie.
fn rank_order(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> SamplerConfig {
        SamplerConfig { temperature, top_k, top_p, repeat_penalty: 1.0, seed }
    }

    #[test]
    fn greedy_returns_argmax_deterministically() {
        let mut s = Sampler::new(SamplerConfig::greedy(), 5).unwrap();
        let logits = [0.1, 2.5, -1.0, 2.5, 0.5];
        // Ties break deterministically to lowest token ID (1).
        assert_eq!(s.sample(&logits, &[]).unwrap(), 1);
    }

    #[test]
    fn repeat_penalty_applies_once_per_unique_token() {
        // Token 0 logit = 2.0, token 1 logit = 1.5, penalty = 1.5.
        // Single occurrence: token 0 -> 2.0 / 1.5 = 1.3333 < 1.5, so token 1 wins.
        // With positive logits and a second case where token 0 = 2.0, token 1 = 1.0, penalty = 1.5:
        // If penalized once: 2.0 / 1.5 = 1.3333 > 1.0 (token 0 MUST still win even after 10 occurrences!).
        // If wrongly compounded as penalty^k: 2.0 / 1.5^10 = 0.0347 < 1.0 (token 1 would wrongly win!).
        let cfg = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repeat_penalty: 1.5,
            seed: 42,
        };
        let mut s = Sampler::new(cfg, 4).unwrap();
        let logits = [2.0, 1.0, -3.0, 0.0];
        let history_once = [0u32];
        let history_ten_times = [0u32; 10];
        assert_eq!(s.sample(&logits, &history_once).unwrap(), 0);
        assert_eq!(s.sample(&logits, &history_ten_times).unwrap(), 0);

        // Negative logit penalized once: -1.0 * 2.0 = -2.0 (NOT -1.0 * 2^5 = -32.0).
        let cfg_neg = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repeat_penalty: 2.0,
            seed: 42,
        };
        let mut s_neg = Sampler::new(cfg_neg, 3).unwrap();
        let neg_logits = [-1.0, -5.0, -10.0];
        assert_eq!(s_neg.sample(&neg_logits, &[0, 0, 0, 0, 0]).unwrap(), 0);
    }

    #[test]
    fn sampling_is_deterministic_for_same_seed() {
        let cfg = SamplerConfig {
            temperature: 0.9,
            top_k: 4,
            top_p: 0.9,
            repeat_penalty: 1.05,
            seed: 12345,
        };
        let logits = [1.0, 1.2, 0.8, 1.5, -0.5, 0.9];
        let mut a = Sampler::new(cfg, logits.len()).unwrap();
        let mut b = Sampler::new(cfg, logits.len()).unwrap();
        let seq_a: Vec<u32> = (0..16).map(|_| a.sample(&logits, &[1, 3]).unwrap()).collect();
        let seq_b: Vec<u32> = (0..16).map(|_| b.sample(&logits, &[1, 3]).unwrap()).collect();
        assert_eq!(seq_a, seq_b);
    }

    #[test]
    fn nan_logits_are_an_error_instead_of_being_skipped() {
        let logits = [0.5f32, f32::NAN, 0.25];
        let mut greedy = Sampler::new(SamplerConfig::greedy(), 3).unwrap();
        assert!(greedy.sample(&logits, &[]).is_err());
        let mut sampled = Sampler::new(config(0.8, 0, 1.0, 7), 3).unwrap();
        assert!(sampled.sample(&logits, &[]).is_err());
        // An all -inf row has no token to sample from either.
        let mut sampled = Sampler::new(config(0.8, 0, 1.0, 7), 3).unwrap();
        assert!(sampled.sample(&[f32::NEG_INFINITY; 3], &[]).is_err());
    }

    #[test]
    fn small_seeds_spread_over_the_first_draw() {
        // A raw xorshift state of 1..=64 shifts to a tiny first output, which lands on the same
        // first token for every small seed. Mixing the seed spreads them over the vocabulary.
        let logits = vec![0.0f32; 64];
        let first: std::collections::BTreeSet<u32> = (1..=64u64)
            .map(|seed| {
                let mut s = Sampler::new(config(1.0, 0, 1.0, seed), logits.len()).unwrap();
                s.sample(&logits, &[]).unwrap()
            })
            .collect();
        assert!(first.len() >= 20, "64 seeds gave only {} distinct first tokens", first.len());
    }

    #[test]
    fn tiny_temperature_stays_finite_and_picks_the_top_token() {
        // Scaling by 1 / 1e-38 sends every logit to f32 infinity. Dividing in f64 keeps the
        // weights finite, so the draw lands on the largest logit and not the lowest token ID.
        let logits = [39.0f32, 40.0, 1.0];
        let mut s = Sampler::new(config(1e-38, 0, 1.0, 99), logits.len()).unwrap();
        for _ in 0..8 {
            assert_eq!(s.sample(&logits, &[]).unwrap(), 1);
        }
        let mut narrow = Sampler::new(config(1e-38, 2, 0.9, 99), logits.len()).unwrap();
        assert_eq!(narrow.sample(&logits, &[]).unwrap(), 1);
    }

    #[test]
    fn top_k_zero_draws_the_same_tokens_as_an_explicit_full_top_k() {
        // Both see the whole vocabulary, so the set of tokens either can draw is the same.
        // Only the nucleus boundary matters, not the order candidates are visited in.
        let logits: Vec<f32> = (0..512).map(|i| ((i * 37) % 211) as f32 * 0.05).collect();
        let draws = |top_k: usize| -> std::collections::BTreeSet<u32> {
            let mut s = Sampler::new(config(0.7, top_k, 0.95, 2024), logits.len()).unwrap();
            (0..4000).map(|_| s.sample(&logits, &[]).unwrap()).collect()
        };
        let all = draws(0);
        let explicit = draws(logits.len());
        assert_eq!(all, explicit, "top_k = 0 must keep exactly the same nucleus");
        assert!(all.len() > 1 && all.len() < logits.len(), "nucleus should be a real subset");
    }

    #[test]
    fn top_k_zero_follows_the_softmax_distribution() {
        // Softmax at temperature 1 of [0, 1, 2] is about [0.09, 0.2447, 0.6652].
        let logits = [0.0f32, 1.0, 2.0];
        let mut s = Sampler::new(config(1.0, 0, 1.0, 31337), 3).unwrap();
        let mut counts = [0u32; 3];
        const DRAWS: u32 = 60_000;
        for _ in 0..DRAWS {
            counts[s.sample(&logits, &[]).unwrap() as usize] += 1;
        }
        for (token, expected) in [0.0900f64, 0.2447, 0.6652].iter().enumerate() {
            let seen = f64::from(counts[token]) / f64::from(DRAWS);
            assert!(
                (seen - expected).abs() < 0.01,
                "token {token}: drew {seen:.4}, softmax says {expected:.4}"
            );
        }
    }

    #[test]
    fn every_mode_follows_the_exact_distribution_over_a_large_vocabulary() {
        let logits: Vec<f32> = (0..40_000u32)
            .map(|i| if i % 9_973 == 7 { 9.0 + (i / 9_973) as f32 * 0.4 } else { (i % 97) as f32 * 0.02 - 6.0 })
            .collect();
        let weights: Vec<f64> = logits.iter().map(|&l| (f64::from(l) / 0.8).exp()).collect();
        for (top_k, top_p) in [(0, 1.0), (0, 0.9), (3, 1.0), (40, 0.95)] {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
            order.truncate(if top_k == 0 { logits.len() } else { top_k });
            let total: f64 = order.iter().map(|&i| weights[i]).sum();
            let mut mass = 0.0;
            order.retain(|&i| {
                let inside = mass < f64::from(top_p) * total;
                mass += weights[i];
                inside
            });
            let kept: f64 = order.iter().map(|&i| weights[i]).sum();

            let mut sampler = Sampler::new(config(0.8, top_k, top_p, 4242), logits.len()).unwrap();
            let mut counts = std::collections::HashMap::<u32, u32>::new();
            const DRAWS: u32 = 20_000;
            for _ in 0..DRAWS {
                *counts.entry(sampler.sample(&logits, &[]).unwrap()).or_default() += 1;
            }
            assert!(counts.keys().all(|&t| order.contains(&(t as usize))), "{top_k} {top_p}");
            for &token in order.iter().take(5) {
                let seen = f64::from(counts.get(&(token as u32)).copied().unwrap_or(0)) / f64::from(DRAWS);
                let expected = weights[token] / kept;
                assert!((seen - expected).abs() < 0.015, "{top_k} {top_p} token {token}: {seen} {expected}");
            }
        }
    }

    #[test]
    fn top_p_keeps_only_the_nucleus() {
        // Softmax at temperature 1 is about [0.9909, 0.0090, 0.0001], so top_p = 0.9 keeps one token.
        let logits = [10.0f32, 5.3, 0.0];
        let mut s = Sampler::new(config(1.0, 0, 0.9, 5), 3).unwrap();
        for _ in 0..64 {
            assert_eq!(s.sample(&logits, &[]).unwrap(), 0);
        }
        // With the whole distribution kept, the second token does come up.
        let mut wide = Sampler::new(config(1.0, 0, 1.0, 5), 3).unwrap();
        let drawn: Vec<u32> = (0..2048).map(|_| wide.sample(&logits, &[]).unwrap()).collect();
        assert!(drawn.contains(&1), "token 1 never drawn from the full distribution");
    }
}
