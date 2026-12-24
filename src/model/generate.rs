//! Single-sequence text generation on top of `InferenceEngine::forward_rows`.
//!
//! A decode round runs the one token whose K/V is still missing, plus any drafted tokens, and
//! asks for logits on every row. Sampling each row against the history it would have had makes
//! the drafted tokens either agree with plain decoding or be thrown away, so the emitted stream
//! is the same either way.

use std::time::Instant;

use crate::error::{Result, TandemError};
use crate::kv_cache::PagedKvManager;
use crate::memory::HostRamSnapshot;
use crate::model::ShortContext;
use crate::model::forward::{BatchRow, InferenceEngine, RowOutput};
use crate::model::scratch::{MAX_BATCH_ROWS, MAX_LOGIT_ROWS};
use crate::profiler::InferenceMetrics;
use crate::sampler::{Sampler, SamplerConfig};
use crate::speculative::{DraftConfig, RoundLimits, Speculator};

/// Sequence id of the engine's own single-sequence calls. Servers number requests from zero.
const LOCAL_SEQ: u64 = u64::MAX;

const MIB: f64 = 1024.0 * 1024.0;

#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub prompt: String,
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub stop_on_eos: bool,
    pub add_bos: Option<bool>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            max_tokens: 32,
            sampler: SamplerConfig::greedy(),
            stop_on_eos: true,
            add_bos: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    MaxTokens,
    EosToken,
    ContextFull,
}

impl StopReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaxTokens => "max_tokens",
            Self::EosToken => "eos_token",
            Self::ContextFull => "context_full",
        }
    }
}

/// What one speculative run proposed and kept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DraftStats {
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
}

impl DraftStats {
    pub fn accept_rate_pct(&self) -> f64 {
        if self.drafted == 0 {
            return 0.0;
        }
        self.accepted as f64 * 100.0 / self.drafted as f64
    }
}

#[derive(Debug, Clone)]
pub struct GenerateResult {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    /// The generated text. A stop token ends the answer and its own text is left out.
    pub text: String,
    pub stop_reason: StopReason,
    pub draft: DraftStats,
    pub metrics: InferenceMetrics,
}

/// Tokens and timings of one decode run.
struct Generation {
    tokens: Vec<u32>,
    stop_reason: StopReason,
    draft: DraftStats,
    ttft_ms: f64,
    decode_ms: f64,
    kv_blocks: usize,
}

impl InferenceEngine {
    /// Generates one completion without speculation.
    pub fn generate(&mut self, options: &GenerateOptions) -> Result<GenerateResult> {
        self.generate_with(options, DraftConfig::OFF)
    }

    /// Generates one completion, drafting ahead as `draft` allows.
    pub fn generate_with(
        &mut self,
        options: &GenerateOptions,
        draft: DraftConfig,
    ) -> Result<GenerateResult> {
        const CONTEXT: &str = "InferenceEngine::generate";
        if options.max_tokens == 0 {
            return Err(TandemError::invalid_input(CONTEXT, "max_tokens must be greater than 0"));
        }
        options.sampler.validate()?;
        let add_bos = options.add_bos.unwrap_or(self.config().add_bos_token);
        let prompt = self.tokenizer().encode(&options.prompt, add_bos);
        let max_context = self.config().max_context_length;
        if prompt.is_empty() || prompt.len() > max_context {
            return Err(TandemError::invalid_input(
                CONTEXT,
                ShortContext::explain(
                    self.short_context().filter(|_| !prompt.is_empty()),
                    format!("prompt has {} tokens, expected 1 to {max_context}", prompt.len()),
                ),
            ));
        }

        let replays_before = self.graph_replays();
        self.reset_pcie_traffic();
        let run = self.with_local_sequence(prompt.len(), |engine| {
            engine.generate_tokens(&prompt, options, draft)
        })?;
        let metrics = self.metrics(prompt.len(), &run, self.graph_replays() - replays_before)?;
        Ok(GenerateResult {
            text: self.visible_text(&run.tokens),
            prompt_tokens: prompt,
            generated_tokens: run.tokens,
            stop_reason: run.stop_reason,
            draft: run.draft,
            metrics,
        })
    }

    /// Logits after the last of `tokens`.
    pub fn forward_logits_for_tokens(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(TandemError::invalid_input(
                "InferenceEngine::forward_logits_for_tokens",
                "tokens must not be empty",
            ));
        }
        self.with_local_sequence(tokens.len(), |engine| {
            engine.prefill(LOCAL_SEQ, tokens, 0)?;
            Ok(engine.logits(0).to_vec())
        })
    }

    /// Runs `tokens` from `start_pos` in chunks and leaves logits for the last one.
    pub fn prefill(&mut self, seq: u64, tokens: &[u32], start_pos: usize) -> Result<()> {
        self.prefill_for(RowOutput::Logits, seq, tokens, start_pos)
    }

    fn prefill_for(
        &mut self,
        last_output: RowOutput,
        seq: u64,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(TandemError::invalid_input(
                "InferenceEngine::prefill",
                "tokens must not be empty",
            ));
        }
        let rows: Vec<BatchRow> = tokens
            .iter()
            .enumerate()
            .map(|(i, &token)| BatchRow {
                seq,
                token,
                pos: start_pos + i,
                output: if i + 1 == tokens.len() { last_output } else { RowOutput::Nothing },
            })
            .collect();
        rows.chunks(MAX_BATCH_ROWS).try_for_each(|chunk| self.forward_rows(chunk))
    }

    /// Runs `body` with KV for `tokens` tokens and releases it however `body` ends.
    fn with_local_sequence<T>(
        &mut self,
        tokens: usize,
        body: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.kv_mut().prepare(PagedKvManager::blocks_for_tokens(tokens));
        let allocated = self.kv_mut().allocate_sequence(LOCAL_SEQ, tokens);
        allocated.map_err(|error| self.explain_a_full_cache(error))?;
        let result = body(self);
        self.kv_mut().release_sequence(LOCAL_SEQ);
        result.map_err(|error| self.explain_a_full_cache(error))
    }

    fn explain_a_full_cache(&self, error: TandemError) -> TandemError {
        match (error, self.kv().refusal()) {
            (TandemError::OutOfVram { .. }, Some(reason)) => TandemError::invalid_input("InferenceEngine::generate", reason),
            (error, _) => error,
        }
    }

    /// Text of `tokens` without the stop token that ended them.
    fn visible_text(&self, tokens: &[u32]) -> String {
        let tokenizer = self.tokenizer();
        let visible: Vec<u32> =
            tokens.iter().copied().filter(|&t| !tokenizer.is_stop_token(t)).collect();
        tokenizer.decode(&visible)
    }

    fn generate_tokens(
        &mut self,
        prompt: &[u32],
        options: &GenerateOptions,
        draft: DraftConfig,
    ) -> Result<Generation> {
        let mut sampler = Sampler::new(options.sampler, self.config().vocab_size)?;
        let mut speculator = Speculator::new(draft, self.is_hybrid(), self.draft_block_size().is_some());
        let mut history = prompt.to_vec();

        let started = Instant::now();
        self.prefill_for(RowOutput::for_sampler(&sampler), LOCAL_SEQ, prompt, 0)?;
        history.push(self.sample_row(0, &mut sampler, &history)?);
        let ttft_ms = elapsed_ms(started);

        let decode_started = Instant::now();
        let mut stop = self.stop_reason(&history, prompt.len(), options);
        while stop.is_none() {
            stop = self.decode_round(
                &mut history,
                prompt.len(),
                options,
                &mut sampler,
                &mut speculator,
            )?;
        }
        Ok(Generation {
            tokens: history.split_off(prompt.len()),
            stop_reason: stop.unwrap_or(StopReason::MaxTokens),
            draft: DraftStats {
                rounds: speculator.rounds(),
                drafted: speculator.drafted(),
                accepted: speculator.accepted(),
            },
            ttft_ms,
            decode_ms: elapsed_ms(decode_started),
            kv_blocks: self.active_kv_blocks(),
        })
    }

    /// Runs the pending token and any draft behind it, then keeps the sampled tokens up to the
    /// first one the draft got wrong. Returns the reason to stop, if one came up.
    fn decode_round(
        &mut self,
        history: &mut Vec<u32>,
        prompt_len: usize,
        options: &GenerateOptions,
        sampler: &mut Sampler,
        speculator: &mut Speculator,
    ) -> Result<Option<StopReason>> {
        let budget = self.draft_budget(history.len(), prompt_len, options);
        // The last token of the history is the one whose K/V has not been written yet.
        let base = history.len() - 1;
        let limits = RoundLimits { budget, other_rows: 0, other_tokens: 0 };
        let draft = speculator.propose(history, limits, &self.pass_costs(), || {
            self.try_draft_block(LOCAL_SEQ, history[base], base)
        })?;
        let output = RowOutput::for_sampler(sampler);
        let mut rows = Vec::with_capacity(draft.len() + 1);
        rows.push(BatchRow { seq: LOCAL_SEQ, token: history[base], pos: base, output });
        for (j, &token) in draft.iter().enumerate() {
            rows.push(BatchRow { seq: LOCAL_SEQ, token, pos: base + 1 + j, output });
        }
        for row in &rows {
            self.kv_mut().append_token_slot(LOCAL_SEQ, row.pos + 1)?;
        }
        self.forward_rows(&rows)?;

        let engine = &*self;
        let (accepted, stop) = verify_round(
            &draft,
            history,
            |i, history| engine.sample_row(i, sampler, history),
            |tokens| engine.stop_reason(tokens, prompt_len, options),
        )?;
        speculator.record(draft.len(), accepted);
        if !draft.is_empty() {
            // Everything the draft got wrong is still in the KV cache, so cut it back to the
            // tokens the run actually kept. The last token's K/V is written next round.
            self.kv_mut().truncate_sequence(LOCAL_SEQ, history.len() - 1)?;
        }
        Ok(stop)
    }

    /// Draft tokens that still fit in this run's token budget, its context and one batch.
    fn draft_budget(
        &self,
        history_len: usize,
        prompt_len: usize,
        options: &GenerateOptions,
    ) -> usize {
        let generated = history_len - prompt_len;
        let room_in_context = self.config().max_context_length.saturating_sub(history_len);
        options
            .max_tokens
            .saturating_sub(generated + 1)
            .min(room_in_context)
            .min(MAX_LOGIT_ROWS - 1)
    }

    /// Why generation ends after the last token of `history`, if it does.
    fn stop_reason(
        &self,
        history: &[u32],
        prompt_len: usize,
        options: &GenerateOptions,
    ) -> Option<StopReason> {
        let token = *history.last()?;
        if options.stop_on_eos && self.tokenizer().is_stop_token(token) {
            return Some(StopReason::EosToken);
        }
        if history.len() - prompt_len >= options.max_tokens {
            return Some(StopReason::MaxTokens);
        }
        if history.len() > self.config().max_context_length {
            return Some(StopReason::ContextFull);
        }
        None
    }

    fn metrics(
        &self,
        prompt_tokens: usize,
        run: &Generation,
        graph_replays: u64,
    ) -> Result<InferenceMetrics> {
        let decode_steps = (run.tokens.len() - 1) as f64;
        let per_second = |count: f64, ms: f64| if ms > 0.0 { count * 1000.0 / ms } else { 0.0 };
        let device_used_vram_mib = self.device_used_bytes()? as f64 / MIB;
        Ok(InferenceMetrics {
            model_arch: self.config().arch.as_str().to_string(),
            prompt_tokens,
            generated_tokens: run.tokens.len(),
            stop_reason: run.stop_reason.as_str().to_string(),
            ttft_ms: run.ttft_ms,
            tpot_ms: run.decode_ms / decode_steps.max(1.0),
            prefill_tps: per_second(prompt_tokens as f64, run.ttft_ms),
            decode_tps: per_second(decode_steps, run.decode_ms),
            graph_captures: self.graph_captures(),
            graph_replays,
            arena_vram_mib: self.model.mapped_vram_bytes() as f64 / MIB,
            device_used_vram_mib,
            peak_vram_mib: device_used_vram_mib,
            vram_budget_mib: self.model.budget.usable_bytes as f64 / MIB,
            kv_blocks_used: run.kv_blocks,
            kv_dtype: self.model.kv_dtype.as_str().to_string(),
            l2_window_mib: self.l2_window_mib(),
            free_os_ram_mib: HostRamSnapshot::query()?.available_physical_bytes as f64 / MIB,
        })
    }
}

fn elapsed_ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// Samples row `i` of a verify batch against the history that row was run with, and keeps going
/// only while the sampled token is the one the draft proposed. Row `i` of the batch holds the
/// logits that follow `history` plus the first `i` draft tokens, so every token this appends is
/// the token plain decoding would have produced. Returns how many draft tokens were accepted.
pub(crate) fn verify_round(
    draft: &[u32],
    history: &mut Vec<u32>,
    mut sample_row: impl FnMut(usize, &[u32]) -> Result<u32>,
    stop: impl Fn(&[u32]) -> Option<StopReason>,
) -> Result<(usize, Option<StopReason>)> {
    let mut accepted = 0usize;
    for i in 0..=draft.len() {
        let token = sample_row(i, history)?;
        history.push(token);
        let reason = stop(history);
        if reason.is_some() {
            return Ok((accepted, reason));
        }
        if i == draft.len() || token != draft[i] {
            return Ok((accepted, None));
        }
        accepted += 1;
    }
    Ok((accepted, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculative::NgramSpeculator;

    const VOCAB: usize = 24;
    const STOP_TOKEN: u32 = 0;

    /// A stand-in model whose logits depend on the last two tokens, so sampling a row against the
    /// wrong history gives a different token.
    fn model_logits(history: &[u32]) -> Vec<f32> {
        let a = u64::from(*history.last().unwrap_or(&1));
        let b = u64::from(history.get(history.len().wrapping_sub(2)).copied().unwrap_or(2));
        let seed = a.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(b * 1_442_695_041);
        (0..VOCAB)
            .map(|t| {
                let mixed = seed.wrapping_add((t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                ((mixed >> 33) % 1000) as f32 * 0.01
            })
            .collect()
    }

    fn stop_after(max_tokens: usize, prompt_len: usize) -> impl Fn(&[u32]) -> Option<StopReason> {
        move |tokens: &[u32]| {
            if *tokens.last().expect("non-empty") == STOP_TOKEN {
                return Some(StopReason::EosToken);
            }
            (tokens.len() - prompt_len >= max_tokens).then_some(StopReason::MaxTokens)
        }
    }

    /// Decodes with `drafts` supplying each round's proposal, mimicking what a verify batch
    /// returns: row `i` holds the logits after the first `i` draft tokens.
    fn decode(
        prompt: &[u32],
        max_tokens: usize,
        config: SamplerConfig,
        mut drafts: impl FnMut(&[u32]) -> Vec<u32>,
    ) -> (Vec<u32>, StopReason, usize) {
        let mut sampler = Sampler::new(config, VOCAB).expect("sampler");
        let stop = stop_after(max_tokens, prompt.len());
        let mut history = prompt.to_vec();
        history.push(sampler.sample(&model_logits(&history), &history).expect("first"));
        let mut accepted_total = 0usize;
        let mut reason = stop(&history);
        while reason.is_none() {
            let draft = drafts(&history);
            let rows: Vec<Vec<f32>> = (0..=draft.len())
                .map(|i| {
                    let mut seen = history.clone();
                    seen.extend_from_slice(&draft[..i]);
                    model_logits(&seen)
                })
                .collect();
            let (accepted, got) = verify_round(
                &draft,
                &mut history,
                |i, history| sampler.sample(&rows[i], history),
                &stop,
            )
            .expect("verify");
            accepted_total += accepted;
            reason = got;
        }
        (history.split_off(prompt.len()), reason.expect("reason"), accepted_total)
    }

    fn sampled_config() -> SamplerConfig {
        SamplerConfig { temperature: 0.8, top_k: 8, top_p: 0.9, repeat_penalty: 1.2, seed: 4242 }
    }

    /// Drafts the tokens a reference run produced, with the `wrong_at`-th one of each round
    /// replaced, so rounds end with every acceptance count in turn.
    fn partly_right_drafts(
        reference: Vec<u32>,
        prompt_len: usize,
        length: usize,
    ) -> impl FnMut(&[u32]) -> Vec<u32> {
        let mut round = 0usize;
        move |history: &[u32]| {
            let emitted = history.len() - prompt_len;
            let wrong_at = round % (length + 1);
            round += 1;
            (0..length)
                .map(|j| {
                    let right = reference.get(emitted + j).copied().unwrap_or(7);
                    if j == wrong_at { (right + 1) % VOCAB as u32 } else { right }
                })
                .collect()
        }
    }

    #[test]
    fn drafting_does_not_change_the_token_stream() {
        let prompt = [5u32, 6, 7, 5, 6, 7, 5, 6, 7];
        for config in [SamplerConfig::greedy(), sampled_config()] {
            let plain = decode(&prompt, 48, config, |_| Vec::new());

            // Drafts that are right up to one token, covering every acceptance count.
            let partly = decode(
                &prompt,
                48,
                config,
                partly_right_drafts(plain.0.clone(), prompt.len(), 5),
            );

            // Drafts of arbitrary tokens, so most rounds are rejected at the first one.
            let mut counter = 0u32;
            let noisy = decode(&prompt, 48, config, |_| {
                counter = counter.wrapping_add(7);
                (0..5).map(|j| (counter + j) % VOCAB as u32).collect()
            });

            // Drafts straight off the n-gram index.
            let mut spec = NgramSpeculator::new(DraftConfig::ngram(6), false);
            let looked_up = decode(&prompt, 48, config, |history| spec.propose(history, 6, 0));

            for (label, run) in [("partly right", &partly), ("noisy", &noisy), ("lookup", &looked_up)]
            {
                assert_eq!(plain.0, run.0, "{label} drafts changed the stream");
                assert_eq!(plain.1, run.1, "{label} drafts changed the stop reason");
            }
            assert!(partly.2 > 0, "drafts that are mostly right should be accepted");
        }
    }

    fn chi_square(counts: &[usize], logits: &[f32], temperature: f32) -> f64 {
        let weights: Vec<f64> = logits.iter().map(|&l| f64::from(l / temperature).exp()).collect();
        let (all, total) = (weights.iter().sum::<f64>(), counts.iter().sum::<usize>() as f64);
        weights.iter().zip(counts).map(|(w, &n)| (n as f64 - w / all * total).powi(2) / (w / all * total)).sum()
    }

    #[test]
    fn drafted_tokens_follow_the_distribution_of_the_model() {
        const ROUNDS: usize = 200_000;
        const CHI_SQUARE_LIMIT_23_FREEDOMS: f64 = 49.7;
        let logits_after = |seen: &[u32]| model_logits(seen).iter().map(|l| l * 0.2).collect::<Vec<f32>>();
        let start = [5u32, 6, 7];
        let first = logits_after(&start);
        let mut by_logit: Vec<u32> = (0..VOCAB as u32).collect();
        by_logit.sort_by(|&a, &b| first[b as usize].total_cmp(&first[a as usize]));
        for drafted in [by_logit[0], by_logit[VOCAB / 2], by_logit[VOCAB - 1]] {
            let draft = [drafted, 9];
            let rows = [first.clone(), logits_after(&[6, 7, drafted]), logits_after(&[7, drafted, 9])];
            let config =
                SamplerConfig { temperature: 0.8, top_k: 0, top_p: 1.0, repeat_penalty: 1.0, seed: 77 };
            let mut sampler = Sampler::new(config, VOCAB).expect("sampler");
            let mut counts = vec![vec![0usize; VOCAB]; rows.len()];
            for _ in 0..ROUNDS {
                let mut history = start.to_vec();
                verify_round(&draft, &mut history, |i, seen| sampler.sample(&rows[i], seen), |_| None)
                    .expect("verify");
                history[start.len()..].iter().zip(&mut counts).for_each(|(&token, count)| count[token as usize] += 1);
            }
            assert!(counts[1].iter().sum::<usize>() > 1_000, "token {drafted} was hardly ever accepted");
            for (row, count) in counts.iter().enumerate().take(2) {
                let distance = chi_square(count, &rows[row], config.temperature);
                assert!(distance < CHI_SQUARE_LIMIT_23_FREEDOMS, "draft {drafted}, row {row}: {distance:.1}");
            }
        }
    }

    #[test]
    fn a_wrong_draft_token_is_never_emitted() {
        // Every draft is wrong from the first token, so no draft token may reach the output.
        let prompt = [5u32, 6, 7];
        let plain = decode(&prompt, 40, SamplerConfig::greedy(), |_| Vec::new());
        let reference = plain.0.clone();
        let prompt_len = prompt.len();
        let wrong = decode(&prompt, 40, SamplerConfig::greedy(), |history: &[u32]| {
            let emitted = history.len() - prompt_len;
            (0..4)
                .map(|j| (reference.get(emitted + j).copied().unwrap_or(7) + 1) % VOCAB as u32)
                .collect()
        });
        assert_eq!(plain.0, wrong.0);
        assert_eq!(wrong.2, 0, "a draft token that differs was accepted");
    }

    #[test]
    fn a_stop_token_inside_a_draft_ends_the_run() {
        // Row 1 insists on the stop token, and the draft agrees, so the run must end there
        // instead of carrying on through the rest of the draft.
        let mut sampler = Sampler::new(SamplerConfig::greedy(), VOCAB).expect("sampler");
        let mut history = vec![1u32, 2, 3];
        let row = |winner: u32| {
            let mut logits = vec![0.0f32; VOCAB];
            logits[winner as usize] = 9.0;
            logits
        };
        let rows = [row(11), row(STOP_TOKEN), row(12), row(13)];
        let draft = [11u32, STOP_TOKEN, 12];
        let (accepted, reason) = verify_round(
            &draft,
            &mut history,
            |i, history| sampler.sample(&rows[i], history),
            &stop_after(100, 3),
        )
        .expect("verify");
        assert_eq!(accepted, 1);
        assert_eq!(reason, Some(StopReason::EosToken));
        assert_eq!(history, vec![1, 2, 3, 11, STOP_TOKEN]);
    }

    #[test]
    fn max_tokens_cuts_an_accepted_draft_short() {
        let prompt = [5u32, 6, 7, 5, 6, 7, 5, 6, 7];
        let reference = decode(&prompt, 64, SamplerConfig::greedy(), |_| Vec::new()).0;
        for max_tokens in 1..12usize {
            let drafts = partly_right_drafts(reference.clone(), prompt.len(), 6);
            let (tokens, reason, _) = decode(&prompt, max_tokens, SamplerConfig::greedy(), drafts);
            assert!(tokens.len() <= max_tokens, "emitted past the token budget");
            if reason == StopReason::MaxTokens {
                assert_eq!(tokens.len(), max_tokens);
            }
            assert_eq!(tokens, reference[..tokens.len()], "stream changed under a short budget");
        }
    }
}
