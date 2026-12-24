use crate::error::Result;
use crate::model::dflash::DraftBlock;
use crate::speculative::costs::{PassCosts, PassSize};
use crate::speculative::{DEFAULT_MAX_DRAFT_TOKENS, DraftConfig, LONGEST_COPY, NgramSpeculator};

const MEMORY: f32 = 0.85;
const FIRST_PROMISED: f32 = 2.0;
const FIRST_SENT: f32 = 7.0;
const FIRST_ROUNDS: f32 = 2.0;
const FIRST_WAIT: usize = 16;
const LONGEST_WAIT: usize = 128;
const TRUST_MEMORY: f32 = 0.95;
const TRUST_WEIGHT: f32 = 8.0;
const DRAFT_SIZES: [usize; 5] = [1, 3, 7, 15, LONGEST_COPY];
const LEAST_MATCH_TO_EXTEND: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    Nothing,
    Context,
    Model,
}

#[derive(Debug, Clone, Copy)]
struct Average {
    total: f32,
    weight: f32,
}

impl Average {
    fn new(value: f32, weight: f32) -> Self {
        Self { total: value * weight, weight }
    }

    fn value(self) -> f32 {
        self.total / self.weight
    }

    fn with(self, total: f32, weight: f32, memory: f32) -> Self {
        Self { total: self.total * memory + total, weight: self.weight * memory + weight }
    }
}

#[derive(Debug, Clone, Copy)]
struct Round {
    source: Source,
    others: f32,
    cost: f32,
    promised: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct RoundLimits {
    pub budget: usize,
    pub other_rows: usize,
    pub other_tokens: usize,
}

#[derive(Debug)]
pub struct Speculator {
    context: NgramSpeculator,
    longest_copy: usize,
    has_model: bool,
    promised: Average,
    sent: Average,
    trust: Average,
    pace: Option<Average>,
    waited: usize,
    wait: usize,
    round: Option<Round>,
    drafted: u64,
    accepted: u64,
    rounds: u64,
}

struct Offer {
    draft: Vec<u32>,
    promised: f32,
    gain: f32,
}

impl Speculator {
    pub fn new(config: DraftConfig, split_model: bool, has_model: bool) -> Self {
        Self {
            context: NgramSpeculator::new(config, split_model),
            longest_copy: config.longest_copy,
            has_model: has_model && config.is_enabled(),
            promised: Average::new(FIRST_PROMISED, FIRST_ROUNDS),
            sent: Average::new(0.0, 0.0),
            trust: Average::new(1.0, TRUST_WEIGHT),
            pace: None,
            waited: 0,
            wait: FIRST_WAIT,
            round: None,
            drafted: 0,
            accepted: 0,
            rounds: 0,
        }
    }

    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    pub fn drafted(&self) -> u64 {
        self.drafted
    }

    pub fn accepted(&self) -> u64 {
        self.accepted
    }

    pub fn propose(
        &mut self,
        history: &[u32],
        limits: RoundLimits,
        costs: &PassCosts,
        run_model: impl FnOnce() -> Result<Option<DraftBlock>>,
    ) -> Result<Vec<u32>> {
        if !self.has_model {
            return Ok(self.context.propose(history, limits.budget, limits.other_rows));
        }
        let limits = RoundLimits { budget: limits.budget.min(self.longest_draft(limits.other_rows)), ..limits };
        let position = history.len();
        let plain_size = PassSize {
            rows: limits.other_rows + 1,
            sequence_tokens: limits.other_tokens + position,
            row_tokens: limits.other_tokens + position,
        };
        let pass = |tokens: usize| costs.pass(plain_size.with_draft(tokens, position));
        let others = limits.other_rows as f32;
        let pace = self.pace.map_or(plain_size.rows as f32 / pass(0), Average::value);
        let gain = |kept: f32, cost: f32| others + kept - pace * cost;
        let plain = Offer { draft: Vec::new(), promised: 0.0, gain: gain(1.0, pass(0)) };
        let context = self.context_offer(history, limits.budget, pass, gain);
        let best = if context.gain > plain.gain { context } else { plain };

        if limits.budget > 0 && self.wants_model(&best, costs.block(), pass, gain)
            && let Some(block) = run_model()?
        {
            let block = self.extended(block, history, limits.budget);
            let offer = self.model_offer(&block, limits.budget, pass, gain);
            let cost = costs.block() + pass(offer.draft.len());
            self.round = Some(Round { source: Source::Model, others, cost, promised: offer.promised });
            return Ok(offer.draft);
        }
        let source = if best.draft.is_empty() { Source::Nothing } else { Source::Context };
        self.round = Some(Round { source, others, cost: pass(best.draft.len()), promised: best.promised });
        Ok(best.draft)
    }

    pub fn record(&mut self, drafted: usize, accepted: usize) {
        if drafted > 0 {
            self.rounds += 1;
            self.drafted += drafted as u64;
            self.accepted += accepted as u64;
        }
        if !self.has_model {
            if drafted > 0 {
                self.context.record(drafted, accepted);
            }
            return;
        }
        let kept = (accepted + 1) as f32;
        let Some(Round { source, others, cost, promised }) = self.round.take() else {
            return;
        };
        match source {
            Source::Nothing => {}
            Source::Context => self.context.record(drafted, accepted),
            Source::Model => {
                let of_the_drafter = |tokens: f32| tokens.min(DEFAULT_MAX_DRAFT_TOKENS as f32);
                self.promised = self.promised.with(of_the_drafter(promised), 1.0, MEMORY);
                self.sent = self.sent.with(of_the_drafter(drafted as f32), 1.0, MEMORY);
                if drafted > 0 {
                    self.trust = self.trust.with(accepted as f32, promised, TRUST_MEMORY);
                }
            }
        }
        let empty = Average { total: 0.0, weight: 0.0 };
        self.pace = Some(self.pace.unwrap_or(empty).with(others + kept, cost, MEMORY));
    }

    fn wants_model(
        &mut self,
        best: &Offer,
        block_cost: f32,
        pass: impl Fn(usize) -> f32,
        gain: impl Fn(f32, f32) -> f32,
    ) -> bool {
        let usual_tokens = if self.sent.weight > 0.0 { self.sent.value() } else { FIRST_SENT };
        let usual_cost = block_cost + pass(usual_tokens.round() as usize);
        let usual_kept = 1.0 + self.trusted_share() * self.promised.value();
        if gain(usual_kept, usual_cost) > best.gain {
            (self.waited, self.wait) = (0, FIRST_WAIT);
            return true;
        }
        self.waited += 1;
        if self.waited < self.wait || !best.draft.is_empty() {
            return false;
        }
        self.waited = 0;
        self.wait = (self.wait * 2).min(LONGEST_WAIT);
        true
    }

    fn context_offer(
        &mut self,
        history: &[u32],
        budget: usize,
        cost: impl Fn(usize) -> f32,
        gain: impl Fn(f32, f32) -> f32,
    ) -> Offer {
        let (tokens, chance) = self.context.offer(history, budget);
        let kept = |size: usize| (1..=size).map(|i| chance.powi(i as i32)).sum::<f32>();
        best_size(tokens, kept, cost, gain)
    }

    fn trusted_share(&self) -> f32 {
        self.trust.value().min(1.0)
    }

    fn longest_draft(&self, other_rows: usize) -> usize {
        if other_rows == 0 { self.longest_copy } else { self.context.max_draft }
    }

    fn extended(&self, block: DraftBlock, history: &[u32], budget: usize) -> DraftBlock {
        let room = budget.saturating_sub(block.tokens.len());
        if room == 0 {
            return block;
        }
        let text = [history, &block.tokens].concat();
        let Some((more, chance)) = self.context.continued(&text, room, LEAST_MATCH_TO_EXTEND) else {
            return block;
        };
        DraftBlock {
            chances: [block.chances, vec![chance; more.len()]].concat(),
            tokens: [block.tokens, more].concat(),
        }
    }

    fn model_offer(
        &self,
        block: &DraftBlock,
        budget: usize,
        cost: impl Fn(usize) -> f32,
        gain: impl Fn(f32, f32) -> f32,
    ) -> Offer {
        let trust = self.trusted_share();
        let reach: Vec<f32> = block
            .chances
            .iter()
            .scan(1.0f32, |reach, chance| {
                *reach *= chance;
                Some(*reach)
            })
            .collect();
        let tokens = block.tokens.iter().copied().take(budget).collect();
        let promised = |size: usize| reach[..size].iter().sum::<f32>();
        let offer = best_size(tokens, |size| trust * promised(size), cost, gain);
        Offer { promised: promised(offer.draft.len()), ..offer }
    }
}

fn best_size(
    mut tokens: Vec<u32>,
    kept: impl Fn(usize) -> f32,
    cost: impl Fn(usize) -> f32,
    gain: impl Fn(f32, f32) -> f32,
) -> Offer {
    let offer = |size: usize| (size, kept(size), gain(1.0 + kept(size), cost(size)));
    let (size, kept, gain) = DRAFT_SIZES
        .into_iter()
        .filter(|&size| size <= tokens.len())
        .map(offer)
        .fold(offer(0), |best, next| if next.2 > best.2 { next } else { best });
    tokens.truncate(size);
    Offer { draft: tokens, promised: kept, gain }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALONE: RoundLimits = RoundLimits { budget: 15, other_rows: 0, other_tokens: 0 };

    fn speculator() -> Speculator {
        Speculator::new(DraftConfig::ngram(15), false, true)
    }

    fn block(chance: f32) -> DraftBlock {
        DraftBlock { tokens: (900..915).collect(), chances: vec![chance; 15] }
    }

    fn fresh_text(tokens: usize) -> Vec<u32> {
        (0..tokens as u32).map(|i| 1000 + i).collect()
    }

    #[test]
    fn draft_length_follows_the_chances_of_the_model() {
        let costs = PassCosts::new(false);
        let drafted = [0.05, 0.3, 0.99].map(|chance| {
            let draft = speculator().propose(&fresh_text(50), ALONE, &costs, || Ok(Some(block(chance))));
            draft.expect("propose").len()
        });
        assert!(drafted.is_sorted_by(|a, b| a < b), "{drafted:?}");
        assert_eq!(drafted[2], 15);
    }

    #[test]
    fn a_model_that_is_always_wrong_costs_under_three_percent() {
        let costs = PassCosts::new(false);
        let mut spec = speculator();
        let (mut spent, mut plain) = (0.0, 0.0);
        for round in 0..320 {
            let history = fresh_text(100 + round);
            let size = PassSize { rows: 1, sequence_tokens: history.len(), row_tokens: history.len() };
            let mut ran = false;
            let draft = spec
                .propose(&history, ALONE, &costs, || {
                    ran = true;
                    Ok(Some(block(0.6)))
                })
                .expect("propose");
            spec.record(draft.len(), 0);
            plain += costs.pass(size);
            spent += costs.pass(size.with_draft(draft.len(), history.len()));
            spent += if ran { costs.block() } else { 0.0 };
        }
        assert!(spent < plain * 1.03, "{spent} against {plain}");
    }

    #[test]
    fn trust_settles_at_the_share_of_the_promised_tokens_that_is_kept() {
        let costs = PassCosts::new(false);
        let mut spec = speculator();
        for round in 0..200 {
            let draft = spec.propose(&fresh_text(100 + round), ALONE, &costs, || Ok(Some(block(0.95)))).expect("propose");
            let promised = spec.round.expect("a round").promised;
            spec.record(draft.len(), (promised / 2.0).round() as usize);
        }
        let trust = spec.trust.value();
        assert!((trust - 0.5).abs() < 0.05, "{trust} instead of 0.5");
    }

    #[test]
    fn one_unlucky_stretch_does_not_stop_a_drafter_that_pays() {
        let costs = PassCosts::new(false);
        let mut spec = speculator();
        let mut runs = 0;
        for round in 0..120 {
            let draft = spec.propose(&fresh_text(100 + round), ALONE, &costs, || {
                runs += 1;
                Ok(Some(block(0.6)))
            });
            let drafted = draft.expect("propose").len();
            spec.record(drafted, if round % 12 < 6 { 0 } else { drafted.min(3) });
        }
        assert!(runs > 110, "the drafter ran in {runs} of 120 rounds");
    }

    #[test]
    fn a_model_that_recovers_is_used_again() {
        let costs = PassCosts::new(false);
        let mut spec = speculator();
        let mut runs = [0usize; 2];
        for round in 0..600 {
            let is_good = round >= 200;
            let history = fresh_text(100 + round);
            let run = |runs: &mut usize| {
                *runs += 1;
                Ok(Some(block(if is_good { 0.95 } else { 0.3 })))
            };
            let draft = spec.propose(&history, ALONE, &costs, || run(&mut runs[usize::from(is_good)])).expect("propose");
            spec.record(draft.len(), if is_good { draft.len() } else { 0 });
        }
        assert!(runs[0] < 30, "{runs:?}");
        assert!(runs[1] > 250, "{runs:?}");
    }

    #[test]
    fn the_first_round_after_a_prompt_drafts() {
        let costs = PassCosts::new(false);
        let mut spec = speculator();
        spec.record(0, 0);
        let draft = spec.propose(&fresh_text(50), ALONE, &costs, || Ok(Some(block(0.95)))).expect("propose");
        assert!(!draft.is_empty(), "a round that ends a prompt must not count");

        spec.record(draft.len(), draft.len());
        let pace = spec.pace.expect("one round").value();
        spec.record(0, 0);
        assert_eq!(spec.pace.expect("one round").value(), pace, "a prompt read again must not count");
    }

    #[test]
    fn a_drafter_that_was_useful_again_is_retried_as_soon_as_a_new_one() {
        let costs = PassCosts::new(false);
        let mut spec = speculator();
        let mut round = 0;
        let mut quiet_rounds = |rounds: usize, is_good: bool| {
            let mut gaps = vec![0usize];
            for _ in 0..rounds {
                round += 1;
                let mut ran = false;
                let draft = spec.propose(&fresh_text(100 + round), ALONE, &costs, || {
                    ran = true;
                    Ok(Some(block(if is_good { 0.95 } else { 0.3 })))
                });
                let drafted = draft.expect("propose").len();
                spec.record(drafted, if is_good { drafted } else { 0 });
                if ran { gaps.push(0) } else { *gaps.last_mut().expect("a gap") += 1 }
            }
            gaps.into_iter().filter(|&gap| gap > 0).collect::<Vec<usize>>()
        };
        let first = quiet_rounds(400, false)[0];
        quiet_rounds(300, true);
        let again = quiet_rounds(400, false)[0];
        assert_eq!(again, first);
    }

    #[test]
    fn a_proven_repeat_is_copied_without_running_the_model() {
        let costs = PassCosts::new(false);
        let mut spec = speculator();
        let history: Vec<u32> = (0..200).map(|i| 1000 + i % 40).collect();
        let mut runs = 0;
        for _ in 0..30 {
            let draft = spec.propose(&history, ALONE, &costs, || {
                runs += 1;
                Ok(Some(block(0.5)))
            });
            let draft = draft.expect("propose");
            let accepted = if draft.first() == Some(&1000) { draft.len() } else { 0 };
            spec.record(draft.len(), accepted);
        }
        assert!(runs < 15, "the model ran {runs} times");
    }

    #[test]
    fn a_missing_block_falls_back_to_plain_decoding() {
        let draft = speculator().propose(&fresh_text(50), ALONE, &PassCosts::new(false), || Ok(None));
        assert!(draft.expect("propose").is_empty());
    }

    #[test]
    fn nothing_runs_without_a_budget_or_with_drafting_off() {
        let costs = PassCosts::new(false);
        let never = || -> Result<Option<DraftBlock>> { panic!("the model must not run") };
        let limits = RoundLimits { budget: 0, ..ALONE };
        assert!(speculator().propose(&fresh_text(50), limits, &costs, never).expect("propose").is_empty());
        let mut off = Speculator::new(DraftConfig::OFF, false, true);
        assert!(off.propose(&fresh_text(50), ALONE, &costs, never).expect("propose").is_empty());
    }

    const WIDE: RoundLimits = RoundLimits { budget: 31, other_rows: 0, other_tokens: 0 };

    fn repeating_text() -> Vec<u32> {
        (0..200).map(|i| 1000 + i % 40).collect()
    }

    fn text_with_a_copy_of_the_block() -> Vec<u32> {
        let copied = (890..940).chain(5000..5030).chain(890..900);
        repeating_text().into_iter().chain(copied).collect()
    }

    fn proven(config: DraftConfig) -> Speculator {
        let mut spec = Speculator::new(config, false, true);
        for _ in 0..12 {
            spec.context.offer(&repeating_text(), 15);
            spec.context.record(15, 15);
        }
        spec
    }

    #[test]
    fn a_proven_repeat_is_copied_past_the_length_of_the_drafter() {
        let costs = PassCosts::new(false);
        let mut spec = proven(DraftConfig::STANDARD);
        let mut longest = Vec::new();
        for _ in 0..30 {
            let draft = spec.propose(&repeating_text(), WIDE, &costs, || Ok(Some(block(0.5)))).expect("propose");
            let accepted = if draft.first() == Some(&1000) { draft.len() } else { 0 };
            spec.record(draft.len(), accepted);
            longest = if draft.len() > longest.len() { draft } else { longest };
        }
        assert_eq!(longest, (1000..1023).collect::<Vec<u32>>());
    }

    #[test]
    fn a_block_that_lands_in_an_earlier_text_goes_on_with_it() {
        let costs = PassCosts::new(false);
        let mut spec = proven(DraftConfig::STANDARD);
        let history = text_with_a_copy_of_the_block();
        spec.context.offer(&history, 0);
        let extended = spec.extended(block(0.999), &history, 23);
        assert_eq!(extended.tokens, (900..923).collect::<Vec<u32>>());
        assert_eq!(extended.chances.len(), 23);
        assert_eq!(speculator().extended(block(0.999), &fresh_text(50), 23).tokens.len(), 15);
        assert_eq!(spec.extended(block(0.999), &history, 15).tokens.len(), 15);

        let size = PassSize { rows: 1, sequence_tokens: 100, row_tokens: 100 };
        let pass = |tokens: usize| costs.pass(size.with_draft(tokens, 100));
        let offer = spec.model_offer(&extended, 23, pass, |kept, cost| kept - cost / pass(0));
        assert_eq!(offer.draft.len(), 23);
        spec.round = Some(Round { source: Source::Model, others: 0.0, cost: 20.0, promised: offer.promised });
        spec.record(23, 23);
        assert!(spec.sent.value() <= 15.0 && spec.promised.value() <= 15.0, "{:?} {:?}", spec.sent, spec.promised);
    }

    #[test]
    fn drafts_stay_short_beside_other_users_and_under_a_smaller_limit() {
        let costs = PassCosts::new(false);
        let busy = RoundLimits { other_rows: 1, other_tokens: 200, ..WIDE };
        for (config, limits, most) in [
            (DraftConfig::STANDARD, WIDE, 23),
            (DraftConfig::STANDARD, busy, 15),
            (DraftConfig::ngram(15), WIDE, 15),
            (DraftConfig::ngram(7), WIDE, 7),
        ] {
            for history in [repeating_text(), text_with_a_copy_of_the_block()] {
                let mut spec = proven(config);
                let lengths = (0..30).map(|_| {
                    let draft = spec.propose(&history, limits, &costs, || Ok(Some(block(0.999)))).expect("propose");
                    spec.record(draft.len(), draft.len());
                    draft.len()
                });
                assert_eq!(lengths.max(), Some(most), "{config:?} {limits:?}");
            }
        }
    }
}
