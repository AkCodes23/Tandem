//! Lookup drafter for speculative decoding.
//!
//! It proposes the tokens that followed the longest earlier match of the text so far. It holds no
//! weights and no copy of the history: the caller owns the history and passes it in.

mod choice;
mod costs;

use std::collections::HashMap;

pub use choice::{RoundLimits, Speculator};
pub use costs::{PassCosts, PassSize};

const KEY_TOKENS: usize = 2;
const MAX_CANDIDATES: usize = 32;
const MAX_MATCH_TOKENS: usize = 16;
const DRAFT_SIZES: [usize; 4] = [1, 3, 7, 15];
const ALONE_COST: StepCost = StepCost { several_rows: 0.0, row: 0.007, row_per_context_token: 0.0018 / 1000.0 };
const GPU_COST: StepCost = StepCost { several_rows: 0.0, row: 0.02, row_per_context_token: 0.05 / 1000.0 };
const SPLIT_COST: StepCost = StepCost { several_rows: 0.13, row: 0.035, row_per_context_token: 0.025 / 1000.0 };
const MATCH_CLASSES: usize = 5;
const FIRST_ODDS: [f32; MATCH_CLASSES] = [0.2, 0.3, 0.4, 0.6, 0.8];
const ODDS_WEIGHT: f32 = 3.0;
const MEMORY: f32 = 0.9;
const RECOVERY: f32 = 0.02;

pub const DEFAULT_MAX_DRAFT_TOKENS: usize = 15;
const LONGEST_COPY: usize = 23;

/// How generation drafts. `max_draft_tokens == 0` turns speculation off.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftConfig {
    pub max_draft_tokens: usize,
    longest_copy: usize,
}

impl DraftConfig {
    /// Plain decoding, one token per forward pass.
    pub const OFF: Self = Self { max_draft_tokens: 0, longest_copy: 0 };

    pub const STANDARD: Self = Self { max_draft_tokens: DEFAULT_MAX_DRAFT_TOKENS, longest_copy: LONGEST_COPY };

    pub fn ngram(max_draft_tokens: usize) -> Self {
        Self { max_draft_tokens, longest_copy: max_draft_tokens }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_draft_tokens > 0
    }
}

#[derive(Clone, Copy, Debug)]
struct StepCost {
    several_rows: f32,
    row: f32,
    row_per_context_token: f32,
}

impl StepCost {
    fn of(self, extra_rows: usize, context: usize) -> f32 {
        match extra_rows {
            0 => 1.0,
            n => 1.0 + self.several_rows + (self.row + self.row_per_context_token * context as f32) * n as f32,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Odds {
    right: f32,
    tried: f32,
}

impl Odds {
    fn first(class: usize) -> Self {
        Self { right: FIRST_ODDS[class] * ODDS_WEIGHT, tried: ODDS_WEIGHT }
    }

    fn chance(&self) -> f32 {
        self.right / self.tried
    }

    fn after_round(self, drafted: usize, accepted: usize) -> Self {
        let misses = usize::from(accepted < drafted);
        Self {
            right: self.right * MEMORY + accepted as f32,
            tried: self.tried * MEMORY + (accepted + misses) as f32,
        }
    }

    fn after_skip(self, class: usize) -> Self {
        let first = Self::first(class);
        Self {
            right: self.right + (first.right - self.right) * RECOVERY,
            tried: self.tried + (first.tried - self.tried) * RECOVERY,
        }
    }
}

#[derive(Debug)]
pub struct NgramSpeculator {
    max_draft: usize,
    alone_cost: StepCost,
    cost: StepCost,
    indexed: usize,
    last_end: HashMap<[u32; KEY_TOKENS], usize>,
    previous_end: Vec<Option<usize>>,
    last_token_end: HashMap<u32, usize>,
    odds: [Odds; MATCH_CLASSES],
    drafted_class: usize,
    rounds: u64,
    drafted: u64,
    accepted: u64,
}

struct Match {
    end: usize,
    len: usize,
}

impl NgramSpeculator {
    pub fn new(config: DraftConfig, split_model: bool) -> Self {
        Self {
            max_draft: config.max_draft_tokens,
            alone_cost: if split_model { SPLIT_COST } else { ALONE_COST },
            cost: if split_model { SPLIT_COST } else { GPU_COST },
            indexed: 0,
            last_end: HashMap::new(),
            previous_end: Vec::new(),
            last_token_end: HashMap::new(),
            odds: std::array::from_fn(Odds::first),
            drafted_class: 0,
            rounds: 0,
            drafted: 0,
            accepted: 0,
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

    fn index(&mut self, history: &[u32]) {
        for end in self.indexed..history.len().saturating_sub(1) {
            let key = end.checked_sub(KEY_TOKENS - 1).map(|start| [history[start], history[end]]);
            let earlier = key.and_then(|key| self.last_end.insert(key, end));
            self.previous_end.push(earlier);
            self.last_token_end.insert(history[end], end);
            self.indexed = end + 1;
        }
    }

    pub fn propose(&mut self, history: &[u32], budget: usize, other_rows: usize) -> Vec<u32> {
        let budget = budget.min(self.max_draft);
        if self.max_draft == 0 {
            return Vec::new();
        }
        self.index(history);
        let Some(found) = self.longest_match(history).filter(|_| budget > 0) else {
            return Vec::new();
        };
        let class = match_class(found.len);
        let cost = if other_rows == 0 { self.alone_cost } else { self.cost };
        let step_cost = |extra_rows| cost.of(extra_rows, history.len());
        let take = best_draft(self.odds[class].chance(), budget, other_rows, step_cost);
        if take == 0 {
            self.odds[class] = self.odds[class].after_skip(class);
            return Vec::new();
        }
        self.drafted_class = class;
        continuation(history, found.end, take)
    }

    fn offer(&mut self, history: &[u32], budget: usize) -> (Vec<u32>, f32) {
        self.index(history);
        let Some(found) = self.longest_match(history) else {
            return (Vec::new(), 0.0);
        };
        let class = match_class(found.len);
        let chance = self.odds[class].chance();
        self.odds[class] = self.odds[class].after_skip(class);
        self.drafted_class = class;
        (continuation(history, found.end, budget), chance)
    }

    fn continued(&self, text: &[u32], tokens: usize, least_match: usize) -> Option<(Vec<u32>, f32)> {
        let found = self.longest_match(text).filter(|found| found.len >= least_match)?;
        Some((continuation(text, found.end, tokens), self.odds[match_class(found.len)].chance()))
    }

    pub fn record(&mut self, drafted: usize, accepted: usize) {
        self.rounds += 1;
        self.drafted += drafted as u64;
        self.accepted += accepted as u64;
        self.odds[self.drafted_class] = self.odds[self.drafted_class].after_round(drafted, accepted);
    }

    fn longest_match(&self, history: &[u32]) -> Option<Match> {
        self.keyed_match(history).or_else(|| {
            let end = *self.last_token_end.get(history.last()?)?;
            Some(Match { end, len: 1 })
        })
    }

    fn keyed_match(&self, history: &[u32]) -> Option<Match> {
        let key = history.last_chunk::<KEY_TOKENS>()?;
        let ends = std::iter::successors(self.last_end.get(key).copied(), |end| self.previous_end[*end]);
        let mut best: Option<Match> = None;
        for end in ends.take(MAX_CANDIDATES) {
            let earlier = history[..=end].iter().rev();
            let len = earlier.zip(history.iter().rev()).take(MAX_MATCH_TOKENS).take_while(|(a, b)| a == b).count();
            if best.as_ref().is_none_or(|best| len > best.len) {
                best = Some(Match { end, len });
            }
            if len == MAX_MATCH_TOKENS {
                break;
            }
        }
        best
    }
}

fn continuation(history: &[u32], match_end: usize, tokens: usize) -> Vec<u32> {
    let period = history.len() - 1 - match_end;
    (0..tokens).map(|i| history[match_end + 1 + i % period]).collect()
}

fn match_class(len: usize) -> usize {
    match len {
        0..=1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        _ => 4,
    }
}

fn best_draft(chance: f32, budget: usize, other_rows: usize, step_cost: impl Fn(usize) -> f32) -> usize {
    let speed = |draft: usize| {
        let expected: f32 = (0..=draft).map(|i| chance.powi(i as i32)).sum();
        (other_rows as f32 + expected) / step_cost(other_rows + draft)
    };
    let sizes = DRAFT_SIZES.into_iter().filter(|size| *size <= budget);
    sizes.fold(0, |best, size| if speed(size) > speed(best) { size } else { best })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speculator() -> NgramSpeculator {
        NgramSpeculator::new(DraftConfig::ngram(15), false)
    }

    #[test]
    fn copies_what_followed_the_longest_match_even_when_a_shorter_one_is_newer() {
        let history = [1u32, 2, 3, 4, 50, 51, 52, 9, 3, 4, 60, 61, 62, 1, 2, 3, 4];
        assert_eq!(speculator().propose(&history, 3, 0), vec![50, 51, 52]);
    }

    #[test]
    fn one_user_drafts_a_likely_repeat_in_full_even_in_a_long_text() {
        let text: Vec<u32> = (0..6000).chain(100..112).collect();
        assert_eq!(speculator().propose(&text, 15, 0).len(), 15);
        assert!(speculator().propose(&text, 15, 3).len() < 15);
    }

    #[test]
    fn one_matching_token_is_enough_to_draft() {
        let history = [1u32, 2, 3, 4, 5, 60, 2];
        assert_eq!(speculator().propose(&history, 1, 0), vec![3]);
    }

    #[test]
    fn a_longer_match_wins_over_a_newer_single_token() {
        let history = [1u32, 2, 30, 9, 2, 40, 1, 2];
        assert_eq!(speculator().propose(&history, 1, 0), vec![30]);
    }

    #[test]
    fn equal_matches_prefer_the_newest() {
        let history = [7u32, 8, 40, 41, 42, 0, 7, 8, 50, 51, 52, 1, 7, 8];
        let draft = speculator().propose(&history, 3, 0);
        assert!(!draft.is_empty());
        assert_eq!(draft[0], 50);
    }

    #[test]
    fn a_repeating_pattern_continues_past_the_end_of_the_text() {
        let history = [1u32, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3];
        let mut spec = speculator();
        spec.propose(&history, 7, 0);
        spec.record(7, 7);
        assert_eq!(spec.propose(&history, 7, 0), vec![1, 2, 3, 1, 2, 3, 1]);
    }

    #[test]
    fn nothing_is_proposed_without_a_match_or_a_budget() {
        let fresh = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let repeat = [1u32, 2, 3, 1, 2, 3];
        assert!(speculator().propose(&fresh, 15, 0).is_empty());
        assert!(speculator().propose(&repeat, 0, 0).is_empty());
        assert!(speculator().propose(&[], 15, 0).is_empty());
        assert!(speculator().propose(&[1], 15, 0).is_empty());
        assert!(NgramSpeculator::new(DraftConfig::OFF, false).propose(&repeat, 15, 0).is_empty());
    }

    #[test]
    fn a_growing_text_drafts_like_the_same_text_seen_at_once() {
        let history: Vec<u32> = (0..64).map(|i| i * i % 23).collect();
        let mut stepwise = speculator();
        for len in 1..history.len() {
            stepwise.index(&history[..len]);
        }
        assert_eq!(stepwise.propose(&history, 15, 0), speculator().propose(&history, 15, 0));
    }

    #[test]
    fn drafts_grow_when_they_are_right_and_stop_when_they_are_wrong() {
        let history = [7u32, 8, 40, 41, 42, 43, 44, 45, 46, 47, 7, 8];
        let mut spec = speculator();
        let first = spec.propose(&history, 15, 0).len();
        for _ in 0..10 {
            let drafted = spec.propose(&history, 15, 0).len();
            spec.record(drafted, drafted);
        }
        assert!(spec.propose(&history, 15, 0).len() > first);

        while !spec.propose(&history, 15, 0).is_empty() {
            assert!(spec.rounds() < 200, "a drafter that is always wrong never stops");
            spec.record(1, 0);
        }
        let quiet = (0..500).position(|_| !spec.propose(&history, 15, 0).is_empty());
        assert!(quiet.is_some(), "it never tries again");
    }

    #[test]
    fn busy_batches_draft_less_than_a_single_user() {
        for chance in [0.1, 0.3, 0.5, 0.7, 0.9] {
            let sizes = [0, 7, 31].map(|others| best_draft(chance, 15, others, |rows| GPU_COST.of(rows, 1000)));
            assert!(sizes.is_sorted_by(|a, b| a >= b), "chance {chance}: {sizes:?}");
        }
        assert_eq!(best_draft(0.3, 15, 31, |rows| GPU_COST.of(rows, 1000)), 0);
        assert!(best_draft(0.3, 15, 0, |rows| GPU_COST.of(rows, 1000)) > 0);
    }

    #[test]
    fn long_contexts_draft_less_because_each_row_costs_more() {
        let sizes = [100, 2000, 8000, 30_000].map(|context| best_draft(0.8, 15, 0, |rows| GPU_COST.of(rows, context)));
        assert!(sizes.is_sorted_by(|a, b| a >= b), "{sizes:?}");
        assert!(sizes[0] > sizes[3], "{sizes:?}");
    }

    #[test]
    fn split_models_draft_less_because_the_cpu_layers_cost_more_per_row() {
        let sizes = |cost: StepCost| [0.1, 0.2, 0.4, 0.6].map(|chance| best_draft(chance, 15, 0, |rows| cost.of(rows, 200)));
        let (gpu, split) = (sizes(GPU_COST), sizes(SPLIT_COST));
        assert!(gpu.iter().zip(&split).all(|(gpu, split)| gpu >= split), "{gpu:?} {split:?}");
        assert_ne!(gpu, split);
    }

    #[test]
    fn drafts_use_only_the_fixed_sizes_within_the_budget() {
        assert_eq!(best_draft(1.0, 15, 0, |rows| GPU_COST.of(rows, 100)), 15);
        assert_eq!(best_draft(1.0, 14, 0, |rows| GPU_COST.of(rows, 100)), 7);
        assert_eq!(best_draft(1.0, 2, 0, |rows| GPU_COST.of(rows, 100)), 1);
        assert_eq!(best_draft(1.0, 0, 0, |rows| GPU_COST.of(rows, 100)), 0);
        assert_eq!(best_draft(0.0, 15, 0, |rows| GPU_COST.of(rows, 100)), 0);
    }
}
