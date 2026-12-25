use std::array::from_fn;

const TERMS: usize = 6;
const TRACKED_ROWS: usize = 32;
const LEAST_SHARE: f32 = 0.5;
const DRIFT: f32 = 0.03;
const NOISE: f32 = 0.05;
const LARGEST_SURPRISE: f32 = 0.5;
const GPU_SHAPE: [f32; TERMS] = [1.0, 0.007, 0.0, 0.031, 0.0, 0.0024];
const SPLIT_SHAPE: [f32; TERMS] = [1.0, 0.035, 0.13, 0.0, 0.0, 0.025];
const GPU_SPREAD: [f32; TERMS] = [0.5, 0.009, 0.0, 0.02, 0.0, 0.0275];
const SPLIT_SPREAD: [f32; TERMS] = [0.5, 0.0175, 0.065, 0.0, 0.0, 0.0125];
const GPU_BLOCK: f32 = 0.32;
const SPLIT_BLOCK: f32 = 0.15;
const EXTRA_USER_SHARE: f32 = 0.3;
const BLOCK_MEMORY: f32 = 0.8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassSize {
    pub rows: usize,
    pub sequence_tokens: usize,
    pub row_tokens: usize,
}

impl PassSize {
    fn terms(self) -> [f32; TERMS] {
        let extra = self.rows.saturating_sub(1) as f32;
        let has_several = extra.min(1.0);
        let context = self.sequence_tokens as f32 / 1000.0;
        [1.0, extra, has_several, context, has_several * context, self.row_tokens as f32 / 1000.0]
    }

    pub fn with_draft(self, tokens: usize, position: usize) -> Self {
        Self { rows: self.rows + tokens, row_tokens: self.row_tokens + tokens * position, ..self }
    }
}

fn dot(a: &[f32; TERMS], b: &[f32; TERMS]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[derive(Debug, Clone, Copy)]
pub struct PassCosts {
    weights: [f32; TERMS],
    first_spread: [f32; TERMS],
    spread: [[f32; TERMS]; TERMS],
    is_scaled: bool,
    warm_rows: u64,
    block_share: f32,
    block_ms: Option<f32>,
    blocks_seen: usize,
    extra_user_ms: Option<f32>,
    shared_blocks_seen: usize,
}

impl PassCosts {
    pub fn new(split_model: bool) -> Self {
        let (weights, first_spread, block_share) = match split_model {
            true => (SPLIT_SHAPE, SPLIT_SPREAD, SPLIT_BLOCK),
            false => (GPU_SHAPE, GPU_SPREAD, GPU_BLOCK),
        };
        Self {
            weights,
            first_spread,
            spread: squares(&first_spread),
            is_scaled: false,
            warm_rows: 0,
            block_share,
            block_ms: None,
            blocks_seen: 0,
            extra_user_ms: None,
            shared_blocks_seen: 0,
        }
    }

    pub fn pass(&self, size: PassSize) -> f32 {
        let floor = self.weights[0].abs() * LEAST_SHARE;
        dot(&self.weights, &size.terms()).max(floor)
    }

    pub fn block(&self) -> f32 {
        self.block_ms.unwrap_or_else(|| self.weights[0] * self.block_share)
    }

    pub fn saw_block(&mut self, ms: f32) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        self.blocks_seen += 1;
        if self.blocks_seen > 1 {
            let known = self.block_ms.unwrap_or(ms);
            self.block_ms = Some(known + (ms.min(known * (1.0 + LARGEST_SURPRISE)) - known) * (1.0 - BLOCK_MEMORY));
        }
    }

    pub fn blocks(&self, users: usize) -> f32 {
        match users {
            0 => 0.0,
            _ => self.block() + self.extra_user() * (users - 1) as f32,
        }
    }

    pub fn blocks_in_passes(&self, users: usize, users_per_pass: usize) -> f32 {
        let most = users_per_pass.max(1);
        (users / most) as f32 * self.blocks(most) + self.blocks(users % most)
    }

    fn extra_user(&self) -> f32 {
        self.extra_user_ms.unwrap_or_else(|| self.block() * EXTRA_USER_SHARE)
    }

    pub fn saw_blocks(&mut self, users: usize, ms: f32) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if users <= 1 {
            return self.saw_block(ms);
        }
        self.shared_blocks_seen += 1;
        if self.shared_blocks_seen > 1 {
            let seen = ((ms - self.block()) / (users - 1) as f32).clamp(0.0, self.block());
            self.extra_user_ms = Some(self.extra_user() * BLOCK_MEMORY + seen * (1.0 - BLOCK_MEMORY));
        }
    }

    pub fn saw_pass(&mut self, size: PassSize, ms: f32) {
        if size.rows == 0 || size.rows > TRACKED_ROWS || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let bit = 1u64 << size.rows;
        if self.warm_rows & bit == 0 {
            self.warm_rows |= bit;
            return;
        }
        if !self.is_scaled {
            self.is_scaled = true;
            let scale = ms / dot(&self.weights, &size.terms());
            self.weights = self.weights.map(|weight| weight * scale);
            self.first_spread = self.first_spread.map(|spread| spread * scale);
            self.spread = squares(&self.first_spread);
            return;
        }
        self.learn(size, ms);
    }

    fn learn(&mut self, size: PassSize, ms: f32) {
        let most = squares(&self.first_spread);
        for (i, row) in self.spread.iter_mut().enumerate() {
            row[i] = (row[i] + most[i][i] * DRIFT * DRIFT).min(most[i][i]);
        }
        let terms = size.terms();
        let expected = self.pass(size);
        let surprise = (ms - expected).clamp(-expected * LARGEST_SURPRISE, expected * LARGEST_SURPRISE);
        let reach: [f32; TERMS] = from_fn(|i| dot(&self.spread[i], &terms));
        let noise = expected * NOISE;
        let total = dot(&reach, &terms) + noise * noise;
        let gain = reach.map(|value| value / total);
        self.weights = from_fn(|i| (self.weights[i] + gain[i] * surprise).max(0.0));
        self.spread = from_fn(|i| from_fn(|j| self.spread[i][j] - gain[i] * reach[j]));
    }
}

fn squares(spread: &[f32; TERMS]) -> [[f32; TERMS]; TERMS] {
    from_fn(|i| from_fn(|j| if i == j { spread[i].powi(2) } else { 0.0 }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size(rows: usize, context: usize) -> PassSize {
        PassSize { rows, sequence_tokens: context, row_tokens: rows * context }
    }

    fn truth(rows: usize, context: usize) -> f32 {
        14.0 + 0.2 * (rows - 1) as f32 + 0.001 * context as f32 + 0.0008 * (rows * context) as f32
    }

    #[test]
    fn one_measured_pass_scales_every_size() {
        let mut costs = PassCosts::new(false);
        let before = costs.pass(size(8, 100)) / costs.pass(size(1, 100));
        costs.saw_pass(size(1, 100), 400.0);
        assert!(costs.pass(size(1, 100)) < 2.0, "the first pass of a size includes its setup");
        costs.saw_pass(size(1, 100), 20.0);
        assert!((costs.pass(size(1, 100)) - 20.0).abs() < 1e-3);
        assert!((costs.pass(size(8, 100)) / 20.0 - before).abs() < 1e-3);
    }

    #[test]
    fn one_plain_pass_is_enough_to_price_drafts_at_any_context() {
        let measured = [(8, 128, 14.49), (16, 128, 15.79), (8, 1024, 16.18), (16, 3072, 19.07), (8, 6420, 18.78), (16, 6420, 21.99)];
        let mut costs = PassCosts::new(false);
        costs.saw_pass(size(1, 128), 400.0);
        costs.saw_pass(size(1, 128), 14.24);
        for (rows, context, ms) in measured {
            let priced = costs.pass(size(rows, context));
            assert!((priced / ms - 1.0).abs() < 0.1, "{rows} rows at {context}: {priced:.1} against {ms} ms");
        }
    }

    #[test]
    fn it_learns_the_cost_of_sizes_and_contexts_it_did_not_see() {
        let mut costs = PassCosts::new(false);
        for step in 0..200 {
            let (rows, context) = ([1, 4, 8][step % 3], 100 + step * 8);
            costs.saw_pass(size(rows, context), truth(rows, context));
        }
        for (rows, context) in [(16, 1700), (8, 1700), (1, 1700)] {
            let (got, want) = (costs.pass(size(rows, context)), truth(rows, context));
            assert!((got / want - 1.0).abs() < 0.12, "{rows} rows at {context}: {got} instead of {want}");
        }
    }

    #[test]
    fn it_learns_what_each_extra_user_adds_to_a_shared_block() {
        let mut costs = PassCosts::new(false);
        (0..20).for_each(|_| costs.saw_blocks(1, 4.0));
        (0..40).for_each(|_| costs.saw_blocks(4, 7.0));
        for (users, ms) in [(0, 0.0), (1, 4.0), (2, 5.0), (4, 7.0)] {
            assert!((costs.blocks(users) - ms).abs() < 0.05, "{users} users: {} instead of {ms}", costs.blocks(users));
        }
        for (users, ms) in [(0, 0.0), (3, 6.0), (4, 7.0), (5, 11.0), (8, 14.0)] {
            assert!((costs.blocks_in_passes(users, 4) - ms).abs() < 0.1, "{users} users in passes of 4");
        }
    }

    #[test]
    fn a_stall_barely_moves_the_estimate() {
        let mut costs = PassCosts::new(false);
        (0..50).for_each(|_| costs.saw_pass(size(8, 500), truth(8, 500)));
        let before = costs.pass(size(8, 500));
        costs.saw_pass(size(8, 500), 5000.0);
        assert!(costs.pass(size(8, 500)) < before * 1.3);
        (0..20).for_each(|_| costs.saw_pass(size(8, 500), truth(8, 500)));
        assert!((costs.pass(size(8, 500)) / truth(8, 500) - 1.0).abs() < 0.05);
    }
}
