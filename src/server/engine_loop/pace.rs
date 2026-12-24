use crate::scheduler::admission::follow;
use crate::speculative::{PassCosts, PassSize};

const SHARE_OF_ONE_PASS: f64 = 0.1;
const MOST_ROWS: usize = 32;
const SLOWDOWN_TO_REPORT: f64 = 3.0;

#[derive(Debug)]
pub(super) struct Pace {
    shape: PassCosts,
    present: Option<f64>,
    usual: f64,
}

impl Pace {
    pub(super) fn new(is_hybrid: bool) -> Self {
        Self { shape: PassCosts::new(is_hybrid), present: None, usual: f64::INFINITY }
    }

    pub(super) fn saw_pass(&mut self, size: PassSize, ms: f64) {
        if size.rows == 0 || size.rows > MOST_ROWS || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let of_one_row = ms / f64::from(self.shape.pass(size));
        let present = self.present.map_or(of_one_row, |known| follow(known, of_one_row, SHARE_OF_ONE_PASS));
        self.present = Some(present);
        self.usual = self.usual.min(present);
    }

    pub(super) fn slowdown(&self) -> f64 {
        self.present.map_or(1.0, |present| present / self.usual)
    }

    pub(super) fn is_slow(&self) -> bool {
        self.slowdown() >= SLOWDOWN_TO_REPORT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const USUAL_MS: f64 = 14.0;

    fn alone(context: usize) -> PassSize {
        PassSize { rows: 1, sequence_tokens: context, row_tokens: context }
    }

    fn warm() -> Pace {
        let mut pace = Pace::new(false);
        pace.saw_pass(alone(100), 400.0);
        (0..100).for_each(|_| pace.saw_pass(alone(100), USUAL_MS));
        assert!(pace.slowdown() < 1.1, "{pace:?}");
        pace
    }

    #[test]
    fn a_lasting_slowdown_is_reported_until_it_ends() {
        let mut pace = warm();
        (0..10_000).for_each(|_| pace.saw_pass(alone(100), USUAL_MS * 5.0));
        assert!(pace.is_slow() && (pace.slowdown() - 5.0).abs() < 0.1, "{pace:?}");
        (0..100).for_each(|_| pace.saw_pass(alone(100), USUAL_MS));
        assert!(!pace.is_slow(), "{pace:?}");
    }

    #[test]
    fn one_pause_is_not_a_slowdown() {
        let mut pace = warm();
        pace.saw_pass(alone(100), 3_600_000.0);
        assert!(!pace.is_slow(), "{pace:?}");
    }

    #[test]
    fn long_chats_and_wide_passes_are_not_a_slowdown() {
        let mut pace = warm();
        let measured = [(8, 6_420, 18.78), (16, 6_420, 21.99), (16, 3_072, 19.07)];
        for (rows, context, ms) in measured {
            let size = PassSize { rows, sequence_tokens: context, row_tokens: rows * context };
            (0..200).for_each(|_| pace.saw_pass(size, ms));
            assert!(pace.slowdown() < 1.3, "{rows} rows at {context}: {pace:?}");
        }
        let prompt = PassSize { rows: 256, sequence_tokens: 256, row_tokens: 32_896 };
        (0..200).for_each(|_| pace.saw_pass(prompt, 400.0));
        assert!(!pace.is_slow(), "{pace:?}");
    }
}
