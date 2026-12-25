use crate::error::{Result, TandemError};
use crate::kv_cache::{KV_BLOCK_SIZE, PagedKvManager};

pub const DEFAULT_DEADLINE_MS: u64 = 600_000;
const MIN_RETRY_AFTER_MS: u64 = 100;
const MAX_RETRY_AFTER_MS: u64 = 60_000;
const LARGEST_JUMP: f64 = 2.0;
const LEAST_KNOWN_MS: f64 = 0.01;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueLoad {
    pub waiting: usize,
    pub unread_tokens: usize,
    pub steps_to_start: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdmissionConfig {
    pub max_queue_depth: usize,
    pub default_deadline_ms: u64,
    pub ema_alpha: f64,
    pub initial_prefill_ms_per_tok: f64,
    pub initial_tpot_ms: f64,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            max_queue_depth: 32,
            default_deadline_ms: DEFAULT_DEADLINE_MS,
            ema_alpha: 0.2,
            initial_prefill_ms_per_tok: 0.15,
            initial_tpot_ms: 4.0,
        }
    }
}

impl AdmissionConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_queue_depth == 0 {
            return Err(TandemError::invalid_input(
                "AdmissionConfig::validate",
                "max_queue_depth must be >= 1",
            ));
        }
        if self.default_deadline_ms == 0 {
            return Err(TandemError::invalid_input(
                "AdmissionConfig::validate",
                "default_deadline_ms must be >= 1",
            ));
        }
        if !self.ema_alpha.is_finite() || self.ema_alpha <= 0.0 || self.ema_alpha > 1.0 {
            return Err(TandemError::invalid_input(
                "AdmissionConfig::validate",
                format!("ema_alpha must be in (0.0, 1.0], got {}", self.ema_alpha),
            ));
        }
        if !self.initial_prefill_ms_per_tok.is_finite() || self.initial_prefill_ms_per_tok <= 0.0 {
            return Err(TandemError::invalid_input(
                "AdmissionConfig::validate",
                format!(
                    "initial_prefill_ms_per_tok must be positive finite, got {}",
                    self.initial_prefill_ms_per_tok
                ),
            ));
        }
        if !self.initial_tpot_ms.is_finite() || self.initial_tpot_ms <= 0.0 {
            return Err(TandemError::invalid_input(
                "AdmissionConfig::validate",
                format!(
                    "initial_tpot_ms must be positive finite, got {}",
                    self.initial_tpot_ms
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum AdmissionDecision {
    Admit {
        estimated_finish_ms: f64,
    },
    RejectOverloaded {
        retry_after_ms: u64,
        reason: String,
    },
    RejectInvalid {
        reason: String,
    },
}

impl AdmissionDecision {
    pub fn is_admitted(&self) -> bool {
        matches!(self, Self::Admit { .. })
    }
}

#[derive(Clone, Debug)]
pub struct AdmissionController {
    config: AdmissionConfig,
    ema_prefill_ms_per_tok: f64,
    ema_tpot_ms: f64,
}

impl AdmissionController {
    pub fn new(config: AdmissionConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            ema_prefill_ms_per_tok: config.initial_prefill_ms_per_tok,
            ema_tpot_ms: config.initial_tpot_ms,
            config,
        })
    }

    pub fn config(&self) -> &AdmissionConfig {
        &self.config
    }

    pub fn ema_prefill_ms_per_tok(&self) -> f64 {
        self.ema_prefill_ms_per_tok
    }

    pub fn ema_tpot_ms(&self) -> f64 {
        self.ema_tpot_ms
    }

    /// Updates prefill latency EMA with a measured prefill chunk.
    pub fn observe_prefill(&mut self, tokens: usize, elapsed_ms: f64) {
        if tokens == 0 || !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
            return;
        }
        let sample = elapsed_ms / (tokens as f64);
        self.ema_prefill_ms_per_tok = follow(self.ema_prefill_ms_per_tok, sample, self.config.ema_alpha);
    }

    /// Updates time-per-output-token (TPOT) EMA with a measured decode iteration.
    pub fn observe_decode_step(&mut self, elapsed_ms: f64) {
        if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
            return;
        }
        self.ema_tpot_ms = follow(self.ema_tpot_ms, elapsed_ms, self.config.ema_alpha);
    }

    /// Projects request completion time from queued prefill work, request prefill,
    /// and worst-case generated output tokens.
    pub fn estimate_finish_ms(
        &self,
        queued_prefill_tokens: usize,
        req_prefill_tokens: usize,
        max_tokens: usize,
    ) -> f64 {
        let queued_prefill_ms = (queued_prefill_tokens as f64) * self.ema_prefill_ms_per_tok;
        let req_prefill_ms = (req_prefill_tokens as f64) * self.ema_prefill_ms_per_tok;
        let decode_ms = (max_tokens as f64) * self.ema_tpot_ms;
        queued_prefill_ms + req_prefill_ms + decode_ms
    }

    pub fn evaluate(
        &self,
        load: QueueLoad,
        prompt_tokens: usize,
        max_tokens: usize,
        prefix_hit_blocks: usize,
        deadline_ms: Option<u64>,
        kv_mgr: &PagedKvManager,
    ) -> AdmissionDecision {
        if prompt_tokens == 0 {
            return AdmissionDecision::RejectInvalid {
                reason: "prompt_tokens must be non-empty".to_string(),
            };
        }
        if max_tokens == 0 {
            return AdmissionDecision::RejectInvalid {
                reason: "max_tokens must be >= 1".to_string(),
            };
        }

        let Some(total_tokens) = prompt_tokens.checked_add(max_tokens) else {
            return AdmissionDecision::RejectInvalid {
                reason: "prompt_tokens + max_tokens overflowed".to_string(),
            };
        };
        let total_needed_blocks = PagedKvManager::blocks_for_tokens(total_tokens);
        if total_needed_blocks > kv_mgr.total_blocks() {
            return AdmissionDecision::RejectInvalid {
                reason: format!(
                    "request requires {total_needed_blocks} KV blocks, exceeding pool capacity {}",
                    kv_mgr.total_blocks()
                ),
            };
        }

        if load.waiting >= self.config.max_queue_depth {
            let queued_wait_ms = (load.unread_tokens as f64) * self.ema_prefill_ms_per_tok;
            return AdmissionDecision::RejectOverloaded {
                retry_after_ms: clamp_retry_after_ms(queued_wait_ms.max(self.ema_tpot_ms)),
                reason: format!(
                    "request queue full ({}/{})",
                    load.waiting, self.config.max_queue_depth
                ),
            };
        }

        let cached_tokens = prefix_hit_blocks.saturating_mul(KV_BLOCK_SIZE);
        let req_prefill_tokens = prompt_tokens.saturating_sub(cached_tokens).max(1);
        let after_steps = |steps: usize| self.estimate_finish_ms(load.unread_tokens, req_prefill_tokens, steps);
        let estimated_finish_ms = after_steps(max_tokens.saturating_add(load.steps_to_start));
        let (effective_deadline, projected_ms, goal) = match deadline_ms {
            Some(deadline) => (deadline, estimated_finish_ms, "finish"),
            None => (
                self.config.default_deadline_ms,
                after_steps(1),
                "first token",
            ),
        };
        if effective_deadline == 0 {
            return AdmissionDecision::RejectInvalid {
                reason: "deadline_ms must be >= 1".to_string(),
            };
        }
        if projected_ms > (effective_deadline as f64) {
            return AdmissionDecision::RejectOverloaded {
                retry_after_ms: clamp_retry_after_ms(projected_ms - effective_deadline as f64),
                reason: format!(
                    "projected {goal} {projected_ms:.2} ms exceeds deadline {effective_deadline} ms"
                ),
            };
        }

        AdmissionDecision::Admit {
            estimated_finish_ms,
        }
    }
}

pub(crate) fn follow(known: f64, sample: f64, share: f64) -> f64 {
    let most = known.max(LEAST_KNOWN_MS) * LARGEST_JUMP;
    share * sample.min(most) + (1.0 - share) * known
}

fn clamp_retry_after_ms(raw_ms: f64) -> u64 {
    if !raw_ms.is_finite() || raw_ms <= 0.0 {
        return MIN_RETRY_AFTER_MS;
    }
    let rounded = raw_ms.ceil() as u64;
    rounded.clamp(MIN_RETRY_AFTER_MS, MAX_RETRY_AFTER_MS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::KvConfig;
    use crate::tensor::DType;

    fn test_kv_mgr(total_blocks: usize) -> PagedKvManager {
        let cfg = KvConfig {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 64,
            dtype: DType::F16,
        };
        PagedKvManager::new(cfg, total_blocks).unwrap()
    }

    #[test]
    fn validates_config_rejects_invalid_bounds() {
        assert!(
            AdmissionController::new(AdmissionConfig {
                max_queue_depth: 0,
                ..AdmissionConfig::default()
            })
            .is_err()
        );
        assert!(
            AdmissionController::new(AdmissionConfig {
                ema_alpha: 0.0,
                ..AdmissionConfig::default()
            })
            .is_err()
        );
        assert!(
            AdmissionController::new(AdmissionConfig {
                ema_alpha: 1.5,
                ..AdmissionConfig::default()
            })
            .is_err()
        );
        assert!(
            AdmissionController::new(AdmissionConfig {
                initial_tpot_ms: -1.0,
                ..AdmissionConfig::default()
            })
            .is_err()
        );
    }

    #[test]
    fn estimates_finish_and_updates_ema() {
        let mut ctrl = AdmissionController::new(AdmissionConfig {
            max_queue_depth: 8,
            default_deadline_ms: 1000,
            ema_alpha: 0.5,
            initial_prefill_ms_per_tok: 0.2,
            initial_tpot_ms: 5.0,
        })
        .unwrap();

        // 100 queued + 50 req prefill at 0.2 ms/tok = 30 ms; 20 decode * 5 ms = 100 ms -> 130 ms.
        let est = ctrl.estimate_finish_ms(100, 50, 20);
        assert!((est - 130.0).abs() < 1e-9);

        ctrl.observe_prefill(100, 40.0); // sample = 0.4 -> ema = 0.5*0.4 + 0.5*0.2 = 0.3
        ctrl.observe_decode_step(9.0); // ema = 0.5*9 + 0.5*5 = 7.0
        assert!((ctrl.ema_prefill_ms_per_tok() - 0.3).abs() < 1e-9);
        assert!((ctrl.ema_tpot_ms() - 7.0).abs() < 1e-9);

        // NaN/negative/zero observations are ignored safely.
        ctrl.observe_prefill(0, 100.0);
        ctrl.observe_prefill(10, f64::NAN);
        ctrl.observe_decode_step(-5.0);
        assert!((ctrl.ema_prefill_ms_per_tok() - 0.3).abs() < 1e-9);
        assert!((ctrl.ema_tpot_ms() - 7.0).abs() < 1e-9);
    }

    #[test]
    fn a_lone_user_may_ask_for_a_long_answer_at_the_default_settings() {
        let mut ctrl = AdmissionController::new(AdmissionConfig::default()).unwrap();
        (0..100).for_each(|_| ctrl.observe_decode_step(17.0));
        let decision = ctrl.evaluate(QueueLoad::default(), 100, 8_000, 0, None, &test_kv_mgr(512));
        assert!(matches!(decision, AdmissionDecision::Admit { .. }), "{decision:?}");
    }

    #[test]
    fn rejects_queue_depth_kv_capacity_deadline_and_invalid() {
        let kv = test_kv_mgr(8); // 128 tokens capacity
        let ctrl = AdmissionController::new(AdmissionConfig {
            max_queue_depth: 2,
            default_deadline_ms: 500,
            ema_alpha: 0.2,
            initial_prefill_ms_per_tok: 0.5,
            initial_tpot_ms: 10.0,
        })
        .unwrap();

        // Invalid: empty prompt / zero max_tokens / exceeds total pool.
        assert!(matches!(
            ctrl.evaluate(QueueLoad::default(), 0, 10, 0, None, &kv),
            AdmissionDecision::RejectInvalid { .. }
        ));
        assert!(matches!(
            ctrl.evaluate(QueueLoad::default(), 10, 0, 0, None, &kv),
            AdmissionDecision::RejectInvalid { .. }
        ));
        assert!(matches!(
            ctrl.evaluate(QueueLoad::default(), 128, 1, 0, None, &kv),
            AdmissionDecision::RejectInvalid { .. }
        ));

        // Queue full -> RejectOverloaded.
        let q_rej = ctrl.evaluate(QueueLoad { waiting: 2, unread_tokens: 128, steps_to_start: 0 }, 16, 4, 0, None, &kv);
        assert!(matches!(
            q_rej,
            AdmissionDecision::RejectOverloaded { retry_after_ms, .. } if retry_after_ms >= 100
        ));

        // Tight deadline -> RejectOverloaded.
        let d_rej = ctrl.evaluate(QueueLoad::default(), 32, 16, 0, Some(5), &kv);
        assert!(matches!(
            d_rej,
            AdmissionDecision::RejectOverloaded { retry_after_ms, .. } if retry_after_ms >= 100
        ));

        // Valid request with generous deadline -> Admit.
        let ok = ctrl.evaluate(QueueLoad::default(), 32, 16, 0, Some(500), &kv);
        match ok {
            AdmissionDecision::Admit {
                estimated_finish_ms,
            } => {
                // 32 * 0.5 + 16 * 10 = 176 ms
                assert!((estimated_finish_ms - 176.0).abs() < 1e-9);
            }
            other => panic!("expected Admit, got {other:?}"),
        }

        // Prefix hits shrink estimated prefill cost and satisfy a tighter deadline.
        let hit_ok = ctrl.evaluate(QueueLoad::default(), 32, 16, 2, Some(165), &kv);
        match hit_ok {
            AdmissionDecision::Admit {
                estimated_finish_ms,
            } => {
                // 1 * 0.5 (min 1 token eval) + 16 * 10 = 160.5 ms <= 165 ms
                assert!((estimated_finish_ms - 160.5).abs() < 1e-9);
            }
            other => panic!("expected Admit with prefix hit, got {other:?}"),
        }
    }

    #[test]
    fn blocks_in_use_do_not_refuse_a_request_that_fits_the_pool() {
        let mut kv = test_kv_mgr(4);
        kv.allocate_sequence(99, 48).unwrap();
        let ctrl = AdmissionController::new(AdmissionConfig::default()).unwrap();

        assert!(ctrl.evaluate(QueueLoad::default(), 16, 48, 0, Some(5_000), &kv).is_admitted());
        let too_large = ctrl.evaluate(QueueLoad::default(), 16, 49, 0, Some(5_000), &kv);
        assert!(matches!(too_large, AdmissionDecision::RejectInvalid { .. }));
    }

    #[test]
    fn explicit_deadline_counts_steps_to_start_while_none_checks_ttft() {
        let kv = test_kv_mgr(8);
        let ctrl = AdmissionController::new(AdmissionConfig {
            default_deadline_ms: 500,
            initial_prefill_ms_per_tok: 0.5,
            initial_tpot_ms: 10.0,
            ..AdmissionConfig::default()
        })
        .unwrap();
        let busy = QueueLoad { waiting: 1, unread_tokens: 0, steps_to_start: 60 };
        assert!(ctrl.evaluate(busy, 16, 4, 0, None, &kv).is_admitted());
        let timed = ctrl.evaluate(busy, 16, 4, 0, Some(500), &kv);
        assert!(matches!(timed, AdmissionDecision::RejectOverloaded { .. }), "{timed:?}");
    }
}
