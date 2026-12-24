use super::{AdmissionConfig, AdmissionController, BatcherConfig, ContinuousBatcher, QueueLoad, RequestId};
use crate::kv_cache::{KV_BLOCK_SIZE, KvConfig, PagedKvManager};
use crate::tensor::DType;

const PROMPT: usize = 100;
const LIMITS: [Option<u64>; 2] = [None, Some(600_000)];

fn pool(tokens: usize) -> PagedKvManager {
    let config = KvConfig { num_layers: 2, num_kv_heads: 2, head_dim: 64, dtype: DType::F16 };
    PagedKvManager::new(config, tokens / KV_BLOCK_SIZE).expect("pool")
}

fn steady(ms: f64) -> AdmissionController {
    let mut admission = AdmissionController::new(AdmissionConfig::default()).expect("admission");
    (0..200).for_each(|_| admission.observe_decode_step(ms));
    admission
}

fn takes(admission: &AdmissionController, max_tokens: usize, deadline_ms: Option<u64>) -> bool {
    admission.evaluate(QueueLoad::default(), PROMPT, max_tokens, 0, deadline_ms, &pool(65_536)).is_admitted()
}

fn batcher(slots: usize) -> ContinuousBatcher {
    ContinuousBatcher::new(BatcherConfig { max_batch_size: slots, ..BatcherConfig::default() }).expect("batcher")
}

fn ask(
    batcher: &mut ContinuousBatcher,
    salt: u32,
    max_tokens: usize,
    deadline_ms: Option<u64>,
    kv: &PagedKvManager,
) -> Option<RequestId> {
    batcher.submit(vec![salt; PROMPT], max_tokens, deadline_ms, kv).ok()
}

fn run(batcher: &mut ContinuousBatcher, kv: &mut PagedKvManager) {
    let plan = batcher.step_plan(kv);
    let read = plan.prefill.iter().filter(|item| item.is_final_chunk).map(|item| item.req_id);
    let ids: Vec<RequestId> = plan.decode.iter().map(|item| item.req_id).chain(read).collect();
    for id in ids {
        batcher.record_token(id, 7, false, kv).expect("record");
    }
}

#[test]
fn fault_28_one_pause_at_the_end_of_an_answer_does_not_close_an_idle_server() {
    let mut admission = steady(21.0);
    admission.observe_decode_step(3_000.0);
    for limit in LIMITS {
        let refused: Vec<usize> =
            [256, 1024, 4096, 8000].into_iter().filter(|&most| !takes(&admission, most, limit)).collect();
        assert!(refused.is_empty(), "21 ms per token, one last step of 3000 ms, limit {limit:?}: refused {refused:?}");
    }
}

#[test]
fn fault_28_a_laptop_that_slept_during_an_answer_still_takes_a_one_token_request() {
    let mut admission = steady(21.0);
    admission.observe_decode_step(3_600_000.0);
    for limit in LIMITS {
        assert!(takes(&admission, 1, limit), "one step of an hour: {} ms per token for ever", admission.ema_tpot_ms());
    }
}

#[test]
fn fault_28_a_long_output_limit_is_no_reason_to_refuse_when_no_time_limit_was_asked_for() {
    let admission = steady(33.0);
    assert!(takes(&admission, 32_000, None));
    assert!(!takes(&admission, 32_000, Some(600_000)));
}

#[test]
fn a_lasting_change_of_speed_is_learned_from_any_estimate() {
    let mut admission = steady(0.0);
    (0..100).for_each(|_| admission.observe_decode_step(100.0));
    assert!((admission.ema_tpot_ms() - 100.0).abs() < 1.0, "{}", admission.ema_tpot_ms());
}

#[test]
fn fault_45_a_time_limit_counts_the_answers_that_hold_every_slot() {
    let (mut batcher, mut kv) = (batcher(2), pool(65_536));
    let running = [0, 1].map(|salt| ask(&mut batcher, salt, 1_000, None, &kv).expect("admitted"));
    run(&mut batcher, &mut kv);
    run(&mut batcher, &mut kv);
    let hurried = Some(1_000);
    assert_eq!(ask(&mut batcher, 2, 8, hurried, &kv), None);
    assert!(batcher.cancel(running[0], &mut kv));
    assert!(ask(&mut batcher, 2, 8, hurried, &kv).is_some(), "a slot is free");
    assert_eq!(ask(&mut batcher, 3, 8, Some(30), &kv), None, "the free slot is taken by the one before");
}

#[test]
fn fault_45_a_time_limit_counts_the_answers_that_hold_the_cache() {
    let (mut batcher, mut kv) = (batcher(8), pool(2_048));
    batcher.submit(vec![0; 1_600], 400, None, &kv).expect("admitted");
    run(&mut batcher, &mut kv);
    assert_eq!(ask(&mut batcher, 1, 400, Some(3_000), &kv), None, "the cache has no room before the first ends");
    assert!(ask(&mut batcher, 1, 100, Some(3_000), &kv).is_some());
}

#[test]
fn requests_that_arrive_together_do_not_wait_for_each_other_while_slots_are_free() {
    let (mut batcher, kv) = (batcher(4), pool(65_536));
    let taken = (0..4).filter(|&salt| ask(&mut batcher, salt, 200, Some(1_000), &kv).is_some()).count();
    assert_eq!(taken, 4);
    assert_eq!(ask(&mut batcher, 4, 200, Some(1_000), &kv), None);
}

#[test]
fn a_request_without_a_time_limit_queues_behind_answers_of_any_length() {
    let (mut batcher, mut kv) = (batcher(2), pool(1 << 20));
    for salt in 0..8 {
        assert!(ask(&mut batcher, salt, 250_000, None, &kv).is_some(), "request {salt}");
        run(&mut batcher, &mut kv);
    }
}

#[test]
fn a_huge_output_limit_is_refused_and_not_added_up() {
    let (mut batcher, kv) = (batcher(2), pool(4_096));
    assert_eq!(ask(&mut batcher, 0, usize::MAX - 1, Some(1_000), &kv), None);
    assert_eq!(ask(&mut batcher, 0, usize::MAX, None, &kv), None);
}
