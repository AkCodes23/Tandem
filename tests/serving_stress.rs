//! KV-accounting tests for the scheduler. The serving loop itself, and the HTTP surface over it,
//! are covered in `serve_loop.rs` against the same fake engine the loop really runs.

use tandem::kv_cache::{KvConfig, PagedKvManager};
use tandem::scheduler::{
    AdmissionConfig, BatcherConfig, ContinuousBatcher, RequestStatus,
};
use tandem::tensor::DType;

fn test_kv_mgr(total_blocks: usize) -> PagedKvManager {
    let cfg = KvConfig {
        num_layers: 2,
        num_kv_heads: 2,
        head_dim: 64,
        dtype: DType::F16,
    };
    PagedKvManager::new(cfg, total_blocks).unwrap()
}

fn shared_prompt(len: usize) -> Vec<u32> {
    (0..len).map(|i| 5000 + (i as u32)).collect()
}

// Prefix reuse is covered by `scheduler::batcher` in the crate and, through the real serving
// loop and a KV-aware engine, by `serve_loop.rs`.
#[test]
fn continuous_batcher_preemption_by_recompute_has_zero_kv_leak() {
    let mut kv = test_kv_mgr(6);
    let mut batcher = ContinuousBatcher::new(BatcherConfig {
        max_batch_size: 4,
        prefill_chunk_size: 64,
        admission: AdmissionConfig {
            max_queue_depth: 8,
            default_deadline_ms: 60_000,
            ..AdmissionConfig::default()
        },
        ..BatcherConfig::default()
    })
    .unwrap();

    let p1: Vec<u32> = (1..=16).collect();
    let p2: Vec<u32> = (101..=116).collect();
    let id1 = batcher.submit(p1, 20, None, &kv).unwrap();
    let id2 = batcher.submit(p2.clone(), 20, None, &kv).unwrap();

    let plan0 = batcher.step_plan(&mut kv);
    assert_eq!(plan0.prefill.len(), 2);
    assert_eq!(kv.active_blocks(), 2);
    kv.allocate_sequence(99, 32).unwrap();

    batcher.record_token(id1, 501, false, &mut kv).unwrap();
    batcher.record_token(id2, 601, false, &mut kv).unwrap();
    let plan1 = batcher.step_plan(&mut kv);
    assert_eq!(plan1.decode.len(), 2);
    assert_eq!(kv.active_blocks(), 6);

    for step in 2u32..=16 {
        batcher
            .record_token(id1, 500 + step, false, &mut kv)
            .unwrap();
        batcher
            .record_token(id2, 600 + step, false, &mut kv)
            .unwrap();
        let p = batcher.step_plan(&mut kv);
        assert_eq!(p.decode.len(), 2);
    }

    // Trigger block 3 allocation -> OOM -> preempt MRU (id2) by recompute.
    batcher.record_token(id1, 517, false, &mut kv).unwrap();
    batcher.record_token(id2, 617, false, &mut kv).unwrap();
    let oom_plan = batcher.step_plan(&mut kv);
    assert_eq!(oom_plan.preempted, vec![id2]);
    assert_eq!(batcher.stats().preemptions, 1);
    let victim = batcher.request(id2).unwrap();
    assert_eq!(victim.status, RequestStatus::Preempted);
    assert_eq!(victim.prompt_tokens, p2);
    assert_eq!(victim.generated_tokens.len(), 17);
    kv.release_sequence(99);

    // Drain id1 and recomputed id2 to completion.
    let mut safety = 0usize;
    while batcher.active_count() > 0 || batcher.queued_count() > 0 {
        safety += 1;
        assert!(safety < 100, "drain loop did not terminate");
        let p = batcher.step_plan(&mut kv);
        for pre in p.prefill {
            if pre.is_final_chunk {
                batcher
                    .record_token(pre.req_id, 900, false, &mut kv)
                    .unwrap();
            }
        }
        for dec in p.decode {
            batcher
                .record_token(dec.req_id, 901, false, &mut kv)
                .unwrap();
        }
    }

    assert_eq!(batcher.stats().completed, 2);
    assert_eq!(kv.active_blocks(), 0);
    assert_eq!(kv.allocatable_blocks(), 6);
    let _ = kv.flush_cached_blocks();
    assert_eq!(kv.free_blocks(), 6);
}

#[test]
fn continuous_batcher_cancellation_has_zero_kv_leak() {
    let mut kv = test_kv_mgr(16);
    let start_free = kv.free_blocks();
    let mut batcher = ContinuousBatcher::new(BatcherConfig::default()).unwrap();

    let active_id = batcher.submit(shared_prompt(64), 16, None, &kv).unwrap();
    let queued_id = batcher.submit(shared_prompt(32), 8, None, &kv).unwrap();
    let _ = batcher.step_plan(&mut kv);
    assert!(kv.active_blocks() > 0);

    assert!(batcher.cancel(queued_id, &mut kv));
    assert!(!batcher.cancel(queued_id, &mut kv));
    assert!(batcher.cancel(active_id, &mut kv));

    assert_eq!(batcher.stats().cancelled, 2);
    assert_eq!(batcher.active_count(), 0);
    assert_eq!(batcher.queued_count(), 0);
    assert_eq!(kv.active_blocks(), 0);
    assert_eq!(kv.allocatable_blocks(), start_free);
    let _ = kv.flush_cached_blocks();
    assert_eq!(kv.free_blocks(), start_free);
}
