//! KV-accounting tests for the scheduler. The serving loop itself, and the HTTP surface over it,
//! are covered in `serve_loop.rs` against the same fake engine the loop really runs.

use tandem::kv_cache::{BlockMemory, KV_BLOCK_SIZE, KvConfig, PagedKvManager};
use tandem::scheduler::{
    AdmissionConfig, BatcherConfig, ContinuousBatcher, RequestId, RequestStatus, StepPlan,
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

struct Pool {
    kv: PagedKvManager,
    batcher: ContinuousBatcher,
    finished: Vec<RequestId>,
}

impl Pool {
    fn new(total_blocks: usize) -> Self {
        let admission = AdmissionConfig { default_deadline_ms: 600_000, ..AdmissionConfig::default() };
        let config = BatcherConfig { admission, ..BatcherConfig::default() };
        Self {
            kv: test_kv_mgr(total_blocks),
            batcher: ContinuousBatcher::new(config).unwrap(),
            finished: Vec::new(),
        }
    }

    fn submit(&mut self, first_token: u32, prompt_len: usize, max_tokens: usize) -> RequestId {
        let prompt = (0..prompt_len as u32).map(|i| first_token + i).collect();
        self.batcher.submit(prompt, max_tokens, None, &self.kv).expect("queued")
    }

    fn step(&mut self) -> StepPlan {
        let plan = self.batcher.step_plan(&mut self.kv);
        assert!(plan.failed.is_empty(), "{:?}", plan.failed);
        for item in &plan.prefill {
            self.batcher.commit_prefix(item.req_id, item.start_pos + item.tokens.len(), &mut self.kv);
        }
        let prefilled = plan.prefill.iter().filter(|item| item.is_final_chunk).map(|item| item.req_id);
        for id in plan.decode.iter().map(|item| item.req_id).chain(prefilled) {
            let status = self.batcher.record_token(id, 7, false, &mut self.kv).unwrap();
            if status == RequestStatus::Completed {
                self.finished.push(id);
            }
        }
        plan
    }

    fn preempted_in(&mut self, steps: usize) -> Vec<RequestId> {
        (0..steps).flat_map(|_| self.step().preempted).collect()
    }

    fn finish(&mut self, id: RequestId, limit: usize) {
        for _ in 0..limit {
            if self.finished.contains(&id) {
                return;
            }
            self.step();
        }
        panic!("request {} did not finish in {limit} steps", id.0);
    }

    fn held(&self, id: RequestId) -> usize {
        self.kv.block_table(id.0).map_or(0, <[_]>::len)
    }
}

#[test]
fn a_request_alone_may_fill_the_whole_pool() {
    let mut pool = Pool::new(64);
    let long = pool.submit(1000, 24, 1000);
    assert!(pool.preempted_in(999).is_empty());
    assert_eq!(pool.held(long), 64);
    pool.step();
    assert_eq!(pool.finished, [long]);
}

#[test]
fn a_request_holding_most_of_the_pool_makes_room_for_a_waiting_one() {
    let mut pool = Pool::new(64);
    let long = pool.submit(1000, 24, 1000);
    pool.preempted_in(800);
    assert!(pool.held(long) > 48);

    let short = pool.submit(5000, 300, 20);
    assert_eq!(pool.preempted_in(1), [long]);
    pool.finish(short, 30);
    pool.finish(long, 300);
    assert_eq!(pool.kv.active_blocks(), 0);
}

#[test]
fn a_request_that_shares_its_blocks_keeps_running_because_stopping_it_frees_little() {
    let mut pool = Pool::new(64);
    let first = pool.submit(1000, 600, 160);
    pool.preempted_in(1);
    let second = pool.submit(1000, 600, 160);
    pool.preempted_in(100);
    assert!(pool.held(first) > 32 && pool.held(second) > 32);

    let waiting = pool.submit(5000, 200, 20);
    assert!(pool.preempted_in(40).is_empty());
    pool.finish(waiting, 200);
}

#[test]
fn running_out_of_blocks_evicts_the_largest_holder_and_not_the_newcomer() {
    let mut pool = Pool::new(64);
    let long = pool.submit(1000, 24, 1000);
    pool.preempted_in(300);
    let short = pool.submit(5000, 16, 400);

    assert_eq!(pool.preempted_in(410), [long]);
    assert_eq!(pool.finished, [short]);
    pool.finish(long, 800);
}

#[test]
fn a_long_request_finishes_despite_a_steady_stream_of_short_ones() {
    let mut pool = Pool::new(64);
    let long = pool.submit(1000, 24, 1000);
    pool.preempted_in(600);

    let mut newest = pool.submit(5000, 300, 60);
    let mut served = 0;
    for step in 0..6000 {
        pool.step();
        if pool.finished.contains(&long) {
            break;
        }
        if pool.finished.contains(&newest) {
            served += 1;
            newest = pool.submit(10_000 + step * 300, 300, 60);
        }
    }
    assert!(pool.finished.contains(&long), "the long request starved behind {served} short ones");
    assert!(served >= 3, "only {served} short requests were served");
}

#[test]
fn two_requests_that_both_need_most_of_the_pool_take_turns() {
    let mut pool = Pool::new(128);
    let first = pool.submit(1000, 24, 2000);
    pool.preempted_in(1100);
    let second = pool.submit(5000, 24, 2000);

    pool.preempted_in(700);
    assert!(pool.finished.is_empty());
    let progress = pool.batcher.request(second).map_or(0, |request| request.generated_tokens.len());
    assert!(progress >= 500, "the second request got {progress} tokens");
    pool.finish(first, 4000);
    pool.finish(second, 4000);
    let preemptions = pool.batcher.stats().preemptions;
    assert!(preemptions <= 8, "{preemptions} preemptions cost more than they give");
}

#[test]
fn requests_with_a_limit_as_large_as_the_pool_run_at_the_same_time() {
    let mut pool = Pool::new(512);
    let agents = [0, 1].map(|agent| pool.submit(100_000 * (agent + 1), 1000, 7000));
    pool.preempted_in(20);
    assert!(agents.iter().all(|&agent| pool.held(agent) > 60), "{:?}", agents.map(|agent| pool.held(agent)));
    for agent in agents {
        pool.finish(agent, 30_000);
    }
    assert_eq!(pool.kv.active_blocks(), 0);
}

#[test]
fn a_pause_that_is_not_forced_lets_another_request_start_at_once() {
    let mut pool = Pool::new(256);
    let small = pool.submit(500_000, 16, 3000);
    pool.submit(1000, 2100, 1500);
    pool.preempted_in(540);
    let room = 256 - pool.held(small);
    let waiting = pool.submit(50_000, room * KV_BLOCK_SIZE - 1024, 1024);
    for step in 0..6000 {
        if pool.finished.contains(&waiting) {
            return;
        }
        let is_full = pool.kv.allocatable_blocks() < pool.batcher.active_count();
        let paused = pool.step().preempted;
        if paused.is_empty() || is_full {
            continue;
        }
        let mut started = pool.step().prefill.into_iter().map(|item| item.req_id);
        assert!(started.any(|id| !paused.contains(&id)), "step {step}: paused {paused:?} for nobody");
    }
    panic!("the waiting request did not finish");
}

#[test]
fn a_large_request_is_not_read_again_more_often_than_its_answer_is_worth() {
    const ROWS_THAT_TAKE_AS_LONG_AS_ONE_TOKEN: usize = 32;
    let mut pool = Pool::new(2048);
    let large = pool.submit(0, 20_000, 4000);
    pool.preempted_in(40);
    let (mut read, mut others) = (0, 0);
    for _ in 0..40_000 {
        while pool.batcher.queued_count() < 3 {
            others += 1;
            pool.submit(100_000 + others * 20_000, 14_000, 100);
        }
        let plan = pool.step();
        read += plan.prefill.iter().filter(|item| item.req_id == large).map(|item| item.tokens.len()).sum::<usize>();
        if pool.finished.contains(&large) {
            break;
        }
    }
    assert!(pool.finished.contains(&large), "the large request starved behind {others} others");
    assert!(others > 6, "only {others} others were let in");
    assert!(read < 4000 * ROWS_THAT_TAKE_AS_LONG_AS_ONE_TOKEN, "{read} rows were read again for 4000 tokens");
}

#[derive(Debug)]
struct MemoryForSomeBlocks {
    ready: usize,
    most: usize,
}

impl BlockMemory for MemoryForSomeBlocks {
    fn hold(&mut self, blocks: usize) -> Result<(), String> {
        if blocks > self.most {
            return Err("other programs took the memory".to_string());
        }
        self.ready = self.ready.max(blocks);
        Ok(())
    }

    fn ready_blocks(&self) -> usize {
        self.ready
    }

    fn mapped_bytes(&self) -> usize {
        self.ready
    }
}

#[test]
fn a_large_request_takes_turns_also_when_the_memory_could_not_grow() {
    let mut pool = Pool::new(1024);
    pool.kv = test_kv_mgr(1024).backed_by(Box::new(MemoryForSomeBlocks { ready: 0, most: 128 }));
    let large = pool.submit(1000, 24, 1900);
    pool.preempted_in(1700);
    assert!(pool.held(large) > 100);
    let refused = pool.submit(300_000, 6000, 16);
    pool.preempted_in(2);
    pool.batcher.cancel(refused, &mut pool.kv);
    let waiting = pool.submit(5000, 300, 20);
    assert_eq!(pool.preempted_in(3), [large]);
    pool.finish(waiting, 60);
}
