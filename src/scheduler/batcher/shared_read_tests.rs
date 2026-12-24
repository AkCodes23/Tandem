use super::*;
use crate::kv_cache::KvConfig;
use crate::tensor::DType;

const CHUNK: usize = 640;

struct Bench {
    batcher: ContinuousBatcher,
    kv: PagedKvManager,
    rows: usize,
    first_token_after: HashMap<RequestId, usize>,
}

impl Bench {
    fn new(blocks: usize) -> Self {
        let batcher = ContinuousBatcher::new(BatcherConfig::default()).unwrap();
        let config = KvConfig { num_layers: 2, num_kv_heads: 2, head_dim: 64, dtype: DType::F16 };
        Self { batcher, kv: PagedKvManager::new(config, blocks).unwrap(), rows: 0, first_token_after: HashMap::new() }
    }

    fn submit(&mut self, prompt: Vec<u32>) -> RequestId {
        self.batcher.submit(prompt, 32, None, &self.kv).unwrap()
    }

    fn step(&mut self) -> StepPlan {
        let plan = self.batcher.step_plan(&mut self.kv);
        self.rows += plan.row_count();
        for item in &plan.prefill {
            self.batcher.commit_prefix(item.req_id, item.start_pos + item.tokens.len(), &mut self.kv);
            if item.is_final_chunk {
                self.batcher.record_token(item.req_id, 7, false, &mut self.kv).unwrap();
                self.first_token_after.insert(item.req_id, self.rows);
            }
        }
        for item in &plan.decode {
            self.batcher.record_token(item.req_id, 7, false, &mut self.kv).unwrap();
        }
        plan
    }

    fn step_until_all_started(&mut self, ids: &[RequestId]) {
        for _ in 0..100 {
            if ids.iter().all(|id| self.first_token_after.contains_key(id)) {
                return;
            }
            self.step();
        }
        panic!("not every request started");
    }
}

fn prompt(shared: usize, user: u32, own: usize) -> Vec<u32> {
    let own = (0..own as u32).map(|i| 100_000 * (user + 1) + i);
    (0..shared as u32).chain(own).collect()
}

#[test]
fn equal_prompts_that_arrive_together_are_read_once() {
    let mut bench = Bench::new(4096);
    let ids: Vec<_> = (0..4).map(|user| bench.submit(prompt(6400, user, 40))).collect();
    bench.step_until_all_started(&ids);
    assert!(bench.rows < 6400 + 4 * 40 + 200, "{} rows", bench.rows);
}

#[test]
fn equal_prompts_need_the_memory_of_one() {
    let mut bench = Bench::new(4096);
    let ids: Vec<_> = (0..4).map(|user| bench.submit(prompt(6400, user, 40))).collect();
    bench.step_until_all_started(&ids);
    let used = bench.kv.total_blocks() - bench.kv.allocatable_blocks();
    assert_eq!(bench.batcher.active_count(), 4);
    assert!(used < 6400 / KV_BLOCK_SIZE + 40, "{used} blocks");
}

#[test]
fn another_prompt_does_not_wait_behind_a_shared_read() {
    let mut bench = Bench::new(4096);
    let first = bench.submit(prompt(6400, 0, 40));
    let same = bench.submit(prompt(6400, 1, 40));
    let other = bench.submit(prompt(0, 2, 40));
    bench.step();
    let status = |id| bench.batcher.request(id).unwrap().status;
    assert_eq!(status(first), RequestStatus::Prefilling);
    assert_eq!(status(same), RequestStatus::Queued);
    assert_eq!(status(other), RequestStatus::Prefilling);
}

#[test]
fn a_waiting_prompt_goes_on_alone_when_the_reader_leaves() {
    let mut bench = Bench::new(4096);
    let reader = bench.submit(prompt(6400, 0, 40));
    let waiting = bench.submit(prompt(6400, 1, 40));
    bench.step();
    bench.step();
    assert!(bench.batcher.cancel(reader, &mut bench.kv));
    bench.step_until_all_started(&[waiting]);
    assert_eq!(bench.rows, 6440);
}

#[test]
fn prompts_with_a_short_common_start_are_read_together() {
    let mut bench = Bench::new(4096);
    let ids = [0, 1].map(|user| bench.submit(prompt(48, user, 100)));
    let plan = bench.step();
    assert_eq!(plan.prefill.len(), 2);
    assert!(ids.iter().all(|id| bench.first_token_after.contains_key(id)));
}

#[test]
fn a_shared_read_holds_a_prompt_only_until_its_part_is_there() {
    let mut bench = Bench::new(4096);
    let long = bench.submit(prompt(6400, 0, 40));
    let short = bench.submit(prompt(CHUNK, 1, 40));
    bench.step();
    assert_eq!(bench.batcher.request(short).unwrap().status, RequestStatus::Queued);
    bench.step();
    assert_eq!(bench.batcher.request(short).unwrap().prefix_hit_blocks, CHUNK / KV_BLOCK_SIZE);
    assert_eq!(bench.batcher.request(long).unwrap().status, RequestStatus::Prefilling);
}

#[test]
fn room_is_owed_to_the_next_request_that_may_start_and_not_to_one_that_waits_for_a_read() {
    let mut bench = Bench::new(512);
    bench.submit(prompt(6400, 0, 40));
    bench.step();
    bench.submit(prompt(6400, 1, 40));
    bench.submit(prompt(0, 2, 7500));
    bench.step();
    assert_eq!((bench.batcher.active_count(), bench.batcher.queued_count()), (1, 2));
    let owed = bench.batcher.blocks_owed_since_before(Instant::now(), &bench.kv);
    assert!(owed >= 7500 / KV_BLOCK_SIZE, "{owed} blocks");
}
