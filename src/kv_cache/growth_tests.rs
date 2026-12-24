use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{BlockId, BlockMemory, KV_BLOCK_SIZE, KvConfig, PAUSE_AFTER_A_REFUSAL, PagedKvManager};
use crate::error::{Result, TandemError};
use crate::tensor::DType;

const STEP: usize = 4;
pub(crate) const REASON: &str = "another program holds the memory";

#[derive(Debug)]
pub(crate) struct Lent {
    ready: usize,
    most: Arc<AtomicUsize>,
    asked: Arc<AtomicUsize>,
}

impl Lent {
    pub(crate) fn up_to(most: usize) -> (Self, Arc<AtomicUsize>) {
        let most = Arc::new(AtomicUsize::new(most));
        (Self { ready: 0, most: Arc::clone(&most), asked: Arc::default() }, most)
    }

    pub(crate) fn asked(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.asked)
    }
}

impl BlockMemory for Lent {
    fn hold(&mut self, blocks: usize) -> std::result::Result<(), String> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        if blocks > self.most.load(Ordering::Relaxed) {
            return Err(REASON.to_string());
        }
        self.ready = blocks.next_multiple_of(STEP);
        Ok(())
    }

    fn ready_blocks(&self) -> usize {
        self.ready
    }

    fn mapped_bytes(&self) -> usize {
        self.ready
    }
}

struct Pool {
    kv: PagedKvManager,
    most: Arc<AtomicUsize>,
    asked: Arc<AtomicUsize>,
}

pub(crate) fn wait_out_the_pause(kv: &mut PagedKvManager) {
    let refusal = kv.refusal.as_mut().expect("a refusal");
    refusal.at = refusal.at.checked_sub(PAUSE_AFTER_A_REFUSAL).expect("the clock runs long enough");
}

fn pool(total: usize, most: usize) -> Pool {
    let config = KvConfig { num_layers: 2, num_kv_heads: 2, head_dim: 64, dtype: DType::F16 };
    let (memory, most) = Lent::up_to(most);
    let asked = Arc::clone(&memory.asked);
    let kv = PagedKvManager::new(config, total).expect("pool").backed_by(Box::new(memory));
    Pool { kv, most, asked }
}

fn publish(kv: &mut PagedKvManager, table: &[BlockId]) {
    for block in table {
        kv.register_prefix_hash(*block, 1_000 + u64::from(block.0)).expect("publish");
    }
}

fn is_out_of_memory<T>(outcome: Result<T>) -> bool {
    matches!(outcome, Err(TandemError::OutOfVram { .. }))
}

fn room(kv: &PagedKvManager) -> [usize; 4] {
    [kv.total_blocks(), kv.usable_blocks(), kv.allocatable_blocks() + kv.active_blocks(), kv.free_blocks()]
}

fn start_like_the_scheduler(kv: &mut PagedKvManager, seq: u64, blocks: usize) -> bool {
    kv.allocate_sequence(seq, 0).expect("new sequence");
    let has_started = (1..=blocks).all(|block| kv.append_token_slot(seq, block * KV_BLOCK_SIZE).is_ok());
    if !has_started {
        kv.release_sequence(seq);
    }
    has_started
}

fn cached_prompt(pool: &mut Pool, blocks: usize) {
    let table = pool.kv.allocate_sequence(100, blocks * KV_BLOCK_SIZE).expect("fits");
    publish(&mut pool.kv, &table);
    pool.kv.release_sequence(100);
}

#[test]
fn after_a_refusal_only_blocks_with_memory_count_until_the_memory_grows() {
    let mut pool = pool(64, 8);
    assert_eq!((room(&pool.kv), pool.kv.ready_blocks()), ([64, 64, 64, 64], 0));
    pool.kv.allocate_sequence(1, 5 * KV_BLOCK_SIZE).expect("fits");
    assert_eq!((room(&pool.kv), pool.kv.ready_blocks()), ([64, 64, 64, 59], 8));
    assert!(is_out_of_memory(pool.kv.allocate_sequence(2, 4 * KV_BLOCK_SIZE)));
    assert_eq!((room(&pool.kv), pool.kv.ready_blocks()), ([64, 8, 8, 3], 8), "the total stays the final one");
    pool.most.store(64, Ordering::Relaxed);
    wait_out_the_pause(&mut pool.kv);
    pool.kv.prepare(4);
    assert_eq!((room(&pool.kv), pool.kv.ready_blocks()), ([64, 64, 64, 59], 12));
}

#[test]
fn a_start_that_is_refused_drops_no_cached_block() {
    let mut pool = pool(64, 12);
    cached_prompt(&mut pool, 8);
    assert!(!start_like_the_scheduler(&mut pool.kv, 1, 14));
    assert_eq!((pool.kv.cached_blocks(), pool.kv.active_blocks()), (8, 0));
    assert!(pool.kv.allocatable_blocks() < 14, "the scheduler must see that it cannot start");
    assert!(start_like_the_scheduler(&mut pool.kv, 2, 10));
    assert_eq!(pool.kv.cached_blocks(), 2, "a start that fits may use cached blocks");
}

#[test]
fn growth_is_tried_again_at_most_once_a_pause() {
    let mut pool = pool(64, 8);
    cached_prompt(&mut pool, 8);
    assert!(!start_like_the_scheduler(&mut pool.kv, 1, 9));
    let asked = |pool: &Pool| pool.asked.load(Ordering::Relaxed);
    let before = asked(&pool);
    for _ in 0..100 {
        pool.kv.prepare(9);
        assert!(is_out_of_memory(pool.kv.allocate_sequence(1, 9 * KV_BLOCK_SIZE)));
    }
    assert_eq!((asked(&pool), pool.kv.cached_blocks()), (before, 8));
    wait_out_the_pause(&mut pool.kv);
    (0..100).for_each(|_| pool.kv.prepare(9));
    assert_eq!((asked(&pool), pool.kv.cached_blocks()), (before + 1, 8));
}

#[test]
fn every_block_that_is_handed_out_has_memory_behind_it() {
    let mut pool = pool(64, 64);
    for tokens in 1..=40 * KV_BLOCK_SIZE {
        let block = match tokens {
            1 => pool.kv.allocate_sequence(1, 1).expect("first")[0],
            _ => pool.kv.append_token_slot(1, tokens).expect("next"),
        };
        assert!((block.0 as usize) < pool.kv.ready_blocks());
    }
    assert_eq!((pool.kv.ready_blocks(), pool.asked.load(Ordering::Relaxed)), (40, 10), "growth is asked for once per step");
}

#[test]
fn a_refused_allocation_leaves_nothing_behind_and_keeps_the_reason() {
    let mut pool = pool(64, 8);
    pool.kv.allocate_sequence(1, 3 * KV_BLOCK_SIZE).expect("fits");
    assert_eq!(pool.kv.refusal(), None);
    assert!(is_out_of_memory(pool.kv.allocate_sequence(2, 6 * KV_BLOCK_SIZE)));
    assert!(pool.kv.refusal().is_some_and(|reason| reason == REASON));
    assert_eq!((pool.kv.active_blocks(), pool.kv.free_blocks()), (3, 5));
    assert_eq!(pool.kv.block_table(2), None);
    assert_eq!(pool.kv.allocate_sequence(2, 5 * KV_BLOCK_SIZE).expect("the rest fits").len(), 5);
}

#[test]
fn cached_prefixes_give_way_once_the_memory_cannot_grow() {
    let mut pool = pool(64, 8);
    cached_prompt(&mut pool, 8);
    assert!(is_out_of_memory(pool.kv.allocate_sequence(2, 8 * KV_BLOCK_SIZE)), "growth is tried first");
    let asked = pool.asked.load(Ordering::Relaxed);
    let table = pool.kv.allocate_sequence(2, 8 * KV_BLOCK_SIZE).expect("cached blocks have memory");
    assert!(table.iter().all(|block| block.0 < 8));
    assert_eq!(pool.asked.load(Ordering::Relaxed), asked, "one refusal is enough while cached blocks are left");
    assert!(is_out_of_memory(pool.kv.append_token_slot(2, 8 * KV_BLOCK_SIZE + 1)));
}

#[test]
fn growth_is_tried_again_once_the_other_program_has_closed() {
    let mut pool = pool(64, 8);
    pool.kv.allocate_sequence(1, 8 * KV_BLOCK_SIZE).expect("fits");
    assert!(is_out_of_memory(pool.kv.append_token_slot(1, 8 * KV_BLOCK_SIZE + 1)));
    pool.most.store(64, Ordering::Relaxed);
    wait_out_the_pause(&mut pool.kv);
    pool.kv.prepare(1);
    assert_eq!(pool.kv.append_token_slot(1, 8 * KV_BLOCK_SIZE + 1), Ok(BlockId(8)));
    assert_eq!((pool.kv.refusal(), pool.kv.ready_blocks()), (None, 12));
}
