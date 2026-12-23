//! `PagedKvManager::truncate_sequence` gives back the blocks past a shorter length and leaves
//! the rest of the allocator exactly as `release_sequence` would.

use tandem::{BlockState, DType, KV_BLOCK_SIZE, KvConfig, PagedKvManager};

fn config() -> KvConfig {
    KvConfig { num_layers: 2, num_kv_heads: 2, head_dim: 64, dtype: DType::F16 }
}

fn manager(total_blocks: usize) -> PagedKvManager {
    PagedKvManager::new(config(), total_blocks).expect("manager")
}

#[test]
fn dropped_blocks_go_back_to_the_free_list() {
    let mut mgr = manager(8);
    let table = mgr.allocate_sequence(1, 5 * KV_BLOCK_SIZE).expect("allocate");
    assert_eq!(table.len(), 5);
    assert_eq!(mgr.free_blocks(), 3);

    // 33 tokens need 3 blocks, so the last 2 come back.
    assert_eq!(mgr.truncate_sequence(1, 33).expect("truncate"), 2);
    assert_eq!(mgr.block_table(1).expect("table").len(), 3);
    assert_eq!(mgr.active_blocks(), 3);
    assert_eq!(mgr.free_blocks(), 5);
    assert_eq!(mgr.block_meta(table[3]).expect("meta").state, BlockState::Free);
    assert_eq!(mgr.block_meta(table[2]).expect("meta").state, BlockState::Active);

    // Truncating to a length that needs the same blocks changes nothing.
    assert_eq!(mgr.truncate_sequence(1, 33).expect("truncate"), 0);
    assert_eq!(mgr.free_blocks(), 5);

    mgr.release_sequence(1);
    assert_eq!(mgr.free_blocks(), 8);
    assert_eq!(mgr.active_blocks(), 0);
}

#[test]
fn truncating_to_zero_releases_every_block() {
    let mut mgr = manager(4);
    mgr.allocate_sequence(1, 40).expect("allocate");
    assert_eq!(mgr.truncate_sequence(1, 0).expect("truncate"), 3);
    assert!(mgr.block_table(1).expect("table").is_empty());
    assert_eq!(mgr.active_blocks(), 0);
    assert_eq!(mgr.free_blocks(), 4);
}

#[test]
fn a_dropped_block_shared_with_another_sequence_stays_active() {
    let mut mgr = manager(6);
    let table = mgr.allocate_sequence(1, 48).expect("allocate");
    mgr.register_prefix_hash(table[2], 0xC0FFEE).expect("hash");
    mgr.allocate_sequence(2, 0).expect("allocate");
    assert_eq!(mgr.attach_prefix_block(2, 0xC0FFEE).expect("attach"), Some(table[2]));
    assert_eq!(mgr.block_meta(table[2]).expect("meta").ref_count, 2);

    // Dropping the shared block only drops this sequence's reference to it.
    assert_eq!(mgr.truncate_sequence(1, 32).expect("truncate"), 1);
    assert_eq!(mgr.block_meta(table[2]).expect("meta").ref_count, 1);
    assert_eq!(mgr.block_meta(table[2]).expect("meta").state, BlockState::Active);
    assert_eq!(mgr.free_blocks(), 3);
    assert_eq!(mgr.active_blocks(), 3);
}

#[test]
fn a_dropped_hashed_block_is_kept_in_the_prefix_cache() {
    let mut mgr = manager(4);
    let table = mgr.allocate_sequence(1, 32).expect("allocate");
    mgr.register_prefix_hash(table[1], 0xBEEF).expect("hash");

    assert_eq!(mgr.truncate_sequence(1, 16).expect("truncate"), 1);
    assert_eq!(mgr.block_meta(table[1]).expect("meta").state, BlockState::Cached);
    assert_eq!(mgr.cached_blocks(), 1);
    assert_eq!(mgr.free_blocks(), 2);
    // The cached block can still be picked up again by hash.
    assert_eq!(mgr.attach_prefix_block(1, 0xBEEF).expect("attach"), Some(table[1]));
}

#[test]
fn cutting_inside_a_block_shared_with_another_sequence_is_refused() {
    let mut mgr = manager(6);
    let table = mgr.allocate_sequence(1, 32).expect("allocate");
    mgr.register_prefix_hash(table[1], 0xABC).expect("hash");
    mgr.allocate_sequence(2, 0).expect("allocate");
    mgr.attach_prefix_block(2, 0xABC).expect("attach");

    // Token 20 is inside the shared block, whose tail would have to be overwritten.
    assert!(mgr.truncate_sequence(1, 20).is_err());
    assert_eq!(mgr.block_table(1).expect("table").len(), 2, "the table must be untouched");
    assert_eq!(mgr.block_meta(table[1]).expect("meta").ref_count, 2);
    assert_eq!(mgr.free_blocks(), 4);

    // Cutting on the block boundary drops the whole shared block, which is fine.
    assert_eq!(mgr.truncate_sequence(1, 16).expect("truncate"), 1);
    assert_eq!(mgr.block_meta(table[1]).expect("meta").ref_count, 1);
}

#[test]
fn cutting_inside_a_hashed_block_forgets_the_hash() {
    let mut mgr = manager(4);
    let table = mgr.allocate_sequence(1, 32).expect("allocate");
    mgr.register_prefix_hash(table[1], 0xD00D).expect("hash");

    // Block 1 keeps tokens 16..19 and loses the rest, so its contents no longer match the hash.
    assert_eq!(mgr.truncate_sequence(1, 20).expect("truncate"), 0);
    assert_eq!(mgr.block_meta(table[1]).expect("meta").prefix_hash, None);
    assert_eq!(mgr.attach_prefix_block(1, 0xD00D).expect("attach"), None);
    // It is still this sequence's block and is freed, not cached, when the sequence ends.
    mgr.release_sequence(1);
    assert_eq!(mgr.free_blocks(), 4);
    assert_eq!(mgr.cached_blocks(), 0);
}

#[test]
fn growing_or_truncating_an_unknown_sequence_is_refused() {
    let mut mgr = manager(4);
    mgr.allocate_sequence(1, 32).expect("allocate");
    assert!(mgr.truncate_sequence(2, 0).is_err(), "sequence 2 does not exist");
    assert!(mgr.truncate_sequence(1, 33).is_err(), "truncate must not grow a sequence");
    assert_eq!(mgr.block_table(1).expect("table").len(), 2);
    assert_eq!(mgr.free_blocks(), 2);
}

#[test]
fn eviction_after_a_cut_takes_the_end_of_the_cached_prefix_first() {
    let mut mgr = manager(4);
    let table = mgr.allocate_sequence(1, 4 * KV_BLOCK_SIZE).expect("allocate");
    for (i, &block) in table.iter().enumerate() {
        mgr.register_prefix_hash(block, 0x100 + i as u64).expect("hash");
    }
    assert_eq!(mgr.truncate_sequence(1, KV_BLOCK_SIZE).expect("truncate"), 3);
    assert_eq!(mgr.cached_blocks(), 3);

    mgr.allocate_sequence(2, 1).expect("allocate");
    let cached = |i: usize| mgr.block_meta(table[i]).expect("meta").prefix_hash.is_some();
    assert!(cached(1) && cached(2));
    assert!(!cached(3));
}
