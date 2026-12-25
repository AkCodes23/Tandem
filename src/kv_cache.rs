#[cfg(test)]
pub(crate) mod growth_tests;

use std::collections::{BTreeSet, HashMap};
use std::fmt::Debug;
use std::time::{Duration, Instant};

use crate::error::{Result, TandemError};
use crate::tensor::DType;

pub const KV_BLOCK_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvDType {
    #[default]
    F16,
    Q8_0,
}

impl KvDType {
    pub const fn as_dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            Self::Q8_0 => DType::Q8_0,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "fp16",
            Self::Q8_0 => "q8_0",
        }
    }

    pub fn parse_cli(raw: &str) -> std::result::Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::F16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            _ => Err(format!("invalid --kv-dtype '{raw}' (expected auto, fp16 or q8_0)")),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KvConfig {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
}

impl KvConfig {
    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0 || self.num_kv_heads == 0 || self.head_dim == 0 {
            return Err(TandemError::invalid_input(
                "KvConfig::validate",
                format!(
                    "KV dimensions must be non-zero (layers={}, kv_heads={}, head_dim={})",
                    self.num_layers, self.num_kv_heads, self.head_dim
                ),
            ));
        }
        let block_elems = self.dtype.block_elements();
        if block_elems == 0 || self.head_dim % block_elems != 0 {
            return Err(TandemError::invalid_input(
                "KvConfig::validate",
                format!(
                    "head_dim {} is not divisible by {:?} block_elements {}",
                    self.head_dim, self.dtype, block_elems
                ),
            ));
        }
        Ok(())
    }

    /// Exact KV bytes per single token across all layers (K + V).
    pub fn bytes_per_token(&self) -> Result<usize> {
        self.validate()?;
        let block_elems = self.dtype.block_elements();
        let block_bytes = self.dtype.block_bytes();
        let blocks_per_head = self.head_dim / block_elems;
        let bytes_per_head = blocks_per_head.checked_mul(block_bytes).ok_or_else(|| {
            TandemError::invalid_input("KvConfig::bytes_per_token", "bytes_per_head overflow")
        })?;
        2usize
            .checked_mul(self.num_layers)
            .and_then(|v| v.checked_mul(self.num_kv_heads))
            .and_then(|v| v.checked_mul(bytes_per_head))
            .ok_or_else(|| {
                TandemError::invalid_input("KvConfig::bytes_per_token", "bytes_per_token overflow")
            })
    }

    /// Exact KV bytes for one 16-token physical block across all layers.
    pub fn bytes_per_block(&self) -> Result<usize> {
        self.bytes_per_token()?
            .checked_mul(KV_BLOCK_SIZE)
            .ok_or_else(|| {
                TandemError::invalid_input("KvConfig::bytes_per_block", "bytes_per_block overflow")
            })
    }

    pub fn max_blocks_for_vram(&self, vram_bytes: usize) -> Result<usize> {
        let bpb = self.bytes_per_block()?;
        Ok(vram_bytes / bpb)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BlockState {
    Free,
    Active,
    Cached,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvBlockMeta {
    pub id: BlockId,
    pub ref_count: u32,
    pub prefix_hash: Option<u64>,
    pub last_used_step: u64,
    pub state: BlockState,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReleaseSummary {
    pub released_slots: usize,
    pub freed_blocks: usize,
    pub cached_blocks: usize,
    pub free_total: usize,
    pub cached_total: usize,
}

pub trait BlockMemory: Debug {
    fn hold(&mut self, blocks: usize) -> std::result::Result<(), String>;
    fn ready_blocks(&self) -> usize;
    fn mapped_bytes(&self) -> usize;
}

const PAUSE_AFTER_A_REFUSAL: Duration = Duration::from_secs(1);

#[derive(Debug)]
struct Refusal {
    reason: String,
    at: Instant,
}

#[derive(Debug)]
pub struct PagedKvManager {
    config: KvConfig,
    bytes_per_block: usize,
    blocks: Vec<KvBlockMeta>,
    free_list: BTreeSet<BlockId>,
    // Ordered by (last_used_step, block_id) for exact O(log N) LRU eviction.
    cached_lru: BTreeSet<(u64, u32)>,
    prefix_index: HashMap<u64, BlockId>,
    sequences: HashMap<u64, Vec<BlockId>>,
    active_block_count: usize,
    step_counter: u64,
    memory: Option<Box<dyn BlockMemory + Send>>,
    refusal: Option<Refusal>,
}

impl PagedKvManager {
    pub fn new(config: KvConfig, total_blocks: usize) -> Result<Self> {
        let bytes_per_block = config.bytes_per_block()?;
        if total_blocks > (u32::MAX as usize) {
            return Err(TandemError::invalid_input(
                "PagedKvManager::new",
                format!("total_blocks {total_blocks} exceeds u32::MAX"),
            ));
        }

        let mut blocks = Vec::with_capacity(total_blocks);
        let mut free_list = BTreeSet::new();
        for i in 0..total_blocks {
            let id = BlockId(i as u32);
            blocks.push(KvBlockMeta {
                id,
                ref_count: 0,
                prefix_hash: None,
                last_used_step: 0,
                state: BlockState::Free,
            });
            free_list.insert(id);
        }

        Ok(Self {
            config,
            bytes_per_block,
            blocks,
            free_list,
            cached_lru: BTreeSet::new(),
            prefix_index: HashMap::new(),
            sequences: HashMap::new(),
            active_block_count: 0,
            step_counter: 0,
            memory: None,
            refusal: None,
        })
    }

    pub fn backed_by(self, memory: Box<dyn BlockMemory + Send>) -> Self {
        Self { memory: Some(memory), ..self }
    }

    pub fn ready_blocks(&self) -> usize {
        self.memory.as_ref().map_or(self.blocks.len(), |memory| memory.ready_blocks())
    }

    pub fn mapped_bytes(&self) -> usize {
        self.memory.as_ref().map_or(0, |memory| memory.mapped_bytes())
    }

    pub fn refusal(&self) -> Option<&str> {
        self.refusal.as_ref().map(|refusal| refusal.reason.as_str())
    }

    pub fn from_vram_budget(config: KvConfig, vram_bytes: usize) -> Result<Self> {
        let max_blocks = config.max_blocks_for_vram(vram_bytes)?;
        Self::new(config, max_blocks)
    }

    pub fn blocks_for_tokens(num_tokens: usize) -> usize {
        num_tokens.div_ceil(KV_BLOCK_SIZE)
    }

    pub fn config(&self) -> KvConfig {
        self.config
    }

    pub fn bytes_per_block(&self) -> usize {
        self.bytes_per_block
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn free_blocks(&self) -> usize {
        self.allocatable_blocks() - self.cached_lru.len()
    }

    pub fn cached_blocks(&self) -> usize {
        self.cached_lru.len()
    }

    pub fn active_blocks(&self) -> usize {
        self.active_block_count
    }

    pub fn usable_blocks(&self) -> usize {
        if self.refusal.is_some() { self.ready_blocks() } else { self.blocks.len() }
    }

    pub fn allocatable_blocks(&self) -> usize {
        self.usable_blocks() - self.active_block_count
    }

    pub fn prepare(&mut self, blocks: usize) {
        let is_too_soon = self.refusal.as_ref().is_some_and(|refusal| refusal.at.elapsed() < PAUSE_AFTER_A_REFUSAL);
        if !is_too_soon {
            let taken = self.active_block_count + self.cached_lru.len();
            self.grow_to(taken + blocks);
        }
    }

    pub fn grow_to(&mut self, blocks: usize) -> bool {
        let wanted = blocks.min(self.blocks.len());
        while self.ready_blocks() < wanted {
            let next = self.ready_blocks() + 1;
            let grown = self.memory.as_mut().map_or(Ok(()), |memory| memory.hold(next));
            self.refusal = grown.err().map(|reason| Refusal { reason, at: Instant::now() });
            if self.refusal.is_some() {
                return false;
            }
        }
        true
    }

    pub fn active_sequences(&self) -> usize {
        self.sequences.len()
    }

    pub fn block_table(&self, seq_id: u64) -> Option<&[BlockId]> {
        self.sequences.get(&seq_id).map(Vec::as_slice)
    }

    pub fn block_meta(&self, id: BlockId) -> Option<&KvBlockMeta> {
        self.blocks.get(id.0 as usize)
    }

    pub fn allocate_sequence(&mut self, seq_id: u64, num_tokens: usize) -> Result<Vec<BlockId>> {
        if self.sequences.contains_key(&seq_id) {
            return Err(TandemError::invalid_input(
                "PagedKvManager::allocate_sequence",
                format!("sequence {seq_id} is already allocated"),
            ));
        }

        let needed = Self::blocks_for_tokens(num_tokens);
        if needed > self.allocatable_blocks() {
            return Err(TandemError::OutOfVram {
                requested_bytes: needed.saturating_mul(self.bytes_per_block),
                available_bytes: self.allocatable_blocks().saturating_mul(self.bytes_per_block),
            });
        }

        let mut table = Vec::with_capacity(needed);
        for _ in 0..needed {
            match self.acquire_block() {
                Ok(block_id) => table.push(block_id),
                Err(refused) => {
                    for block_id in table.into_iter().rev() {
                        self.drop_reference(block_id);
                    }
                    return Err(refused);
                }
            }
        }

        self.sequences.insert(seq_id, table.clone());
        Ok(table)
    }

    pub fn append_token_slot(&mut self, seq_id: u64, seq_len_after: usize) -> Result<BlockId> {
        if seq_len_after == 0 {
            return Err(TandemError::invalid_input(
                "PagedKvManager::append_token_slot",
                "seq_len_after must be >= 1",
            ));
        }
        let current_blocks = match self.sequences.get(&seq_id) {
            Some(table) => table.len(),
            None => {
                return Err(TandemError::invalid_input(
                    "PagedKvManager::append_token_slot",
                    format!("unknown sequence {seq_id}"),
                ));
            }
        };

        let needed = Self::blocks_for_tokens(seq_len_after);
        if needed <= current_blocks {
            let step = self.next_step();
            let block_id = self.sequences[&seq_id][needed - 1];
            self.blocks[block_id.0 as usize].last_used_step = step;
            return Ok(block_id);
        }

        if needed > current_blocks + 1 {
            return Err(TandemError::invalid_input(
                "PagedKvManager::append_token_slot",
                format!(
                    "sequence {seq_id} length jump to {seq_len_after} requires {needed} blocks, currently has {current_blocks}"
                ),
            ));
        }

        let new_block = self.acquire_block()?;
        self.sequences
            .get_mut(&seq_id)
            .expect("sequence checked above")
            .push(new_block);
        Ok(new_block)
    }

    /// Associates a content hash with an active physical block so releasing it
    /// retains it in the LRU prefix cache.
    pub fn register_prefix_hash(&mut self, block_id: BlockId, prefix_hash: u64) -> Result<()> {
        let idx = block_id.0 as usize;
        let Some(meta) = self.blocks.get_mut(idx) else {
            return Err(TandemError::invalid_input(
                "PagedKvManager::register_prefix_hash",
                format!("invalid block id {}", block_id.0),
            ));
        };
        if meta.state != BlockState::Active {
            return Err(TandemError::invalid_input(
                "PagedKvManager::register_prefix_hash",
                format!("block {} must be Active to register prefix hash", block_id.0),
            ));
        }
        if let Some(old_hash) = meta.prefix_hash
            && self.prefix_index.get(&old_hash) == Some(&block_id)
        {
            self.prefix_index.remove(&old_hash);
        }
        meta.prefix_hash = Some(prefix_hash);
        self.prefix_index.insert(prefix_hash, block_id);
        Ok(())
    }

    /// Pins a cached or active prefix block by hash and appends it to `seq_id`'s table.
    pub fn attach_prefix_block(&mut self, seq_id: u64, prefix_hash: u64) -> Result<Option<BlockId>> {
        if !self.sequences.contains_key(&seq_id) {
            return Err(TandemError::invalid_input(
                "PagedKvManager::attach_prefix_block",
                format!("unknown sequence {seq_id}"),
            ));
        }
        let Some(&block_id) = self.prefix_index.get(&prefix_hash) else {
            return Ok(None);
        };
        let step = self.next_step();
        let meta = &mut self.blocks[block_id.0 as usize];
        match meta.state {
            BlockState::Cached => {
                let removed = self.cached_lru.remove(&(meta.last_used_step, block_id.0));
                debug_assert!(removed);
                meta.state = BlockState::Active;
                meta.ref_count = 1;
                meta.last_used_step = step;
                self.active_block_count += 1;
            }
            BlockState::Active => {
                meta.ref_count = meta.ref_count.checked_add(1).ok_or_else(|| {
                    TandemError::invalid_input(
                        "PagedKvManager::attach_prefix_block",
                        "block ref_count overflow",
                    )
                })?;
                meta.last_used_step = step;
            }
            BlockState::Free => {
                self.prefix_index.remove(&prefix_hash);
                return Ok(None);
            }
        }
        self.sequences
            .get_mut(&seq_id)
            .expect("sequence checked above")
            .push(block_id);
        Ok(Some(block_id))
    }

    /// Deterministically releases all blocks owned by `seq_id`.
    /// Blocks with remaining references stay Active; zero-ref blocks with a
    /// prefix hash transition to LRU Cached; all other zero-ref blocks return
    /// immediately to the Free list.
    pub fn release_sequence(&mut self, seq_id: u64) -> Option<ReleaseSummary> {
        let table = self.sequences.remove(&seq_id)?;
        let released_slots = table.len();
        let mut freed_blocks = 0usize;
        let mut cached_blocks = 0usize;

        // Tail first, so the head of a prefix chain ends up the most recently used block. The LRU
        // then evicts a chain from its tail and never orphans the rest of it.
        for block_id in table.into_iter().rev() {
            match self.drop_reference(block_id) {
                BlockState::Cached => cached_blocks += 1,
                BlockState::Free => freed_blocks += 1,
                BlockState::Active => {}
            }
        }

        Some(ReleaseSummary {
            released_slots,
            freed_blocks,
            cached_blocks,
            free_total: self.free_list.len(),
            cached_total: self.cached_lru.len(),
        })
    }

    /// Shortens `seq_id` to `new_len` tokens and releases the blocks past the end the same way
    /// `release_sequence` does. The block that `new_len` lands inside keeps its slots up to
    /// `new_len` and loses the rest, so it must be owned by this sequence alone; its prefix hash
    /// is dropped because its contents no longer match it. Nothing changes when the call fails.
    pub fn truncate_sequence(&mut self, seq_id: u64, new_len: usize) -> Result<usize> {
        let invalid = |reason: String| {
            Err(TandemError::invalid_input("PagedKvManager::truncate_sequence", reason))
        };
        let Some(table) = self.sequences.get(&seq_id) else {
            return invalid(format!("unknown sequence {seq_id}"));
        };
        let keep = Self::blocks_for_tokens(new_len);
        if keep > table.len() {
            return invalid(format!(
                "sequence {seq_id} holds {} blocks, too few for {new_len} tokens",
                table.len()
            ));
        }
        let partial = (new_len % KV_BLOCK_SIZE != 0).then(|| table[keep - 1]);
        if let Some(tail) = partial
            && self.blocks[tail.0 as usize].ref_count > 1
        {
            return invalid(format!(
                "block {} holds tokens of another sequence and cannot be cut mid-block",
                tail.0
            ));
        }

        if let Some(tail) = partial {
            self.forget_prefix(tail);
        }
        let dropped = self.sequences.get_mut(&seq_id).expect("checked above").split_off(keep);
        let released = dropped.len();
        for block_id in dropped.into_iter().rev() {
            self.drop_reference(block_id);
        }
        Ok(released)
    }

    pub fn withdraw_sequence(&mut self, seq_id: u64) {
        for block_id in self.block_table(seq_id).unwrap_or_default().to_vec() {
            self.forget_prefix(block_id);
        }
    }

    fn forget_prefix(&mut self, block_id: BlockId) {
        if let Some(hash) = self.blocks[block_id.0 as usize].prefix_hash.take()
            && self.prefix_index.get(&hash) == Some(&block_id)
        {
            self.prefix_index.remove(&hash);
        }
    }

    fn drop_reference(&mut self, block_id: BlockId) -> BlockState {
        let step = self.next_step();
        let meta = &mut self.blocks[block_id.0 as usize];
        debug_assert!(meta.state == BlockState::Active && meta.ref_count > 0);
        meta.ref_count -= 1;
        meta.last_used_step = step;
        if meta.ref_count > 0 {
            return BlockState::Active;
        }
        self.active_block_count -= 1;
        if meta.prefix_hash.is_some() {
            meta.state = BlockState::Cached;
            self.cached_lru.insert((step, block_id.0));
        } else {
            meta.state = BlockState::Free;
            self.free_list.insert(block_id);
        }
        meta.state
    }

    /// Evicts all zero-ref Cached blocks back into the Free list.
    pub fn flush_cached_blocks(&mut self) -> usize {
        let mut flushed = 0usize;
        while let Some(&(_step, raw_id)) = self.cached_lru.first() {
            self.free_cached_block(BlockId(raw_id));
            flushed += 1;
        }
        flushed
    }

    pub fn free_cached_block(&mut self, id: BlockId) -> bool {
        let Some(meta) = self.blocks.get_mut(id.0 as usize).filter(|meta| meta.state == BlockState::Cached) else {
            return false;
        };
        self.cached_lru.remove(&(meta.last_used_step, id.0));
        meta.state = BlockState::Free;
        self.forget_prefix(id);
        self.free_list.insert(id);
        true
    }

    pub fn utilization_pct(&self) -> f64 {
        if self.blocks.is_empty() {
            return 0.0;
        }
        (self.active_block_count as f64 / self.blocks.len() as f64) * 100.0
    }

    pub fn waste_pct(&self, active_tokens: usize) -> f64 {
        let capacity = self.active_block_count.saturating_mul(KV_BLOCK_SIZE);
        if capacity == 0 {
            return 0.0;
        }
        let wasted = capacity.saturating_sub(active_tokens);
        (wasted as f64 / capacity as f64) * 100.0
    }

    fn next_step(&mut self) -> u64 {
        self.step_counter = self.step_counter.wrapping_add(1);
        self.step_counter
    }

    fn acquire_block(&mut self) -> Result<BlockId> {
        let lowest = self.free_list.first().map(|id| id.0 as usize);
        let has_room = match lowest {
            Some(id) if self.refusal.is_none() => self.grow_to(id + 1),
            _ => true,
        };
        let block_id = if has_room { self.take_free_block().or_else(|| self.evict_oldest_cached()) } else { None };
        let Some(block_id) = block_id else {
            return Err(TandemError::OutOfVram { requested_bytes: self.bytes_per_block, available_bytes: 0 });
        };
        let step = self.next_step();
        let meta = &mut self.blocks[block_id.0 as usize];
        debug_assert_eq!((meta.state, meta.ref_count), (BlockState::Free, 0));
        meta.state = BlockState::Active;
        meta.ref_count = 1;
        meta.last_used_step = step;
        self.active_block_count += 1;
        Ok(block_id)
    }

    fn take_free_block(&mut self) -> Option<BlockId> {
        let ready = self.ready_blocks();
        self.free_list.first().is_some_and(|id| (id.0 as usize) < ready).then(|| self.free_list.pop_first())?
    }

    fn evict_oldest_cached(&mut self) -> Option<BlockId> {
        let &(_, oldest) = self.cached_lru.first()?;
        self.free_cached_block(BlockId(oldest));
        self.free_list.take(&BlockId(oldest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn llama8b_fp16_config() -> KvConfig {
        KvConfig {
            num_layers: 32,
            num_kv_heads: 8,
            head_dim: 128,
            dtype: DType::F16,
        }
    }

    #[test]
    fn exact_kv_sizing_matches_plan_section_6_3() {
        let fp16 = llama8b_fp16_config();
        assert_eq!(fp16.bytes_per_token().unwrap(), 131_072);
        assert_eq!(fp16.bytes_per_block().unwrap(), 131_072 * 16);
        // 320 MiB VRAM budget fits exactly 160 blocks (2,560 tokens).
        assert_eq!(fp16.max_blocks_for_vram(320 * 1024 * 1024).unwrap(), 160);

        let q8 = KvConfig {
            dtype: DType::Q8_0,
            ..fp16
        };
        assert_eq!(q8.bytes_per_token().unwrap(), 69_632);
        assert_eq!(q8.bytes_per_block().unwrap(), 69_632 * 16);
    }

    #[test]
    fn rejected_drafts_reuse_one_block_instead_of_emptying_the_prefix_cache() {
        let mut mgr = PagedKvManager::new(llama8b_fp16_config(), 12).unwrap();
        for (at, block) in mgr.allocate_sequence(1, 160).unwrap().into_iter().enumerate() {
            mgr.register_prefix_hash(block, 100 + at as u64).unwrap();
        }
        mgr.release_sequence(1).unwrap();
        mgr.allocate_sequence(2, 30).unwrap();
        assert_eq!((mgr.free_blocks(), mgr.cached_blocks()), (0, 10));
        for _ in 0..100 {
            for len in 31..=45 {
                mgr.append_token_slot(2, len).unwrap();
            }
            mgr.truncate_sequence(2, 30).unwrap();
        }
        assert_eq!((mgr.free_blocks(), mgr.cached_blocks()), (1, 9));
    }

    #[test]
    fn allocate_append_release_zero_leak() {
        let mut mgr = PagedKvManager::new(llama8b_fp16_config(), 4).unwrap();
        assert_eq!(mgr.free_blocks(), 4);

        let blocks = mgr.allocate_sequence(1, 17).unwrap(); // needs 2 blocks (17..=32)
        assert_eq!(blocks.len(), 2);
        assert_eq!(mgr.active_blocks(), 2);
        assert_eq!(mgr.free_blocks(), 2);
        assert!((mgr.utilization_pct() - 50.0).abs() < 1e-9);
        assert!((mgr.waste_pct(17) - (15.0 / 32.0 * 100.0)).abs() < 1e-9);

        // Tokens 18..=32 reuse block 1.
        for len in 18..=32 {
            let b = mgr.append_token_slot(1, len).unwrap();
            assert_eq!(b, blocks[1]);
        }
        assert_eq!(mgr.active_blocks(), 2);

        // Token 33 allocates a 3rd block.
        let b2 = mgr.append_token_slot(1, 33).unwrap();
        assert_ne!(b2, blocks[0]);
        assert_ne!(b2, blocks[1]);
        assert_eq!(mgr.active_blocks(), 3);
        assert_eq!(mgr.free_blocks(), 1);

        let summary = mgr.release_sequence(1).unwrap();
        assert_eq!(summary.released_slots, 3);
        assert_eq!(summary.freed_blocks, 3);
        assert_eq!(summary.cached_blocks, 0);
        assert_eq!(summary.free_total, 4);
        assert_eq!(mgr.active_blocks(), 0);
        assert_eq!(mgr.free_blocks(), 4);
        assert_eq!(mgr.active_sequences(), 0);
    }

    #[test]
    fn free_blocks_are_handed_out_lowest_id_first() {
        let mut mgr = PagedKvManager::new(llama8b_fp16_config(), 8).unwrap();
        let ids = |blocks: Vec<BlockId>| blocks.into_iter().map(|block| block.0).collect::<Vec<_>>();
        assert_eq!(ids(mgr.allocate_sequence(1, 32).unwrap()), [0, 1]);
        assert_eq!(ids(mgr.allocate_sequence(2, 32).unwrap()), [2, 3]);
        mgr.release_sequence(1).unwrap();
        assert_eq!(ids(mgr.allocate_sequence(3, 48).unwrap()), [0, 1, 4]);
        mgr.truncate_sequence(2, 16).unwrap();
        assert_eq!(ids(mgr.allocate_sequence(4, 32).unwrap()), [3, 5]);
    }

    #[test]
    fn cached_prefixes_are_dropped_before_a_request_is_told_nothing_is_left() {
        let mut mgr = PagedKvManager::new(llama8b_fp16_config(), 4).unwrap();
        for (at, block) in mgr.allocate_sequence(1, 48).unwrap().into_iter().enumerate() {
            mgr.register_prefix_hash(block, 7 + at as u64).unwrap();
        }
        mgr.release_sequence(1).unwrap();
        assert_eq!((mgr.free_blocks(), mgr.cached_blocks()), (1, 3));
        assert_eq!(mgr.allocate_sequence(2, 64).unwrap().len(), 4);
        assert_eq!((mgr.free_blocks(), mgr.cached_blocks()), (0, 0));
        assert!(matches!(mgr.append_token_slot(2, 65), Err(TandemError::OutOfVram { .. })));
    }

    #[test]
    fn oom_is_atomic_and_preserves_state() {
        let mut mgr = PagedKvManager::new(llama8b_fp16_config(), 3).unwrap();
        let _ = mgr.allocate_sequence(1, 32).unwrap(); // 2 blocks
        let err = mgr.allocate_sequence(2, 32).unwrap_err(); // needs 2, only 1 free
        assert!(matches!(err, TandemError::OutOfVram { .. }));
        assert_eq!(mgr.free_blocks(), 1);
        assert_eq!(mgr.active_blocks(), 2);
        assert!(mgr.block_table(2).is_none());
    }

    #[test]
    fn refcount_prefix_sharing_and_lru_eviction() {
        let mut mgr = PagedKvManager::new(llama8b_fp16_config(), 3).unwrap();

        // Sequence 1 allocates 2 blocks and hashes both.
        let seq1 = mgr.allocate_sequence(1, 32).unwrap();
        mgr.register_prefix_hash(seq1[0], 0xAAA1).unwrap();
        mgr.register_prefix_hash(seq1[1], 0xBBB2).unwrap();

        // Sequence 2 shares block 0 via prefix hit.
        let _ = mgr.allocate_sequence(2, 0).unwrap();
        let attached = mgr.attach_prefix_block(2, 0xAAA1).unwrap();
        assert_eq!(attached, Some(seq1[0]));
        assert_eq!(mgr.block_meta(seq1[0]).unwrap().ref_count, 2);

        // Release seq 1: seq1[0] stays Active (ref=1), seq1[1] becomes Cached (ref=0).
        let r1 = mgr.release_sequence(1).unwrap();
        assert_eq!(r1.cached_blocks, 1);
        assert_eq!(mgr.block_meta(seq1[0]).unwrap().state, BlockState::Active);
        assert_eq!(mgr.block_meta(seq1[0]).unwrap().ref_count, 1);
        assert_eq!(mgr.block_meta(seq1[1]).unwrap().state, BlockState::Cached);

        // Release seq 2: seq1[0] now also becomes Cached (more recently used than seq1[1]).
        let r2 = mgr.release_sequence(2).unwrap();
        assert_eq!(r2.cached_blocks, 1);
        assert_eq!(mgr.free_blocks(), 1);
        assert_eq!(mgr.cached_blocks(), 2);
        assert_eq!(mgr.allocatable_blocks(), 3);

        // Allocate 2 blocks for seq 3: takes the 1 Free block, then evicts the LRU cached block (seq1[1]).
        let seq3 = mgr.allocate_sequence(3, 32).unwrap();
        assert_eq!(seq3.len(), 2);
        assert_eq!(seq3[1], seq1[1]); // seq1[1] was older than seq1[0]
        assert_eq!(mgr.block_meta(seq1[0]).unwrap().state, BlockState::Cached);
        assert_eq!(mgr.cached_blocks(), 1);
        assert_eq!(mgr.active_blocks(), 2);

        // Re-attaching seq1[0] promotes it from Cached back to Active.
        let promoted = mgr.attach_prefix_block(3, 0xAAA1).unwrap();
        assert_eq!(promoted, Some(seq1[0]));
        assert_eq!(mgr.block_meta(seq1[0]).unwrap().state, BlockState::Active);
        assert_eq!(mgr.cached_blocks(), 0);
        assert_eq!(mgr.active_blocks(), 3);

        let _ = mgr.release_sequence(3).unwrap();
        let flushed = mgr.flush_cached_blocks();
        assert_eq!(flushed, 1);
        assert_eq!(mgr.free_blocks(), 3);
        assert_eq!(mgr.active_blocks(), 0);
        assert_eq!(mgr.cached_blocks(), 0);
    }
}
