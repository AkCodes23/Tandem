use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use crate::error::{Result, TandemError};
use crate::kv_cache::{BlockId, BlockState, KV_BLOCK_SIZE, PagedKvManager};
use crate::scheduler::admission::{AdmissionConfig, AdmissionController, AdmissionDecision, QueueLoad};

mod draft_room;
mod share;
mod shared_read;

const ROOM_TO_BEGIN_TOKENS: usize = 1024;
pub const DEFAULT_MAX_STEP_ROWS: usize = 256;
/// Rows one forward pass may carry, mirroring `model::scratch::MAX_BATCH_ROWS`.
pub const DEFAULT_IDLE_STEP_ROWS: usize = 640;

const CHAIN_ROOT: u64 = 0;
static PREFIX_HASH_KEY: LazyLock<RandomState> = LazyLock::new(RandomState::new);

pub fn hash_prefix_block(parent_hash: u64, block_tokens: &[u32; KV_BLOCK_SIZE]) -> u64 {
    PREFIX_HASH_KEY.hash_one((parent_hash, block_tokens))
}

pub fn hash_prefix_chain(tokens: &[u32]) -> Vec<u64> {
    let full_blocks = tokens.len() / KV_BLOCK_SIZE;
    let mut hashes = Vec::with_capacity(full_blocks);
    let mut parent = CHAIN_ROOT;
    for chunk in tokens.chunks_exact(KV_BLOCK_SIZE) {
        let block: &[u32; KV_BLOCK_SIZE] = chunk.try_into().expect("chunks_exact guarantees len");
        let h = hash_prefix_block(parent, block);
        hashes.push(h);
        parent = h;
    }
    hashes
}

/// One cached block, keyed by its chained hash. The tokens and the parent hash are kept so a
/// lookup can compare the block's own tokens instead of trusting that the 64-bit hash is unique.
/// Block 0 of a chain is checked against a fixed basis, and a block is only accepted when its
/// parent was accepted, so a whole matched prefix is compared token by token.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PrefixEntry {
    block: BlockId,
    parent: u64,
    tokens: [u32; KV_BLOCK_SIZE],
}

struct ChainLink {
    hash: u64,
    parent: u64,
    tokens: [u32; KV_BLOCK_SIZE],
}

fn prefix_chain(tokens: &[u32]) -> impl Iterator<Item = ChainLink> + '_ {
    let (blocks, _) = tokens.as_chunks::<KV_BLOCK_SIZE>();
    blocks.iter().scan(CHAIN_ROOT, |parent, tokens| {
        let hash = hash_prefix_block(*parent, tokens);
        Some(ChainLink { hash, parent: std::mem::replace(parent, hash), tokens: *tokens })
    })
}

/// A block whose hash may be published once the forward pass that fills its K/V has succeeded.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingPrefix {
    /// Position just past the block's last token. The block is filled once prefill reaches it.
    end_pos: usize,
    hash: u64,
    parent: u64,
    block: BlockId,
    tokens: [u32; KV_BLOCK_SIZE],
}

/// A request the scheduler gave up on, so the caller can tell its client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailedRequest {
    pub req_id: RequestId,
    pub reason: String,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub u64);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RequestStatus {
    Queued,
    Prefilling,
    Decoding,
    Completed,
    Cancelled,
    Preempted,
    Failed,
}

#[derive(Clone, Debug)]
pub struct ScheduledRequest {
    pub id: RequestId,
    pub status: RequestStatus,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub deadline_ms: Option<u64>,
    pub prefix_hit_blocks: usize,
    pub kv_blocks: Vec<BlockId>,
    pub prefilled_tokens: usize,
    /// When the request was admitted to the queue, for deadline expiry.
    pub submitted_at: Instant,
    admit_order: u64,
    was_preempted: bool,
    generated_before_turn: usize,
    pending_prefix: Vec<PendingPrefix>,
}

impl ScheduledRequest {
    /// Total tokens currently in the sequence (`prompt_tokens + generated_tokens`).
    pub fn total_seq_len(&self) -> usize {
        self.prompt_tokens.len() + self.generated_tokens.len()
    }

    /// Concatenated `prompt_tokens + generated_tokens` used for prefill or recompute.
    pub fn all_tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.total_seq_len());
        out.extend_from_slice(&self.prompt_tokens);
        out.extend_from_slice(&self.generated_tokens);
        out
    }

    fn blocks_at_limit(&self) -> usize {
        PagedKvManager::blocks_for_tokens(self.prompt_tokens.len().saturating_add(self.max_tokens))
    }

    fn blocks_to_begin(&self) -> usize {
        let answer = self.tokens_left().min(ROOM_TO_BEGIN_TOKENS);
        PagedKvManager::blocks_for_tokens(self.total_seq_len() + answer)
    }

    fn tokens_left(&self) -> usize {
        self.max_tokens.saturating_sub(self.generated_tokens.len())
    }

    fn unread_tokens(&self) -> usize {
        match self.status {
            RequestStatus::Decoding => 0,
            _ => self.total_seq_len().saturating_sub(self.prefilled_tokens),
        }
    }

    fn token_at(&self, idx: usize) -> u32 {
        if idx < self.prompt_tokens.len() {
            self.prompt_tokens[idx]
        } else {
            self.generated_tokens[idx - self.prompt_tokens.len()]
        }
    }

    fn copy_range(&self, start: usize, end: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for idx in start..end {
            out.push(self.token_at(idx));
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillItem {
    pub req_id: RequestId,
    pub start_pos: usize,
    pub tokens: Vec<u32>,
    pub kv_blocks: Vec<BlockId>,
    pub is_final_chunk: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeItem {
    pub req_id: RequestId,
    pub pos: usize,
    pub last_token: u32,
    pub kv_blocks: Vec<BlockId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepPlan {
    pub prefill: Vec<PrefillItem>,
    pub decode: Vec<DecodeItem>,
    pub preempted: Vec<RequestId>,
    /// Requests dropped while planning. Each one still owes its client an error.
    pub failed: Vec<FailedRequest>,
}

impl StepPlan {
    /// Rows this plan asks the engine to run.
    pub fn row_count(&self) -> usize {
        self.decode.len() + self.prefill.iter().map(|p| p.tokens.len()).sum::<usize>()
    }

    pub fn is_empty(&self) -> bool {
        self.prefill.is_empty() && self.decode.is_empty()
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct BatcherStats {
    pub admitted: u64,
    pub rejected_overload: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub preemptions: u64,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub prefix_hit_rate_pct: f64,
}

#[derive(Clone, Debug)]
pub struct BatcherConfig {
    pub max_batch_size: usize,
    pub prefill_chunk_size: usize,
    /// Rows one step may carry while any sequence is decoding. Decode rows are served first and prefill
    /// shares what is left, so a long prompt never stalls the requests already running.
    pub max_step_rows: usize,
    pub idle_step_rows: usize,
    /// Longest sequence the model can attend over. A request that reaches it finishes.
    pub max_context: usize,
    pub admission: AdmissionConfig,
}

impl Default for BatcherConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 16,
            prefill_chunk_size: DEFAULT_IDLE_STEP_ROWS,
            max_step_rows: DEFAULT_MAX_STEP_ROWS,
            idle_step_rows: DEFAULT_IDLE_STEP_ROWS,
            max_context: usize::MAX,
            admission: AdmissionConfig::default(),
        }
    }
}

impl BatcherConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_batch_size == 0 {
            return Err(TandemError::invalid_input(
                "BatcherConfig::validate",
                "max_batch_size must be >= 1",
            ));
        }
        if self.prefill_chunk_size == 0 {
            return Err(TandemError::invalid_input(
                "BatcherConfig::validate",
                "prefill_chunk_size must be >= 1",
            ));
        }
        if self.max_step_rows < self.max_batch_size {
            return Err(TandemError::invalid_input(
                "BatcherConfig::validate",
                format!(
                    "max_step_rows {} must leave one row per sequence for max_batch_size {}",
                    self.max_step_rows, self.max_batch_size
                ),
            ));
        }
        if self.idle_step_rows < self.max_step_rows {
            return Err(TandemError::invalid_input(
                "BatcherConfig::validate",
                format!(
                    "idle_step_rows {} must be at least max_step_rows {}",
                    self.idle_step_rows, self.max_step_rows
                ),
            ));
        }
        if self.max_context == 0 {
            return Err(TandemError::invalid_input(
                "BatcherConfig::validate",
                "max_context must be >= 1",
            ));
        }
        self.admission.validate()
    }
}

#[derive(Debug)]
pub struct ContinuousBatcher {
    config: BatcherConfig,
    admission: AdmissionController,
    waiting: VecDeque<ScheduledRequest>,
    active: Vec<ScheduledRequest>,
    // Published prefix blocks, keyed by chained hash. An entry is only added after the forward
    // pass that filled the block's K/V succeeded. Every lookup cross-checks live block_meta(), so
    // an evicted entry is never treated as a hit, and compares the block's tokens, so a 64-bit
    // hash collision cannot serve another prompt's KV.
    prefix_blocks: HashMap<u64, PrefixEntry>,
    next_req_id: u64,
    next_admit_order: u64,
    admitted: u64,
    rejected_overload: u64,
    completed: u64,
    cancelled: u64,
    preemptions: u64,
    prefix_hits: u64,
    prefix_misses: u64,
}

impl ContinuousBatcher {
    pub fn new(config: BatcherConfig) -> Result<Self> {
        config.validate()?;
        let admission = AdmissionController::new(config.admission.clone())?;
        Ok(Self {
            config,
            admission,
            waiting: VecDeque::new(),
            active: Vec::new(),
            prefix_blocks: HashMap::new(),
            next_req_id: 1,
            next_admit_order: 1,
            admitted: 0,
            rejected_overload: 0,
            completed: 0,
            cancelled: 0,
            preemptions: 0,
            prefix_hits: 0,
            prefix_misses: 0,
        })
    }

    pub fn admission_mut(&mut self) -> &mut AdmissionController {
        &mut self.admission
    }

    pub fn admission(&self) -> &AdmissionController {
        &self.admission
    }

    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    pub fn queued_count(&self) -> usize {
        self.waiting.len()
    }

    pub fn request(&self, req_id: RequestId) -> Option<&ScheduledRequest> {
        self.active
            .iter()
            .find(|r| r.id == req_id)
            .or_else(|| self.waiting.iter().find(|r| r.id == req_id))
    }

    pub fn stats(&self) -> BatcherStats {
        let total = self.prefix_hits + self.prefix_misses;
        let prefix_hit_rate_pct = if total == 0 {
            0.0
        } else {
            (self.prefix_hits as f64 / total as f64) * 100.0
        };
        BatcherStats {
            admitted: self.admitted,
            rejected_overload: self.rejected_overload,
            completed: self.completed,
            cancelled: self.cancelled,
            preemptions: self.preemptions,
            prefix_hits: self.prefix_hits,
            prefix_misses: self.prefix_misses,
            prefix_hit_rate_pct,
        }
    }

    /// Evaluates admission control against queue depth, live KV capacity, prefix hits,
    /// and deadline, then enqueues the request when admitted.
    pub fn submit(
        &mut self,
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        deadline_ms: Option<u64>,
        kv_mgr: &PagedKvManager,
    ) -> std::result::Result<RequestId, AdmissionDecision> {
        let id = RequestId(self.next_req_id);
        let req = ScheduledRequest {
            id,
            status: RequestStatus::Queued,
            prompt_tokens,
            generated_tokens: Vec::with_capacity(max_tokens.min(256)),
            max_tokens,
            deadline_ms,
            prefix_hit_blocks: 0,
            kv_blocks: Vec::new(),
            prefilled_tokens: 0,
            submitted_at: Instant::now(),
            admit_order: 0,
            was_preempted: false,
            generated_before_turn: 0,
            pending_prefix: Vec::new(),
        };
        let prompt_len = req.prompt_tokens.len();
        let est_hits = self.live_prefix_blocks(&req.prompt_tokens, prompt_len, kv_mgr).len();
        let load = self.load_ahead_of(&req, kv_mgr);
        let decision = self.admission.evaluate(load, prompt_len, max_tokens, est_hits, deadline_ms, kv_mgr);

        match decision {
            AdmissionDecision::Admit { .. } => {
                self.next_req_id = self.next_req_id.wrapping_add(1);
                self.waiting.push_back(req);
                self.admitted += 1;
                Ok(id)
            }
            AdmissionDecision::RejectOverloaded { .. } => {
                self.rejected_overload += 1;
                Err(decision)
            }
            AdmissionDecision::RejectInvalid { .. } => Err(decision),
        }
    }

    /// Cancels a queued or active request immediately, releasing all owned KV blocks.
    pub fn cancel(&mut self, req_id: RequestId, kv_mgr: &mut PagedKvManager) -> bool {
        if let Some(pos) = self.waiting.iter().position(|r| r.id == req_id) {
            let mut req = self.waiting.remove(pos).expect("index checked");
            req.status = RequestStatus::Cancelled;
            self.cancelled += 1;
            return true;
        }
        if let Some(pos) = self.active.iter().position(|r| r.id == req_id) {
            let mut req = self.active.remove(pos);
            let _ = kv_mgr.release_sequence(req.id.0);
            req.kv_blocks.clear();
            req.status = RequestStatus::Cancelled;
            self.cancelled += 1;
            return true;
        }
        false
    }

    /// Produces the next iteration-level scheduling plan:
    /// 1. Admits waiting requests up to `max_batch_size` when KV blocks allow.
    /// 2. Ensures KV slots for active decode requests; if `OutOfVram` occurs,
    ///    preempts by recompute the sequence over its share, or else the most-recently-admitted one.
    /// 3. Emits chunked prefill slices and single-token decode items.
    pub fn step_plan(&mut self, kv_mgr: &mut PagedKvManager) -> StepPlan {
        let mut plan = StepPlan::default();

        // Step 1: admit waiting requests if batch slots and KV capacity allow.
        let mut next = 0;
        while self.active.len() < self.config.max_batch_size {
            let Some(front) = self.waiting.get(next) else {
                break;
            };
            let seq_len = front.total_seq_len();
            let total_blocks_needed = PagedKvManager::blocks_for_tokens(seq_len);
            if total_blocks_needed > kv_mgr.total_blocks() || seq_len > self.config.max_context {
                // Impossible request. Drop it so it does not block the queue, and tell the client.
                let mut failed = self.waiting.remove(next).expect("index checked");
                failed.status = RequestStatus::Failed;
                plan.failed.push(FailedRequest {
                    req_id: failed.id,
                    reason: format!(
                        "sequence of {seq_len} tokens needs {total_blocks_needed} KV blocks; pool holds {} and context is {}",
                        kv_mgr.total_blocks(),
                        self.config.max_context
                    ),
                });
                continue;
            }
            if self.is_being_read_for(front, kv_mgr) {
                next += 1;
                continue;
            }
            if self.blocks_to_start(front, kv_mgr) > kv_mgr.allocatable_blocks() {
                break;
            }

            let mut req = self.waiting.remove(next).expect("index checked");
            match self.allocate_prefill_kv(&mut req, kv_mgr) {
                Ok(()) => {
                    req.admit_order = self.next_admit_order;
                    self.next_admit_order = self.next_admit_order.wrapping_add(1);
                    req.status = RequestStatus::Prefilling;
                    self.active.push(req);
                }
                Err(_) => {
                    // Atomic rollback already occurred inside allocate_prefill_kv.
                    req.status = RequestStatus::Queued;
                    self.waiting.insert(next, req);
                    break;
                }
            }
        }

        plan.preempted.extend(self.make_room(kv_mgr));

        // Step 2: ensure KV slots for active Decoding requests, preempting on OOM.
        let max_preemptions = self.active.len();
        let mut preempted_this_step = 0usize;
        let mut idx = 0usize;
        while idx < self.active.len() {
            if self.active[idx].status != RequestStatus::Decoding {
                idx += 1;
                continue;
            }
            let req_id = self.active[idx].id;
            let seq_len_after = self.active[idx].total_seq_len();
            match kv_mgr.append_token_slot(req_id.0, seq_len_after) {
                Ok(_) => {
                    if let Some(table) = kv_mgr.block_table(req_id.0) {
                        self.active[idx].kv_blocks = table.to_vec();
                    }
                    idx += 1;
                }
                Err(TandemError::OutOfVram { .. }) => {
                    if preempted_this_step >= max_preemptions {
                        break;
                    }
                    let Some((victim_idx, victim_id)) = self.evict_one(kv_mgr) else {
                        break;
                    };
                    plan.preempted.push(victim_id);
                    preempted_this_step += 1;
                    if victim_idx < idx {
                        idx = idx.saturating_sub(1);
                    }
                    // Retry the current index unless it was the victim itself (now removed).
                    if victim_idx == idx && idx >= self.active.len() {
                        break;
                    }
                }
                Err(err) => {
                    // Unrecoverable KV error for this request; release cleanly and report it.
                    let mut failed = self.active.remove(idx);
                    let _ = kv_mgr.release_sequence(failed.id.0);
                    failed.kv_blocks.clear();
                    failed.status = RequestStatus::Failed;
                    plan.failed.push(FailedRequest {
                        req_id: failed.id,
                        reason: format!("KV allocation failed: {err}"),
                    });
                }
            }
        }

        // Step 3a: every decoding sequence gets its one row, so no running request stalls.
        for req in &self.active {
            if req.status != RequestStatus::Decoding {
                continue;
            }
            let seq_len = req.total_seq_len();
            if seq_len == 0 {
                continue;
            }
            let pos = seq_len - 1;
            plan.decode.push(DecodeItem {
                req_id: req.id,
                pos,
                last_token: req.token_at(pos),
                kv_blocks: req.kv_blocks.clone(),
            });
        }

        // Step 3b: prefill shares the rows left over, first come first served.
        let step_rows =
            if plan.decode.is_empty() { self.config.idle_step_rows } else { self.config.max_step_rows };
        let mut budget = step_rows.saturating_sub(plan.decode.len());
        for req in &mut self.active {
            if budget == 0 {
                break;
            }
            if req.status != RequestStatus::Prefilling {
                continue;
            }
            let seq_len = req.total_seq_len();
            if seq_len == 0 {
                continue;
            }
            // When every prompt block was a prefix hit, still run the last token so the forward
            // pass produces logits for the first generated token.
            let start = req.prefilled_tokens.min(seq_len - 1);
            let chunk = self.config.prefill_chunk_size.min(budget);
            let end = (start + chunk).min(seq_len);
            let is_final_chunk = end == seq_len;
            let tokens = req.copy_range(start, end);
            budget -= tokens.len();
            req.prefilled_tokens = end;
            plan.prefill.push(PrefillItem {
                req_id: req.id,
                start_pos: start,
                tokens,
                kv_blocks: req.kv_blocks.clone(),
                is_final_chunk,
            });
        }

        plan
    }

    /// Records one generated token for `req_id`. Transitions `Prefilling -> Decoding`
    /// after the final prefill chunk, or releases KV blocks immediately on EOS / `max_tokens`.
    pub fn record_token(
        &mut self,
        req_id: RequestId,
        token_id: u32,
        is_eos: bool,
        kv_mgr: &mut PagedKvManager,
    ) -> Result<RequestStatus> {
        let Some(pos) = self.active.iter().position(|r| r.id == req_id) else {
            return Err(TandemError::invalid_input(
                "ContinuousBatcher::record_token",
                format!("request {} is not active", req_id.0),
            ));
        };

        let max_context = self.config.max_context;
        let should_complete = {
            let req = &mut self.active[pos];
            req.generated_tokens.push(token_id);
            is_eos
                || req.generated_tokens.len() >= req.max_tokens
                || req.total_seq_len() >= max_context
        };

        if should_complete {
            let mut req = self.active.remove(pos);
            self.publish_reply(&req, kv_mgr);
            let _ = kv_mgr.release_sequence(req.id.0);
            req.kv_blocks.clear();
            req.status = RequestStatus::Completed;
            self.completed += 1;
            return Ok(RequestStatus::Completed);
        }

        let req = &mut self.active[pos];
        req.status = RequestStatus::Decoding;
        Ok(RequestStatus::Decoding)
    }

    pub fn fail(&mut self, req_id: RequestId, kv_mgr: &mut PagedKvManager) {
        kv_mgr.withdraw_sequence(req_id.0);
        self.drop_request(req_id, kv_mgr);
    }

    fn load_ahead_of(&self, req: &ScheduledRequest, kv_mgr: &PagedKvManager) -> QueueLoad {
        QueueLoad {
            waiting: self.waiting.len(),
            unread_tokens: self.waiting.iter().chain(&self.active).map(ScheduledRequest::unread_tokens).sum(),
            steps_to_start: self.steps_to_start(req, kv_mgr),
        }
    }

    fn steps_to_start(&self, req: &ScheduledRequest, kv_mgr: &PagedKvManager) -> usize {
        let mut slots: Vec<usize> = self.active.iter().map(ScheduledRequest::tokens_left).collect();
        let blocks_ahead: usize = self.waiting.iter().map(ScheduledRequest::blocks_to_begin).sum();
        if blocks_ahead + self.blocks_to_start(req, kv_mgr) <= kv_mgr.allocatable_blocks() {
            slots.resize(self.config.max_batch_size, 0);
        }
        for ahead in &self.waiting {
            if let Some(first_free) = slots.iter_mut().min() {
                *first_free += ahead.tokens_left();
            }
        }
        slots.into_iter().min().unwrap_or(0)
    }

    /// Publishes the prefix blocks of `req_id` that prefill has now filled.
    ///
    /// Call this only after the forward pass that wrote their K/V succeeded, and before
    /// `record_token`, which can release the blocks on the same step.
    pub fn commit_prefix(&mut self, req_id: RequestId, filled_upto: usize, kv_mgr: &mut PagedKvManager) {
        let Some(req) = self.active.iter_mut().find(|r| r.id == req_id) else {
            return;
        };
        let (filled, still_pending): (Vec<_>, Vec<_>) =
            std::mem::take(&mut req.pending_prefix).into_iter().partition(|p| p.end_pos <= filled_upto);
        req.pending_prefix = still_pending;
        self.publish_blocks(filled, kv_mgr);
    }

    fn publish_reply(&mut self, req: &ScheduledRequest, kv_mgr: &mut PagedKvManager) {
        let mut in_cache = req.all_tokens();
        in_cache.pop();
        let table = kv_mgr.block_table(req.id.0).unwrap_or_default().to_vec();
        self.publish_prefix(&in_cache, &table, kv_mgr);
    }

    pub fn cached_prefix(&self, tokens: &[u32], kv_mgr: &PagedKvManager) -> Vec<BlockId> {
        self.live_prefix_blocks(tokens, tokens.len() + 1, kv_mgr)
    }

    pub fn publish_prefix(&mut self, tokens: &[u32], table: &[BlockId], kv_mgr: &mut PagedKvManager) {
        let blocks = prefix_chain(tokens).zip(table).enumerate().map(|(i, (link, &block))| PendingPrefix {
            end_pos: (i + 1) * KV_BLOCK_SIZE,
            hash: link.hash,
            parent: link.parent,
            block,
            tokens: link.tokens,
        });
        let blocks = blocks.collect();
        self.publish_blocks(blocks, kv_mgr);
    }

    fn publish_blocks(&mut self, blocks: Vec<PendingPrefix>, kv_mgr: &mut PagedKvManager) {
        for pending in blocks {
            // Two identical prompts can race here. Keep whichever block was published first,
            // because replacing it would strand the one already in the cache.
            let live = self
                .prefix_blocks
                .get(&pending.hash)
                .filter(|e| e.parent == pending.parent && e.tokens == pending.tokens)
                .and_then(|e| kv_mgr.block_meta(e.block))
                .is_some_and(|m| m.prefix_hash == Some(pending.hash) && m.state != BlockState::Free);
            if live || kv_mgr.register_prefix_hash(pending.block, pending.hash).is_err() {
                continue;
            }
            self.prefix_blocks.insert(
                pending.hash,
                PrefixEntry { block: pending.block, parent: pending.parent, tokens: pending.tokens },
            );
        }
        self.prune_prefix_blocks(kv_mgr);
    }

    fn prune_prefix_blocks(&mut self, kv_mgr: &PagedKvManager) {
        if self.prefix_blocks.len() <= 2 * kv_mgr.total_blocks() {
            return;
        }
        self.prefix_blocks.retain(|&hash, entry| {
            kv_mgr
                .block_meta(entry.block)
                .is_some_and(|m| m.prefix_hash == Some(hash) && m.state != BlockState::Free)
        });
    }

    /// Drops every queued or active request whose deadline has passed, releasing its KV.
    pub fn expire_deadlines(
        &mut self,
        default_deadline_ms: u64,
        now: Instant,
        kv_mgr: &mut PagedKvManager,
    ) -> Vec<RequestId> {
        let budget = |req: &ScheduledRequest| {
            Duration::from_millis(req.deadline_ms.unwrap_or(default_deadline_ms))
        };
        let expired: Vec<RequestId> = self
            .waiting
            .iter()
            .chain(self.active.iter())
            .filter(|req| now.saturating_duration_since(req.submitted_at) >= budget(req))
            .map(|req| req.id)
            .collect();
        for &req_id in &expired {
            self.drop_request(req_id, kv_mgr);
        }
        expired
    }

    /// Removes a request without counting it as cancelled or completed.
    fn drop_request(&mut self, req_id: RequestId, kv_mgr: &mut PagedKvManager) {
        if let Some(pos) = self.waiting.iter().position(|r| r.id == req_id) {
            self.waiting.remove(pos);
            return;
        }
        if let Some(pos) = self.active.iter().position(|r| r.id == req_id) {
            let req = self.active.remove(pos);
            let _ = kv_mgr.release_sequence(req.id.0);
        }
    }

    /// Blocks of `prompt_tokens` that a sequence of `seq_len` tokens may reuse.
    ///
    /// The block holding the last token is never reusable: that token is re-run to produce the
    /// first logits, and re-running it writes K/V into the block, which other sequences share.
    fn reusable_block_cap(seq_len: usize) -> usize {
        seq_len.saturating_sub(1) / KV_BLOCK_SIZE
    }

    fn live_prefix_blocks(
        &self,
        prompt_tokens: &[u32],
        seq_len: usize,
        kv_mgr: &PagedKvManager,
    ) -> Vec<BlockId> {
        let cap = Self::reusable_block_cap(seq_len);
        prefix_chain(prompt_tokens)
            .take(cap)
            .map_while(|link| self.lookup_live_prefix_block(&link, kv_mgr))
            .collect()
    }

    /// The cached block for `hash`, once its parent and all 16 of its tokens match.
    fn lookup_live_prefix_block(&self, link: &ChainLink, kv_mgr: &PagedKvManager) -> Option<BlockId> {
        let entry = self.prefix_blocks.get(&link.hash)?;
        if entry.parent != link.parent || entry.tokens != link.tokens {
            return None;
        }
        let meta = kv_mgr.block_meta(entry.block)?;
        if meta.prefix_hash == Some(link.hash) && meta.state != BlockState::Free {
            Some(entry.block)
        } else {
            None
        }
    }

    fn allocate_prefill_kv(
        &mut self,
        req: &mut ScheduledRequest,
        kv_mgr: &mut PagedKvManager,
    ) -> Result<()> {
        let seq_id = req.id.0;
        let seq_len = req.total_seq_len();
        let prompt_len = req.prompt_tokens.len();
        let full_prompt_blocks = prompt_len / KV_BLOCK_SIZE;

        kv_mgr.allocate_sequence(seq_id, 0)?;
        req.pending_prefix.clear();

        // The chained hash of every full prompt block, with the parent it was chained from.
        let chain: Vec<ChainLink> = prefix_chain(&req.prompt_tokens).collect();

        // Phase 1: attach the leading run of cached blocks whose tokens match exactly.
        let cap = Self::reusable_block_cap(seq_len);
        let mut hit_blocks = 0usize;
        for link in chain.iter().take(cap) {
            if self.lookup_live_prefix_block(link, kv_mgr).is_none() {
                break;
            }
            match kv_mgr.attach_prefix_block(seq_id, link.hash) {
                Ok(Some(_)) => hit_blocks += 1,
                Ok(None) => break,
                Err(err) => {
                    let _ = kv_mgr.release_sequence(seq_id);
                    return Err(err);
                }
            }
        }

        // Phase 2: allocate remaining blocks for uncached prompt + any already-generated tokens.
        let total_blocks_needed = PagedKvManager::blocks_for_tokens(seq_len);
        for block_idx in hit_blocks..total_blocks_needed {
            let target_len = ((block_idx + 1) * KV_BLOCK_SIZE).min(seq_len);
            let block_id = match kv_mgr.append_token_slot(seq_id, target_len) {
                Ok(bid) => bid,
                Err(err) => {
                    let _ = kv_mgr.release_sequence(seq_id);
                    return Err(err);
                }
            };
            // A full prompt block becomes publishable once prefill has filled its K/V.
            if let Some(&ChainLink { hash, parent, tokens }) = chain.get(block_idx) {
                req.pending_prefix.push(PendingPrefix {
                    end_pos: (block_idx + 1) * KV_BLOCK_SIZE,
                    hash,
                    parent,
                    block: block_id,
                    tokens,
                });
            }
        }

        if !req.was_preempted {
            self.prefix_hits += hit_blocks as u64;
            self.prefix_misses += (full_prompt_blocks.min(cap).saturating_sub(hit_blocks)) as u64;
        }

        req.kv_blocks = kv_mgr
            .block_table(seq_id)
            .map(<[BlockId]>::to_vec)
            .unwrap_or_default();
        req.prefix_hit_blocks = hit_blocks;
        req.prefilled_tokens = (hit_blocks * KV_BLOCK_SIZE).min(seq_len);
        Ok(())
    }

    pub fn blocks_owed_since_before(&self, moment: Instant, kv_mgr: &PagedKvManager) -> usize {
        let next = self.next_to_start(kv_mgr).filter(|next| next.submitted_at < moment);
        next.map_or(0, |next| self.blocks_to_start(next, kv_mgr))
    }

    fn next_to_start(&self, kv_mgr: &PagedKvManager) -> Option<&ScheduledRequest> {
        self.waiting.iter().find(|req| !self.is_being_read_for(req, kv_mgr))
    }

    fn blocks_to_start(&self, req: &ScheduledRequest, kv_mgr: &PagedKvManager) -> usize {
        self.blocks_to_start_without(req, None, kv_mgr)
    }

    fn blocks_to_start_without(&self, req: &ScheduledRequest, gone: Option<usize>, kv_mgr: &PagedKvManager) -> usize {
        let staying = || self.active.iter().enumerate().filter(|(at, _)| Some(*at) != gone).map(|(_, req)| req);
        let seq_len = req.total_seq_len();
        let shared = self
            .live_prefix_blocks(&req.prompt_tokens, seq_len, kv_mgr)
            .into_iter()
            .filter_map(|id| kv_mgr.block_meta(id))
            .filter(|meta| meta.state == BlockState::Active)
            .filter(|meta| meta.ref_count > 1 || gone.is_none_or(|at| !self.active[at].kv_blocks.contains(&meta.id)))
            .count();
        if staying().next().is_none() {
            return PagedKvManager::blocks_for_tokens(seq_len).saturating_sub(shared);
        }
        let growing = staying().filter(|req| req.blocks_at_limit() > req.kv_blocks.len()).count();
        req.blocks_to_begin().saturating_sub(shared) + growing
    }

    fn select_preemption_victim(&self) -> Option<usize> {
        self.active
            .iter()
            .enumerate()
            .max_by_key(|(_, req)| req.admit_order)
            .map(|(idx, _)| idx)
    }

    fn preempt_at(&mut self, victim_idx: usize, kv_mgr: &mut PagedKvManager) -> RequestId {
        let mut victim = self.active.remove(victim_idx);
        let victim_id = victim.id;
        let _ = kv_mgr.release_sequence(victim_id.0);
        victim.kv_blocks.clear();
        victim.prefix_hit_blocks = 0;
        victim.prefilled_tokens = 0;
        victim.pending_prefix.clear();
        victim.status = RequestStatus::Preempted;
        victim.was_preempted = true;
        victim.generated_before_turn = victim.generated_tokens.len();
        self.preemptions += 1;
        // Move back to front of waiting queue for recompute (`prompt_tokens + generated_tokens`).
        self.waiting.push_front(victim);
        victim_id
    }
}

#[cfg(test)]
mod shared_read_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::KvConfig;
    use crate::tensor::DType;

    fn kv_mgr(total_blocks: usize) -> PagedKvManager {
        let cfg = KvConfig {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 64,
            dtype: DType::F16,
        };
        PagedKvManager::new(cfg, total_blocks).unwrap()
    }

    fn shared_prompt(len: usize) -> Vec<u32> {
        (0..len).map(|i| 1000 + (i as u32)).collect()
    }

    #[test]
    fn a_prefix_chain_is_sensitive_to_parent_and_content() {
        let b0 = [1u32; KV_BLOCK_SIZE];
        let mut b0_diff = b0;
        b0_diff[15] = 2;
        let b1 = [7u32; KV_BLOCK_SIZE];

        let h0_a = hash_prefix_block(CHAIN_ROOT, &b0);
        let h0_b = hash_prefix_block(CHAIN_ROOT, &b0_diff);
        assert_ne!(h0_a, h0_b);

        // Same block b1 under different parents produces distinct chained hashes.
        let h1_a = hash_prefix_block(h0_a, &b1);
        let h1_b = hash_prefix_block(h0_b, &b1);
        assert_ne!(h1_a, h1_b);
        assert_eq!(h1_a, hash_prefix_block(h0_a, &b1));
    }

    /// Drives one request from admission to completion, returning the prefill rows it ran.
    /// Mirrors the serving loop: publish a chunk's prefix blocks only after its forward pass.
    fn run_one(batcher: &mut ContinuousBatcher, kv: &mut PagedKvManager, prompt: &[u32]) -> usize {
        let id = batcher.submit(prompt.to_vec(), 4, None, kv).unwrap();
        let mut prefill_rows = 0usize;
        loop {
            let plan = batcher.step_plan(kv);
            for item in &plan.prefill {
                prefill_rows += item.tokens.len();
                batcher.commit_prefix(item.req_id, item.start_pos + item.tokens.len(), kv);
            }
            let produced = plan.decode.len()
                + plan.prefill.iter().filter(|p| p.is_final_chunk).count();
            for _ in 0..produced {
                let status = batcher.record_token(id, 42, false, kv).unwrap();
                if status == RequestStatus::Completed {
                    return prefill_rows;
                }
            }
            assert!(!plan.is_empty(), "scheduler made no progress");
        }
    }

    #[test]
    fn repeated_shared_prefix_skips_prefill_rows_and_exceeds_95pct_hit_rate() {
        let mut kv = kv_mgr(128);
        let mut batcher = ContinuousBatcher::new(BatcherConfig {
            max_batch_size: 16,
            admission: AdmissionConfig {
                max_queue_depth: 64,
                default_deadline_ms: 60_000,
                ..AdmissionConfig::default()
            },
            ..BatcherConfig::default()
        })
        .unwrap();

        // 33 full 16-token blocks. The block holding the last token is never reused, so 32 of
        // them can hit: 1 cold run plus 24 warm ones gives 24*32 / (25*32) = 96.0%.
        let prompt = shared_prompt(528);
        let cold_rows = run_one(&mut batcher, &mut kv, &prompt);
        assert_eq!(cold_rows, 528, "the first run must prefill the whole prompt");

        let mut warm_rows = 0usize;
        for _ in 0..24 {
            warm_rows += run_one(&mut batcher, &mut kv, &prompt);
        }
        // Each warm run re-runs only the 16 tokens of the final, never-shared block.
        assert_eq!(warm_rows, 24 * 16, "prefix hits must skip real prefill rows");

        let stats = batcher.stats();
        assert_eq!(stats.completed, 25);
        assert_eq!(stats.prefix_misses, 32);
        assert_eq!(stats.prefix_hits, 24 * 32);
        assert!(
            stats.prefix_hit_rate_pct >= 95.0,
            "expected >= 95% hit rate, got {:.2}%",
            stats.prefix_hit_rate_pct
        );

        assert_eq!(kv.active_blocks(), 0);
        assert_eq!(kv.allocatable_blocks(), 128);
        let _ = kv.flush_cached_blocks();
        assert_eq!(kv.free_blocks(), 128);
    }

    #[test]
    fn a_cached_block_with_an_equal_hash_is_reused_only_for_the_same_tokens_and_parent() {
        let prompt = shared_prompt(5 * KV_BLOCK_SIZE);
        let second = prefix_chain(&prompt).nth(1).expect("block").hash;
        let changes: [fn(&mut PrefixEntry); 2] = [|entry| entry.tokens[7] ^= 1, |entry| entry.parent ^= 1];
        for change in changes {
            let mut kv = kv_mgr(64);
            let mut batcher = ContinuousBatcher::new(BatcherConfig::default()).unwrap();
            run_one(&mut batcher, &mut kv, &prompt);
            let before = run_one(&mut batcher, &mut kv, &prompt);
            change(batcher.prefix_blocks.get_mut(&second).expect("cached"));

            let after = run_one(&mut batcher, &mut kv, &prompt);

            assert_eq!((before, after), (KV_BLOCK_SIZE, 4 * KV_BLOCK_SIZE));
        }
    }

    #[test]
    fn preemption_by_recompute_handles_kv_exhaustion_with_zero_leaks() {
        let mut kv = kv_mgr(6);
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
        let id1 = batcher.submit(p1.clone(), 20, None, &kv).unwrap();
        let id2 = batcher.submit(p2.clone(), 20, None, &kv).unwrap();

        let plan0 = batcher.step_plan(&mut kv);
        assert_eq!(plan0.prefill.len(), 2);
        assert_eq!(kv.active_blocks(), 2);
        kv.allocate_sequence(99, 32).unwrap();

        // First generated token puts both into Decoding (still fits inside their 1st block? No, token 17 needs block 2!).
        batcher.record_token(id1, 501, false, &mut kv).unwrap();
        batcher.record_token(id2, 601, false, &mut kv).unwrap();

        let plan1 = batcher.step_plan(&mut kv);
        assert_eq!(plan1.decode.len(), 2);
        assert_eq!(kv.active_blocks(), 6);
        assert_eq!(kv.free_blocks(), 0);

        // Generate up to token 32 (end of block 2 for both).
        let mut next_tok = 2u32;
        for _ in 0..15 {
            batcher.record_token(id1, 500 + next_tok, false, &mut kv).unwrap();
            batcher.record_token(id2, 600 + next_tok, false, &mut kv).unwrap();
            let p = batcher.step_plan(&mut kv);
            assert_eq!(p.decode.len(), 2);
            next_tok += 1;
        }
        // Push token 17 into both (seq_len = 33 -> needs block 3 on next step -> OOM!).
        batcher.record_token(id1, 517, false, &mut kv).unwrap();
        batcher.record_token(id2, 617, false, &mut kv).unwrap();

        // Next step_plan MUST preempt the most-recently-admitted sequence (id2)!
        let oom_plan = batcher.step_plan(&mut kv);
        assert_eq!(oom_plan.preempted, vec![id2]);
        assert_eq!(batcher.stats().preemptions, 1);
        assert_eq!(batcher.queued_count(), 1);
        let victim = batcher.request(id2).unwrap();
        assert_eq!(victim.status, RequestStatus::Preempted);
        assert_eq!(victim.prompt_tokens, p2);
        assert_eq!(victim.generated_tokens.len(), 17);
        kv.release_sequence(99);

        // Drain id1 and then recomputed id2 to completion.
        let mut safety = 0usize;
        while batcher.active_count() > 0 || batcher.queued_count() > 0 {
            safety += 1;
            assert!(safety < 100, "drain loop did not terminate");
            let p = batcher.step_plan(&mut kv);
            for pre in p.prefill {
                if pre.is_final_chunk {
                    batcher.record_token(pre.req_id, 999, false, &mut kv).unwrap();
                }
            }
            for dec in p.decode {
                batcher.record_token(dec.req_id, 888, false, &mut kv).unwrap();
            }
        }

        assert_eq!(batcher.stats().completed, 2);
        assert_eq!(kv.active_blocks(), 0);
        assert_eq!(kv.allocatable_blocks(), 6);
        let _ = kv.flush_cached_blocks();
        assert_eq!(kv.free_blocks(), 6);
    }

    #[test]
    fn a_long_prompt_gets_wide_slices_only_while_nobody_is_generating() {
        let mut kv = kv_mgr(256);
        let mut batcher = ContinuousBatcher::new(BatcherConfig::default()).unwrap();
        let slices = |plan: &StepPlan| -> Vec<usize> {
            plan.prefill.iter().map(|item| item.tokens.len()).collect()
        };
        let prompt_len = DEFAULT_IDLE_STEP_ROWS + 88;
        batcher.submit(shared_prompt(prompt_len), 64, None, &kv).unwrap();
        let alone = batcher.step_plan(&mut kv);
        assert_eq!(slices(&alone), [DEFAULT_IDLE_STEP_ROWS]);
        let last = batcher.step_plan(&mut kv);
        assert_eq!(slices(&last), [prompt_len - DEFAULT_IDLE_STEP_ROWS]);
        batcher.record_token(last.prefill[0].req_id, 7, false, &mut kv).unwrap();

        batcher.submit((10_000..10_600).collect(), 64, None, &kv).unwrap();
        let busy = batcher.step_plan(&mut kv);
        assert_eq!(busy.decode.len(), 1);
        assert_eq!(slices(&busy), [DEFAULT_MAX_STEP_ROWS - 1]);
    }

    #[test]
    fn idle_steps_may_not_be_narrower_than_busy_steps() {
        let config = BatcherConfig { max_step_rows: 256, idle_step_rows: 255, ..BatcherConfig::default() };
        assert!(ContinuousBatcher::new(config).is_err());
    }

    #[test]
    fn cancellation_teardown_returns_exact_starting_free_blocks() {
        let mut kv = kv_mgr(16);
        let start_free = kv.free_blocks();
        let mut batcher = ContinuousBatcher::new(BatcherConfig::default()).unwrap();

        let id_active = batcher.submit(shared_prompt(64), 16, None, &kv).unwrap();
        let id_queued = batcher.submit(shared_prompt(32), 8, None, &kv).unwrap();

        // Admit only id_active into active, cancel id_queued before admission or both after.
        let _ = batcher.step_plan(&mut kv);
        assert!(kv.active_blocks() > 0);

        assert!(batcher.cancel(id_queued, &mut kv));
        assert!(!batcher.cancel(id_queued, &mut kv)); // idempotent
        assert!(batcher.cancel(id_active, &mut kv));

        assert_eq!(batcher.stats().cancelled, 2);
        assert_eq!(batcher.active_count(), 0);
        assert_eq!(batcher.queued_count(), 0);
        assert_eq!(kv.active_blocks(), 0);
        assert_eq!(kv.allocatable_blocks(), start_free);

        let _ = kv.flush_cached_blocks();
        assert_eq!(kv.free_blocks(), start_free);
    }

    #[test]
    fn unique_prompts_do_not_grow_the_prefix_index_without_limit() {
        let mut kv = kv_mgr(8);
        let mut batcher = ContinuousBatcher::new(BatcherConfig::default()).unwrap();
        for round in 0..100u32 {
            let prompt: Vec<u32> = (0..64).map(|i| 1000 + round * 64 + i).collect();
            let id = batcher.submit(prompt, 4, None, &kv).unwrap();
            let plan = batcher.step_plan(&mut kv);
            for item in &plan.prefill {
                batcher.commit_prefix(item.req_id, item.start_pos + item.tokens.len(), &mut kv);
            }
            batcher.cancel(id, &mut kv);
        }
        assert!(!batcher.prefix_blocks.is_empty());
        assert!(batcher.prefix_blocks.len() <= 2 * kv.total_blocks(), "{}", batcher.prefix_blocks.len());
    }

    #[test]
    fn a_prompt_that_cannot_fit_yet_leaves_other_cached_prefixes_alone() {
        let mut kv = kv_mgr(9);
        let mut batcher = ContinuousBatcher::new(BatcherConfig::default()).unwrap();
        let shared = shared_prompt(96);
        for cached in [shared[..64].to_vec(), (5000..5016).collect()] {
            let id = batcher.submit(cached, 4, None, &kv).unwrap();
            for item in &batcher.step_plan(&mut kv).prefill {
                batcher.commit_prefix(item.req_id, item.start_pos + item.tokens.len(), &mut kv);
            }
            batcher.cancel(id, &mut kv);
        }
        assert_eq!(kv.cached_blocks(), 5);

        batcher.submit((9000..9050).collect(), 4, None, &kv).unwrap();
        batcher.step_plan(&mut kv);
        batcher.submit(shared, 4, None, &kv).unwrap();
        batcher.step_plan(&mut kv);

        assert_eq!((batcher.active_count(), batcher.queued_count()), (1, 1));
        assert_eq!(kv.cached_blocks(), 5);
    }

    #[test]
    fn a_large_waiting_request_keeps_fifo_order_against_smaller_arrivals() {
        let mut kv = kv_mgr(8);
        let mut batcher = ContinuousBatcher::new(BatcherConfig::default()).unwrap();
        let big = batcher.submit(shared_prompt(80), 4, None, &kv).unwrap();
        let small = batcher.submit((2000..2016).collect(), 4, None, &kv).unwrap();
        kv.allocate_sequence(99, 64).unwrap();
        let plan = batcher.step_plan(&mut kv);
        assert!(plan.prefill.is_empty());
        assert_eq!(batcher.queued_count(), 2);
        assert!(batcher.request(big).is_some() && batcher.request(small).is_some());
    }
}
