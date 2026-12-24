use super::{ContinuousBatcher, RequestId, ScheduledRequest};
use crate::kv_cache::PagedKvManager;

const CONTENDED_SHARE_DIVISOR: usize = 2;
const TURN_TOKENS: usize = 128;
const TURN_TOKENS_BEFORE_A_LARGE_REQUEST: usize = 512;
const TURN_TOKENS_PER_LOST_BLOCK: usize = 1;

impl ContinuousBatcher {
    pub(super) fn make_room(&mut self, kv_mgr: &mut PagedKvManager) -> Option<RequestId> {
        if self.active.len() >= self.config.max_batch_size {
            return None;
        }
        let next = self.next_to_start(kv_mgr)?;
        let (at, held) = self.holder_of_too_much(kv_mgr)?;
        let needed = self.blocks_to_start_without(next, Some(at), kv_mgr);
        let is_large = needed > share_of(kv_mgr);
        let may_yield = needed <= kv_mgr.allocatable_blocks() + held && self.has_had_its_turn(at, is_large, kv_mgr);
        may_yield.then(|| self.yield_at(at, kv_mgr))
    }

    pub(super) fn evict_one(&mut self, kv_mgr: &mut PagedKvManager) -> Option<(usize, RequestId)> {
        if let Some((at, _)) = self.holder_of_too_much(kv_mgr)
            && self.has_had_its_turn(at, false, kv_mgr)
        {
            return Some((at, self.yield_at(at, kv_mgr)));
        }
        let at = self.select_preemption_victim()?;
        Some((at, self.preempt_at(at, kv_mgr)))
    }

    fn yield_at(&mut self, at: usize, kv_mgr: &mut PagedKvManager) -> RequestId {
        let id = self.preempt_at(at, kv_mgr);
        self.waiting.rotate_left(1);
        id
    }

    fn holder_of_too_much(&self, kv_mgr: &PagedKvManager) -> Option<(usize, usize)> {
        let share = share_of(kv_mgr);
        let holders = self.active.iter().enumerate().filter(|(_, req)| req.kv_blocks.len() > share);
        holders.map(|(at, req)| (at, blocks_held_alone(req, kv_mgr))).find(|&(_, held)| held > share)
    }

    fn has_had_its_turn(&self, at: usize, before_a_large_request: bool, kv_mgr: &PagedKvManager) -> bool {
        let least = if before_a_large_request { TURN_TOKENS_BEFORE_A_LARGE_REQUEST } else { TURN_TOKENS };
        let worth_the_read = self.blocks_lost_by_pausing(at, kv_mgr) * TURN_TOKENS_PER_LOST_BLOCK;
        tokens_this_turn(&self.active[at]) >= least.max(worth_the_read)
    }

    fn blocks_lost_by_pausing(&self, at: usize, kv_mgr: &PagedKvManager) -> usize {
        let req = &self.active[at];
        let answer = PagedKvManager::blocks_for_tokens(req.generated_tokens.len());
        let asked: usize = self.waiting.iter().map(ScheduledRequest::blocks_to_begin).sum();
        answer.max(asked.saturating_sub(kv_mgr.allocatable_blocks())).min(req.kv_blocks.len())
    }
}

fn share_of(kv_mgr: &PagedKvManager) -> usize {
    kv_mgr.usable_blocks() / CONTENDED_SHARE_DIVISOR
}

fn blocks_held_alone(req: &ScheduledRequest, kv_mgr: &PagedKvManager) -> usize {
    let blocks = req.kv_blocks.iter().filter_map(|&block| kv_mgr.block_meta(block));
    blocks.filter(|meta| meta.ref_count == 1).count()
}

fn tokens_this_turn(req: &ScheduledRequest) -> usize {
    req.generated_tokens.len() - req.generated_before_turn
}
