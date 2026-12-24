use super::{ContinuousBatcher, RequestStatus, ScheduledRequest, prefix_chain};
use crate::kv_cache::PagedKvManager;

const LEAST_SHARED_BLOCKS: usize = 4;

impl ContinuousBatcher {
    pub(super) fn is_being_read_for(&self, req: &ScheduledRequest, kv_mgr: &PagedKvManager) -> bool {
        let mut readers = self
            .active
            .iter()
            .filter(|reader| reader.status == RequestStatus::Prefilling && !reader.pending_prefix.is_empty())
            .peekable();
        if readers.peek().is_none() {
            return false;
        }
        let seq_len = req.total_seq_len();
        let ready = self.live_prefix_blocks(&req.prompt_tokens, seq_len, kv_mgr).len();
        let missing: Vec<u64> = prefix_chain(&req.prompt_tokens)
            .take(Self::reusable_block_cap(seq_len))
            .skip(ready)
            .take(LEAST_SHARED_BLOCKS)
            .map(|link| link.hash)
            .collect();
        missing.len() == LEAST_SHARED_BLOCKS
            && readers.any(|reader| {
                let coming = reader.pending_prefix.iter().map(|block| block.hash);
                coming.skip_while(|hash| *hash != missing[0]).take(LEAST_SHARED_BLOCKS).eq(missing.iter().copied())
            })
    }
}
