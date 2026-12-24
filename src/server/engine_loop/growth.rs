use super::{ServeLoop, StepEngine};
use crate::kv_cache::PagedKvManager;
use crate::prefix_store::SavedPrompts;
use crate::scheduler::RequestId;
use crate::server::http::EngineCommand;

impl<E: StepEngine, K: SavedPrompts<EngineCommand>> ServeLoop<E, K> {
    pub(super) fn grow_ahead(&mut self) {
        let is_waiting = self.batcher.queued_count() > 0;
        let running = self.batcher.active_count();
        let kv = self.engine.kv_mut();
        let is_held_back = is_waiting && kv.refusal().is_some();
        let blocks = if is_held_back { running.max(kv.free_blocks() + 1) } else { running };
        kv.prepare(blocks);
    }

    pub(super) fn end_requests_that_cannot_grow(&mut self) {
        if self.batcher.active_count() > 0 || self.engine.kv().refusal().is_none() {
            return;
        }
        let blocks_of = |id: RequestId| {
            self.batcher.request(id).map(|request| PagedKvManager::blocks_for_tokens(request.total_seq_len()))
        };
        let ids = self.sessions.keys().copied().map(RequestId);
        let needs: Vec<(RequestId, usize)> = ids.filter_map(|id| Some((id, blocks_of(id)?))).collect();
        for (req_id, blocks) in needs {
            let kv = self.engine.kv_mut();
            if !kv.grow_to(blocks) {
                let reason = kv.refusal().unwrap_or_default().to_string();
                self.send_error(req_id, &reason);
            }
        }
    }
}
