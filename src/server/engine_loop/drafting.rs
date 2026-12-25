use super::session::Session;
use super::{ServeLoop, StepEngine};
use crate::error::Result;
use crate::kv_cache::PagedKvManager;
use crate::model::dflash::{DraftAsk, DraftBlock};
use crate::model::scratch::{MAX_BATCH_ROWS, MAX_LOGIT_ROWS};
use crate::prefix_store::SavedPrompts;
use crate::scheduler::{DecodeItem, StepPlan};
use crate::server::http::EngineCommand;
use crate::speculative::{Member, RoundLimits, SharedLimits, propose_together};

const MOST_USERS_WHO_ALL_DRAFT: usize = 2;
const MOST_DRAFT_PASSES: usize = 2;

impl<E: StepEngine, K: SavedPrompts<EngineCommand>> ServeLoop<E, K> {
    pub(super) fn draft_ahead(&mut self, plan: &StepPlan) -> Result<Vec<Vec<u32>>> {
        let finishing = plan.prefill.iter().filter(|item| item.is_final_chunk).count();
        let mut room = (MAX_LOGIT_ROWS - finishing.min(MAX_LOGIT_ROWS))
            .saturating_sub(plan.decode.len())
            .min(MAX_BATCH_ROWS.saturating_sub(plan.row_count()));
        if self.drafts_are_shared(plan.decode.len()) {
            return Ok(self.draft_together(plan, room));
        }
        let mut other_rows = plan.decode.len().saturating_sub(1);
        let counts_guesses = plan.decode.len() > MOST_USERS_WHO_ALL_DRAFT;
        let tokens: usize = plan.decode.iter().map(|item| item.pos + 1).sum();
        let mut drafts = Vec::with_capacity(plan.decode.len());
        for item in &plan.decode {
            let Some(session) = self.sessions.get_mut(&item.req_id.0) else {
                drafts.push(Vec::new());
                continue;
            };
            let budget = session.draft_budget(room, self.config.max_context);
            let mut draft = if self.config.draft.is_enabled()
                && !self.engine.has_drafter()
                && budget > 0
                && !self.grammars.is_step_spent()
            {
                session
                    .sampler
                    .constraint()
                    .map(|constraint| constraint.forced_tokens(self.engine.tokenizer(), budget))
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            if draft.is_empty() {
                let limits = RoundLimits { budget, other_rows, other_tokens: tokens - (item.pos + 1) };
                let costs = self.engine.pass_costs();
                let (engine, failed_drafts) = (&mut self.engine, &mut self.counters.failed_drafts);
                draft = session.drafter.propose(&session.history, limits, &costs, || {
                    let block = engine.draft_block(item.req_id.0, item.last_token, item.pos);
                    Ok(drafted_or_none(block, failed_drafts))
                })?;
            }
            let original_len = draft.len();
            keep_what_fits(&mut draft, item, self.engine.kv_mut());
            if draft.len() < original_len
                && let Some(session) = self.sessions.get_mut(&item.req_id.0)
            {
                session.drafter.note_truncated(draft.len());
            }
            room -= draft.len();
            other_rows += if counts_guesses { draft.len() } else { 0 };
            drafts.push(draft);
        }
        Ok(drafts)
    }

    fn drafts_are_shared(&self, users: usize) -> bool {
        self.config.draft.is_enabled()
            && self.engine.has_drafter()
            && self.engine.most_users_in_a_draft_pass() > 1
            && (2..=self.engine.most_users_in_a_draft_pass() * MOST_DRAFT_PASSES).contains(&users)
    }

    fn draft_together(&mut self, plan: &StepPlan, room: usize) -> Vec<Vec<u32>> {
        let Self { engine, sessions, counters, .. } = self;
        let place = |id: &u64| plan.decode.iter().position(|item| item.req_id.0 == *id);
        let mut drafts = vec![Vec::new(); plan.decode.len()];
        let mut writing: Vec<(usize, &mut Session)> = sessions
            .iter_mut()
            .filter_map(|(id, session)| Some((place(id)?, session)))
            .collect();
        writing.sort_by_key(|(at, _)| *at);
        let positions: Vec<usize> = writing.iter().map(|(at, _)| *at).collect();
        let items: Vec<&DecodeItem> = positions.iter().map(|&at| &plan.decode[at]).collect();
        let members = writing.into_iter().map(|(_, session)| {
            let budget = session.draft_budget(room, self.config.max_context);
            Member { drafter: &mut session.drafter, history: &session.history, budget }
        });
        let costs = engine.pass_costs();
        let limits = SharedLimits { rows: room, users_per_pass: engine.most_users_in_a_draft_pass() };
        let proposed = propose_together(members.collect(), limits, &costs, |asking| {
            let ask = |&at: &usize| DraftAsk {
                seq: items[at].req_id.0,
                token: items[at].last_token,
                pos: items[at].pos,
            };
            let asks: Vec<DraftAsk> = asking.iter().map(ask).collect();
            let blocks = engine.draft_blocks(&asks).into_iter();
            blocks.map(|block| drafted_or_none(block, &mut counters.failed_drafts)).collect()
        });
        for (at, draft) in positions.into_iter().zip(proposed) {
            drafts[at] = draft;
        }
        for (item, draft) in plan.decode.iter().zip(drafts.iter_mut()) {
            let original_len = draft.len();
            keep_what_fits(draft, item, engine.kv_mut());
            if draft.len() < original_len
                && let Some(session) = sessions.get_mut(&item.req_id.0)
            {
                session.drafter.note_truncated(draft.len());
            }
        }
        drafts
    }
}

fn drafted_or_none(block: Result<Option<DraftBlock>>, failed_drafts: &mut u64) -> Option<DraftBlock> {
    block.unwrap_or_else(|err| {
        if *failed_drafts == 0 {
            eprintln!("[tandem] the draft model failed, so this step runs without it: {err}");
        }
        *failed_drafts += 1;
        None
    })
}

fn keep_what_fits(draft: &mut Vec<u32>, item: &DecodeItem, kv: &mut PagedKvManager) {
    let fits = (0..draft.len()).take_while(|i| kv.append_token_slot(item.req_id.0, item.pos + 2 + i).is_ok()).count();
    draft.truncate(fits);
}
