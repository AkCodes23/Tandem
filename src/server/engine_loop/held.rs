use std::time::Duration;

use super::{ServeLoop, StepEngine};
use crate::kv_cache::PagedKvManager;
use crate::prefix_store::{Released, SavedPrompts};
use crate::server::http::{CompletionRequest, EngineCommand};
use crate::server::prompt::fit_prompt;

impl<E: StepEngine, K: SavedPrompts<EngineCommand>> ServeLoop<E, K> {
    pub fn tend_saved_prompts(&mut self) {
        let idle = self.is_idle();
        let Some(keeper) = &mut self.keeper else {
            return;
        };
        if self.released.is_empty() {
            self.released.extend(keeper.pump(&mut self.engine, &mut self.batcher, idle));
        }
        let mut is_spent = false;
        while let Some(next) = self.released.pop_front_if(|next| !is_spent || !has_grammar(&next.waiting)) {
            self.accept(after_waiting(next));
            is_spent = self.grammars.is_step_spent();
        }
    }

    pub(super) fn hold_for_restore(&mut self, mut command: EngineCommand) -> Option<EngineCommand> {
        if self.engine.has_drafter() {
            return Some(command);
        }
        let max_context = self.context_limit();
        let (Some(keeper), EngineCommand::Submit { request, .. }) = (&mut self.keeper, &mut command) else {
            return Some(command);
        };
        let Ok(tokens) = fit_prompt(self.engine.tokenizer(), request, self.config.add_bos, max_context) else {
            return Some(command);
        };
        let deadline = Duration::from_millis(request.deadline_ms.unwrap_or(self.config.default_deadline_ms));
        let max_tokens = request.max_tokens;
        if self.engine.kv().refusal().is_some() {
            self.engine.kv_mut().prepare(PagedKvManager::blocks_for_tokens(tokens.len()));
        }
        keeper.hold(&tokens, max_tokens, deadline, command, self.engine.kv(), &self.batcher)
    }
}

fn has_grammar(command: &EngineCommand) -> bool {
    matches!(command, EngineCommand::Submit { request, .. } if request.chat.grammar.is_some())
}

fn after_waiting(released: Released<EngineCommand>) -> EngineCommand {
    let held = released.since.elapsed().as_millis() as u64;
    match released.waiting {
        EngineCommand::Submit { request, events_tx, reply_tx } => {
            let deadline_ms = request.deadline_ms.map(|limit| limit.saturating_sub(held).max(1));
            let request = CompletionRequest { deadline_ms, ..request };
            EngineCommand::Submit { request, events_tx, reply_tx }
        }
        other => other,
    }
}
