use std::time::Duration;

use super::{MAX_PROMPT_BYTES_PER_TOKEN, ServeLoop, StepEngine};
use crate::prefix_store::{Released, SavedPrompts};
use crate::server::http::{CompletionRequest, EngineCommand};
use crate::server::prompt::build_prompt_tokens;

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
            self.accept(after_waiting(next, self.config.default_deadline_ms));
            is_spent = self.grammars.is_step_spent();
        }
    }

    pub(super) fn hold_for_restore(&mut self, command: EngineCommand) -> Option<EngineCommand> {
        if self.engine.has_drafter() {
            return Some(command);
        }
        let max_context = self.config.max_context;
        let (Some(keeper), EngineCommand::Submit { request, .. }) = (&mut self.keeper, &command) else {
            return Some(command);
        };
        if request.prompt_bytes() > max_context.saturating_mul(MAX_PROMPT_BYTES_PER_TOKEN) {
            return Some(command);
        }
        match build_prompt_tokens(self.engine.tokenizer(), request, self.config.add_bos) {
            Ok(tokens) if tokens.len() <= max_context => {
                let deadline = request.deadline_ms.unwrap_or(self.config.default_deadline_ms);
                let deadline = Duration::from_millis(deadline);
                let max_tokens = request.output_limit(tokens.len(), max_context);
                keeper.hold(&tokens, max_tokens, deadline, command, self.engine.kv(), &self.batcher)
            }
            _ => Some(command),
        }
    }
}

fn has_grammar(command: &EngineCommand) -> bool {
    matches!(command, EngineCommand::Submit { request, .. } if request.chat.grammar.is_some())
}

fn after_waiting(released: Released<EngineCommand>, default_deadline_ms: u64) -> EngineCommand {
    let held = released.since.elapsed().as_millis() as u64;
    match released.waiting {
        EngineCommand::Submit { request, events_tx, reply_tx } => {
            let left = request.deadline_ms.unwrap_or(default_deadline_ms).saturating_sub(held).max(1);
            let request = CompletionRequest { deadline_ms: Some(left), ..request };
            EngineCommand::Submit { request, events_tx, reply_tx }
        }
        other => other,
    }
}
