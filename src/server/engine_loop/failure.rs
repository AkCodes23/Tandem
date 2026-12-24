use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::{ServeLoop, StepEngine};
use crate::error::TandemError;
use crate::prefix_store::SavedPrompts;
use crate::server::http::{EngineCommand, HealthSnapshot, RejectInfo, StreamEvent};

const TIME_TO_TELL_CLIENTS: Duration = Duration::from_secs(1);

impl<E: StepEngine, K: SavedPrompts<EngineCommand>> ServeLoop<E, K> {
    pub(super) fn end_after(&mut self, cause: String, cmd_rx: &mpsc::Receiver<EngineCommand>) -> TandemError {
        let failure = TandemError::GpuFailed { cause };
        let reason = failure.to_string();
        for (_, session) in self.sessions.drain() {
            let _ = session.events_tx.send(StreamEvent::Error { message: reason.clone() });
        }
        let held = self.keeper.as_mut().map(K::take_held).unwrap_or_default();
        for command in self.released.drain(..).map(|next| next.waiting).chain(held).collect::<Vec<_>>() {
            self.answer_after_failure(command, &reason);
        }
        let end = Instant::now() + TIME_TO_TELL_CLIENTS;
        while let Some(left) = end.checked_duration_since(Instant::now())
            && let Ok(command) = cmd_rx.recv_timeout(left)
        {
            self.answer_after_failure(command, &reason);
        }
        failure
    }

    fn answer_after_failure(&self, command: EngineCommand, reason: &str) {
        match command {
            EngineCommand::Submit { reply_tx, .. } => {
                let _ = reply_tx.send(Err(RejectInfo::Unavailable { reason: reason.to_string() }));
            }
            EngineCommand::Health { reply_tx } => {
                let _ = reply_tx.send(HealthSnapshot { status: "failed".to_string(), ..self.health() });
            }
            EngineCommand::CountTokens { reply_tx, .. } => {
                let _ = reply_tx.send(Err(RejectInfo::Unavailable { reason: reason.to_string() }));
            }
            EngineCommand::ListModels { .. } | EngineCommand::Cancel { .. } | EngineCommand::Shutdown => {}
        }
    }
}
