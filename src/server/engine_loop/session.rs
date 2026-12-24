use std::sync::mpsc;

use super::budget::ThinkingBudget;
use super::stop_texts::StopTexts;
use super::{LoopCounters, StepEngine};
use crate::error::Result;
use crate::model::{StopReason, verify_round};
use crate::sampler::Sampler;
use crate::scheduler::RequestId;
use crate::server::http::{CompletionRequest, StreamEvent};
use crate::speculative::Speculator;
use crate::tokenizer::{TextStream, Tokenizer};

pub(super) struct Session {
    pub sampler: Sampler,
    pub budget: Option<ThinkingBudget>,
    pub text: TextStream,
    pub stops: StopTexts,
    pub history: Vec<u32>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub max_tokens: usize,
    pub drafter: Speculator,
    pub owes_think_open: bool,
    pub waits: usize,
    pub events_tx: mpsc::Sender<StreamEvent>,
    pub asked: Option<CompletionRequest>,
}

pub(super) struct OutputRun {
    pub req_id: RequestId,
    pub draft: Vec<u32>,
}

pub(super) struct Sampled {
    pub req_id: RequestId,
    pub token: u32,
    pub before: String,
    pub text: String,
    pub is_stop: bool,
}

impl Session {
    pub fn report_stop(&self) {
        if let Some(text) = self.stops.matched() {
            let _ = self.events_tx.send(StreamEvent::Stopped { text: text.to_string() });
        }
    }

    pub fn sample_run<E: StepEngine>(
        &mut self,
        engine: &mut E,
        run: &OutputRun,
        first_row: usize,
        counters: &mut LoopCounters,
    ) -> Result<Vec<Sampled>> {
        let Self { sampler, budget, history, drafter, prompt_tokens, .. } = self;
        let known = history.len();
        let (accepted, stop) = verify_round(
            &run.draft,
            history,
            |i, history| {
                let model = |sampler: &mut Sampler| engine.sample_row(first_row + i, sampler, history);
                match budget {
                    Some(budget) => budget.choose(history.len() - *prompt_tokens, sampler, model),
                    None => model(sampler),
                }
            },
            |history| {
                let stops = history.last().is_some_and(|&token| engine.tokenizer().is_stop_token(token));
                stops.then_some(StopReason::EosToken)
            },
        )?;
        self.completion_tokens += history.len() - known;
        drafter.record(run.draft.len(), accepted);
        if !run.draft.is_empty() {
            counters.drafted_rows += run.draft.len() as u64;
            counters.accepted_rows += accepted as u64;
            engine.kv_mut().truncate_sequence(run.req_id.0, history.len() - 1)?;
        }
        let ends_turn = stop.is_some();
        Ok(self.sampled_since(known, ends_turn, engine.tokenizer(), run.req_id))
    }

    fn sampled_since(&mut self, known: usize, ends_turn: bool, tokenizer: &Tokenizer, req_id: RequestId) -> Vec<Sampled> {
        let last = self.history.len() - 1;
        let mut out = Vec::with_capacity(self.history.len() - known);
        for at in known..self.history.len() {
            let token = self.history[at];
            if ends_turn && at == last {
                out.push(Sampled { req_id, token, before: String::new(), text: String::new(), is_stop: true });
                break;
            }
            let is_marker = tokenizer.is_marker_token(token);
            let piece = self.text.push(tokenizer, token);
            let (before, text, is_stop) = match is_marker {
                true => (self.stops.pass_marker(&piece), piece, false),
                false => {
                    let (text, is_stop) = self.stops.push(piece);
                    (String::new(), text, is_stop)
                }
            };
            out.push(Sampled { req_id, token, before, text, is_stop });
            if is_stop {
                self.completion_tokens -= last - at;
                self.history.truncate(at + 1);
                break;
            }
        }
        out
    }
}
