//! The serving loop.
//!
//! One forward pass per step carries a decode row for every running request plus a slice of the
//! prompts still filling, so a long prompt never stalls the requests already producing tokens.
//! Each sampled token is streamed to its client as soon as it exists.

mod failure;
#[cfg(test)]
mod failure_tests;
mod held;
mod next_turn;
#[cfg(test)]
mod waiting_tests;

use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::error::Result;
use crate::grammar::{Constraint, GrammarCache};
use crate::kv_cache::PagedKvManager;
use crate::model::dflash::DraftBlock;
use crate::model::forward::{BatchRow, InferenceEngine, RowOutput};
use crate::model::scratch::{MAX_BATCH_ROWS, MAX_LOGIT_ROWS};
use crate::model::{StopReason, verify_round};
use crate::prefix_store::{KvBlockIo, NoPrompts, Released, SavedPrompts};
use crate::sampler::{Sampler, SamplerConfig};
use crate::scheduler::{AdmissionDecision, BatcherStats, ContinuousBatcher, RequestId, StepPlan};
use crate::server::chat::{THINK_OPEN, ends_in_open_thinking};
use crate::server::http::{
    CompletionRequest, EngineCommand, HealthSnapshot, ModelEntry, RejectInfo, StreamEvent,
};
use crate::server::prompt::build_prompt_tokens;
use crate::speculative::{DraftConfig, PassCosts, RoundLimits, Speculator};
use crate::tokenizer::{TextStream, Tokenizer};
use next_turn::NextTurn;

/// A deadline that passed while the request was still generating.
pub const FINISH_DEADLINE: &str = "deadline";
/// Generation ended on a stop token.
pub const FINISH_STOP: &str = "stop";
/// Generation hit `max_tokens` or the end of the context.
pub const FINISH_LENGTH: &str = "length";

const MAX_PROMPT_BYTES_PER_TOKEN: usize = 64;
const WAITS_BEFORE_A_TURN: usize = 8;
const MAX_COMMANDS_PER_STEP: usize = 32;
const MIN_PREFILL_SAMPLE_ROWS: usize = 64;

/// What the serving loop needs from a model. `InferenceEngine` implements it, and tests use a
/// fake so the scheduling can be exercised without a GPU.
pub trait StepEngine {
    fn forward_rows(&mut self, rows: &[BatchRow]) -> Result<()>;
    /// The token `sampler` picks for the `index`-th row with an output in the last batch, in the
    /// caller's order.
    fn sample_row(&self, index: usize, sampler: &mut Sampler, history: &[u32]) -> Result<u32>;
    fn kv(&self) -> &PagedKvManager;
    fn kv_mut(&mut self) -> &mut PagedKvManager;
    fn tokenizer(&self) -> &Tokenizer;
    fn vocab_size(&self) -> usize;
    fn is_hybrid(&self) -> bool {
        false
    }
    fn failure(&self) -> Option<&str> {
        None
    }
    fn block_io(&mut self) -> Option<&mut dyn KvBlockIo> {
        None
    }
    fn has_drafter(&self) -> bool {
        false
    }
    fn draft_block(&mut self, _seq: u64, _token: u32, _pos: usize) -> Result<Option<DraftBlock>> {
        Ok(None)
    }
    fn pass_costs(&self) -> PassCosts {
        PassCosts::new(self.is_hybrid())
    }
}

impl StepEngine for InferenceEngine {
    fn block_io(&mut self) -> Option<&mut dyn KvBlockIo> {
        Some(self)
    }

    fn failure(&self) -> Option<&str> {
        InferenceEngine::failure(self)
    }

    fn is_hybrid(&self) -> bool {
        InferenceEngine::is_hybrid(self)
    }

    fn has_drafter(&self) -> bool {
        self.draft_block_size().is_some()
    }

    fn draft_block(&mut self, seq: u64, token: u32, pos: usize) -> Result<Option<DraftBlock>> {
        self.try_draft_block(seq, token, pos)
    }

    fn pass_costs(&self) -> PassCosts {
        InferenceEngine::pass_costs(self)
    }

    fn forward_rows(&mut self, rows: &[BatchRow]) -> Result<()> {
        InferenceEngine::forward_rows(self, rows)
    }

    fn sample_row(&self, index: usize, sampler: &mut Sampler, history: &[u32]) -> Result<u32> {
        InferenceEngine::sample_row(self, index, sampler, history)
    }

    fn kv(&self) -> &PagedKvManager {
        InferenceEngine::kv(self)
    }

    fn kv_mut(&mut self) -> &mut PagedKvManager {
        InferenceEngine::kv_mut(self)
    }

    fn tokenizer(&self) -> &Tokenizer {
        InferenceEngine::tokenizer(self)
    }

    fn vocab_size(&self) -> usize {
        self.config().vocab_size
    }
}

#[derive(Clone, Debug)]
pub struct LoopConfig {
    pub model_id: String,
    pub add_bos: bool,
    pub max_context: usize,
    pub default_deadline_ms: u64,
    /// How long to wait for a command when there is no work.
    pub idle_poll: Duration,
    pub draft: DraftConfig,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            model_id: "tandem-model".to_string(),
            add_bos: false,
            max_context: 2048,
            default_deadline_ms: crate::scheduler::DEFAULT_DEADLINE_MS,
            idle_poll: Duration::from_millis(20),
            draft: DraftConfig::STANDARD,
        }
    }
}

/// Work the loop has done, for `/health` and for tests that need to see real batching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoopCounters {
    pub steps: u64,
    pub forward_us: u64,
    pub step_us: u64,
    pub prefill_rows: u64,
    pub decode_rows: u64,
    pub drafted_rows: u64,
    pub accepted_rows: u64,
    pub failed_drafts: u64,
    pub ahead_rows: u64,
    pub ahead_us: u64,
    pub peak_batch_seqs: usize,
}

/// One client's generation state.
struct Session {
    sampler: Sampler,
    text: TextStream,
    /// Prompt followed by every token generated so far, for the repetition penalty.
    history: Vec<u32>,
    prompt_tokens: usize,
    completion_tokens: usize,
    max_tokens: usize,
    drafter: Speculator,
    owes_think_open: bool,
    waits: usize,
    events_tx: mpsc::Sender<StreamEvent>,
    asked: Option<CompletionRequest>,
}

struct OutputRun {
    req_id: RequestId,
    draft: Vec<u32>,
}

impl Session {
    fn sample_run<E: StepEngine>(
        &mut self,
        engine: &mut E,
        run: &OutputRun,
        first_row: usize,
        counters: &mut LoopCounters,
    ) -> Result<Vec<Sampled>> {
        let Self { sampler, history, drafter, text, .. } = self;
        let known = history.len();
        let (accepted, stop) = verify_round(
            &run.draft,
            history,
            |i, history| engine.sample_row(first_row + i, sampler, history),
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
        let last = history.len() - 1;
        let sampled = (known..history.len()).map(|at| {
            let token = history[at];
            let is_stop = stop.is_some() && at == last;
            // A stop token ends the turn and never appears in the text.
            let text = match is_stop {
                true => String::new(),
                false => text.push(engine.tokenizer(), token),
            };
            Sampled { req_id: run.req_id, token, text, is_stop }
        });
        Ok(sampled.collect())
    }
}

/// One token produced in a step, with the text it completes.
struct Sampled {
    req_id: RequestId,
    token: u32,
    text: String,
    is_stop: bool,
}

pub struct ServeLoop<E: StepEngine, K = NoPrompts> {
    engine: E,
    batcher: ContinuousBatcher,
    sessions: HashMap<u64, Session>,
    config: LoopConfig,
    counters: LoopCounters,
    seed_counter: u64,
    grammars: GrammarCache,
    shutdown: bool,
    keeper: Option<K>,
    released: VecDeque<Released<EngineCommand>>,
    next_turns: VecDeque<NextTurn>,
}

impl<E: StepEngine> ServeLoop<E> {
    pub fn new(engine: E, batcher: ContinuousBatcher, config: LoopConfig) -> Self {
        Self {
            engine,
            batcher,
            sessions: HashMap::new(),
            config,
            counters: LoopCounters::default(),
            seed_counter: 0,
            grammars: GrammarCache::default(),
            shutdown: false,
            keeper: None,
            released: VecDeque::new(),
            next_turns: VecDeque::new(),
        }
    }

    pub fn with_keeper<K: SavedPrompts<EngineCommand>>(self, keeper: Option<K>) -> ServeLoop<E, K> {
        ServeLoop {
            engine: self.engine,
            batcher: self.batcher,
            sessions: self.sessions,
            config: self.config,
            counters: self.counters,
            seed_counter: self.seed_counter,
            grammars: self.grammars,
            shutdown: self.shutdown,
            keeper,
            released: self.released,
            next_turns: self.next_turns,
        }
    }
}

impl<E: StepEngine, K: SavedPrompts<EngineCommand>> ServeLoop<E, K> {
    pub fn keeper(&self) -> Option<&K> {
        self.keeper.as_ref()
    }

    pub fn counters(&self) -> LoopCounters {
        self.counters
    }

    pub fn batcher_stats(&self) -> BatcherStats {
        self.batcher.stats()
    }

    pub fn engine(&self) -> &E {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut E {
        &mut self.engine
    }

    pub fn run(&mut self, cmd_rx: &mpsc::Receiver<EngineCommand>) -> Result<()> {
        while !self.shutdown {
            let has_work = self.keeper.as_ref().is_some_and(K::has_work) || !self.next_turns.is_empty();
            if self.is_idle() && !has_work {
                match cmd_rx.recv_timeout(self.config.idle_poll) {
                    Ok(cmd) => self.handle_command(cmd),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            if self.drain_commands(cmd_rx) || self.shutdown {
                break;
            }
            self.tend_saved_prompts();
            self.step();
            if let Some(cause) = self.engine.failure().map(str::to_string) {
                return Err(self.end_after(cause, cmd_rx));
            }
        }
        if let Some(keeper) = &mut self.keeper {
            keeper.close(&mut self.engine, &self.batcher);
        }
        self.release_all();
        Ok(())
    }

    fn is_idle(&self) -> bool {
        self.batcher.active_count() == 0 && self.batcher.queued_count() == 0 && self.released.is_empty()
    }

    pub fn drain_commands(&mut self, cmd_rx: &mpsc::Receiver<EngineCommand>) -> bool {
        self.grammars.begin_step();
        for _ in 0..MAX_COMMANDS_PER_STEP {
            if self.grammars.is_step_spent() {
                break;
            }
            match cmd_rx.try_recv() {
                Ok(cmd) => self.handle_command(cmd),
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.shutdown = true;
                    return true;
                }
            }
        }
        false
    }

    fn handle_command(&mut self, cmd: EngineCommand) {
        if let Some(cmd) = self.hold_for_restore(cmd) {
            self.accept(cmd);
        }
    }

    fn accept(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::Submit { request, events_tx, reply_tx } => {
                let outcome = self.admit(request, events_tx);
                if let Err(mpsc::SendError(Ok(req_id))) = reply_tx.send(outcome) {
                    self.cancel(req_id);
                }
            }
            EngineCommand::Cancel { req_id } => self.cancel(req_id),
            EngineCommand::Health { reply_tx } => {
                let _ = reply_tx.send(self.health());
            }
            EngineCommand::ListModels { reply_tx } => {
                let _ = reply_tx.send(vec![ModelEntry {
                    id: self.config.model_id.clone(),
                    owned_by: "tandem".to_string(),
                }]);
            }
            EngineCommand::Shutdown => self.shutdown = true,
        }
    }

    /// Frees a cancelled request's KV immediately, so the next step can use it.
    fn cancel(&mut self, req_id: u64) {
        self.sessions.remove(&req_id);
        self.batcher.cancel(RequestId(req_id), self.engine.kv_mut());
    }

    pub fn health(&self) -> HealthSnapshot {
        let kv = self.engine.kv();
        let total_blocks = kv.total_blocks().max(1);
        HealthSnapshot {
            status: "ok".to_string(),
            active: self.batcher.active_count(),
            queued: self.batcher.queued_count(),
            kv_utilization_pct: (kv.active_blocks() as f64 / total_blocks as f64) * 100.0,
            prefix_hit_rate_pct: self.batcher.stats().prefix_hit_rate_pct,
            active_kv_blocks: kv.active_blocks(),
            prefill_rows: self.counters.prefill_rows,
            decode_rows: self.counters.decode_rows,
            forward_us: self.counters.forward_us,
            step_us: self.counters.step_us,
            peak_batch_seqs: self.counters.peak_batch_seqs,
            preemptions: self.batcher.stats().preemptions,
        }
    }

    /// Tokenizes the prompt once, builds the request's own sampler, and queues it.
    fn admit(
        &mut self,
        request: CompletionRequest,
        events_tx: mpsc::Sender<StreamEvent>,
    ) -> std::result::Result<u64, RejectInfo> {
        let invalid = |reason: String| RejectInfo::Invalid { reason };
        let max_context = self.config.max_context;
        let max_bytes = max_context.saturating_mul(MAX_PROMPT_BYTES_PER_TOKEN);
        if request.prompt_bytes() > max_bytes {
            return Err(invalid(format!(
                "prompt is larger than {max_bytes} bytes, which cannot fit the {max_context}-token context"
            )));
        }
        let tokens = build_prompt_tokens(self.engine.tokenizer(), &request, self.config.add_bos)
            .map_err(invalid)?;
        if tokens.is_empty() {
            return Err(invalid("prompt encoded to no tokens".to_string()));
        }
        let vocab_size = self.engine.vocab_size();
        if let Some(token) = tokens.iter().find(|&&token| token as usize >= vocab_size) {
            return Err(invalid(format!("token {token} is outside the model's {vocab_size}-token vocabulary")));
        }
        let max_tokens = request.output_limit(tokens.len(), max_context);
        if tokens.len().saturating_add(max_tokens) > max_context {
            return Err(invalid(format!(
                "prompt of {} tokens plus max_tokens {} exceeds the {max_context}-token context",
                tokens.len(),
                max_tokens
            )));
        }
        let owes_think_open = request.prompt.is_none() && ends_in_open_thinking(self.engine.tokenizer(), &tokens);
        let req_id = self
            .batcher
            .submit(tokens.clone(), max_tokens, request.deadline_ms, self.engine.kv())
            .map_err(reject_info)?;
        let sampler = self.sampler_for(&request).map_err(|err| {
            self.batcher.cancel(req_id, self.engine.kv_mut());
            invalid(err.to_string())
        })?;
        self.next_turns.retain(|turn| !turn.is_continued_by(&request));
        self.sessions.insert(
            req_id.0,
            Session {
                sampler,
                text: TextStream::new(),
                prompt_tokens: tokens.len(),
                history: tokens,
                completion_tokens: 0,
                max_tokens,
                drafter: Speculator::new(self.config.draft, self.engine.is_hybrid(), self.engine.has_drafter()),
                owes_think_open,
                waits: 0,
                events_tx,
                asked: (request.prompt.is_none() && !self.engine.is_hybrid()).then_some(request),
            },
        );
        Ok(req_id.0)
    }

    fn sampler_for(&mut self, request: &CompletionRequest) -> Result<Sampler> {
        let config = SamplerConfig {
            temperature: request.temperature,
            top_k: request.top_k,
            top_p: request.top_p,
            repeat_penalty: 1.0,
            seed: request.seed.unwrap_or_else(|| self.next_seed()),
        };
        let sampler = Sampler::new(config, self.engine.vocab_size())?;
        let tokenizer = self.engine.tokenizer();
        let constraint = request.chat.grammar.as_ref().map(|grammar| {
            self.grammars.constrain(grammar, tokenizer, request.thinks_first(tokenizer))
        });
        Ok(sampler.constrained_by(constraint.transpose()?))
    }

    /// A seed that differs per request when the caller gave none.
    fn next_seed(&mut self) -> u64 {
        self.seed_counter = self.seed_counter.wrapping_add(1);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        splitmix64(nanos ^ self.seed_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    /// Runs one scheduling iteration: plan, one forward pass, then sample and stream.
    pub fn step(&mut self) {
        let step_at = Instant::now();
        self.grammars.begin_step();
        let expired =
            self.batcher
                .expire_deadlines(self.config.default_deadline_ms, Instant::now(), self.engine.kv_mut());
        for req_id in expired {
            self.finish(req_id, FINISH_DEADLINE);
        }

        let plan = self.batcher.step_plan(self.engine.kv_mut());
        for failed in &plan.failed {
            self.send_error(failed.req_id, &failed.reason);
        }
        if plan.is_empty() {
            self.read_ahead();
            return;
        }

        let drafts = match self.draft_ahead(&plan) {
            Ok(drafts) => drafts,
            Err(err) => {
                self.fail_batch(&plan, &err.to_string());
                return;
            }
        };
        let (rows, runs) = build_rows(&plan, drafts, |req_id| {
            self.sessions
                .get(&req_id.0)
                .map_or(RowOutput::GreedyToken, |session| RowOutput::for_sampler(&session.sampler))
        });
        self.count(&plan);
        let started = Instant::now();
        let forward_result = self.engine.forward_rows(&rows);
        self.counters.forward_us += started.elapsed().as_micros() as u64;
        if let Err(err) = forward_result {
            self.fail_batch(&plan, &err.to_string());
            return;
        }
        let forward_ms = started.elapsed().as_secs_f64() * 1000.0;

        // Publish prefix blocks before recording tokens, because a request whose last token
        // lands on this step releases its blocks inside `record_token`.
        for item in &plan.prefill {
            let filled = item.start_pos + item.tokens.len();
            self.batcher.commit_prefix(item.req_id, filled, self.engine.kv_mut());
        }
        let sampled = self.sample_runs(&runs);
        self.observe_timing(&plan, forward_ms, sampled.len());
        self.record_and_stream(sampled);
        self.counters.step_us += step_at.elapsed().as_micros() as u64;
    }

    fn draft_ahead(&mut self, plan: &StepPlan) -> Result<Vec<Vec<u32>>> {
        let finishing = plan.prefill.iter().filter(|item| item.is_final_chunk).count();
        let mut room = (MAX_LOGIT_ROWS - finishing.min(MAX_LOGIT_ROWS))
            .saturating_sub(plan.decode.len())
            .min(MAX_BATCH_ROWS.saturating_sub(plan.row_count()));
        let mut other_rows = plan.decode.len().saturating_sub(1);
        let tokens: usize = plan.decode.iter().map(|item| item.pos + 1).sum();
        let mut drafts = Vec::with_capacity(plan.decode.len());
        for item in &plan.decode {
            let Some(session) = self.sessions.get_mut(&item.req_id.0) else {
                drafts.push(Vec::new());
                continue;
            };
            let budget = if session.waits > 0 { 0 } else { room }
                .min(session.max_tokens.saturating_sub(session.completion_tokens + 1))
                .min(self.config.max_context.saturating_sub(session.history.len()));
            let limits = RoundLimits { budget, other_rows, other_tokens: tokens - (item.pos + 1) };
            let costs = self.engine.pass_costs();
            let (engine, failed_drafts) = (&mut self.engine, &mut self.counters.failed_drafts);
            let mut draft = session.drafter.propose(&session.history, limits, &costs, || {
                let block = engine.draft_block(item.req_id.0, item.last_token, item.pos);
                Ok(block.unwrap_or_else(|err| {
                    if *failed_drafts == 0 {
                        eprintln!("[tandem] the draft model failed, so this step runs without it: {err}");
                    }
                    *failed_drafts += 1;
                    None
                }))
            })?;
            let kv = self.engine.kv_mut();
            let fits = (0..draft.len())
                .take_while(|i| kv.append_token_slot(item.req_id.0, item.pos + 2 + i).is_ok())
                .count();
            draft.truncate(fits);
            room -= draft.len();
            other_rows += draft.len();
            drafts.push(draft);
        }
        Ok(drafts)
    }

    fn sample_runs(&mut self, runs: &[OutputRun]) -> Vec<Sampled> {
        let Self { engine, sessions, counters, grammars, .. } = self;
        let mut out = Vec::with_capacity(runs.len());
        let mut first_row = 0;
        let mut order = Vec::with_capacity(runs.len());
        for run in runs {
            let turn = sessions.get(&run.req_id.0).and_then(|session| {
                let constraint = session.sampler.constraint()?;
                Some((Reverse(session.waits / WAITS_BEFORE_A_TURN), constraint.work()))
            });
            order.push((turn, first_row, run));
            first_row += run.draft.len() + 1;
        }
        order.sort_by_key(|&(turn, first_row, _)| (turn, first_row));
        for (turn, first_row, run) in order {
            if let Some(session) = sessions.get_mut(&run.req_id.0) {
                let waits = turn.is_some() && grammars.is_step_spent();
                session.waits = if waits { session.waits + 1 } else { 0 };
                let sampled = match waits {
                    true if run.draft.is_empty() => Ok(Vec::new()),
                    true => engine.kv_mut().truncate_sequence(run.req_id.0, session.history.len()).map(|_| Vec::new()),
                    false => session.sample_run(engine, run, first_row, counters),
                };
                match sampled {
                    Ok(sampled) => out.extend(sampled),
                    Err(err) => {
                        let is_costly = session.sampler.constraint().is_some_and(Constraint::is_over_budget);
                        let _ = session.events_tx.send(match is_costly {
                            true => StreamEvent::Invalid { reason: err.to_string() },
                            false => StreamEvent::Error { message: err.to_string() },
                        });
                        out.push(Sampled { req_id: run.req_id, token: 0, text: String::new(), is_stop: true });
                    }
                }
            }
        }
        out
    }

    /// Records each token with the scheduler and sends its text on.
    fn record_and_stream(&mut self, sampled: Vec<Sampled>) {
        for item in sampled {
            let status =
                self.batcher
                    .record_token(item.req_id, item.token, item.is_stop, self.engine.kv_mut());
            let is_marker = self.engine.tokenizer().is_marker_token(item.token);
            self.send_think_open(item.req_id);
            if !item.text.is_empty()
                && !self.send(item.req_id, StreamEvent::Token { text: item.text, token_id: item.token, is_marker })
            {
                continue;
            }
            let completed = matches!(status, Ok(crate::scheduler::RequestStatus::Completed));
            if completed {
                let reason = if item.is_stop { FINISH_STOP } else { FINISH_LENGTH };
                self.finish(item.req_id, reason);
            }
        }
    }

    fn send_think_open(&mut self, req_id: RequestId) {
        let Some(session) = self.sessions.get_mut(&req_id.0) else {
            return;
        };
        if std::mem::take(&mut session.owes_think_open) {
            let event = |text: &str, is_marker| StreamEvent::Token { text: text.to_string(), token_id: 0, is_marker };
            let _ = session.events_tx.send(event(THINK_OPEN, true));
            let _ = session.events_tx.send(event("\n", false));
        }
    }

    /// Sends an event, cancelling the request when its client has gone.
    fn send(&mut self, req_id: RequestId, event: StreamEvent) -> bool {
        let Some(session) = self.sessions.get(&req_id.0) else {
            return false;
        };
        if session.events_tx.send(event).is_ok() {
            return true;
        }
        self.cancel(req_id.0);
        false
    }

    fn finish(&mut self, req_id: RequestId, finish_reason: &'static str) {
        let Some(mut session) = self.sessions.remove(&req_id.0) else {
            return;
        };
        // Stopping part-way through a multi-byte character leaves bytes in the stream. Flushing
        // turns them into a replacement character, so the client sees every byte the model made.
        let tail = session.text.finish();
        if !tail.is_empty() {
            let _ = session.events_tx.send(StreamEvent::Token { text: tail, token_id: 0, is_marker: false });
        }
        let is_received = session.events_tx.send(StreamEvent::Done {
            finish_reason,
            prompt_tokens: session.prompt_tokens,
            completion_tokens: session.completion_tokens,
        });
        if let Some(keeper) = &mut self.keeper {
            keeper.remember(&session.history[..session.history.len().saturating_sub(1)]);
        }
        if let Some(asked) = session.asked.filter(|_| is_received.is_ok()) {
            let tokenizer = self.engine.tokenizer();
            let turn = NextTurn::after(asked, session.history, session.prompt_tokens, finish_reason, tokenizer);
            turn.into_iter().for_each(|turn| self.expect_next_turn(turn));
        }
        // A deadline or an error leaves the request in the scheduler; a completion does not.
        self.batcher.cancel(req_id, self.engine.kv_mut());
    }

    fn send_error(&mut self, req_id: RequestId, message: &str) {
        if let Some(session) = self.sessions.remove(&req_id.0) {
            let _ = session
                .events_tx
                .send(StreamEvent::Error { message: message.to_string() });
        }
        self.batcher.cancel(req_id, self.engine.kv_mut());
    }

    /// A failed forward pass fails every request in that batch and keeps the server alive.
    fn fail_batch(&mut self, plan: &StepPlan, message: &str) {
        let ids = plan
            .decode
            .iter()
            .map(|d| d.req_id)
            .chain(plan.prefill.iter().map(|p| p.req_id));
        for req_id in ids.collect::<Vec<_>>() {
            self.send_error(req_id, message);
        }
    }

    fn count(&mut self, plan: &StepPlan) {
        self.counters.steps += 1;

        self.counters.decode_rows += plan.decode.len() as u64;
        self.counters.prefill_rows +=
            plan.prefill.iter().map(|p| p.tokens.len() as u64).sum::<u64>();
        let seqs = plan.decode.len() + plan.prefill.len();
        self.counters.peak_batch_seqs = self.counters.peak_batch_seqs.max(seqs);
    }

    /// Feeds the admission estimates from steps that measured one thing only.
    fn observe_timing(&mut self, plan: &StepPlan, elapsed_ms: f64, new_tokens: usize) {
        let admission = self.batcher.admission_mut();
        if plan.prefill.is_empty() {
            let tokens_per_request = new_tokens as f64 / plan.decode.len() as f64;
            admission.observe_decode_step(elapsed_ms / tokens_per_request.max(1.0));
            return;
        }
        if plan.decode.is_empty() {
            let tokens: usize = plan.prefill.iter().map(|p| p.tokens.len()).sum();
            if tokens >= MIN_PREFILL_SAMPLE_ROWS {
                admission.observe_prefill(tokens, elapsed_ms);
            }
        }
    }

    fn release_all(&mut self) {
        for req_id in self.sessions.keys().copied().collect::<Vec<_>>() {
            self.cancel(req_id);
        }
    }
}

/// Lays out the step's rows: every decode row first, then each prefill chunk.
///
/// `forward_rows` keeps the caller's order among the rows with an output, so the returned runs
/// cover `sample_row(0..n)` in order, each with one row more than its draft.
fn build_rows(
    plan: &StepPlan,
    drafts: Vec<Vec<u32>>,
    output_of: impl Fn(RequestId) -> RowOutput,
) -> (Vec<BatchRow>, Vec<OutputRun>) {
    let mut rows = Vec::with_capacity(plan.row_count());
    let mut runs = Vec::new();
    for (item, draft) in plan.decode.iter().zip(drafts) {
        let output = output_of(item.req_id);
        rows.push(BatchRow {
            seq: item.req_id.0,
            token: item.last_token,
            pos: item.pos,
            output,
        });
        for (i, &token) in draft.iter().enumerate() {
            rows.push(BatchRow { seq: item.req_id.0, token, pos: item.pos + 1 + i, output });
        }
        runs.push(OutputRun { req_id: item.req_id, draft });
    }
    for item in &plan.prefill {
        if item.tokens.is_empty() {
            continue;
        }
        let last = item.tokens.len() - 1;
        for (offset, &token) in item.tokens.iter().enumerate() {
            rows.push(BatchRow {
                seq: item.req_id.0,
                token,
                pos: item.start_pos + offset,
                output: match item.is_final_chunk && offset == last {
                    true => output_of(item.req_id),
                    false => RowOutput::Nothing,
                },
            });
        }
        if item.is_final_chunk {
            runs.push(OutputRun { req_id: item.req_id, draft: Vec::new() });
        }
    }
    (rows, runs)
}

fn reject_info(decision: AdmissionDecision) -> RejectInfo {
    match decision {
        AdmissionDecision::RejectOverloaded { retry_after_ms, reason } => {
            RejectInfo::Overloaded { retry_after_ms, reason }
        }
        AdmissionDecision::RejectInvalid { reason } => RejectInfo::Invalid { reason },
        AdmissionDecision::Admit { .. } => RejectInfo::Unavailable {
            reason: "admission returned Admit on a rejected path".to_string(),
        },
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
