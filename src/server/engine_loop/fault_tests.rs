use std::time::Duration;

use super::{ServeLoop, StepEngine};
use crate::error::{Result as EngineResult, TandemError};
use crate::kv_cache::PagedKvManager;
use crate::model::forward::{BatchRow, RowOutput};
use crate::prefix_store::fakes::{Client, FakeEngine, FakeKeeper, Folder, Host, PLAIN, Work, prompt, request, serve_loop};
use crate::sampler::Sampler;
use crate::scheduler::{AdmissionConfig, BatcherConfig, ContinuousBatcher};
use crate::server::http::{CompletionRequest, RejectInfo};
use crate::tokenizer::Tokenizer;

const CONTEXT: usize = 8192;

fn host_with_the_limits_of_the_program(folder: &Folder) -> Host {
    let mut host = Host::start(folder, PLAIN);
    let batcher = BatcherConfig {
        max_batch_size: 8,
        max_context: CONTEXT,
        admission: AdmissionConfig::default(),
        ..BatcherConfig::default()
    };
    host.serve.batcher = ContinuousBatcher::new(batcher).expect("batcher");
    host.serve.config.max_context = CONTEXT;
    host.serve.config.default_deadline_ms = crate::scheduler::DEFAULT_DEADLINE_MS;
    host
}

fn reply(host: &mut Host, client: &mut Client) -> Result<u64, RejectInfo> {
    host.turn();
    client.poll().replied.clone().expect("a reply")
}

#[test]
fn fault_28_an_idle_server_takes_a_request_after_one_slow_last_step() {
    let folder = Folder::new("fault_28");
    let mut host = host_with_the_limits_of_the_program(&folder);
    host.serve.engine_mut().delay = Duration::from_millis(14);
    let mut first = host.submit(request(&prompt(1, 4), 40));
    while first.poll().tokens.len() < 39 {
        host.turn();
    }
    host.serve.engine_mut().delay = Duration::from_millis(3_000);
    host.turn();
    host.serve.engine_mut().delay = Duration::from_millis(14);
    assert!(first.poll().is_finished());

    let mut outcomes = Vec::new();
    for attempt in 1..=3 {
        let health = host.serve.health();
        assert_eq!((health.active, health.queued, health.active_kv_blocks), (0, 0, 0), "attempt {attempt}");
        let mut next = host.submit(request(&prompt(2, 4), 1024));
        outcomes.push(reply(&mut host, &mut next));
        drop(next);
        assert!(host.turn_until(Duration::from_secs(5), |host| host.serve.health().active == 0));
    }
    let mut short = host.submit(request(&prompt(3, 4), 256));
    let is_short_taken = reply(&mut host, &mut short).is_ok();
    assert!(outcomes.iter().all(Result::is_ok), "idle, max_tokens 1024: {outcomes:#?}; 256 taken: {is_short_taken}");
}

#[test]
fn fault_45_a_request_that_cannot_finish_in_time_is_refused_and_not_starved() {
    let folder = Folder::new("fault_45");
    let mut host = host_with_the_limits_of_the_program(&folder);
    host.serve.engine_mut().delay = Duration::from_millis(5);
    let mut long: Vec<Client> = (0..8).map(|salt| host.submit(request(&prompt(salt, 2), 1000))).collect();
    while long.iter_mut().any(|client| client.poll().tokens.len() < 20) {
        host.turn();
    }

    let hurried = CompletionRequest { deadline_ms: Some(1_000), ..request(&prompt(100, 2), 32) };
    let mut hurried = host.submit(hurried);
    let answer = reply(&mut host, &mut hurried);
    assert!(host.turn_until(Duration::from_secs(20), |_| hurried.poll().is_finished()));
    let left = 1000 - long[0].poll().tokens.len();
    let is_fair = answer.is_err() || !hurried.tokens.is_empty();
    assert!(
        is_fair,
        "accepted as {answer:?} with 1000 ms to live behind eight answers, ended as {:?} with {} tokens while the first answer still had {left} to write",
        hurried.finish,
        hurried.tokens.len()
    );
}

#[test]
fn a_request_without_a_time_limit_waits_behind_long_answers() {
    let folder = Folder::new("no_limit");
    let mut host = host_with_the_limits_of_the_program(&folder);
    let mut long: Vec<Client> = (0..8).map(|salt| host.submit(request(&prompt(salt, 2), 40))).collect();
    host.turn();
    let mut patient = host.submit(request(&prompt(100, 2), 5_000));
    assert!(reply(&mut host, &mut patient).is_ok());
    assert!(host.turn_until(Duration::from_secs(20), |_| patient.poll().tokens.len() > 8));
    assert!(long.iter_mut().all(|client| client.poll().is_finished()));
}

const BROKEN_SEQUENCE_ERROR: &str = "the logits of output 0 contain NaN";

struct SpoiledCache {
    inner: FakeEngine,
    spoil_next_pass: bool,
    spoiled: std::collections::HashSet<u32>,
    outputs: Vec<u64>,
}

impl StepEngine for SpoiledCache {
    fn forward_rows(&mut self, rows: &[BatchRow]) -> EngineResult<()> {
        for row in rows {
            let block = self.inner.kv().block_table(row.seq).expect("blocks")[row.pos / 16].0;
            if row.pos.is_multiple_of(16) {
                self.spoiled.remove(&block);
            }
            if self.spoil_next_pass {
                self.spoiled.insert(block);
            }
        }
        self.spoil_next_pass = false;
        self.outputs = rows.iter().filter(|row| row.output != RowOutput::Nothing).map(|row| row.seq).collect();
        self.inner.forward_rows(rows)
    }

    fn sample_row(&self, index: usize, sampler: &mut Sampler, history: &[u32]) -> EngineResult<u32> {
        let table = self.inner.kv().block_table(self.outputs[index]).expect("blocks");
        match table.iter().any(|block| self.spoiled.contains(&block.0)) {
            true => Err(TandemError::invalid_input("SpoiledCache", BROKEN_SEQUENCE_ERROR)),
            false => self.inner.sample_row(index, sampler, history),
        }
    }

    fn kv(&self) -> &PagedKvManager {
        self.inner.kv()
    }

    fn kv_mut(&mut self) -> &mut PagedKvManager {
        self.inner.kv_mut()
    }

    fn tokenizer(&self) -> &Tokenizer {
        self.inner.tokenizer()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
}

fn ask_alone(serve: &mut ServeLoop<SpoiledCache>, prompt: &[u32]) -> (usize, Option<String>, u64) {
    let (commands, inbox) = std::sync::mpsc::channel();
    let (events_tx, events) = std::sync::mpsc::channel();
    let (reply_tx, _reply) = std::sync::mpsc::channel();
    let before = serve.counters().prefill_rows;
    let submit = crate::server::http::EngineCommand::Submit { request: request(prompt, 4), events_tx, reply_tx };
    commands.send(submit).expect("send");
    let (mut tokens, mut error) = (0, None);
    for _ in 0..12 {
        serve.drain_commands(&inbox);
        serve.step();
        while let Ok(event) = events.try_recv() {
            match event {
                crate::server::http::StreamEvent::Token { .. } => tokens += 1,
                crate::server::http::StreamEvent::Error { message } => error = Some(message),
                _ => {}
            }
        }
    }
    (tokens, error, serve.counters().prefill_rows - before)
}

#[test]
fn fault_32_a_prompt_that_failed_once_with_an_invalid_number_works_the_second_time() {
    let ServeLoop { engine, batcher, config, .. } = serve_loop(PLAIN);
    let spoiled = SpoiledCache { inner: engine, spoil_next_pass: true, spoiled: Default::default(), outputs: Vec::new() };
    let mut serve = ServeLoop::new(spoiled, batcher, config);
    let asked = prompt(1, 5);

    let first = ask_alone(&mut serve, &asked);
    assert!(first.1.as_deref().is_some_and(|message| message.contains(BROKEN_SEQUENCE_ERROR)), "{first:?}");
    let again: Vec<_> = (0..3).map(|_| ask_alone(&mut serve, &asked)).collect();
    let other = ask_alone(&mut serve, &prompt(2, 5));
    assert_eq!(other.0, 4, "another prompt is not affected: {other:?}");
    assert!(
        again.iter().all(|(tokens, error, _)| *tokens == 4 && error.is_none()),
        "81 prompt tokens, one spoiled pass, then healthy passes only; (tokens, error, prompt rows run) of three retries: {again:#?}"
    );
}

#[test]
fn fault_32_a_prompt_that_failed_is_not_saved_to_disk() {
    let folder = Folder::new("fault_32");
    let mut host = Host::start(&folder, PLAIN);
    host.serve.engine_mut().break_at(Work::Sample, 1, 0);
    let mut failed = host.submit(request(&prompt(1, 20), 4));
    assert!(host.turn_until(Duration::from_secs(20), |_| failed.poll().is_finished()));
    assert!(failed.finish.as_deref().is_some_and(|reason| reason.contains("injected")), "{:?}", failed.finish);
    host.settle();
    drop(host);

    let mut restarted: Host = Host::start(&folder, PLAIN);
    let keeper: Option<&FakeKeeper> = restarted.serve.keeper();
    assert!(keeper.is_some());
    restarted.ask(&prompt(1, 20), 4);
    let (files, restored) = (folder.files().len(), restarted.restored());
    assert_eq!((files, restored), (0, 0), "files saved and blocks read back after a restart");
}

#[test]
fn fault_48_health_shows_that_the_card_became_five_times_slower() {
    let folder = Folder::new("fault_48");
    let mut host = host_with_the_limits_of_the_program(&folder);
    let mut statuses = Vec::new();
    for delay in [4, 20] {
        host.serve.engine_mut().delay = Duration::from_millis(delay);
        let before = host.serve.health();
        host.ask(&prompt(1, 2), 100);
        let after = host.serve.health();
        let rows = after.decode_rows - before.decode_rows;
        let ms_per_pass = (after.forward_us - before.forward_us) as f64 / 1000.0 / rows as f64;
        statuses.push((delay, format!("{ms_per_pass:.0} ms"), after.status));
    }
    assert_ne!(statuses[0].2, statuses[1].2, "(ms per pass, computed from two health pages, status): {statuses:?}");
}

#[test]
fn a_prompt_that_shares_its_start_with_a_failed_one_works() {
    let ServeLoop { engine, batcher, config, .. } = serve_loop(PLAIN);
    let spoiled = SpoiledCache { inner: engine, spoil_next_pass: true, spoiled: Default::default(), outputs: Vec::new() };
    let mut serve = ServeLoop::new(spoiled, batcher, config);
    let first = prompt(1, 5);
    let longer: Vec<u32> = first.iter().copied().chain(prompt(9, 2)).collect();
    assert!(ask_alone(&mut serve, &first).1.is_some());
    assert_eq!((ask_alone(&mut serve, &longer).0, ask_alone(&mut serve, &first).0), (4, 4));
    assert_eq!(serve.engine().kv().active_blocks(), 0);
}

#[test]
fn a_failed_request_is_told_once_and_leaves_nothing_behind() {
    let folder = Folder::new("told_once");
    let mut host = Host::start(&folder, PLAIN);
    host.serve.engine_mut().break_at(Work::Sample, 1, 2);
    let mut failed = host.submit(request(&prompt(1, 20), 8));
    assert!(host.turn_until(Duration::from_secs(20), |_| failed.poll().is_finished()));
    assert_eq!(failed.tokens.len(), 2);
    let health = host.serve.health();
    assert_eq!((health.active, health.queued, health.active_kv_blocks), (0, 0, 0));
    assert_eq!(host.serve.batcher_stats().completed, 0);
}
