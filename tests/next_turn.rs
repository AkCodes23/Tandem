use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use tandem::error::{Result, TandemError};
use tandem::gguf::GgufFile;
use tandem::grammar::GrammarCache;
use tandem::kv_cache::{KV_BLOCK_SIZE, KvConfig, PagedKvManager};
use tandem::model::forward::{BatchRow, RowOutput};
use tandem::prefix_store::{Released, SavedPrompts};
use tandem::sampler::Sampler;
use tandem::scheduler::{AdmissionConfig, BatcherConfig, ContinuousBatcher};
use tandem::server::engine_loop::{FINISH_DEADLINE, FINISH_LENGTH, FINISH_STOP, LoopConfig, ServeLoop, StepEngine};
use tandem::server::http::{ChatMessage, CompletionRequest, EngineCommand, RejectInfo, StreamEvent};
use tandem::server::{THINKING_TOKENS, parse_completion_request};
use tandem::tensor::DType;
use tandem::tokenizer::Tokenizer;
use tandem::DraftConfig;

const MAX_CONTEXT: usize = 4096;
const POOL_BLOCKS: usize = 512;
const UNWRITTEN: u32 = u32::MAX;
const EMPTY_THINK: &str = "<think>\n\n</think>\n\n";
const LEFT_TO_READ: u64 = 64;
const LONGEST_PASS: u64 = 128;

static QWEN3: LazyLock<Tokenizer> = LazyLock::new(|| tokenizer_of("qwen3-8b/Qwen3-8B-Q4_K_M.gguf"));
static MINICPM5: LazyLock<Tokenizer> = LazyLock::new(|| tokenizer_of("minicpm5-2b/MiniCPM5-2B-Q4_K_M.gguf"));
static QWEN25: LazyLock<Tokenizer> = LazyLock::new(|| tokenizer_of("qwen2.5-0.5b-instruct-q4_k_m.gguf"));

fn tokenizer_of(model: &str) -> Tokenizer {
    let path = format!("models/{model}");
    Tokenizer::from_gguf(&GgufFile::open(&path).expect(&path)).expect("tokenizer")
}

struct ScriptedEngine {
    tokenizer: &'static Tokenizer,
    kv: PagedKvManager,
    cells: Vec<[u32; KV_BLOCK_SIZE]>,
    script: VecDeque<u32>,
    next: Vec<u32>,
    longest_silent_pass: usize,
    passes: usize,
    fails_silent_passes: bool,
    dies_in_silent_pass: bool,
    is_gpu_lost: Arc<AtomicBool>,
    is_hybrid: bool,
}

impl ScriptedEngine {
    fn new(tokenizer: &'static Tokenizer, blocks: usize) -> Self {
        let config = KvConfig { num_layers: 2, num_kv_heads: 2, head_dim: 64, dtype: DType::F16 };
        Self {
            tokenizer,
            kv: PagedKvManager::new(config, blocks).expect("kv"),
            cells: vec![[UNWRITTEN; KV_BLOCK_SIZE]; blocks],
            script: VecDeque::new(),
            next: Vec::new(),
            longest_silent_pass: 0,
            passes: 0,
            fails_silent_passes: false,
            dies_in_silent_pass: false,
            is_gpu_lost: Arc::default(),
            is_hybrid: false,
        }
    }

    fn digest(&self, seq: u64, tokens: usize) -> Result<u32> {
        let table = self.kv.block_table(seq).expect("a running sequence has blocks");
        let digest = (0..tokens).try_fold(0xcbf2_9ce4_8422_2325u64, |digest, at| {
            match self.cells[table[at / KV_BLOCK_SIZE].0 as usize][at % KV_BLOCK_SIZE] {
                UNWRITTEN => Err(TandemError::invalid_input("ScriptedEngine", format!("position {at} was never written"))),
                cell => Ok((digest ^ u64::from(cell)).wrapping_mul(0x0000_0100_0000_01b3)),
            }
        })?;
        Ok((digest >> 32) as u32 >> 1)
    }
}

impl StepEngine for ScriptedEngine {
    fn forward_rows(&mut self, rows: &[BatchRow]) -> Result<()> {
        self.passes += 1;
        let is_silent = rows.iter().all(|row| row.output == RowOutput::Nothing);
        if is_silent && self.dies_in_silent_pass {
            self.is_gpu_lost.store(true, Ordering::Release);
        }
        if is_silent && (self.fails_silent_passes || self.dies_in_silent_pass) {
            return Err(TandemError::invalid_input("ScriptedEngine", "injected failure"));
        }
        if is_silent {
            self.longest_silent_pass = self.longest_silent_pass.max(rows.len());
        }
        self.next.clear();
        for row in rows {
            let block = self.kv.block_table(row.seq).expect("blocks")[row.pos / KV_BLOCK_SIZE].0 as usize;
            let before = self.digest(row.seq, row.pos)?;
            self.cells[block][row.pos % KV_BLOCK_SIZE] = (before ^ row.token.wrapping_mul(0x9E37_79B1)) >> 1;
            if row.output != RowOutput::Nothing {
                let derived = 1000 + self.digest(row.seq, row.pos + 1)? % 1000;
                self.next.push(self.script.pop_front().unwrap_or(derived));
            }
        }
        Ok(())
    }

    fn sample_row(&self, index: usize, _: &mut Sampler, _: &[u32]) -> Result<u32> {
        Ok(self.next[index])
    }

    fn kv(&self) -> &PagedKvManager {
        &self.kv
    }

    fn kv_mut(&mut self) -> &mut PagedKvManager {
        &mut self.kv
    }

    fn tokenizer(&self) -> &Tokenizer {
        self.tokenizer
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    fn is_hybrid(&self) -> bool {
        self.is_hybrid
    }

    fn failure(&self) -> Option<&str> {
        self.is_gpu_lost.load(Ordering::Acquire).then_some("CUDA error 700")
    }
}

struct BusyKeeper {
    is_busy: bool,
}

impl SavedPrompts<EngineCommand> for BusyKeeper {
    fn has_work(&self) -> bool {
        self.is_busy
    }

    fn hold(
        &mut self,
        _: &[u32],
        _: usize,
        _: Duration,
        waiting: EngineCommand,
        _: &PagedKvManager,
        _: &ContinuousBatcher,
    ) -> Option<EngineCommand> {
        Some(waiting)
    }

    fn remember(&mut self, _: &[u32]) {}

    fn pump<E: StepEngine>(&mut self, _: &mut E, _: &mut ContinuousBatcher, _: bool) -> Vec<Released<EngineCommand>> {
        Vec::new()
    }

    fn close<E: StepEngine>(&mut self, _: &mut E, _: &ContinuousBatcher) {}

    fn take_held(&mut self) -> Vec<EngineCommand> {
        Vec::new()
    }
}

struct Client {
    events: Receiver<StreamEvent>,
    reply: Receiver<std::result::Result<u64, RejectInfo>>,
}

#[derive(Debug, PartialEq)]
struct Answer {
    text: String,
    finish: String,
}

const MOST_TURNS: usize = 4000;

struct Host {
    serve: ServeLoop<ScriptedEngine, BusyKeeper>,
    commands: Sender<EngineCommand>,
    inbox: Receiver<EngineCommand>,
}

impl Host {
    fn new(tokenizer: &'static Tokenizer) -> Self {
        Self::with(tokenizer, POOL_BLOCKS, false)
    }

    fn with(tokenizer: &'static Tokenizer, blocks: usize, is_busy: bool) -> Self {
        let batcher = ContinuousBatcher::new(BatcherConfig {
            max_batch_size: 4,
            max_context: MAX_CONTEXT,
            admission: AdmissionConfig {
                default_deadline_ms: 60_000,
                initial_prefill_ms_per_tok: 0.001,
                initial_tpot_ms: 0.001,
                ..AdmissionConfig::default()
            },
            ..BatcherConfig::default()
        });
        let config = LoopConfig {
            max_context: MAX_CONTEXT,
            default_deadline_ms: 60_000,
            idle_poll: Duration::from_secs(30),
            draft: DraftConfig::OFF,
            ..LoopConfig::default()
        };
        let serve = ServeLoop::new(ScriptedEngine::new(tokenizer, blocks), batcher.expect("batcher"), config);
        let (commands, inbox) = channel();
        Self { serve: serve.with_keeper(Some(BusyKeeper { is_busy })), commands, inbox }
    }

    fn submit(&self, request: CompletionRequest) -> Client {
        let (events_tx, events) = channel();
        let (reply_tx, reply) = channel();
        self.commands.send(EngineCommand::Submit { request, events_tx, reply_tx }).expect("send");
        Client { events, reply }
    }

    fn turn(&mut self) {
        self.serve.drain_commands(&self.inbox);
        self.serve.step();
    }

    fn finish(&mut self, client: &Client) -> Answer {
        let mut text = String::new();
        for _ in 0..MOST_TURNS {
            self.turn();
            while let Ok(event) = client.events.try_recv() {
                match event {
                    StreamEvent::Token { text: more, .. } => text.push_str(&more),
                    StreamEvent::Done { finish_reason, .. } => return Answer { text, finish: finish_reason.to_string() },
                    StreamEvent::Stopped { .. } => {}
                    other => panic!("unexpected event {other:?}"),
                }
            }
        }
        panic!("no answer within {MOST_TURNS} turns, reply {:?}", client.reply.try_recv());
    }

    fn ask(&mut self, request: CompletionRequest) -> Answer {
        let client = self.submit(request);
        self.finish(&client)
    }

    fn reply_with(&mut self, request: CompletionRequest, reply: &str) -> Answer {
        let tokenizer = self.serve.engine().tokenizer;
        let mut script = tokenizer.encode(reply, false);
        script.push(tokenizer.token_id("<|im_end|>").expect("im_end"));
        self.serve.engine_mut().script = script.into();
        self.ask(request)
    }

    fn rest(&mut self) -> u64 {
        for _ in 0..64 {
            self.turn();
            assert_eq!(self.serve.health().active_kv_blocks, 0, "a pass between requests kept blocks");
        }
        self.serve.counters().ahead_rows
    }

    fn rows_for(&mut self, request: CompletionRequest) -> (Answer, u64) {
        let before = self.serve.counters().prefill_rows;
        let answer = self.ask(request);
        (answer, self.serve.counters().prefill_rows - before)
    }
}

fn request(messages: &[(&str, &str)], fields: &str) -> CompletionRequest {
    let body = format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"max_tokens":{THINKING_TOKENS}{fields}}}"#);
    let messages = messages.iter().map(|(role, content)| ChatMessage::new(*role, *content)).collect();
    CompletionRequest { messages, ..parse_completion_request(&body, 60_000).expect("request") }
}

fn short(request: CompletionRequest) -> CompletionRequest {
    CompletionRequest { max_tokens: 24, ..request }
}

fn body(lines: usize) -> String {
    (0..lines).map(|line| format!("{line}. A bank account keeps a balance and a list of entries.\n")).collect::<String>() + "Done."
}

fn check_follow_up(tokenizer: &'static Tokenizer, fields: &str, reply: &str, sent_back: &str) -> u64 {
    let first = [("system", "Be brief."), ("user", "Write a class.")];
    let next = [first[0], first[1], ("assistant", sent_back), ("user", "Add a transfer method.")];
    let mut host = Host::new(tokenizer);
    assert_eq!(host.reply_with(request(&first, fields), reply).finish, FINISH_STOP);
    let ahead = host.rest();
    let (warm, warm_rows) = host.rows_for(short(request(&next, fields)));

    let (cold, cold_rows) = Host::new(tokenizer).rows_for(short(request(&next, fields)));
    assert_eq!(warm, cold);
    assert!(cold_rows > 400 && warm_rows <= LEFT_TO_READ, "read {warm_rows} rows, {cold_rows} without the cache");
    ahead
}

const TOOL: &str = r#","tools":[{"type":"function","function":{"name":"find","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]"#;
const THINKING_OFF: &str = r#","chat_template_kwargs":{"enable_thinking":false}"#;

#[test]
fn a_follow_up_finds_the_answer_read_whichever_way_the_client_sends_it() {
    let answer = body(30);
    let thought = format!("<think>\nThe user wants a class.\n{}\n</think>\n\n", body(4));
    for think in [EMPTY_THINK, thought.as_str()] {
        let reply = format!("{think}{answer}");
        for sent_back in [&answer, &reply] {
            check_follow_up(&QWEN3, "", &reply, sent_back);
        }
    }
}

#[test]
fn an_answer_whose_prompt_opened_the_thinking_is_read_in_the_form_the_client_saw() {
    let answer = body(30);
    let reply = format!("The user wants a class.\n</think>\n\n{answer}");
    for sent_back in [answer.clone(), format!("<think>\n{reply}")] {
        assert!(check_follow_up(&MINICPM5, "", &reply, &sent_back) > 0);
    }
}

#[test]
fn an_answer_split_from_its_thoughts_is_read_in_its_one_form() {
    let answer = body(30);
    let answer_rows = QWEN3.encode(&answer, false).len() as u64;
    let thought = format!("<think>\nHm.\n</think>\n\n{answer}");
    let thinking_on = THINKING_OFF.replace("false", "true");
    for (fields, reply) in [(THINKING_OFF, &answer), (&thinking_on, &thought), (TOOL, &thought)] {
        let ahead = check_follow_up(&QWEN3, fields, reply, &answer);
        assert!(ahead <= answer_rows + 32, "read {ahead} rows for an answer of {answer_rows}");
    }
}

#[test]
fn an_answer_the_cache_already_matches_is_not_read_again() {
    for lines in 26..34 {
        assert_eq!(check_follow_up(&QWEN25, "", &body(lines), &body(lines)), 0);
    }
}

#[test]
fn a_known_client_costs_one_reading_per_answer() {
    let (answer, reply) = (body(30), format!("{EMPTY_THINK}{}", body(30)));
    let one_form = QWEN3.encode(&reply, false).len() as u64 + 32;
    for sent_back in [&answer, &reply] {
        let mut host = Host::new(&QWEN3);
        let chat = [("user", "Write a class."), ("assistant", sent_back), ("user", "Again.")];
        host.reply_with(request(&chat, ""), &reply);
        let ahead = host.rest();
        assert!(ahead > 0 && ahead <= one_form, "read {ahead} rows, one form has {one_form}");

        let next = [chat[0], chat[1], chat[2], ("assistant", sent_back), ("user", "Once more.")];
        let (_, rows) = host.rows_for(short(request(&next, "")));
        assert!(rows <= LEFT_TO_READ, "{rows}");
    }
}

#[test]
fn a_chat_that_went_on_is_not_prepared_for_its_old_question() {
    let (long, brief) = (body(60), body(8));
    let mut host = Host::new(&QWEN3);
    let first = ("user", "Write a class.");
    host.reply_with(request(&[first], ""), &format!("{EMPTY_THINK}{long}"));
    host.reply_with(request(&[first, ("assistant", &long), ("user", "Shorter.")], ""), &format!("{EMPTY_THINK}{brief}"));
    let ahead = host.rest();
    let brief_rows = QWEN3.encode(&brief, false).len() as u64;
    assert!(ahead > 0 && ahead <= brief_rows + 32, "read {ahead} rows for an answer of {brief_rows}");
}

#[test]
fn the_newest_chat_is_read_before_the_older_ones() {
    const IDLE_TURNS: usize = 8;
    let mut host = Host::new(&QWEN3);
    let (answer, reply) = (body(30), format!("{EMPTY_THINK}{}", body(30)));
    for chat in ["One.", "Two.", "Three.", "Four."] {
        host.reply_with(request(&[("user", chat)], ""), &reply);
    }
    (0..IDLE_TURNS).for_each(|_| host.turn());
    let next = [("user", "Four."), ("assistant", &*answer), ("user", "Next.")];
    let (_, rows) = host.rows_for(short(request(&next, "")));
    assert!(rows <= LEFT_TO_READ, "the follow-up still had {rows} rows to read");

    host.rest();
    let older = [("user", "One."), ("assistant", &*answer), ("user", "Next.")];
    let (_, rows) = host.rows_for(short(request(&older, "")));
    assert!(rows <= LEFT_TO_READ, "an older chat was forgotten: {rows} rows");
}

#[test]
fn a_new_request_waits_for_one_small_pass_at_most() {
    const POOL: usize = MAX_CONTEXT / KV_BLOCK_SIZE;
    let mut host = Host::with(&QWEN3, POOL, false);
    host.reply_with(request(&[("user", "Write a class.")], ""), &format!("{EMPTY_THINK}{}", body(60)));
    (0..2).for_each(|_| host.turn());
    let ahead = host.serve.counters().ahead_rows;
    assert!(ahead > 0 && ahead <= LONGEST_PASS, "{ahead} rows in the first pass");
    let nearly_all = MAX_CONTEXT - KV_BLOCK_SIZE;
    let large = CompletionRequest { max_tokens: nearly_all, ..request(&[("user", "Something else.")], "") };
    let client = host.submit(large);
    host.turn();
    assert!(client.reply.try_recv().expect("reply").is_ok());
    assert!(matches!(client.events.try_recv(), Ok(StreamEvent::Token { .. })), "the first word took another pass");
    for _ in 0..40 {
        host.turn();
    }
    assert_eq!(host.serve.health().active, 1);
    assert_eq!(host.serve.counters().ahead_rows, ahead, "read ahead while a request was running");
    assert!(host.serve.engine().longest_silent_pass as u64 <= LONGEST_PASS);
    assert_eq!(host.serve.batcher_stats().rejected_overload, 0);
}

#[test]
fn nothing_is_read_while_saved_prompts_have_work() {
    for is_busy in [true, false] {
        let mut host = Host::with(&QWEN3, POOL_BLOCKS, is_busy);
        host.reply_with(request(&[("user", "Write a class.")], ""), &format!("{EMPTY_THINK}{}", body(30)));
        assert_eq!(host.rest() == 0, is_busy);
    }
}

#[test]
fn a_full_pool_keeps_the_other_chat() {
    let (answer, reply) = (body(30), format!("{EMPTY_THINK}{}", body(30)));
    let other = [("user", &*format!("Remember this. {}", body(40)))];
    let chat = [("user", "Write a class."), ("assistant", "Which one?"), ("user", "A bank account.")];
    for earlier in [0, 2] {
        let mut host = Host::with(&QWEN3, 75, false);
        let (_, other_rows) = host.rows_for(CompletionRequest { max_tokens: 1, ..request(&other, "") });
        host.reply_with(CompletionRequest { max_tokens: 500, ..request(&chat[earlier..], "") }, &reply);
        let free_rows = host.serve.engine().kv.free_blocks() * KV_BLOCK_SIZE;
        let ahead = host.rest();
        assert!(ahead > 300 && free_rows < 200, "read {ahead} rows with room for {free_rows}");

        let (_, again) = host.rows_for(CompletionRequest { max_tokens: 1, ..request(&other, "") });
        assert!(other_rows > 500 && again <= 16, "the other chat was read again: {again} of {other_rows} rows");
        let next = [&chat[earlier..], &[("assistant", &answer), ("user", "Next.")]].concat();
        let (_, rows) = host.rows_for(short(request(&next, "")));
        assert!(rows <= LEFT_TO_READ, "{rows}");
    }
}

#[test]
fn a_failed_pass_costs_nobody_an_answer() {
    let mut host = Host::new(&QWEN3);
    host.serve.engine_mut().fails_silent_passes = true;
    host.reply_with(request(&[("user", "Write a class.")], ""), &format!("{EMPTY_THINK}{}", body(30)));
    assert_eq!(host.rest(), 0);
    let passes = host.serve.engine().passes;
    host.rest();
    assert_eq!(host.serve.engine().passes, passes, "a failed pass is tried for ever");
    let answer = host.ask(short(request(&[("user", "Hello.")], "")));
    assert_eq!(answer.finish, FINISH_LENGTH);
}

#[test]
fn a_gpu_lost_while_reading_ahead_ends_the_server_and_the_next_client_is_told() {
    let mut host = Host::new(&QWEN3);
    let mut script = QWEN3.encode(&format!("{EMPTY_THINK}{}", body(30)), false);
    script.push(QWEN3.token_id("<|im_end|>").expect("im_end"));
    let engine = host.serve.engine_mut();
    engine.script = script.into();
    engine.dies_in_silent_pass = true;
    let is_gpu_lost = Arc::clone(&engine.is_gpu_lost);
    let first = host.submit(request(&[("user", "Write a class.")], ""));
    let Host { mut serve, commands, inbox } = host;
    let worker = std::thread::spawn(move || serve.run(&inbox));

    let until = Instant::now() + Duration::from_secs(20);
    while !is_gpu_lost.load(Ordering::Acquire) {
        assert!(Instant::now() < until, "nothing was read ahead");
        std::thread::yield_now();
    }
    let (events_tx, _events) = channel();
    let (reply_tx, late) = channel();
    let late_request = request(&[("user", "Hello.")], "");
    commands.send(EngineCommand::Submit { request: late_request, events_tx, reply_tx }).expect("send");

    let told = late.recv_timeout(Duration::from_secs(20)).expect("a reply");
    assert!(matches!(told, Err(RejectInfo::Unavailable { reason }) if reason.contains("CUDA error 700")));
    assert!(worker.join().expect("no panic").is_err());
    assert!(first.events.try_iter().any(|event| matches!(event, StreamEvent::Done { .. })));
}

#[test]
fn an_answer_cut_by_the_token_limit_is_read() {
    let reply = format!("{EMPTY_THINK}{}", body(30));
    let mut host = Host::new(&QWEN3);
    let first = [("user", "Write a class.")];
    let cut = CompletionRequest { max_tokens: 300, ..request(&first, "") };
    let answer = host.reply_with(cut, &reply);
    assert_eq!(answer.finish, FINISH_LENGTH);
    host.serve.engine_mut().script.clear();
    assert!(host.rest() > 0);
    let visible = answer.text.strip_prefix(EMPTY_THINK).expect("a think part");
    let next = [first[0], ("assistant", visible), ("user", "Go on.")];
    let (_, rows) = host.rows_for(short(request(&next, "")));
    assert!(rows <= LEFT_TO_READ, "{rows}");
}

#[test]
fn replies_no_follow_up_can_match_are_left_alone() {
    let long = body(30);
    let call = format!("<think>\n\n</think>\n\n{long}\n<tool_call>\n{{\"name\": \"find\", \"arguments\": {{\"q\": \"x\"}}}}\n</tool_call>");
    let ask = [("user", "Write a class.")];

    let mut host = Host::new(&QWEN3);
    host.reply_with(request(&ask, TOOL), &call);
    assert_eq!(host.rest(), 0, "a tool call");

    let mut host = Host::new(&QWEN3);
    let raw = CompletionRequest { messages: Vec::new(), prompt: Some("Write a class.".to_string()), ..request(&ask, "") };
    host.reply_with(raw, &long);
    assert_eq!(host.rest(), 0, "a raw prompt");

    let mut host = Host::new(&QWEN3);
    host.serve.engine_mut().is_hybrid = true;
    host.reply_with(request(&ask, ""), &format!("{EMPTY_THINK}{long}"));
    assert_eq!(host.rest(), 0, "a model split over GPU and CPU");

    let mut host = Host::new(&QWEN3);
    let client = host.submit(request(&ask, ""));
    (0..200).for_each(|_| host.turn());
    let req_id = client.reply.try_recv().expect("reply").expect("admitted");
    host.commands.send(EngineCommand::Cancel { req_id }).expect("send");
    assert_eq!(host.rest(), 0, "a cancelled reply");

    let mut host = Host::new(&QWEN3);
    let client = host.submit(CompletionRequest { deadline_ms: Some(300), ..request(&ask, "") });
    (0..200).for_each(|_| host.turn());
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(host.finish(&client).finish, FINISH_DEADLINE);
    assert_eq!(host.rest(), 0, "an expired reply");
}

#[test]
fn an_idle_server_reads_without_waiting_for_a_command() {
    let mut host = Host::new(&QWEN3);
    let reply = format!("{EMPTY_THINK}{}", body(30));
    let mut script = QWEN3.encode(&reply, false);
    script.push(QWEN3.token_id("<|im_end|>").expect("im_end"));
    host.serve.engine_mut().script = script.into();
    let client = host.submit(request(&[("user", "Write a class.")], ""));
    let Host { mut serve, commands, inbox } = host;
    let worker = std::thread::spawn(move || {
        serve.run(&inbox).expect("a clean end");
        serve.counters().ahead_rows
    });
    let next_event = || client.events.recv_timeout(Duration::from_secs(20)).expect("no event within 20 s");
    let is_done = (0..2000).any(|_| matches!(next_event(), StreamEvent::Done { .. }));
    assert!(is_done, "no end within 2000 events");
    std::thread::sleep(Duration::from_millis(500));
    commands.send(EngineCommand::Shutdown).expect("send");
    let stopping = Instant::now();
    while !worker.is_finished() {
        assert!(stopping.elapsed() < Duration::from_secs(10), "the loop did not stop within 10 s");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(worker.join().expect("loop") > 400);
}

const CLOSING: &str = "\n\nI have to stop thinking here and give my answer now.\n</think>\n\n";

#[test]
fn long_thinking_is_closed_in_time_for_an_answer() {
    let thinking_on = THINKING_OFF.replace("false", "true");
    for tokenizer in [&QWEN3, &MINICPM5] {
        for (limit, kept) in [(400, 100), (3072, 512)] {
            let asked = CompletionRequest { max_tokens: limit, ..request(&[("user", "How many?")], &thinking_on) };
            let answer = Host::new(tokenizer).reply_with(asked, &format!("<think>\n{}", "It may be two. ".repeat(900)));
            assert_eq!(answer.finish, FINISH_LENGTH);
            let (thought, after) = answer.text.split_once(CLOSING).expect("the thinking was closed");
            assert!(thought.starts_with("<think>") && !after.contains(CLOSING), "{after}");
            let used = tokenizer.encode(thought, false).len() + tokenizer.encode(CLOSING, false).len();
            assert!((limit - kept).abs_diff(used) <= 2, "{used} tokens of {limit} before the answer");
        }
    }
}

#[test]
fn thinking_that_ends_in_time_is_left_alone() {
    let thinking_on = THINKING_OFF.replace("false", "true");
    let reply = format!("<think>\nTwo or three. Two.\n</think>\n\n{}", body(20));
    let limit = QWEN3.encode(&reply, false).len() + 1;
    let asked = CompletionRequest { max_tokens: limit, ..request(&[("user", "How many?")], &thinking_on) };
    let answer = Host::new(&QWEN3).reply_with(asked, &reply);
    assert_eq!(answer, Answer { text: reply, finish: FINISH_STOP.to_string() });
}

#[test]
fn closed_thinking_fits_the_grammar_of_a_json_answer() {
    let fields = format!(r#"{},"response_format":{{"type":"json_object"}}"#, THINKING_OFF.replace("false", "true"));
    let asked = request(&[("user", "How many?")], &fields);
    let grammar = asked.chat.grammar.as_ref().expect("grammar");
    let mut constraint = GrammarCache::default().constrain(grammar, &QWEN3, true).expect("constraint");
    let tokens = [vec![QWEN3.token_id("<think>").expect("open")], QWEN3.encode("\nTwo", false), QWEN3.encode(CLOSING, false)];
    assert!(tokens.concat().into_iter().all(|token| constraint.accept(token).expect("grammar")));
    assert!(constraint.accept(QWEN3.encode("{", false)[0]).expect("grammar"));
}

#[test]
fn an_answer_ends_before_a_stop_text() {
    let ask = |stop: &str| request(&[("user", "Count.")], &format!(r#","stop":{stop}{THINKING_OFF}"#));
    let answer = Host::new(&QWEN3).reply_with(ask(r#"["END","four"]"#), "one two three four five END six");
    assert_eq!(answer, Answer { text: "one two three ".to_string(), finish: FINISH_STOP.to_string() });
    let whole = Host::new(&QWEN3).reply_with(ask(r#""END""#), "one EN two EN");
    assert_eq!(whole, Answer { text: "one EN two EN".to_string(), finish: FINISH_STOP.to_string() });
}
