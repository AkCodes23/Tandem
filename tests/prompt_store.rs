use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{RwLock, RwLockReadGuard, mpsc};
use std::time::{Duration, Instant};

use tandem::model::KvDType;
use tandem::model::dflash::{DraftFile, DraftModel};
use tandem::prefix_store::{
    KvBlockIo, ModelFingerprints, Opened, PromptKeeper, SegmentWindow, StoreOptions, store_key,
};
use tandem::scheduler::{AdmissionConfig, BatcherConfig, ContinuousBatcher};
use tandem::server::chat::ChatOptions;
use tandem::server::{CompletionRequest, EngineCommand, LoopConfig, ServeLoop, StreamEvent};
use tandem::{BlockId, CudaContext, DeviceOrdinal, InferenceEngine, LoadedModel};

mod common;

const MODEL: &str = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf";
const CTX: usize = 4096;
const LIMIT: Duration = Duration::from_secs(60);
const ROOMY: u64 = 1 << 30;
static CARD: RwLock<()> = RwLock::new(());

#[derive(Clone, Copy)]
struct Setup {
    model: &'static str,
    draft_model: Option<&'static str>,
    kv_dtype: KvDType,
    gpu_layers: Option<usize>,
    limit_bytes: u64,
}

const PLAIN: Setup =
    Setup { model: MODEL, draft_model: None, kv_dtype: KvDType::F16, gpu_layers: None, limit_bytes: ROOMY };
const WITH_DRAFTER: Setup = Setup {
    model: "models/qwen3-8b/Qwen3-8B-Q4_K_M.gguf",
    draft_model: Some("models/qwen3-8b-dflash2/qwen3-8b-dflash2-Q4_K_M.gguf"),
    ..PLAIN
};

fn share_card() -> RwLockReadGuard<'static, ()> {
    CARD.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn engine_for(setup: Setup) -> (CudaContext, InferenceEngine) {
    for path in [Some(setup.model), setup.draft_model].into_iter().flatten() {
        assert!(Path::new(path).exists(), "{path} is missing");
    }
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let file = setup.draft_model.map(|path| DraftFile::open(path).expect("draft file"));
    let (kv_dtype, layers) = (setup.kv_dtype, setup.gpu_layers);
    let loaded = LoadedModel::load_beside(&ctx, setup.model, Some(CTX), None, kv_dtype, layers, file.as_ref())
        .expect("load the model");
    let drafter = file.map(|file| DraftModel::load(&ctx, &file, &loaded).expect("load the draft model"));
    let engine = InferenceEngine::with_drafter(ctx.clone(), loaded, drafter, 0).expect("engine");
    (ctx, engine)
}

struct Host {
    serve: ServeLoop<InferenceEngine, PromptKeeper<EngineCommand>>,
    commands: mpsc::Sender<EngineCommand>,
    inbox: mpsc::Receiver<EngineCommand>,
}

impl Host {
    fn start(dir: &Path, setup: Setup) -> Self {
        let (ctx, engine) = engine_for(setup);
        let files = ModelFingerprints::of(Path::new(setup.model), setup.draft_model.map(Path::new));
        let key = store_key(files.expect("model fingerprints"), &engine).expect("program fingerprint");
        let options = StoreOptions { dir: dir.to_path_buf(), limit_bytes: setup.limit_bytes };
        let keeper = match PromptKeeper::open(&ctx, &options, key).expect("open the store") {
            Opened::Ready(keeper) => keeper,
            Opened::Off(reason) => panic!("the store is off: {reason}"),
        };
        let config = LoopConfig { max_context: CTX, default_deadline_ms: 120_000, ..LoopConfig::default() };
        let batcher = ContinuousBatcher::new(BatcherConfig {
            max_batch_size: 4,
            max_context: CTX,
            admission: AdmissionConfig { default_deadline_ms: 120_000, ..AdmissionConfig::default() },
            ..BatcherConfig::default()
        });
        let serve = ServeLoop::new(engine, batcher.expect("batcher"), config).with_keeper(Some(keeper));
        let (commands, inbox) = mpsc::channel();
        Self { serve, commands, inbox }
    }

    fn submit(&self, prompt: &str, max_tokens: usize) -> Client {
        let (events_tx, events) = mpsc::channel();
        let (reply_tx, reply) = mpsc::channel();
        let request = CompletionRequest {
            model: String::new(),
            messages: Vec::new(),
            prompt: Some(prompt.to_string()),
            max_tokens,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: Some(1),
            stream: true,
            deadline_ms: None,
            chat: ChatOptions::default(),
        };
        self.commands.send(EngineCommand::Submit { request, events_tx, reply_tx }).expect("send");
        Client { events, reply, tokens: Vec::new(), text: String::new(), admitted: false, done: false }
    }

    fn turn(&mut self) {
        self.serve.drain_commands(&self.inbox);
        self.serve.tend_saved_prompts();
        self.serve.step();
    }

    fn ask(&mut self, prompt: &str, max_tokens: usize) -> Client {
        let mut client = self.submit(prompt, max_tokens);
        let started = Instant::now();
        while !client.poll() {
            assert!(started.elapsed() < LIMIT, "no answer in time");
            self.turn();
        }
        client
    }

    fn settle(&mut self) {
        let started = Instant::now();
        while !self.serve.keeper().expect("keeper").is_settled() {
            assert!(started.elapsed() < LIMIT, "the store never settled");
            self.turn();
        }
    }

    fn restored(&self) -> u64 {
        self.serve.keeper().expect("keeper").counters().restored_blocks
    }

    fn refused(&self) -> u64 {
        self.serve.keeper().expect("keeper").counters().refused_files
    }
}

struct Client {
    events: mpsc::Receiver<StreamEvent>,
    reply: mpsc::Receiver<Result<u64, tandem::server::RejectInfo>>,
    tokens: Vec<u32>,
    text: String,
    admitted: bool,
    done: bool,
}

impl Client {
    fn poll(&mut self) -> bool {
        match self.reply.try_recv() {
            Ok(Err(rejected)) => panic!("the request was rejected: {rejected:?}"),
            Ok(Ok(_)) => self.admitted = true,
            Err(_) => {}
        }
        while let Ok(event) = self.events.try_recv() {
            match event {
                StreamEvent::Token { text, token_id, .. } => {
                    self.tokens.push(token_id);
                    self.text.push_str(&text);
                }
                StreamEvent::Done { .. } => self.done = true,
                other => panic!("unexpected event {other:?}"),
            }
        }
        self.done
    }
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("tandem_prompts_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        Self(path)
    }

    fn files(&self) -> Vec<PathBuf> {
        let all = fs::read_dir(&self.0).expect("list").map(|entry| entry.expect("entry").path());
        all.filter(|path| path.extension().is_some_and(|kind| kind == "kv")).collect()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn story(topic: &str, lines: usize) -> String {
    let line = |i: usize| format!("Line {i} of the {topic} log says that crate {} went to dock {}.\n", i * 37 % 911, i % 7);
    (0..lines).map(line).collect::<String>() + "Summary of the log:"
}

#[test]
fn a_restarted_server_gives_the_same_answers_without_reading_the_prompt_again() {
    let _card = share_card();
    let folder = Folder::new("restart");
    let first_prompt = story("harbour", 90);
    let (first, second_prompt, second) = {
        let mut host = Host::start(&folder.0, PLAIN);
        let answer = host.ask(&first_prompt, 40);
        let first = host.ask(&first_prompt, 40);
        assert_eq!(first.tokens, answer.tokens, "a memory hit and a fresh read agree on this prompt");
        let second_prompt = format!("{first_prompt}{} Next, list the docks:", first.text);
        host.ask(&second_prompt, 40);
        let second = host.ask(&second_prompt, 40);
        host.settle();
        assert_eq!((host.restored(), host.refused()), (0, 0));
        (first, second_prompt, second)
    };

    let mut host = Host::start(&folder.0, PLAIN);
    let restored_second = host.ask(&second_prompt, 40);
    let blocks = host.restored();
    let read_rows = host.serve.counters().prefill_rows;
    let restored_first = host.ask(&first_prompt, 40);

    assert_eq!(restored_second.tokens, second.tokens);
    assert_eq!(restored_first.tokens, first.tokens);
    assert!(blocks >= 100, "restored only {blocks} blocks");
    assert!(read_rows <= 32, "read {read_rows} prompt tokens again");
    assert_eq!(host.refused(), 0);
}

#[test]
fn damaged_and_cut_files_are_ignored_and_the_answer_stays_right() {
    let _card = share_card();
    let folder = Folder::new("damaged");
    let prompt = story("railway", 90);
    let expected = {
        let mut host = Host::start(&folder.0, PLAIN);
        host.ask(&prompt, 24);
        let expected = host.ask(&prompt, 24);
        host.settle();
        expected
    };
    let saved = folder.files();
    let originals: Vec<Vec<u8>> = saved.iter().map(|path| fs::read(path).expect("read")).collect();
    assert!(!saved.is_empty());

    for damage in ["flip", "cut"] {
        for (path, original) in saved.iter().zip(&originals) {
            let mut bytes = original.clone();
            match damage {
                "flip" => bytes[original.len() * 2 / 3] ^= 1,
                _ => bytes.truncate(original.len() / 2),
            }
            fs::write(path, bytes).expect("damage");
        }
        let mut host = Host::start(&folder.0, PLAIN);
        let answer = host.ask(&prompt, 24);
        assert_eq!(answer.tokens, expected.tokens, "{damage}");
        assert_eq!(host.restored(), 0, "{damage}");
        host.settle();
        assert_eq!(host.ask(&prompt, 24).tokens, expected.tokens, "{damage}");
    }

    let mut host = Host::start(&folder.0, PLAIN);
    assert_eq!(host.ask(&prompt, 24).tokens, expected.tokens);
    assert!(host.restored() > 0, "the prompt was saved again after the damage");
}

#[test]
fn prompts_saved_by_another_configuration_are_never_restored() {
    let _card = share_card();
    let folder = Folder::new("config");
    let prompt = story("orchard", 60);
    {
        let mut host = Host::start(&folder.0, PLAIN);
        host.ask(&prompt, 8);
        host.settle();
    }
    let saved = folder.files().len();
    assert!(saved > 0);

    for other in [Setup { kv_dtype: KvDType::Q8_0, ..PLAIN }, Setup { gpu_layers: Some(12), ..PLAIN }] {
        let mut host = Host::start(&folder.0, other);
        host.ask(&prompt, 40);
        assert_eq!(host.restored(), 0);
        let reused = host.ask(&prompt, 40);
        host.settle();
        drop(host);
        let mut host = Host::start(&folder.0, other);
        assert_eq!(host.ask(&prompt, 40).tokens, reused.tokens);
        assert!(host.restored() > 0, "each configuration restores its own prompts");
    }
    assert!(folder.files().len() > saved);
}

#[test]
fn the_folder_stays_under_its_size_limit() {
    let _card = share_card();
    let folder = Folder::new("limit");
    let limit_bytes = 40 << 20;
    let mut host = Host::start(&folder.0, Setup { limit_bytes, ..PLAIN });
    for topic in ["alpha", "bravo", "charlie", "delta", "echo"] {
        host.ask(&story(topic, 60), 4);
        host.settle();
        let used: u64 = folder.files().iter().map(|path| fs::metadata(path).expect("size").len()).sum();
        assert!(used > 0 && used <= limit_bytes, "{used} bytes after {topic}");
        assert_eq!(used, host.serve.keeper().expect("keeper").stored_bytes());
    }
    drop(host);

    let mut host = Host::start(&folder.0, Setup { limit_bytes, ..PLAIN });
    host.ask(&story("echo", 60), 4);
    assert!(host.restored() > 0, "the newest prompt survives");
    host.ask(&story("alpha", 60), 4);
    assert_eq!(host.refused(), 0);
}

#[derive(Debug, PartialEq)]
struct Overlap {
    busy: Vec<u32>,
    saved: Vec<u32>,
    joined_after: usize,
}

fn overlap(host: &mut Host, busy_prompt: &str, saved_prompt: &str, start_after: usize) -> (Overlap, usize) {
    let mut busy = host.submit(busy_prompt, 120);
    while busy.tokens.len() < start_after {
        host.turn();
        busy.poll();
    }
    let mut saved = host.submit(saved_prompt, 16);
    let (mut joined_after, mut quiet_turns, mut longest_quiet) = (0, 0, 0);
    while !(saved.poll() & busy.poll()) {
        let before = busy.tokens.len();
        if !saved.admitted {
            joined_after = before;
        }
        host.turn();
        busy.poll();
        quiet_turns = if busy.tokens.len() > before || busy.done { 0 } else { quiet_turns + 1 };
        longest_quiet = longest_quiet.max(quiet_turns);
    }
    (Overlap { busy: busy.tokens, saved: saved.tokens, joined_after }, longest_quiet)
}

#[test]
fn a_restore_does_not_hold_up_or_change_a_request_that_is_already_answering() {
    let _card = share_card();
    let folder = Folder::new("shared");
    let (saved_prompt, busy_prompt) = (story("quarry", 140), story("market", 10));
    {
        let mut host = Host::start(&folder.0, PLAIN);
        host.ask(&saved_prompt, 16);
        host.ask(&busy_prompt, 120);
        host.settle();
    }

    let mut host = Host::start(&folder.0, PLAIN);
    let (restored, longest_quiet) = overlap(&mut host, &busy_prompt, &saved_prompt, 10);
    let restored_blocks = host.restored();
    host.settle();
    let (from_memory, _) = overlap(&mut host, &busy_prompt, &saved_prompt, restored.joined_after);

    assert!(restored_blocks > 0);
    assert_eq!(host.restored(), restored_blocks, "the second round is served from memory");
    assert!(longest_quiet <= 1, "the first request waited {longest_quiet} steps");
    assert_eq!(restored, from_memory);
}

#[test]
fn a_restored_prompt_keeps_its_answer_and_its_drafts() {
    let _card = CARD.write().unwrap_or_else(|poisoned| poisoned.into_inner());
    let folder = Folder::new("drafter");
    let prompt = story("foundry", 90);
    let expected = {
        let mut host = Host::start(&folder.0, WITH_DRAFTER);
        let answers = [host.ask(&prompt, 64).tokens, host.ask(&prompt, 64).tokens];
        host.settle();
        answers
    };
    assert!(!folder.files().is_empty());

    let mut host = Host::start(&folder.0, WITH_DRAFTER);
    let from_disk = host.ask(&prompt, 64).tokens;
    let read_rows = host.serve.counters().prefill_rows;
    let answers = [from_disk, host.ask(&prompt, 64).tokens];

    assert!(host.restored() >= 100, "restored only {} blocks", host.restored());
    assert!(read_rows <= 32, "read {read_rows} prompt tokens again");
    assert_eq!(answers, expected);
    assert!(host.serve.counters().accepted_rows > 0, "the draft model helps with a restored prompt");
    assert_eq!((host.serve.counters().failed_drafts, host.refused()), (0, 0));
}

#[test]
fn kv_blocks_survive_a_copy_to_other_blocks_bit_for_bit() {
    let _card = share_card();
    for setup in [PLAIN, Setup { kv_dtype: KvDType::Q8_0, ..PLAIN }, Setup { gpu_layers: Some(12), ..PLAIN }] {
        check_copies(setup);
    }
}

#[test]
fn blocks_shared_with_a_draft_model_survive_a_copy_bit_for_bit() {
    let _card = CARD.write().unwrap_or_else(|poisoned| poisoned.into_inner());
    check_copies(WITH_DRAFTER);
}

fn check_copies(setup: Setup) {
    let (_ctx, mut engine) = engine_for(setup);
    let block_bytes = engine.block_bytes();
    let mut random = common::Rng::new(0x51AB);
    let payload: Vec<u8> = (0..6 * block_bytes).map(|_| random.next_u8()).collect();
    let source = [9u32, 10, 11, 3, 40, 2].map(BlockId);
    let window = |segment_blocks, first| SegmentWindow { segment_blocks, first };

    engine.copy_in(window(6, 0), &source, &payload).expect("copy in");
    let mut whole = vec![0u8; payload.len()];
    engine.copy_out(window(6, 0), &source, &mut whole).expect("copy out");
    assert!(whole == payload);

    engine.copy_in(window(6, 2), &[20, 21].map(BlockId), &payload).expect("copy two blocks");
    let mut pair = vec![0u8; 2 * block_bytes];
    engine.copy_out(window(2, 0), &[20, 21].map(BlockId), &mut pair).expect("copy out");
    let mut expected = vec![0u8; 2 * block_bytes];
    engine.copy_out(window(2, 0), &source[2..4], &mut expected).expect("copy out");
    assert!(pair == expected);
    assert!(engine.copy_in(window(6, 0), &[BlockId(u32::MAX)], &payload).is_err());
    assert!(engine.copy_out(window(6, 0), &source, &mut whole[1..]).is_err());
}
