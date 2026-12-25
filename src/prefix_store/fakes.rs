use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::process::Command;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime};

use crate::cuda::failure::Failure;
use crate::error::{Result, TandemError};
use crate::kv_cache::{BlockId, KV_BLOCK_SIZE, KvConfig, PagedKvManager};
use crate::model::dflash::DraftBlock;
use crate::model::forward::{BatchRow, RowOutput};
use crate::prefix_store::buffers::BufferPool;
use crate::prefix_store::disk::{ReadOutcome, SegmentDisk, read_segment};
use crate::prefix_store::format::StoreKey;
use crate::prefix_store::index::{SegmentIndex, SegmentPlan};
use crate::prefix_store::private_file::OwnerOnly;
use crate::prefix_store::{KvBlockIo, PromptKeeper, SegmentWindow};
use crate::sampler::Sampler;
use crate::scheduler::{AdmissionConfig, BatcherConfig, ContinuousBatcher};
use crate::server::chat::ChatOptions;
use crate::server::engine_loop::{LoopConfig, ServeLoop, StepEngine};
use crate::server::http::{CompletionRequest, EngineCommand, RejectInfo, StreamEvent};
use crate::server::parse_completion_request;
use crate::tensor::DType;
use crate::tokenizer::{PreTokenizerStyle, TokenType, Tokenizer, TokenizerKind};

pub const VOCAB: usize = 512;
const DRAFT_TOKENS: usize = 3;
const JSON_PIECES: [&str; 8] = ["</s>", "[", "]", ",", ",\u{2581}", "\u{2581}", "true", "false"];
pub const BLOCK_BYTES: usize = KV_BLOCK_SIZE * 4;
pub const KEY: StoreKey = StoreKey {
    model_bytes: 1,
    model_modified: 2,
    model_content: 3,
    program: 5,
    kv_dtype: 6,
    layers: 7,
    gpu_layers: 8,
    kv_values_per_token: 9,
    block_bytes: BLOCK_BYTES as u64,
    drafter_bytes: 0,
    drafter_modified: 0,
    drafter_content: 0,
};
const MAX_CONTEXT: usize = 2048;
const UNWRITTEN: u32 = u32::MAX;

pub struct Folder(pub PathBuf);

impl Folder {
    pub fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("tandem_keeper_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create folder");
        Self(path)
    }

    pub fn files(&self) -> Vec<PathBuf> {
        let all = fs::read_dir(&self.0).expect("list").map(|entry| entry.expect("entry").path());
        all.filter(|path| path.extension().is_some_and(|kind| kind == "kv")).collect()
    }

    pub fn bytes(&self) -> u64 {
        self.files().iter().map(|path| fs::metadata(path).expect("metadata").len()).sum()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(windows)]
pub struct ReadOnly(PathBuf);

#[cfg(windows)]
impl ReadOnly {
    pub fn new(dir: &Path) -> Self {
        let this = Self(dir.to_path_buf());
        this.icacls(&["/deny", "*S-1-1-0:(WD,AD,DC)"]);
        this
    }

    fn icacls(&self, change: &[&str]) {
        let status = Command::new("icacls").arg(&self.0).args(change).arg("/q").output().expect("run icacls").status;
        assert!(status.success(), "icacls {change:?}");
    }
}

#[cfg(windows)]
impl Drop for ReadOnly {
    fn drop(&mut self) {
        self.icacls(&["/remove:d", "*S-1-1-0"]);
    }
}

#[derive(Default)]
struct DiskState {
    stuck: bool,
    delay: Duration,
    started: usize,
}

#[derive(Clone, Default)]
pub struct FakeDisk(Arc<(Mutex<DiskState>, Condvar)>);

impl FakeDisk {
    pub fn set_stuck(&self, stuck: bool) {
        self.0.0.lock().expect("disk state").stuck = stuck;
        self.0.1.notify_all();
    }

    pub fn set_delay(&self, delay: Duration) {
        self.0.0.lock().expect("disk state").delay = delay;
    }

    pub fn reads_started(&self) -> usize {
        self.0.0.lock().expect("disk state").started
    }

    fn read(&self, plan: &SegmentPlan, used: SystemTime, buffer: &mut [u8]) -> ReadOutcome {
        let mut state = self.0.0.lock().expect("disk state");
        state.started += 1;
        let delay = state.delay;
        drop(self.0.1.wait_while(state, |state| state.stuck).expect("disk state"));
        std::thread::sleep(delay);
        read_segment(plan, used, buffer)
    }
}

pub struct HeapBuffers {
    free: Vec<Vec<u8>>,
    count: usize,
}

impl HeapBuffers {
    pub fn new(count: usize, bytes: usize) -> Self {
        Self { free: vec![vec![0; bytes]; count], count }
    }
}

impl BufferPool for HeapBuffers {
    type Buffer = Vec<u8>;

    fn take(&mut self) -> Option<Vec<u8>> {
        self.free.pop()
    }

    fn give_back(&mut self, buffer: Vec<u8>) {
        self.free.push(buffer);
    }

    fn lent(&self) -> usize {
        self.count - self.free.len()
    }

    fn slot_count(&self) -> usize {
        self.count
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Work {
    Forward,
    Sample,
    Draft,
    Save,
}

#[derive(Clone, Copy)]
struct Fault {
    work: Work,
    code: i32,
    after: usize,
}

pub struct FakeEngine {
    fault: Cell<Option<Fault>>,
    failure: Failure,
    tokenizer: Tokenizer,
    kv: PagedKvManager,
    cells: Vec<[u32; KV_BLOCK_SIZE]>,
    draft_cells: Vec<[u32; KV_BLOCK_SIZE]>,
    next: Vec<u32>,
    has_drafter: bool,
    pub drafted_blocks: usize,
    pub delay: Duration,
    pub visits: usize,
}

fn piece(token: u32) -> String {
    format!("<|{token}|>")
}

pub fn text_of(tokens: &[u32]) -> String {
    tokens.iter().map(|&token| piece(token)).collect()
}

fn extend(digest: u64, token: u32) -> u64 {
    (digest ^ u64::from(token)).wrapping_mul(0x0000_0100_0000_01b3)
}

fn token_of(digest: u64) -> u32 {
    ((digest >> 32) % VOCAB as u64) as u32
}

fn cell_of(digest: u64, token: u32) -> u32 {
    token_of(digest) * VOCAB as u32 + token
}

impl FakeEngine {
    fn new(blocks: usize, has_drafter: bool) -> Self {
        let config = KvConfig { num_layers: 2, num_kv_heads: 2, head_dim: 64, dtype: DType::F16 };
        let mut token_types = vec![TokenType::UserDefined; VOCAB];
        token_types.push(TokenType::Control);
        token_types.resize(VOCAB + JSON_PIECES.len(), TokenType::Normal);
        let tokenizer = Tokenizer::from_parts(
            TokenizerKind::SentencePiece,
            PreTokenizerStyle::Qwen2,
            (0..VOCAB as u32).map(piece).chain(JSON_PIECES.map(str::to_string)).collect(),
            Vec::new(),
            Vec::new(),
            token_types,
            None,
            Some(VOCAB as u32),
            None,
            false,
            false,
            None,
        );
        Self {
            fault: Cell::new(None),
            failure: Failure::default(),
            tokenizer: tokenizer.expect("fake vocabulary"),
            kv: PagedKvManager::new(config, blocks).expect("kv"),
            cells: vec![[UNWRITTEN; KV_BLOCK_SIZE]; blocks],
            draft_cells: vec![[UNWRITTEN; KV_BLOCK_SIZE]; blocks],
            next: Vec::new(),
            has_drafter,
            drafted_blocks: 0,
            delay: Duration::ZERO,
            visits: 0,
        }
    }

    pub fn break_at(&mut self, work: Work, code: i32, after: usize) {
        self.fault.set(Some(Fault { work, code, after }));
    }

    fn attempt(&self, work: Work) -> Result<()> {
        let is_dead = self.failure.cause().is_some();
        let Some(fault) = self.fault.get().filter(|fault| fault.work == work || is_dead) else {
            return Ok(());
        };
        if fault.after > 0 {
            self.fault.set(Some(Fault { after: fault.after - 1, ..fault }));
            return Ok(());
        }
        let (name, description) = ("CUDA_ERROR".to_string(), "injected".to_string());
        let error = TandemError::CudaDriver { call: "cuLaunchKernel", code: fault.code, name, description };
        self.failure.note(&error);
        if self.failure.cause().is_none() {
            self.fault.set(None);
        }
        Err(error)
    }

    fn digest(&self, cells: &[[u32; KV_BLOCK_SIZE]], seq: u64, tokens: usize) -> Result<u64> {
        let table = self.kv.block_table(seq).expect("a running sequence has blocks");
        (0..tokens).try_fold(0xcbf2_9ce4_8422_2325u64, |digest, at| {
            match cells[table[at / KV_BLOCK_SIZE].0 as usize][at % KV_BLOCK_SIZE] {
                UNWRITTEN => {
                    Err(TandemError::invalid_input("FakeEngine", format!("position {at} was never written")))
                }
                token => Ok(extend(digest, token)),
            }
        })
    }

    fn planes(&self) -> usize {
        1 + usize::from(self.has_drafter)
    }

    fn next_token(&self, row: &BatchRow) -> Result<u32> {
        self.digest(&self.cells, row.seq, row.pos + 1).map(token_of)
    }
}

impl StepEngine for FakeEngine {
    fn forward_rows(&mut self, rows: &[BatchRow]) -> Result<()> {
        std::thread::sleep(self.delay);
        self.attempt(Work::Forward)?;
        for row in rows {
            let table = self.kv.block_table(row.seq).expect("a running sequence has blocks");
            let block = table[row.pos / KV_BLOCK_SIZE].0 as usize;
            let cell = cell_of(self.digest(&self.cells, row.seq, row.pos)?, row.token);
            self.cells[block][row.pos % KV_BLOCK_SIZE] = cell;
            self.draft_cells[block][row.pos % KV_BLOCK_SIZE] = cell;
        }
        let outputs = rows.iter().filter(|row| row.output != RowOutput::Nothing);
        self.next = outputs.map(|row| self.next_token(row)).collect::<Result<_>>()?;
        Ok(())
    }

    fn sample_row(&self, index: usize, sampler: &mut Sampler, history: &[u32]) -> Result<u32> {
        self.attempt(Work::Sample)?;
        let next = self.next[index];
        if sampler.constraint().is_none() {
            return Ok(next);
        }
        let score = |token| (extend(u64::from(next), token) % 1009) as f32;
        let logits: Vec<f32> = (0..self.vocab_size() as u32).map(score).collect();
        sampler.sample(&logits, history)
    }

    fn kv(&self) -> &PagedKvManager {
        &self.kv
    }

    fn kv_mut(&mut self) -> &mut PagedKvManager {
        self.visits += 1;
        &mut self.kv
    }

    fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    fn vocab_size(&self) -> usize {
        VOCAB + JSON_PIECES.len()
    }

    fn has_drafter(&self) -> bool {
        self.has_drafter
    }

    fn draft_block(&mut self, seq: u64, token: u32, pos: usize) -> Result<Option<DraftBlock>> {
        self.drafted_blocks += 1;
        self.attempt(Work::Draft)?;
        let mut digest = self.digest(&self.draft_cells, seq, pos)?;
        if digest != self.digest(&self.cells, seq, pos)? {
            return Err(TandemError::invalid_input("FakeEngine", "the drafter holds another prompt"));
        }
        let mut last = token;
        let tokens = std::iter::repeat_with(|| {
            digest = extend(digest, cell_of(digest, last));
            last = token_of(digest);
            last
        });
        Ok(Some(DraftBlock { tokens: tokens.take(DRAFT_TOKENS).collect(), chances: vec![0.9; DRAFT_TOKENS] }))
    }

    fn block_io(&mut self) -> Option<&mut dyn KvBlockIo> {
        Some(self)
    }

    fn failure(&self) -> Option<&str> {
        self.failure.cause()
    }
}

impl KvBlockIo for FakeEngine {
    fn block_bytes(&self) -> usize {
        self.planes() * BLOCK_BYTES
    }

    fn copy_out(&mut self, window: SegmentWindow, blocks: &[BlockId], payload: &mut [u8]) -> Result<()> {
        self.attempt(Work::Save)?;
        let (cells, _) = payload.as_chunks_mut::<4>();
        for (plane, held) in [&self.cells, &self.draft_cells].into_iter().take(self.planes()).enumerate() {
            let first = plane * window.segment_blocks + window.first;
            for (block, out) in blocks.iter().zip(cells[first * KV_BLOCK_SIZE..].chunks_mut(KV_BLOCK_SIZE)) {
                let tokens = held[block.0 as usize];
                out.iter_mut().zip(tokens).for_each(|(out, token)| *out = token.to_le_bytes());
            }
        }
        Ok(())
    }

    fn copy_in(&mut self, window: SegmentWindow, blocks: &[BlockId], payload: &[u8]) -> Result<()> {
        let (cells, _) = payload.as_chunks::<4>();
        let planes = self.planes();
        for (plane, held) in [&mut self.cells, &mut self.draft_cells].into_iter().take(planes).enumerate() {
            let first = plane * window.segment_blocks + window.first;
            for (block, tokens) in blocks.iter().zip(cells[first * KV_BLOCK_SIZE..].chunks(KV_BLOCK_SIZE)) {
                held[block.0 as usize] = std::array::from_fn(|i| u32::from_le_bytes(tokens[i]));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Setup {
    pub kv_blocks: usize,
    pub segment_blocks: usize,
    pub limit_bytes: u64,
    pub deadline_ms: u64,
    pub max_batch: usize,
    pub max_queue: usize,
    pub drafter: u64,
}

impl Setup {
    fn key(&self) -> StoreKey {
        let planes = 1 + u64::from(self.drafter > 0);
        StoreKey { drafter_content: self.drafter, block_bytes: planes * KEY.block_bytes, ..KEY }
    }
}

pub const PLAIN: Setup = Setup {
    kv_blocks: 1024,
    segment_blocks: 8,
    limit_bytes: 1 << 30,
    deadline_ms: 60_000,
    max_batch: 8,
    max_queue: 32,
    drafter: 0,
};

pub type FakeKeeper = PromptKeeper<EngineCommand, HeapBuffers>;

pub struct Host {
    pub serve: ServeLoop<FakeEngine, FakeKeeper>,
    pub commands: Sender<EngineCommand>,
    pub inbox: Receiver<EngineCommand>,
    pub disk: FakeDisk,
}

pub fn keeper(dir: &Path, setup: Setup, disk: &FakeDisk) -> FakeKeeper {
    let disk = disk.clone();
    let owner = OwnerOnly::current_user().expect("user");
    let read = move |plan: &SegmentPlan, used: SystemTime, buffer: &mut [u8]| disk.read(plan, used, buffer);
    let key = setup.key();
    PromptKeeper::with_parts(
        SegmentDisk::start_with(owner, 4, read).expect("disk threads"),
        HeapBuffers::new(4, setup.segment_blocks * key.block_bytes as usize),
        SegmentIndex::scan(dir, key, setup.limit_bytes).expect("scan"),
        key,
        setup.segment_blocks,
    )
}

pub fn serve_loop(setup: Setup) -> ServeLoop<FakeEngine> {
    let batcher = ContinuousBatcher::new(BatcherConfig {
        max_batch_size: setup.max_batch,
        max_context: MAX_CONTEXT,
        admission: AdmissionConfig {
            max_queue_depth: setup.max_queue,
            default_deadline_ms: setup.deadline_ms,
            initial_prefill_ms_per_tok: 0.001,
            initial_tpot_ms: 0.001,
            ..AdmissionConfig::default()
        },
        ..BatcherConfig::default()
    });
    let config =
        LoopConfig { max_context: MAX_CONTEXT, default_deadline_ms: setup.deadline_ms, ..LoopConfig::default() };
    ServeLoop::new(FakeEngine::new(setup.kv_blocks, setup.drafter > 0), batcher.expect("batcher"), config)
}

pub fn request(prompt: &[u32], max_tokens: usize) -> CompletionRequest {
    CompletionRequest {
        model: String::new(),
        messages: Vec::new(),
        prompt: Some(text_of(prompt)),
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: Some(1),
        stream: true,
        deadline_ms: None,
        chat: ChatOptions::default(),
    }
}

pub fn request_with_schema(prompt: &[u32], max_tokens: usize, schema: &str) -> CompletionRequest {
    let format = format!(r#"{{"type":"json_schema","json_schema":{{"name":"n","schema":{schema}}}}}"#);
    let body = format!(r#"{{"prompt":"p","response_format":{format}}}"#);
    let chat = parse_completion_request(&body, 1000).expect("request").chat;
    CompletionRequest { chat, ..request(prompt, max_tokens) }
}

impl Host {
    pub fn start(folder: &Folder, setup: Setup) -> Self {
        let disk = FakeDisk::default();
        let serve = serve_loop(setup).with_keeper(Some(keeper(&folder.0, setup, &disk)));
        let (commands, inbox) = channel();
        Self { serve, commands, inbox, disk }
    }

    pub fn submit(&self, request: CompletionRequest) -> Client {
        let (events_tx, events) = channel();
        let (reply_tx, reply) = channel();
        self.commands.send(EngineCommand::Submit { request, events_tx, reply_tx }).expect("send");
        Client { events, reply, tokens: Vec::new(), text: String::new(), replied: None, finish: None }
    }

    pub fn turn(&mut self) {
        self.serve.drain_commands(&self.inbox);
        self.serve.tend_saved_prompts();
        self.serve.step();
    }

    pub fn turn_until(&mut self, limit: Duration, mut done: impl FnMut(&Self) -> bool) -> bool {
        let started = Instant::now();
        while !done(self) {
            if started.elapsed() > limit {
                return false;
            }
            self.turn();
        }
        true
    }

    pub fn finish(&mut self, client: &mut Client) {
        assert!(self.turn_until(Duration::from_secs(20), |_| client.poll().is_finished()), "no answer in time");
        assert_eq!(client.finish.as_deref(), Some("length"));
    }

    pub fn ask(&mut self, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
        let mut client = self.submit(request(prompt, max_tokens));
        self.finish(&mut client);
        client.tokens
    }

    pub fn settle(&mut self) {
        let settled = |host: &Self| host.keeper().is_settled();
        assert!(self.turn_until(Duration::from_secs(20), settled), "the store never settled");
    }

    pub fn keeper(&self) -> &FakeKeeper {
        self.serve.keeper().expect("keeper")
    }

    pub fn restored(&self) -> u64 {
        self.keeper().counters().restored_blocks
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.disk.set_delay(Duration::ZERO);
        self.disk.set_stuck(false);
    }
}

pub struct Client {
    events: Receiver<StreamEvent>,
    reply: Receiver<std::result::Result<u64, RejectInfo>>,
    pub tokens: Vec<u32>,
    pub text: String,
    pub replied: Option<std::result::Result<u64, RejectInfo>>,
    pub finish: Option<String>,
}

impl Client {
    pub fn poll(&mut self) -> &mut Self {
        if let Ok(reply) = self.reply.try_recv() {
            self.replied = Some(reply);
        }
        while let Ok(event) = self.events.try_recv() {
            match event {
                StreamEvent::Token { token_id, text, .. } => {
                    self.tokens.push(token_id);
                    self.text.push_str(&text);
                }
                StreamEvent::Invalid { reason } => self.finish = Some(reason),
                StreamEvent::Error { message } => self.finish = self.finish.take().or(Some(message)),
                StreamEvent::Done { finish_reason, .. } => {
                    self.finish.get_or_insert_with(|| finish_reason.to_string());
                }
                other => panic!("unexpected event {other:?}"),
            }
        }
        self
    }

    pub fn is_finished(&self) -> bool {
        self.finish.is_some() || self.is_refused()
    }

    pub fn is_refused(&self) -> bool {
        matches!(self.replied, Some(Err(_)))
    }
}

pub fn prompt(salt: u32, blocks: usize) -> Vec<u32> {
    let token = |i: u32| i.wrapping_mul(31).wrapping_add(salt * 97) % VOCAB as u32;
    std::iter::once(salt).chain((1..=(blocks * KV_BLOCK_SIZE) as u32).map(token)).collect()
}
