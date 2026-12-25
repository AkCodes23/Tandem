mod common;

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, channel};
use std::time::Instant;

use tandem::json::parse_json;
use tandem::kv_cache::KV_BLOCK_SIZE;
use tandem::model::KvDType;
use tandem::model::dflash::{DraftFile, DraftModel};
use tandem::prefix_store::{KvBlockIo, SegmentWindow};
use tandem::scheduler::{AdmissionConfig, BatcherConfig, ContinuousBatcher};
use tandem::server::chat::ChatOptions;
use tandem::server::engine_loop::{LoopConfig, ServeLoop};
use tandem::server::http::{ChatMessage, CompletionRequest, EngineCommand, StreamEvent};
use tandem::server::parse_completion_request;
use tandem::server::prompt::build_prompt_tokens;
use tandem::{
    BatchRow, CudaContext, DeviceOrdinal, DraftConfig, GenerateOptions, InferenceEngine, LoadedModel, RowOutput,
    SamplerConfig, TandemError,
};

static GPU_LOCK: Mutex<()> = Mutex::new(());

const TARGET: &str = "qwen3-8b/Qwen3-8B-Q4_K_M.gguf";
const DRAFTER: &str = "qwen3-8b-dflash2/qwen3-8b-dflash2-Q4_K_M.gguf";
const CONTEXT_TOKENS: usize = 4096;
const REPEATS: usize = 25;
const NEAR_TIE_LOGIT_GAP: f32 = 0.25;
const WHOLE_CARD: usize = 8 << 30;
const SMALL_REMAINDER: usize = 64 << 20;
const DRAFTER_BLOCK_BYTES: usize = 5 * 2 * KV_BLOCK_SIZE * 8 * 128 * 2;

fn model_path(name: &str) -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models").join(name);
    if !common::has_model(&path) {
        return None;
    }
    Some(path)
}

fn load_target() -> Option<InferenceEngine> {
    load_target_with(KvDType::F16)
}

fn load_target_with(kv_dtype: KvDType) -> Option<InferenceEngine> {
    let path = model_path(TARGET)?;
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let model = LoadedModel::load_with_options(&ctx, &path, Some(CONTEXT_TOKENS), Some(WHOLE_CARD), kv_dtype, None).expect("target");
    assert!(!model.is_hybrid(), "the target must be on the GPU in full");
    println!("arena {:.0} MiB, budget {:?}", model.planned_vram_bytes() as f64 / 1048576.0, model.budget);
    Some(InferenceEngine::new(ctx, model).expect("engine"))
}

fn load_pair() -> Option<InferenceEngine> {
    load_pair_with(CONTEXT_TOKENS, KvDType::F16)
}

fn load_pair_with(context_tokens: usize, kv_dtype: KvDType) -> Option<InferenceEngine> {
    let (target, drafter) = (model_path(TARGET)?, model_path(DRAFTER)?);
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let file = DraftFile::open(&drafter).expect("draft file");
    let model = LoadedModel::load_beside(&ctx, &target, Some(context_tokens), None, kv_dtype, None, Some(&file))
        .expect("target");
    let draft = DraftModel::load(&ctx, &file, &model).expect("drafter");
    println!(
        "target {:.0} MiB, drafter {:.0} MiB",
        model.planned_vram_bytes() as f64 / 1048576.0,
        draft.vram_bytes() as f64 / 1048576.0
    );
    Some(InferenceEngine::with_drafter(ctx, model, Some(draft), 0).expect("engine"))
}

fn tasks() -> Vec<(&'static str, String)> {
    let code: String = include_str!("../src/sampler.rs").replace("\r\n", "\n").chars().skip(600).take(3000).collect();
    let notes: String = include_str!("../README.md").chars().take(3500).collect();
    vec![
        ("chat", "Explain how a refrigerator works to a curious teenager, then suggest three simple experiments.".into()),
        ("reason", "A shop sells pens at 3 for $2 and notebooks at $4 each. Dana buys 12 pens and 5 notebooks and pays with a $50 note. Work out the change step by step, then check your answer another way.".into()),
        ("code", "Write a Python class for an LRU cache with get, put and delete, plus unit tests.".into()),
        ("edit", format!("Rename the variable `out` to `penalized` in this code and return the full code.\n```rust\n{code}\n```")),
        ("summary", format!("Summarize these notes in ten bullet points.\n{notes}")),
    ]
}

fn chat_text(user: &str) -> String {
    format!(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{user} /no_think<|im_end|>\n<|im_start|>assistant\n"
    )
}

fn chat_tokens(engine: &InferenceEngine, user: &str) -> Vec<u32> {
    engine.tokenizer().encode(&chat_text(user), false)
}

fn options(prompt: &str, max_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        prompt: prompt.to_string(),
        max_tokens,
        sampler: SamplerConfig::greedy(),
        stop_on_eos: true,
        add_bos: None,
    }
}

#[test]
fn drafted_answers_match_plain_ones_and_take_fewer_passes() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair() else { return };
    for (name, user) in tasks() {
        let options = options(&chat_text(&user), 160);
        let plain = engine.generate(&options).expect("plain");
        let drafted = engine.generate_with(&options, DraftConfig::STANDARD).expect("drafted");
        assert_eq!(engine.active_kv_blocks(), 0, "{name}: KV blocks leaked");
        assert_eq!(plain.draft.drafted, 0);
        assert!(drafted.draft.accepted * 3 > drafted.generated_tokens.len() as u64, "{name}: {:?}", drafted.draft);
        assert_eq!(drafted.generated_tokens, plain.generated_tokens, "drafting changed the answer");
    }
}

#[test]
fn loading_a_drafter_changes_no_answer_in_either_cache_format() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_, user) = &tasks()[2];
    let options = options(&chat_text(user), 128);
    for kv_dtype in [KvDType::F16, KvDType::Q8_0] {
        let Some(mut alone) = load_target_with(kv_dtype) else { return };
        let plain = alone.generate(&options).expect("plain").generated_tokens;
        drop(alone);
        let Some(mut pair) = load_pair_with(CONTEXT_TOKENS, kv_dtype) else { return };
        assert_eq!(pair.kv_dtype(), kv_dtype);
        let drafted = pair.generate_with(&options, DraftConfig::STANDARD).expect("drafted");
        println!("{kv_dtype:?}: {:?}", drafted.draft);
        assert!(drafted.draft.accepted > 0);
        assert_eq!(drafted.generated_tokens, plain, "{kv_dtype:?}");
    }
}

#[test]
fn long_copies_change_no_answer_in_either_cache_format() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let code: String = include_str!("../src/speculative.rs").replace("\r\n", "\n").chars().take(2400).collect();
    let options = options(&chat_text(&format!("Write this code again without any change.\n```rust\n{code}\n```")), 400);
    for kv_dtype in [KvDType::F16, KvDType::Q8_0] {
        let Some(mut pair) = load_pair_with(CONTEXT_TOKENS, kv_dtype) else { return };
        let plain = pair.generate(&options).expect("plain").generated_tokens;
        let drafted = pair.generate_with(&options, DraftConfig::STANDARD).expect("drafted");
        println!("{kv_dtype:?}: {:?}", drafted.draft);
        assert!(drafted.draft.drafted > 15 * drafted.draft.rounds, "no draft was longer than the drafter's own");
        assert_eq!(drafted.generated_tokens, plain, "{kv_dtype:?}");
    }
}

#[test]
fn a_sampled_answer_is_the_same_with_a_drafter() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair() else { return };
    for (seed, (name, user)) in tasks().into_iter().take(3).enumerate() {
        let sampler =
            SamplerConfig { temperature: 0.8, top_k: 40, top_p: 0.95, repeat_penalty: 1.0, seed: 11 + seed as u64 };
        let options = GenerateOptions { sampler, ..options(&chat_text(&user), 160) };
        let plain = engine.generate(&options).expect("plain");
        let drafted = engine.generate_with(&options, DraftConfig::STANDARD).expect("drafted");
        println!("{name} at temperature 0.8: {:?}", drafted.draft);
        assert!(drafted.draft.accepted > 0);
        assert_eq!(drafted.generated_tokens, plain.generated_tokens, "{name}: drafting changed the answer");
    }
}

fn plain_request(prompt: &str) -> CompletionRequest {
    CompletionRequest {
        model: "8b".into(),
        messages: Vec::new(),
        prompt: Some(prompt.to_string()),
        max_tokens: 96,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: None,
        stream: true,
        deadline_ms: None,
        chat: ChatOptions::default(),
    }
}

fn serve_together(serve: &mut ServeLoop<InferenceEngine>, prompts: &[String]) -> Vec<String> {
    serve_requests(serve, prompts.iter().map(|prompt| plain_request(prompt)).collect())
}

fn serve_requests(serve: &mut ServeLoop<InferenceEngine>, requests: Vec<CompletionRequest>) -> Vec<String> {
    let (tx, rx) = channel();
    let mut clients = Vec::new();
    for request in requests {
        let ((events_tx, events), (reply_tx, reply)) = (channel(), channel());
        tx.send(EngineCommand::Submit { request, events_tx, reply_tx }).expect("submit");
        clients.push((events, reply));
    }
    serve.drain_commands(&rx);
    while serve.health().active + serve.health().queued > 0 {
        serve.step();
    }
    let text = |events: &Receiver<StreamEvent>| {
        let pieces = events.try_iter().filter_map(|event| match event {
            StreamEvent::Token { text, .. } => Some(text),
            StreamEvent::Done { .. } => None,
            other => panic!("{other:?}"),
        });
        pieces.collect::<String>()
    };
    clients.iter().map(|(events, _)| text(events)).collect()
}

struct FollowUp {
    prompt: Vec<u32>,
    answer: String,
    prompt_rows: u64,
    accepted: u64,
}

fn follow_up(serve: &mut ServeLoop<InferenceEngine>, user: &str, is_stripped: bool, idle_steps: usize) -> FollowUp {
    let turn = |role: &str, content: &str| ChatMessage::new(role, content);
    let asks = |messages: Vec<ChatMessage>, max_tokens: usize| {
        CompletionRequest { messages, prompt: None, max_tokens, ..plain_request("") }
    };
    serve.engine_mut().kv_mut().flush_cached_blocks();
    let first = turn("user", &format!("{user} /no_think"));
    let reply = serve_requests(serve, vec![asks(vec![first.clone()], 300)]).remove(0);
    let start = serve.counters();
    (0..idle_steps).for_each(|_| serve.step());
    assert_eq!(serve.engine().active_kv_blocks(), 0);
    let sent_back = if is_stripped { reply.replacen("<think>\n\n</think>\n\n", "", 1) } else { reply };
    let next = asks(vec![first, turn("assistant", &sent_back), turn("user", "Shorten it. /no_think")], 128);
    let prompt = build_prompt_tokens(serve.engine().tokenizer(), &next, false).expect("prompt");
    let before = serve.counters();
    println!("{} rows ahead in {} us", before.ahead_rows - start.ahead_rows, before.ahead_us - start.ahead_us);
    let answer = serve_requests(serve, vec![next]).remove(0);
    let after = serve.counters();
    let prompt_rows = after.prefill_rows - before.prefill_rows;
    FollowUp { prompt, answer, prompt_rows, accepted: after.accepted_rows - before.accepted_rows }
}

#[test]
fn a_question_after_an_answer_read_ahead_keeps_its_answer_and_its_drafts() {
    const IDLE_STEPS: usize = 40;
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = load_pair() else { return };
    let mut serve = serve_loop(engine, CONTEXT_TOKENS);
    for (name, user) in tasks().into_iter().take(3) {
        for is_stripped in [true, false] {
            let at_once = follow_up(&mut serve, &user, is_stripped, 0);
            let rested = follow_up(&mut serve, &user, is_stripped, IDLE_STEPS);
            println!(
                "{name}: prompt rows {} and {}, accepted {} and {}",
                at_once.prompt_rows, rested.prompt_rows, at_once.accepted, rested.accepted
            );
            assert_eq!(at_once.prompt, rested.prompt, "{name}");
            assert!(rested.prompt_rows <= 64 && at_once.prompt_rows > 300);
            assert!(rested.accepted * 10 >= at_once.accepted * 8, "{name}: drafts got worse");
            let alone = serve.engine().tokenizer().encode(&at_once.answer, false);
            check_same_or_near_tie_after(serve.engine_mut(), &at_once.prompt, &alone, &rested.answer);
        }
    }
}

#[test]
fn users_served_together_get_the_answers_they_get_alone() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair() else { return };
    let prompts: Vec<String> = tasks().iter().take(4).map(|(_, user)| chat_text(user)).collect();
    let alone: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| engine.generate(&options(prompt, 96)).expect("plain").generated_tokens)
        .collect();
    let mut serve = serve_loop(engine, CONTEXT_TOKENS);
    for users in [2, 4] {
        let together = serve_together(&mut serve, &prompts[..users]);
        println!("{users} users: {:?}", serve.counters());
        assert!(serve.counters().accepted_rows > 0);
        for ((prompt, alone), got) in prompts.iter().zip(&alone).zip(&together) {
            check_same_or_near_tie(serve.engine_mut(), prompt, alone, got);
        }
    }
}

#[test]
fn a_constrained_answer_is_the_same_with_a_drafter() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = load_pair() else { return };
    let schema = r#"{"type":"object","properties":{"steps":{"type":"array","items":{"type":"object","properties":{"title":{"type":"string"},"minutes":{"type":"integer","minimum":1,"maximum":90}},"required":["title","minutes"]},"minItems":4,"maxItems":4}},"required":["steps"]}"#;
    let body = format!(r#"{{"prompt":"p","response_format":{{"type":"json_schema","json_schema":{{"name":"n","schema":{schema}}}}}}}"#);
    let chat = parse_completion_request(&body, 1000).expect("request").chat;
    let prompt = chat_text("Plan how to bake bread in four steps, each with a title and minutes. Answer in JSON.");
    let requests = |temperature: f32| {
        vec![CompletionRequest { chat: chat.clone(), max_tokens: 300, temperature, seed: Some(5), ..plain_request(&prompt) }]
    };
    let mut serve = serve_loop(engine, CONTEXT_TOKENS);
    let drafted = [0.0, 0.8].map(|temperature| serve_requests(&mut serve, requests(temperature)).remove(0));
    let counters = serve.counters();
    println!("constrained with a drafter: {counters:?}");
    assert!(counters.accepted_rows > 0 && counters.failed_drafts == 0);
    let config = LoopConfig { max_context: CONTEXT_TOKENS, default_deadline_ms: 600_000, draft: DraftConfig::OFF, ..LoopConfig::default() };
    drop(serve);
    let mut serve = serve_loop_with(load_pair().expect("pair"), config);
    let plain = [0.0, 0.8].map(|temperature| serve_requests(&mut serve, requests(temperature)).remove(0));
    assert_eq!(serve.counters().drafted_rows, 0);
    assert_eq!(drafted, plain);
    for text in &drafted {
        assert!(parse_json(text).is_ok(), "{text}");
    }
}

fn serve_loop(engine: InferenceEngine, max_context: usize) -> ServeLoop<InferenceEngine> {
    let draft = DraftConfig::STANDARD;
    let config = LoopConfig { max_context, default_deadline_ms: 600_000, draft, ..LoopConfig::default() };
    serve_loop_with(engine, config)
}

fn serve_loop_with(engine: InferenceEngine, config: LoopConfig) -> ServeLoop<InferenceEngine> {
    let batcher = ContinuousBatcher::new(BatcherConfig {
        max_batch_size: 4,
        max_context: config.max_context,
        admission: AdmissionConfig { default_deadline_ms: 600_000, ..AdmissionConfig::default() },
        ..BatcherConfig::default()
    })
    .expect("batcher");
    ServeLoop::new(engine, batcher, config)
}

#[test]
fn a_reused_prefix_and_a_preempted_user_keep_their_answers_and_their_drafts() {
    const SMALL_CONTEXT: usize = 256;
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair_with(SMALL_CONTEXT, KvDType::F16) else { return };
    let story = "Write a short story about a lighthouse keeper who finds a message in a bottle.";
    let users = [tasks()[0].1.clone(), tasks()[1].1.clone(), tasks()[2].1.clone(), story.to_string()];
    let prompts = users.map(|user| chat_text(&user));
    let alone: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| engine.generate(&options(prompt, 96)).expect("plain").generated_tokens)
        .collect();
    let mut serve = serve_loop(engine, SMALL_CONTEXT);

    let mut accepted = Vec::new();
    for _ in 0..2 {
        let before = serve.counters();
        let got = serve_together(&mut serve, &prompts[1..2]);
        check_same_or_near_tie(serve.engine_mut(), &prompts[1], &alone[1], &got[0]);
        let after = serve.counters();
        accepted.push(after.accepted_rows - before.accepted_rows);
        println!("prompt rows {}, accepted {:?}", after.prefill_rows - before.prefill_rows, accepted);
    }
    assert!(serve.health().prefix_hit_rate_pct > 0.0, "{:?}", serve.health());
    assert!(accepted[1] * 10 >= accepted[0] * 8, "drafts got worse after a prefix hit: {accepted:?}");

    let together = serve_together(&mut serve, &prompts);
    assert!(serve.batcher_stats().preemptions > 0, "{:?}", serve.batcher_stats());
    for ((prompt, alone), got) in prompts.iter().zip(&alone).zip(&together) {
        check_same_or_near_tie(serve.engine_mut(), prompt, alone, got);
    }
}

fn check_same_or_near_tie(engine: &mut InferenceEngine, prompt: &str, alone: &[u32], together: &str) {
    let prompt = engine.tokenizer().encode(prompt, false);
    check_same_or_near_tie_after(engine, &prompt, alone, together);
}

fn check_same_or_near_tie_after(engine: &mut InferenceEngine, prompt: &[u32], alone: &[u32], together: &str) {
    let text_of = |engine: &InferenceEngine, tokens: &[u32]| engine.tokenizer().decode(tokens);
    if text_of(engine, alone) == together {
        return;
    }
    let shared = |at: &usize| together.starts_with(&text_of(engine, &alone[..*at]));
    let at = (0..alone.len()).rev().find(shared).expect("an empty answer is shared");
    let rest = &together[text_of(engine, &alone[..at]).len()..];
    let context = [prompt, &alone[..at]].concat();
    let logits = engine.forward_logits_for_tokens(&context).expect("logits");
    let continues = |&token: &u32| {
        let piece = text_of(engine, &[token]);
        token != alone[at] && !piece.is_empty() && rest.starts_with(&piece)
    };
    let other = (0..logits.len() as u32).filter(continues).map(|token| logits[token as usize]).fold(f32::MIN, f32::max);
    let gap = logits[alone[at] as usize] - other;
    println!("near tie at token {at} of {}, logit gap {gap:.4}", alone.len());
    assert!(gap.abs() <= NEAR_TIE_LOGIT_GAP, "answers differ at token {at} by a logit gap of {gap}");
}

#[test]
fn a_full_context_ends_a_drafted_answer_where_it_ends_a_plain_one() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair_with(192, KvDType::F16) else { return };
    let options = options(&chat_text(&tasks()[0].1), 512);
    let plain = engine.generate(&options).expect("plain");
    let drafted = engine.generate_with(&options, DraftConfig::STANDARD).expect("drafted");
    assert!(drafted.draft.accepted > 0);
    assert_eq!(plain.stop_reason, tandem::StopReason::ContextFull);
    assert_eq!(drafted.stop_reason, plain.stop_reason);
    assert_eq!(drafted.generated_tokens.len(), plain.generated_tokens.len());
    assert_eq!(engine.active_kv_blocks(), 0);
}

#[test]
fn a_drafter_that_does_not_fit_says_how_much_is_missing() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(target), Some(drafter)) = (model_path(TARGET), model_path(DRAFTER)) else { return };
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let file = DraftFile::open(&drafter).expect("draft file");
    for limit in [1200, 4000] {
        let limit_bytes = Some(limit << 20);
        let refused = LoadedModel::load_beside(&ctx, &target, Some(CONTEXT_TOKENS), limit_bytes, None, None, Some(&file));
        let message = refused.err().expect("the limit cannot hold both").to_string();
        assert!(message.contains("draft model") && message.contains(&format!("only {limit} MiB")), "{message}");
    }
}

#[test]
fn a_planned_drafter_loads_even_when_the_driver_reports_little_free_memory() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(target), Some(drafter)) = (model_path(TARGET), model_path(DRAFTER)) else { return };
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let file = DraftFile::open(&drafter).expect("draft file");
    let model = LoadedModel::load_beside(&ctx, &target, Some(CONTEXT_TOKENS), None, None, None, Some(&file))
        .expect("target");
    let free = ctx.mem_info().expect("memory").free_bytes;
    let _filler = (free > 2 * SMALL_REMAINDER).then(|| ctx.alloc(free - SMALL_REMAINDER).expect("filler"));
    assert!(ctx.mem_info().expect("memory").free_bytes <= 2 * SMALL_REMAINDER);
    DraftModel::load(&ctx, &file, &model).expect("the plan already holds room for the drafter");
}

#[test]
fn a_drafter_left_out_of_the_plan_gets_only_what_the_plan_left() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(target), Some(drafter)) = (model_path(TARGET), model_path(DRAFTER)) else { return };
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let file = DraftFile::open(&drafter).expect("draft file");
    let limit = Some(5_900 << 20);
    let model = LoadedModel::load_with_options(&ctx, &target, Some(CONTEXT_TOKENS), limit, KvDType::F16, None)
        .expect("target");
    let left = model.budget.usable_bytes - model.planned_vram_bytes();
    match DraftModel::load(&ctx, &file, &model) {
        Err(TandemError::OutOfVram { available_bytes, .. }) => assert_eq!(available_bytes, left),
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("only {} MiB were left", left >> 20),
    }
}

#[test]
fn only_a_drafter_made_for_the_model_is_accepted() {
    let (Some(target), Some(drafter)) = (model_path(TARGET), model_path(DRAFTER)) else { return };
    let not_a_drafter = DraftFile::open(&target).err().expect("a language model is not a drafter").to_string();
    assert!(not_a_drafter.contains("DFlash2"), "{not_a_drafter}");
    let Some(other) = model_path("qwen2.5-0.5b-instruct-q4_k_m.gguf") else { return };
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let file = DraftFile::open(&drafter).expect("draft file");
    assert!(LoadedModel::load_beside(&ctx, &other, Some(512), None, None, None, Some(&file)).is_err());
}

#[derive(Default)]
struct Tally {
    rounds: usize,
    accepted: usize,
    draft_ms: Vec<f64>,
    verify_ms: Vec<f64>,
}

fn best_token(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).expect("logits").0 as u32
}

fn draft_every_round(engine: &mut InferenceEngine, prompt: &[u32], max_tokens: usize, keep: usize) -> (Vec<u32>, Tally) {
    let size = engine.draft_block_size().expect("a drafter");
    engine.kv_mut().allocate_sequence(1, prompt.len() + max_tokens + size).expect("kv");
    engine.prefill(1, prompt, 0).expect("prefill");
    draft_after_reading(engine, 1, prompt, max_tokens, keep)
}

fn draft_after_reading(
    engine: &mut InferenceEngine,
    seq: u64,
    prompt: &[u32],
    max_tokens: usize,
    keep: usize,
) -> (Vec<u32>, Tally) {
    let mut history = prompt.to_vec();
    let mut tally = Tally::default();
    history.push(best_token(engine.logits(0)));
    while history.len() - prompt.len() < max_tokens && !engine.tokenizer().is_stop_token(history[history.len() - 1]) {
        let base = history.len() - 1;
        let started = Instant::now();
        let draft = match keep {
            0 => Vec::new(),
            keep => engine.draft_block(seq, history[base], base).expect("draft").tokens[..keep].to_vec(),
        };
        tally.draft_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        let rows: Vec<BatchRow> = std::iter::once(&history[base])
            .chain(&draft)
            .enumerate()
            .map(|(i, &token)| BatchRow { seq, token, pos: base + i, output: RowOutput::GreedyToken })
            .collect();
        let started = Instant::now();
        engine.forward_rows(&rows).expect("verify");
        tally.verify_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        tally.rounds += 1;
        for i in 0..=draft.len() {
            let token = engine.greedy_token(i).expect("token");
            history.push(token);
            if engine.tokenizer().is_stop_token(token) || draft.get(i) != Some(&token) {
                break;
            }
            tally.accepted += 1;
        }
    }
    engine.kv_mut().release_sequence(seq);
    (history.split_off(prompt.len()), tally)
}

struct SavedBlocks {
    blocks: usize,
    payload: Vec<u8>,
}

impl SavedBlocks {
    fn window(&self) -> SegmentWindow {
        SegmentWindow { segment_blocks: self.blocks, first: 0 }
    }

    fn of(engine: &mut InferenceEngine, seq: u64, blocks: usize) -> Self {
        let mut saved = Self { blocks, payload: vec![0; blocks * engine.block_bytes()] };
        let source = engine.kv().block_table(seq).expect("a sequence")[..blocks].to_vec();
        engine.copy_out(saved.window(), &source, &mut saved.payload).expect("copy out");
        saved
    }

    fn restore(&self, engine: &mut InferenceEngine, seq: u64, tokens: usize) {
        let target = engine.kv_mut().allocate_sequence(seq, tokens).expect("kv");
        engine.copy_in(self.window(), &target[..self.blocks], &self.payload).expect("copy in");
    }
}

#[test]
fn a_restored_cache_drafts_exactly_like_the_one_it_was_saved_from() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair_with(CONTEXT_TOKENS, KvDType::Q8_0) else { return };
    let (new_tokens, keep) = (160, 7);
    for (name, user) in tasks() {
        let prompt = chat_tokens(&engine, &user);
        let room = prompt.len() + new_tokens + engine.draft_block_size().expect("a drafter");
        engine.kv_mut().allocate_sequence(1, room).expect("kv");
        engine.prefill(1, &prompt, 0).expect("prefill");
        let token = best_token(engine.logits(0));
        let mut all = SavedBlocks::of(&mut engine, 1, prompt.len().div_ceil(KV_BLOCK_SIZE));
        let whole = SavedBlocks::of(&mut engine, 1, prompt.len() / KV_BLOCK_SIZE);
        let expected = engine.draft_block(1, token, prompt.len()).expect("draft");

        all.restore(&mut engine, 2, room);
        assert_eq!(engine.draft_block(2, token, prompt.len()).expect("draft"), expected, "{name}");
        engine.kv_mut().release_sequence(2);

        let of_drafter = all.payload.len() - all.blocks * DRAFTER_BLOCK_BYTES;
        all.payload[of_drafter..].fill(0);
        all.restore(&mut engine, 2, room);
        assert_ne!(engine.draft_block(2, token, prompt.len()).expect("draft"), expected, "{name} without its cache");
        engine.kv_mut().release_sequence(2);

        engine.prefill(1, &prompt[prompt.len() - 1..], prompt.len() - 1).expect("logits");
        let (fresh, fresh_tally) = draft_after_reading(&mut engine, 1, &prompt, new_tokens, keep);
        engine.kv_mut().allocate_sequence(3, room).expect("kv");
        SavedBlocks { blocks: whole.blocks, payload: vec![0; whole.payload.len()] }.restore(&mut engine, 2, room);
        engine.kv_mut().release_sequence(2);
        whole.restore(&mut engine, 2, room);
        let unread = (whole.blocks * KV_BLOCK_SIZE).min(prompt.len() - 1);
        engine.prefill(2, &prompt[unread..], unread).expect("prefill");
        let (restored, restored_tally) = draft_after_reading(&mut engine, 2, &prompt, new_tokens, keep);
        engine.kv_mut().release_sequence(3);
        println!(
            "{name:8} prompt {:4} kept per round {:.3} fresh, {:.3} restored",
            prompt.len(),
            fresh_tally.accepted as f64 / fresh_tally.rounds as f64,
            restored_tally.accepted as f64 / restored_tally.rounds as f64
        );
        assert_eq!(restored, fresh, "{name}");
        assert_eq!(
            (restored_tally.rounds, restored_tally.accepted),
            (fresh_tally.rounds, fresh_tally.accepted),
            "{name}"
        );
    }
}

#[test]
#[ignore = "timing run, needs an idle GPU"]
fn drafter_acceptance() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair() else { return };
    for (name, user) in tasks() {
        let prompt = chat_tokens(&engine, &user);
        let mut plain = None;
        for keep in [0usize, 3, 7, 15] {
            let captures = engine.graph_captures();
            let started = Instant::now();
            let (tokens, mut tally) = draft_every_round(&mut engine, &prompt, 320, keep);
            let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
            let slowest = tally.verify_ms.iter().copied().fold(0.0, f64::max);
            let decode_ms: f64 = tally.verify_ms.iter().chain(&tally.draft_ms).sum();
            let speed = tokens.len() as f64 / decode_ms * 1000.0;
            let base = *plain.get_or_insert(speed);
            println!(
                "{name:8} prompt {:4} keep {keep:2} out {:3} rounds {:3} accepted/round {:.2} draft {:.2} verify {:.2} slowest {slowest:.1} ms captures {} wall {wall_ms:.0} ms, {speed:.1} tok/s = {:.2}x",
                prompt.len(),
                tokens.len(),
                tally.rounds,
                tally.accepted as f64 / tally.rounds as f64,
                median(&mut tally.draft_ms),
                median(&mut tally.verify_ms),
                engine.graph_captures() - captures,
                speed / base
            );
        }
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn pass_ms(engine: &mut InferenceEngine, start: usize, rows: usize) -> f64 {
    let batch: Vec<BatchRow> = (0..rows)
        .map(|i| BatchRow { seq: 1, token: 100 + i as u32, pos: start + i, output: RowOutput::GreedyToken })
        .collect();
    engine.forward_rows(&batch).expect("warm up");
    let mut times: Vec<f64> = (0..REPEATS)
        .map(|_| {
            let started = Instant::now();
            engine.forward_rows(&batch).expect("forward");
            started.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    median(&mut times)
}

#[test]
#[ignore = "timing run, needs an idle GPU"]
fn target_pass_costs() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_target() else { return };
    engine.kv_mut().allocate_sequence(1, CONTEXT_TOKENS).expect("kv");
    let mut start = 0;
    for context in [128usize, 1024, 3072] {
        let prompt: Vec<u32> = (start..context).map(|i| 100 + i as u32).collect();
        engine.prefill(1, &prompt, start).expect("prefill");
        start = context;
        for rows in [1usize, 2, 4, 8, 16] {
            println!("context {context}: {rows:2} rows = {:.2} ms", pass_ms(&mut engine, start, rows));
        }
    }
    engine.kv_mut().release_sequence(1);
}

#[test]
#[ignore = "timing run, needs an idle GPU"]
fn long_prompt_round_costs() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair_with(8192, KvDType::Q8_0) else { return };
    let notes: String = include_str!("../src/model/forward.rs").chars().take(22_000).collect();
    let prompt = chat_tokens(&engine, &format!("Summarize these notes in ten bullet points.\n{notes}"));
    for keep in [0usize, 1, 3, 7, 15] {
        let (tokens, mut tally) = draft_every_round(&mut engine, &prompt, 256, keep);
        let decode_ms: f64 = tally.verify_ms.iter().chain(&tally.draft_ms).sum();
        println!(
            "prompt {} keep {keep:2} rounds {:3} accepted/round {:.2} draft {:.2} verify {:.2} ms, {:.1} tok/s",
            prompt.len(),
            tally.rounds,
            tally.accepted as f64 / tally.rounds as f64,
            median(&mut tally.draft_ms),
            median(&mut tally.verify_ms),
            tokens.len() as f64 / decode_ms * 1000.0
        );
    }
}
