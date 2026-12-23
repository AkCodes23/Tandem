//! Greedy decoding must emit the same tokens with and without speculation, and speculation must
//! actually draft on repetitive text.
//!
//! The benchmarks are `#[ignore]`d:
//! `cargo test --release --test speculative_parity -- --ignored --nocapture --test-threads=1`

mod common;

use std::path::PathBuf;
use std::sync::Mutex;

use tandem::{
    CudaContext, DeviceOrdinal, DraftConfig, GenerateOptions, InferenceEngine, LoadedModel,
    SamplerConfig,
};

static GPU_LOCK: Mutex<()> = Mutex::new(());

const SMALL: &str = "qwen2.5-0.5b-instruct-q4_k_m.gguf";
const LARGE: &str = "qwen2.5-3b-instruct-q4_k_m.gguf";
const CONTEXT_TOKENS: usize = 1024;

/// Repeats a shape the model is likely to carry on, which is what the n-gram drafter looks for.
const REPETITIVE: &str = "Repeat this code with one change, naming the last one eta.\n\
fn alpha(x: i32) -> i32 { x + 1 }\n\
fn beta(x: i32) -> i32 { x + 2 }\n\
fn gamma(x: i32) -> i32 { x + 3 }\n\
fn delta(x: i32) -> i32 { x + 4 }\n\
fn epsilon(x: i32) -> i32 { x + 5 }\n\
fn alpha(x: i32) -> i32 { x + 1 }\n\
fn beta(x: i32) -> i32 { x + 2 }\n";

const PROSE: &str = "Write a short paragraph about how the printing press changed Europe. \
The printing press, invented in the middle of the fifteenth century,";

fn load(name: &str) -> Option<InferenceEngine> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models").join(name);
    if !common::has_model(&path) {
        return None;
    }
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let model = LoadedModel::load(&ctx, &path, Some(CONTEXT_TOKENS), None).expect("load model");
    Some(InferenceEngine::new(ctx, model).expect("engine"))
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

/// Two greedy tokens this close apart can swap places on rounding alone, because a verify batch
/// and a single-row graph replay sum the same matmul in different orders. `tests/batched_engine.rs`
/// measures that spread and allows a cosine as low as 0.997 between the two sets of logits.
const NEAR_TIE_LOGIT_GAP: f32 = 0.25;

/// Checks the first place two greedy streams disagree. A disagreement is only allowed where the
/// two tokens were within rounding of each other.
fn check_divergence(engine: &mut InferenceEngine, prompt: &[u32], plain: &[u32], spec: &[u32]) {
    let Some(at) = (0..plain.len().min(spec.len())).find(|&i| plain[i] != spec[i]) else {
        assert_eq!(plain.len(), spec.len(), "one stream is a prefix of the other");
        return;
    };
    let mut context = prompt.to_vec();
    context.extend_from_slice(&plain[..at]);
    let logits = engine.forward_logits_for_tokens(&context).expect("logits");
    let gap = logits[plain[at] as usize] - logits[spec[at] as usize];
    assert!(
        gap.abs() <= NEAR_TIE_LOGIT_GAP,
        "streams differ at token {at} on more than rounding: \
         plain {} vs speculative {}, logit gap {gap:.6}",
        plain[at],
        spec[at],
    );
    eprintln!(
        "near-tie flip at token {at} of {}: plain {} vs speculative {}, logit gap {gap:.6}",
        plain.len(),
        plain[at],
        spec[at],
    );
}

fn check_parity(name: &str, prompt: &str, expect_drafts: bool) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load(name) else { return };
    let total_blocks = engine.total_kv_blocks();
    let opts = options(prompt, 64);

    let plain = engine.generate(&opts).expect("plain");
    assert_eq!(engine.active_kv_blocks(), 0, "KV blocks leaked without speculation");
    let spec = engine.generate_with(&opts, DraftConfig::ngram(16)).expect("speculative");
    assert_eq!(engine.active_kv_blocks(), 0, "KV blocks leaked with speculation");
    assert_eq!(engine.free_kv_blocks(), total_blocks);

    if expect_drafts {
        assert!(spec.draft.drafted > 0, "{name}: nothing was drafted on repetitive text");
        assert!(
            spec.draft.accepted > 0,
            "{name}: no draft token was accepted, so nothing was verified"
        );
    }
    assert_eq!(plain.draft.drafted, 0, "plain decoding must not draft");

    if plain.generated_tokens == spec.generated_tokens {
        assert_eq!(plain.text, spec.text);
        assert_eq!(plain.stop_reason, spec.stop_reason);
    } else {
        let prompt_tokens = plain.prompt_tokens.clone();
        check_divergence(
            &mut engine,
            &prompt_tokens,
            &plain.generated_tokens,
            &spec.generated_tokens,
        );
    }
    eprintln!(
        "{name}: {} tokens, drafted {} accepted {} ({:.1}%)",
        spec.generated_tokens.len(),
        spec.draft.drafted,
        spec.draft.accepted,
        spec.draft.accept_rate_pct(),
    );
}

#[test]
fn greedy_stream_is_unchanged_on_repetitive_text_0_5b() {
    check_parity(SMALL, REPETITIVE, true);
}

#[test]
fn greedy_stream_is_unchanged_on_repetitive_text_3b() {
    check_parity(LARGE, REPETITIVE, true);
}

#[test]
fn greedy_stream_is_unchanged_on_prose_0_5b() {
    check_parity(SMALL, PROSE, false);
}

#[test]
fn stop_token_text_is_left_out_of_the_answer() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load(SMALL) else { return };
    let prompt = "<|im_start|>user\nSay the single word: hello<|im_end|>\n<|im_start|>assistant\n";
    let result = engine.generate(&options(prompt, 48)).expect("generate");

    assert_eq!(result.stop_reason, tandem::StopReason::EosToken, "the run must end on a stop token");
    let last = *result.generated_tokens.last().expect("at least one token");
    assert!(engine.tokenizer().is_stop_token(last), "token {last} should be a stop token");
    let piece = engine.tokenizer().token_str(last).expect("piece").to_string();
    assert!(
        !result.text.contains(&piece),
        "stop token text {piece:?} leaked into the answer {:?}",
        result.text
    );
    // The stop token stays in the token list, which the server streams and metrics count.
    assert_eq!(result.metrics.generated_tokens, result.generated_tokens.len());
    eprintln!("stop token {last} ({piece:?}), answer {:?}", result.text);
}

#[test]
fn a_full_context_stops_both_paths_at_the_same_place() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models").join(SMALL);
    if !common::has_model(&path) {
        return;
    }
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    // A context barely longer than the prompt, so the run hits the end of the KV pool.
    let model = LoadedModel::load(&ctx, &path, Some(192), None).expect("load model");
    let mut engine = InferenceEngine::new(ctx, model).expect("engine");

    let opts = options(REPETITIVE, 512);
    let plain = engine.generate(&opts).expect("plain");
    let spec = engine.generate_with(&opts, DraftConfig::ngram(16)).expect("speculative");
    assert!(spec.draft.drafted > 0, "the context must be long enough for a draft");
    assert_eq!(plain.stop_reason, tandem::StopReason::ContextFull);
    assert_eq!(spec.stop_reason, plain.stop_reason, "speculation changed where the context ran out");
    assert_eq!(spec.generated_tokens.len(), plain.generated_tokens.len());
    assert_eq!(engine.active_kv_blocks(), 0);
}

#[test]
fn an_empty_token_slice_is_rejected() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load(SMALL) else { return };
    assert!(engine.forward_logits_for_tokens(&[]).is_err());
    engine.kv_mut().allocate_sequence(3, 8).expect("kv");
    assert!(engine.prefill(3, &[], 0).is_err());
    engine.kv_mut().release_sequence(3);
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Interleaves plain and speculative runs so thermal drift hits both the same way.
fn benchmark(name: &str, label: &str, prompt: &str, max_tokens: usize, runs: usize) {
    let Some(mut engine) = load(name) else { return };
    let opts = options(prompt, max_tokens);
    let draft = DraftConfig::ngram(16);
    let (mut plain_tps, mut spec_tps) = (Vec::new(), Vec::new());
    let (mut drafted, mut accepted) = (0u64, 0u64);
    let mut streams_match = true;

    for _ in 0..runs {
        let plain = engine.generate(&opts).expect("plain");
        let spec = engine.generate_with(&opts, draft).expect("speculative");
        plain_tps.push(plain.metrics.decode_tps);
        spec_tps.push(spec.metrics.decode_tps);
        drafted += spec.draft.drafted;
        accepted += spec.draft.accepted;
        streams_match &= plain.generated_tokens == spec.generated_tokens;
    }
    let plain_median = median(&mut plain_tps);
    let spec_median = median(&mut spec_tps);
    let rate = if drafted == 0 { 0.0 } else { accepted as f64 * 100.0 / drafted as f64 };
    println!(
        "{name} {label}: plain {plain_median:7.2} tok/s  speculative {spec_median:7.2} tok/s  \
         x{:.2}  accepted {accepted}/{drafted} ({rate:.1}%)  streams match: {streams_match}",
        spec_median / plain_median,
    );
}

/// Prints decode speed per draft length, which is how `DEFAULT_MAX_DRAFT_TOKENS` was chosen.
fn sweep(name: &str, runs: usize) {
    let Some(mut engine) = load(name) else { return };
    let opts = options(REPETITIVE, 128);
    for k in [0usize, 8, 16, 24, 31] {
        let mut tps = Vec::with_capacity(runs);
        let (mut drafted, mut accepted) = (0u64, 0u64);
        for _ in 0..runs {
            let run = engine.generate_with(&opts, DraftConfig::ngram(k)).expect("generate");
            tps.push(run.metrics.decode_tps);
            drafted += run.draft.drafted;
            accepted += run.draft.accepted;
        }
        println!("{name} draft={k:2}: {:7.2} tok/s  accepted {accepted}/{drafted}", median(&mut tps));
    }
}

#[test]
#[ignore = "needs an idle GPU and a model file"]
fn draft_length_sweep() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    sweep(SMALL, 3);
}

#[test]
#[ignore = "needs an idle GPU and a model file"]
fn draft_length_sweep_3b() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    sweep(LARGE, 3);
}

#[test]
#[ignore = "needs an idle GPU and a model file"]
fn benchmark_0_5b() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    benchmark(SMALL, "repetitive", REPETITIVE, 128, 5);
    benchmark(SMALL, "prose     ", PROSE, 128, 5);
}

#[test]
#[ignore = "needs an idle GPU and a model file"]
fn benchmark_3b() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    benchmark(LARGE, "repetitive", REPETITIVE, 128, 5);
    benchmark(LARGE, "prose     ", PROSE, 128, 5);
}
