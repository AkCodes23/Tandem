//! Cost curve of a verify batch against a single-row graph replay.
//!
//! `cargo test --release --test speculative_cost -- --ignored --nocapture`
//! prints the time of one forward pass of `k + 1` rows relative to one row, which is what
//! decides how many tokens the speculative path may draft.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use tandem::{
    BatchRow, CudaContext, DeviceOrdinal, InferenceEngine, LoadedModel, RowOutput, Sampler,
    SamplerConfig,
};

const CONTEXT_TOKENS: usize = 1024;
const PREFILL: usize = 128;
const REPEATS: usize = 25;

fn load(name: &str) -> Option<InferenceEngine> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models").join(name);
    if !common::has_model(&path) {
        return None;
    }
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let model = LoadedModel::load(&ctx, &path, Some(CONTEXT_TOKENS), None).expect("load model");
    Some(InferenceEngine::new(ctx, model).expect("engine"))
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Median milliseconds of one `forward_rows` of `rows` rows plus one sample per row.
fn round_ms(engine: &mut InferenceEngine, seq: u64, rows: usize, sampler: &mut Sampler) -> f64 {
    let output = RowOutput::for_sampler(sampler);
    let batch: Vec<BatchRow> = (0..rows)
        .map(|i| BatchRow { seq, token: 100 + i as u32, pos: PREFILL + i, output })
        .collect();
    let history: Vec<u32> = (0..PREFILL as u32).collect();
    let mut times = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let started = Instant::now();
        engine.forward_rows(&batch).expect("forward");
        for i in 0..rows {
            engine.sample_row(i, sampler, &history).expect("sample");
        }
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    median(&mut times)
}

fn report(name: &str) {
    let Some(mut engine) = load(name) else { return };
    let vocab = engine.config().vocab_size;
    let mut sampler = Sampler::new(SamplerConfig::greedy(), vocab).expect("sampler");
    engine.kv_mut().allocate_sequence(1, CONTEXT_TOKENS / 2).expect("kv");
    let prompt: Vec<u32> = (0..PREFILL as u32).map(|i| 100 + i).collect();
    engine.prefill(1, &prompt, 0).expect("prefill");

    // Warm up the graph capture and the batched path before timing either.
    round_ms(&mut engine, 1, 1, &mut sampler);
    round_ms(&mut engine, 1, 2, &mut sampler);

    let single = round_ms(&mut engine, 1, 1, &mut sampler);
    println!("\n{name}: one row = {single:.3} ms");
    for rows in [2usize, 3, 4, 5, 6, 9, 17, 32] {
        let ms = round_ms(&mut engine, 1, rows, &mut sampler);
        let ratio = ms / single;
        // A round of k drafts emits at most k + 1 tokens, so it pays off only above this.
        println!(
            "  {rows:2} rows = {ms:7.3} ms  ratio {ratio:5.2}  break-even accept rate {:.2}",
            (ratio - 1.0) / (rows as f64 - 1.0)
        );
    }
    engine.kv_mut().release_sequence(1);
}

#[test]
#[ignore = "needs an idle GPU and a model file"]
fn verify_batch_cost_curve() {
    report("qwen2.5-0.5b-instruct-q4_k_m.gguf");
    report("qwen2.5-3b-instruct-q4_k_m.gguf");
}

#[test]
#[ignore = "needs an idle GPU and a model file"]
fn sampler_cost_by_top_k() {
    let Some(mut engine) = load("qwen2.5-0.5b-instruct-q4_k_m.gguf") else { return };
    let vocab = engine.config().vocab_size;
    let prompt = engine.tokenizer().encode("The capital of France is", false);
    let real = engine.forward_logits_for_tokens(&prompt).expect("logits");
    // A flat row is the worst case: nothing is far enough below the top to be skipped.
    let flat: Vec<f32> = (0..vocab).map(|i| ((i % 977) as f32) * 0.01 - 4.0).collect();
    let spread = |l: &[f32]| {
        let max = l.iter().copied().fold(f32::MIN, f32::max);
        let within = |n: f32| l.iter().filter(|&&v| v >= max - n).count();
        format!("max {max:.2}, {} within 8, {} within 24", within(8.0), within(24.0))
    };
    println!("\nreal logits: {}", spread(&real));
    println!("flat logits: {}", spread(&flat));

    let history: Vec<u32> = (0..64).collect();
    for (name, logits) in [("real", &real), ("flat", &flat)] {
        for (label, cfg) in [
            ("greedy  ", SamplerConfig::greedy()),
            ("top_k=40", SamplerConfig { temperature: 0.8, top_k: 40, ..SamplerConfig::default() }),
            ("top_k=0 ", SamplerConfig { temperature: 0.8, top_k: 0, ..SamplerConfig::default() }),
            (
                "top_k=0 top_p=1",
                SamplerConfig { temperature: 0.8, top_k: 0, top_p: 1.0, ..SamplerConfig::default() },
            ),
        ] {
            let mut sampler = Sampler::new(cfg, vocab).expect("sampler");
            let mut times = Vec::with_capacity(REPEATS);
            for _ in 0..REPEATS {
                let started = Instant::now();
                sampler.sample(logits, &history).expect("sample");
                times.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            println!("  {name} {label}: {:.3} ms (vocab {vocab})", median(&mut times));
        }
    }
}
