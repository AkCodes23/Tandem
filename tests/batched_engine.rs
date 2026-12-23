//! A batch of rows must give the same logits as the same tokens run one at a time.

mod common;

use std::path::PathBuf;
use std::sync::Mutex;

use tandem::model::KvDType;
use tandem::{BatchRow, CudaContext, DeviceOrdinal, InferenceEngine, LoadedModel, RowOutput};

static GPU_LOCK: Mutex<()> = Mutex::new(());

const CONTEXT_TOKENS: usize = 1024;
/// The GPU's batched and single-row matmuls sum in different orders. Quantizing activations to
/// `Q8_1` amplifies that rounding: changing `rope_theta` by one part in a million moves these
/// logits just as far, to a cosine of 0.998 at worst. Batching moves them to 0.9967 at worst.
const GPU_MIN_COSINE: f64 = 0.99;
/// Storing K and V as `Q8_0` rounds once more: the same change moves logits to 0.9967, and batching
/// moves them to 0.9951.
const GPU_Q8_0_KV_MIN_COSINE: f64 = 0.99;
/// The CPU's matmul sums each row the same way at any batch size.
const CPU_MIN_COSINE: f64 = 0.999_999_9;

fn load_engine(kv_dtype: KvDType, gpu_layers: Option<usize>) -> Option<InferenceEngine> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen2.5-0.5b-instruct-q4_k_m.gguf");
    if !common::has_model(&path) {
        return None;
    }
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let model =
        LoadedModel::load_with_options(&ctx, &path, Some(CONTEXT_TOKENS), None, kv_dtype, gpu_layers)
            .expect("load model");
    Some(InferenceEngine::new(ctx, model).expect("engine"))
}

fn prompt(engine: &InferenceEngine, seed: usize, len: usize) -> Vec<u32> {
    let text = "The quick brown fox jumps over the lazy dog while seven wizards study old maps. ";
    let tokens = engine.tokenizer().encode(&text.repeat(1 + (seed + len) / 10), false);
    tokens[seed..seed + len].to_vec()
}

fn row(seq: u64, token: u32, pos: usize, want_logits: bool) -> BatchRow {
    let output = if want_logits { RowOutput::Logits } else { RowOutput::Nothing };
    BatchRow { seq, token, pos, output }
}

fn one_at_a_time(engine: &mut InferenceEngine, seq: u64, tokens: &[u32]) -> Vec<Vec<f32>> {
    engine.kv_mut().allocate_sequence(seq, tokens.len()).unwrap();
    let logits = tokens
        .iter()
        .enumerate()
        .map(|(pos, &token)| {
            engine.forward_rows(&[row(seq, token, pos, true)]).unwrap();
            engine.logits(0).to_vec()
        })
        .collect();
    engine.kv_mut().release_sequence(seq);
    logits
}

fn assert_same_logits(label: &str, expected: &[f32], actual: &[f32], min_cosine: f64) {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum()
    };
    let cosine = dot(expected, actual) / (dot(expected, expected) * dot(actual, actual)).sqrt();
    assert!(cosine > min_cosine, "{label}: cosine {cosine}");
}

fn check_prefill(kv_dtype: KvDType, gpu_layers: Option<usize>, min_cosine: f64) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(kv_dtype, gpu_layers) else { return };
    engine.set_stream_min_rows(usize::MAX);
    for len in [2usize, 9, 33, 65, 300] {
        let tokens = prompt(&engine, 0, len);
        let expected = one_at_a_time(&mut engine, 1, &tokens);
        let actual = engine.forward_logits_for_tokens(&tokens).unwrap();
        assert_same_logits(&format!("prefill of {len}"), &expected[len - 1], &actual, min_cosine);
    }
    assert_eq!(engine.active_kv_blocks(), 0);
}

#[test]
fn chunked_prefill_matches_single_token_steps() {
    check_prefill(KvDType::F16, None, GPU_MIN_COSINE);
}

#[test]
fn chunked_prefill_matches_single_token_steps_with_q8_0_kv() {
    check_prefill(KvDType::Q8_0, None, GPU_Q8_0_KV_MIN_COSINE);
}

#[test]
fn hybrid_chunked_prefill_matches_single_token_steps_in_a_hybrid_split() {
    check_prefill(KvDType::F16, Some(12), GPU_MIN_COSINE);
}

#[test]
fn hybrid_chunked_prefill_matches_single_token_steps_with_every_layer_on_the_cpu() {
    check_prefill(KvDType::F16, Some(0), CPU_MIN_COSINE);
}

fn check_streamed_prefill(kv_dtype: KvDType, gpu_layers: usize) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(kv_dtype, Some(gpu_layers)) else { return };
    engine.set_stream_min_rows(2);
    for len in [2usize, 33, 300] {
        let tokens = prompt(&engine, 0, len);
        let expected = one_at_a_time(&mut engine, 1, &tokens);
        engine.reset_pcie_traffic();
        let actual = engine.forward_logits_for_tokens(&tokens).unwrap();
        assert!(engine.pcie_traffic().weight_bytes > 0, "prefill of {len} did not stream");
        assert_same_logits(&format!("streamed prefill of {len}"), &expected[len - 1], &actual, GPU_MIN_COSINE);
    }
    assert_eq!(engine.active_kv_blocks(), 0);
}

#[test]
fn hybrid_streamed_prefill_matches_single_token_steps_in_a_hybrid_split() {
    check_streamed_prefill(KvDType::F16, 12);
}

#[test]
fn hybrid_streamed_prefill_matches_single_token_steps_with_every_layer_on_the_cpu() {
    check_streamed_prefill(KvDType::F16, 0);
}

#[test]
fn hybrid_streamed_prefill_works_beside_q8_0_kv_on_the_gpu_layers() {
    check_streamed_prefill(KvDType::Q8_0, 12);
}

#[test]
fn hybrid_streamed_and_cpu_passes_continue_each_others_sequence() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(KvDType::F16, Some(12)) else { return };
    engine.set_stream_min_rows(8);
    let tokens = prompt(&engine, 3, 121);
    let expected = one_at_a_time(&mut engine, 1, &tokens);

    engine.reset_pcie_traffic();
    engine.kv_mut().allocate_sequence(2, tokens.len()).unwrap();
    for (first, last) in [(0usize, 57usize), (57, 58), (58, 61), (61, 120), (120, 121)] {
        let sent = engine.pcie_traffic().weight_bytes;
        let rows: Vec<BatchRow> =
            (first..last).map(|pos| row(2, tokens[pos], pos, pos + 1 == last)).collect();
        engine.forward_rows(&rows).unwrap();
        let streamed = engine.pcie_traffic().weight_bytes > sent;
        assert_eq!(streamed, rows.len() >= 8, "rows {first}..{last}");
        assert_same_logits(
            &format!("rows {first}..{last}"),
            &expected[last - 1],
            engine.logits(0),
            GPU_MIN_COSINE,
        );
    }
    engine.kv_mut().release_sequence(2);
}

/// Runs three sequences as one batch and returns the logits of sequence 1 at `KEPT_POSITIONS`.
/// `salt` changes every token that those rows must not see.
fn logits_beside_other_tokens(engine: &mut InferenceEngine, salt: u32) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    for pos in 0..80 {
        for seq in 0..3u64 {
            let is_visible = seq == 1 && pos <= KEPT_POSITIONS[1];
            let token = pos as u32 * 577 + seq as u32 * 31 + if is_visible { 0 } else { salt };
            rows.push(row(seq, token, pos, seq == 1 && KEPT_POSITIONS.contains(&pos)));
        }
    }
    engine.forward_rows(&rows).unwrap();
    (0..KEPT_POSITIONS.len()).map(|i| engine.logits(i).to_vec()).collect()
}

const KEPT_POSITIONS: [usize; 2] = [5, 70];

fn check_isolation(kv_dtype: KvDType, gpu_layers: Option<usize>) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(kv_dtype, gpu_layers) else { return };
    for seq in 0..3 {
        engine.kv_mut().allocate_sequence(seq, 80).unwrap();
    }
    let first = logits_beside_other_tokens(&mut engine, 0);
    let second = logits_beside_other_tokens(&mut engine, 977);
    // The batch has the same shape both times, so there is no rounding difference to allow for.
    assert!(first == second, "{kv_dtype:?}: other sequences or later tokens changed the logits");
}

#[test]
fn a_row_sees_only_earlier_tokens_of_its_own_sequence() {
    check_isolation(KvDType::F16, None);
    check_isolation(KvDType::Q8_0, None);
}

#[test]
fn hybrid_a_row_sees_only_earlier_tokens_of_its_own_sequence() {
    check_isolation(KvDType::F16, Some(12));
}

fn check_mixed_sequences(gpu_layers: Option<usize>) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(KvDType::F16, gpu_layers) else { return };
    let prompts: Vec<Vec<u32>> =
        [(0, 20), (3, 7), (11, 37)].iter().map(|&(seed, len)| prompt(&engine, seed, len)).collect();
    let expected: Vec<_> =
        prompts.iter().map(|tokens| one_at_a_time(&mut engine, 9, tokens)).collect();

    // Interleave the sequences, and ask for logits in the middle of each one as well as its end.
    let mut rows = Vec::new();
    let mut wanted = Vec::new();
    for pos in 0..37 {
        for (seq, tokens) in prompts.iter().enumerate() {
            let Some(&token) = tokens.get(pos) else { continue };
            let want = pos == 5 || pos + 1 == tokens.len();
            rows.push(row(seq as u64, token, pos, want));
            if want {
                wanted.push((seq, pos));
            }
        }
    }
    for (seq, tokens) in prompts.iter().enumerate() {
        engine.kv_mut().allocate_sequence(seq as u64, tokens.len()).unwrap();
    }
    engine.forward_rows(&rows).unwrap();
    for (i, &(seq, pos)) in wanted.iter().enumerate() {
        let label = format!("sequence {seq} position {pos}");
        assert_same_logits(&label, &expected[seq][pos], engine.logits(i), GPU_MIN_COSINE);
    }
}

#[test]
fn interleaved_sequences_match_single_token_steps() {
    check_mixed_sequences(None);
}

/// One serving step at the limit: 31 sequences decode a token while a prompt fills beside them.
/// The prompt attends in tiles and the decoding rows attend one by one, in the same pass.
#[test]
fn a_prompt_fills_beside_31_decoding_sequences() {
    const DECODING: usize = 31;
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(KvDType::F16, None) else { return };
    let prompts: Vec<Vec<u32>> = (0..DECODING).map(|i| prompt(&engine, i, 2 + i)).collect();
    let filling = prompt(&engine, 5, 150);
    let expected: Vec<Vec<f32>> = prompts
        .iter()
        .chain([&filling])
        .map(|tokens| one_at_a_time(&mut engine, 99, tokens).pop().unwrap())
        .collect();

    // Store every decoding sequence except its last token, then run the shared step.
    let mut stored = Vec::new();
    let mut step = Vec::new();
    for (seq, tokens) in prompts.iter().enumerate() {
        let seq = seq as u64;
        engine.kv_mut().allocate_sequence(seq, tokens.len()).unwrap();
        let last = tokens.len() - 1;
        stored.extend(tokens[..last].iter().enumerate().map(|(pos, &t)| row(seq, t, pos, false)));
        step.push(row(seq, tokens[last], last, true));
    }
    for rows in stored.chunks(256) {
        engine.forward_rows(rows).unwrap();
    }
    let seq = DECODING as u64;
    engine.kv_mut().allocate_sequence(seq, filling.len()).unwrap();
    step.extend(
        filling.iter().enumerate().map(|(pos, &t)| row(seq, t, pos, pos + 1 == filling.len())),
    );
    engine.forward_rows(&step).unwrap();

    for (i, expected) in expected.iter().enumerate() {
        assert_same_logits(&format!("sequence {i}"), expected, engine.logits(i), GPU_MIN_COSINE);
    }
}

#[test]
fn hybrid_interleaved_sequences_match_single_token_steps_in_a_hybrid_split() {
    check_mixed_sequences(Some(12));
}

/// Runs one step of `count` sequences and returns the logits of the last one.
fn check_drafted_passes(kv_dtype: KvDType, gpu_layers: Option<usize>) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(kv_dtype, gpu_layers) else { return };
    let counts = [1usize, 2, 3, 4, 5, 8, 16, 1, 24, 32, 8, 24, 24, 2, 8, 32, 32, 32, 32, 32, 16, 1, 8, 32];
    let tokens = prompt(&engine, 0, counts.iter().sum());
    let expected = one_at_a_time(&mut engine, 1, &tokens);

    engine.kv_mut().allocate_sequence(2, tokens.len()).unwrap();
    let mut start = 0;
    for count in counts {
        let rows: Vec<BatchRow> = (start..start + count).map(|pos| row(2, tokens[pos], pos, true)).collect();
        engine.forward_rows(&rows).unwrap();
        for i in 0..count {
            let same = engine.logits(i).iter().zip(&expected[start + i]).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "row {i} of {count} at position {} differs from a pass of one row", start + i);
        }
        start += count;
    }
    assert_eq!(start, tokens.len());
}

#[test]
fn a_drafted_pass_gives_the_same_bits_as_one_row_passes() {
    check_drafted_passes(KvDType::F16, None);
}

#[test]
fn a_drafted_pass_gives_the_same_bits_as_one_row_passes_with_q8_0_kv() {
    check_drafted_passes(KvDType::Q8_0, None);
}

#[test]
fn hybrid_a_drafted_pass_gives_the_same_bits_as_one_row_passes() {
    check_drafted_passes(KvDType::F16, Some(12));
}

fn check_logits_beside_a_drafting_user(kv_dtype: KvDType) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(kv_dtype, None) else { return };
    let tokens = prompt(&engine, 0, 340);
    for seq in [1, 2] {
        engine.kv_mut().allocate_sequence(seq, tokens.len()).unwrap();
        let rows: Vec<BatchRow> = (0..300).map(|pos| row(seq, tokens[pos], pos, false)).collect();
        engine.forward_rows(&rows).unwrap();
    }
    let mut beside = |drafted: usize| {
        let mut rows = vec![row(1, tokens[300], 300, true)];
        rows.extend((300..=300 + drafted).map(|pos| row(2, tokens[pos], pos, true)));
        engine.forward_rows(&rows).unwrap();
        engine.logits(0).iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    let alone = beside(0);
    for drafted in [1, 3, 7, 15, 30] {
        assert!(beside(drafted) == alone, "{drafted} tokens drafted by another user changed the logits");
    }
}

#[test]
fn drafts_of_another_user_leave_a_long_context_unchanged() {
    check_logits_beside_a_drafting_user(KvDType::F16);
}

#[test]
fn drafts_of_another_user_leave_a_long_context_unchanged_with_q8_0_kv() {
    check_logits_beside_a_drafting_user(KvDType::Q8_0);
}

fn first_step(engine: &mut InferenceEngine, count: u64, salt: u32) -> Vec<f32> {
    let rows: Vec<BatchRow> =
        (0..count).map(|seq| row(seq, 1000 + salt + seq as u32 * 97, 0, true)).collect();
    engine.forward_rows(&rows).unwrap();
    engine.logits(count as usize - 1).to_vec()
}

#[test]
fn repeated_batch_shapes_use_the_tokens_of_each_call() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(KvDType::F16, None) else { return };
    // More shapes than the engine keeps graphs for, up to the most sequences a batch may have.
    let counts: Vec<u64> = (1..=20).chain([32]).collect();
    for seq in 0..32 {
        engine.kv_mut().allocate_sequence(seq, 1).unwrap();
    }
    let first: Vec<_> = counts.iter().map(|&n| first_step(&mut engine, n, 0)).collect();
    for (&n, before) in counts.iter().zip(&first) {
        assert!(first_step(&mut engine, n, 7) != *before, "{n} sequences ignored their new tokens");
        assert!(first_step(&mut engine, n, 0) == *before, "{n} sequences gave another result");
    }
}

#[test]
fn rejects_rows_without_a_kv_slot_or_outside_the_vocabulary() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_engine(KvDType::F16, None) else { return };
    assert!(engine.forward_rows(&[]).is_err());
    assert!(engine.forward_rows(&[row(1, 0, 0, true)]).is_err(), "unknown sequence");
    engine.kv_mut().allocate_sequence(1, 16).unwrap();
    assert!(engine.forward_rows(&[row(1, 0, 16, true)]).is_err(), "position past the last block");
    let vocab = engine.config().vocab_size as u32;
    assert!(engine.forward_rows(&[row(1, vocab, 0, true)]).is_err(), "token out of range");
    let twice = [row(1, 0, 3, false), row(1, 1, 3, true)];
    assert!(engine.forward_rows(&twice).is_err(), "two tokens for one KV slot");
    assert!(engine.forward_rows(&[row(1, 0, 15, true)]).is_ok());
}
