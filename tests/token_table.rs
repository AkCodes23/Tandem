mod common;

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use tandem::cpu::dequantize_row;
use tandem::model::KvDType;
use tandem::model::dflash::{DraftFile, DraftModel};
use tandem::ops::PackedOps;
use tandem::{
    BatchRow, CudaContext, DType, Device, DeviceOrdinal, DraftConfig, GenerateOptions, GpuOps, InferenceEngine,
    LoadedModel, RowOutput, SamplerConfig, TensorView,
};

static GPU_LOCK: Mutex<()> = Mutex::new(());

const MIB: usize = 1024 * 1024;
const CONTEXT_TOKENS: usize = 2048;
const SMALL: &str = "qwen2.5-0.5b-instruct-q4_k_m.gguf";
const LARGE: &str = "qwen3-8b/Qwen3-8B-Q4_K_M.gguf";
const DRAFTER: &str = "qwen3-8b-dflash2/qwen3-8b-dflash2-Q4_K_M.gguf";
const PROMPT_TOKENS: usize = 700;
const BETWEEN_STREAM_SLOTS_AND_TABLE: usize = 70 * MIB;

fn take_gpu() -> MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn model(relative: &str) -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models").join(relative);
    common::has_model(&path).then_some(path)
}

#[derive(Clone, Copy)]
struct Load<'a> {
    path: &'a PathBuf,
    drafter: Option<&'a PathBuf>,
    kv_dtype: KvDType,
    gpu_layers: Option<usize>,
}

impl Load<'_> {
    fn engine(&self, limit: Option<usize>) -> (InferenceEngine, usize, bool) {
        let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
        let file = self.drafter.map(|path| DraftFile::open(path).unwrap());
        let kv_dtype = self.kv_dtype;
        let loaded = LoadedModel::load_beside(
            &ctx, self.path, Some(CONTEXT_TOKENS), limit, kv_dtype, self.gpu_layers, file.as_ref(),
        )
        .unwrap();
        let on_gpu = loaded.weights.token_embd.is_on_gpu();
        assert_eq!(loaded.stream_slots.is_some(), loaded.is_hybrid(), "a split model must be able to stream");
        let drafter = file.map(|file| DraftModel::load(&ctx, &file, &loaded).unwrap());
        let bytes = loaded.planned_vram_bytes() + drafter.as_ref().map_or(0, DraftModel::vram_bytes);
        (InferenceEngine::with_drafter(ctx, loaded, drafter, 0).unwrap(), bytes, on_gpu)
    }

    fn on_both_sides<T: PartialEq>(&self, label: &str, answer: impl Fn(&mut InferenceEngine) -> T) {
        let (mut engine, bytes, on_gpu) = self.engine(None);
        let limit = bytes - if engine.is_hybrid() { BETWEEN_STREAM_SLOTS_AND_TABLE } else { MIB };
        assert!(on_gpu, "{label}: the table left the GPU although everything fits");
        let expected = answer(&mut engine);
        drop(engine);
        let (mut engine, moved_bytes, on_gpu) = self.engine(Some(limit));
        assert!(!on_gpu, "{label}: the table stayed on the GPU");
        assert!(moved_bytes <= limit, "{label}: {moved_bytes} of {bytes} bytes");
        assert!(answer(&mut engine) == expected, "{label}: the answers differ");
    }
}

fn row(seq: u64, token: u32, pos: usize, wants_logits: bool) -> BatchRow {
    let output = if wants_logits { RowOutput::Logits } else { RowOutput::Nothing };
    BatchRow { seq, token, pos, output }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn logits_of_every_kind_of_pass(engine: &mut InferenceEngine) -> Vec<Vec<u32>> {
    let text = "The quick brown fox jumps over the lazy dog while seven wizards study old maps. ";
    let tokens = engine.tokenizer().encode(&text.repeat(PROMPT_TOKENS / 10), false);
    let mut seen = Vec::new();
    for (seq, start) in [(1u64, 0usize), (2, 3)] {
        engine.kv_mut().allocate_sequence(seq, PROMPT_TOKENS + 16).unwrap();
        engine.prefill(seq, &tokens[start..start + PROMPT_TOKENS], 0).unwrap();
        seen.push(bits(engine.logits(0)));
    }
    for step in 0..6 {
        let pos = PROMPT_TOKENS + step;
        engine.forward_rows(&[row(1, tokens[step], pos, true)]).unwrap();
        seen.push(bits(engine.logits(0)));
        engine.forward_rows(&[row(2, tokens[step + 9], pos, true)]).unwrap();
        seen.push(bits(engine.logits(0)));
    }
    let pos = PROMPT_TOKENS + 6;
    let mixed = [row(2, tokens[1], pos + 1, true), row(1, tokens[2], pos, true), row(2, tokens[3], pos, false)];
    engine.forward_rows(&mixed).unwrap();
    seen.extend([bits(engine.logits(0)), bits(engine.logits(1))]);
    for seq in [1, 2] {
        engine.kv_mut().release_sequence(seq);
    }
    seen
}

fn greedy(prompt: &str, max_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        prompt: format!("<|im_start|>user\n{prompt} /no_think<|im_end|>\n<|im_start|>assistant\n"),
        max_tokens,
        sampler: SamplerConfig::greedy(),
        stop_on_eos: true,
        add_bos: None,
    }
}

fn answers(engine: &mut InferenceEngine, draft: DraftConfig) -> Vec<Vec<u32>> {
    ["Write a Python class for an LRU cache with unit tests.", "Explain how a refrigerator works.", "Zähle auf Deutsch bis zwanzig."]
        .map(|prompt| engine.generate_with(&greedy(prompt, 200), draft).unwrap().generated_tokens)
        .to_vec()
}

fn random_rows(dtype: DType, rows: usize, dim: usize) -> Vec<u8> {
    let mut rng = common::Rng::new(0x51AB_77F0 + dtype.ggml_type_id() as u64);
    (0..dtype.byte_size_for_elements(rows * dim).unwrap()).map(|_| rng.next_u8()).collect()
}

fn gpu_rows(ctx: &CudaContext, dtype: DType, table: &[u8], vocab: usize, dim: usize, ids: &[u32]) -> Vec<f32> {
    let stream = ctx.create_stream().unwrap();
    let packer = PackedOps::new(ctx).unwrap();
    let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let (ids_gpu, out) = (common::upload(ctx, &id_bytes), ctx.alloc(ids.len() * dim * 4).unwrap());
    let rows = ids.len() as u32;
    if dtype.is_quantized() {
        let (_packed, weight) = common::pack_weight(ctx, &stream, &packer, dtype, table, vocab, dim, vocab);
        packer.embed(&stream, &weight, ids_gpu.ptr(), out.ptr(), rows).unwrap();
        return common::download_f32(&stream, &out, ids.len() * dim);
    }
    let table = common::upload(ctx, table);
    let shape = [vocab as u64, dim as u64];
    let view = TensorView::contiguous(table.ptr().as_raw(), dtype, Device::Cuda(0), &shape, 0, table.len_bytes());
    GpuOps::new(ctx).unwrap().embed_lookup(&stream, &view.unwrap(), ids_gpu.ptr(), out.ptr(), rows).unwrap();
    common::download_f32(&stream, &out, ids.len() * dim)
}

#[test]
fn rows_read_on_the_cpu_equal_the_gpu_lookup_bit_for_bit() {
    let _gpu = take_gpu();
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let (vocab, dim) = (631usize, 1024usize);
    let ids: Vec<u32> = (0..vocab as u32).rev().collect();
    for dtype in [DType::F32, DType::F16, DType::Q4K, DType::Q5_0, DType::Q6K, DType::Q8_0] {
        let table = random_rows(dtype, vocab, dim);
        let expected = gpu_rows(&ctx, dtype, &table, vocab, dim, &ids);
        let row_bytes = table.len() / vocab;
        let mut row = vec![0.0f32; dim];
        for (&id, expected) in ids.iter().zip(expected.chunks_exact(dim)) {
            let at = id as usize * row_bytes;
            dequantize_row(dtype, &table[at..at + row_bytes], &mut row).unwrap();
            let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
            assert!(row.iter().zip(expected).all(same), "{dtype} row {id}");
        }
    }
}

#[test]
fn a_row_of_the_wrong_size_or_type_is_refused() {
    let mut out = vec![0.0f32; 256];
    assert!(dequantize_row(DType::Q4K, &[0; 143], &mut out).is_err());
    assert!(dequantize_row(DType::Q8_0, &[0; 144], &mut out).is_err());
    assert!(dequantize_row(DType::Q2K, &[0; 84], &mut out).is_err());
}

#[test]
fn a_table_in_main_memory_changes_no_logit() {
    let _gpu = take_gpu();
    let Some(path) = model(SMALL) else { return };
    for kv_dtype in [KvDType::F16, KvDType::Q8_0] {
        let load = Load { path: &path, drafter: None, kv_dtype, gpu_layers: Some(24) };
        load.on_both_sides(kv_dtype.as_str(), logits_of_every_kind_of_pass);
    }
}

#[test]
fn a_table_in_main_memory_changes_no_logit_of_a_split_model() {
    let _gpu = take_gpu();
    let Some(path) = model(SMALL) else { return };
    for gpu_layers in [20, 0] {
        let load = Load { path: &path, drafter: None, kv_dtype: KvDType::F16, gpu_layers: Some(gpu_layers) };
        for stream_min_rows in [48, usize::MAX] {
            load.on_both_sides(&format!("{gpu_layers} layers, {stream_min_rows}"), |engine| {
                engine.set_stream_min_rows(stream_min_rows);
                logits_of_every_kind_of_pass(engine)
            });
        }
    }
}

#[test]
fn an_8b_model_gives_the_same_logits_and_tokens_with_the_table_on_either_side() {
    let _gpu = take_gpu();
    let Some(path) = model(LARGE) else { return };
    let load = Load { path: &path, drafter: None, kv_dtype: KvDType::Q8_0, gpu_layers: Some(36) };
    load.on_both_sides("8B", |engine| (logits_of_every_kind_of_pass(engine), answers(engine, DraftConfig::OFF)));
}

#[test]
fn a_drafter_proposes_the_same_tokens_with_the_table_on_either_side() {
    let _gpu = take_gpu();
    let (Some(path), Some(drafter)) = (model(LARGE), model(DRAFTER)) else { return };
    let load = Load { path: &path, drafter: Some(&drafter), kv_dtype: KvDType::Q8_0, gpu_layers: None };
    load.on_both_sides("8B with a drafter", |engine| {
        let tokens = engine.tokenizer().encode("def fibonacci(n):\n    if n < 2:\n        return n\n", false);
        let size = engine.draft_block_size().unwrap();
        engine.kv_mut().allocate_sequence(7, tokens.len() + size).unwrap();
        engine.prefill(7, &tokens, 0).unwrap();
        let block = engine.draft_block(7, tokens[0], tokens.len()).unwrap();
        engine.kv_mut().release_sequence(7);
        (block.tokens, bits(&block.chances), answers(engine, DraftConfig::STANDARD), answers(engine, DraftConfig::OFF))
    });
}
