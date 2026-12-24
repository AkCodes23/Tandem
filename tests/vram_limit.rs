mod common;

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use tandem::kv_cache::KV_BLOCK_SIZE;
use tandem::model::KvDType;
use tandem::{CudaContext, DeviceOrdinal, GenerateOptions, InferenceEngine, LoadedModel, SamplerConfig, VramRequest};

static GPU_LOCK: Mutex<()> = Mutex::new(());

const MIB: usize = 1024 * 1024;
const QWEN3_8B_AT_8K_MIB: usize = 6_100;
const RESERVE_MIB: usize = 512;
const LONG_CONTEXT: usize = 32_768;

fn take_gpu() -> MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn model(relative: &str) -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models").join(relative);
    common::has_model(&path).then_some(path)
}

fn gpu_and_total_layers(path: &PathBuf, context: usize, limit: Option<usize>) -> (usize, usize) {
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let loaded = LoadedModel::load_with_options(&ctx, path, Some(context), limit, KvDType::F16, None).unwrap();
    eprintln!(
        "{context} tokens, {} of {} layers on the GPU, {} MiB allocated, {} MiB allowed",
        loaded.split_plan.gpu_layers,
        loaded.config.num_layers,
        loaded.planned_vram_bytes() / MIB,
        loaded.budget.usable_bytes / MIB,
    );
    (loaded.split_plan.gpu_layers, loaded.config.num_layers)
}

#[test]
fn a_limit_below_the_model_size_moves_layers_to_the_cpu() {
    let _gpu = take_gpu();
    let Some(path) = model("qwen2.5-0.5b-instruct-q4_k_m.gguf") else { return };
    let (free, total) = gpu_and_total_layers(&path, 1024, None);
    assert_eq!(free, total);
    let (limited, total) = gpu_and_total_layers(&path, 1024, Some(350 * MIB));
    assert!(limited < total, "{limited} of {total} layers stayed on the GPU");
}

#[test]
fn an_8b_model_with_8k_context_stays_on_the_gpu_when_the_card_has_room() {
    let _gpu = take_gpu();
    let Some(path) = model("qwen3-8b/Qwen3-8B-Q4_K_M.gguf") else { return };
    let free = CudaContext::new(DeviceOrdinal(0)).unwrap().mem_info().unwrap().free_bytes;
    if free < (QWEN3_8B_AT_8K_MIB + RESERVE_MIB) * MIB {
        eprintln!("skipped, only {} MiB free", free / MIB);
        return;
    }
    let (gpu, total) = gpu_and_total_layers(&path, 8192, None);
    assert_eq!(gpu, total);
}

#[test]
fn a_smaller_reserve_gives_the_engine_the_difference_and_a_limit_still_holds() {
    let _gpu = take_gpu();
    let Some(path) = model("qwen2.5-0.5b-instruct-q4_k_m.gguf") else { return };
    let allowed = |limit_bytes, reserve_mib: usize| {
        let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
        let vram = VramRequest { limit_bytes, reserve_bytes: reserve_mib * MIB, full_context: false };
        let budget = LoadedModel::load_beside(&ctx, &path, Some(512), vram, None, None, None).unwrap().budget;
        assert_eq!(budget.wddm_reserve_bytes, reserve_mib * MIB);
        (budget.usable_bytes, budget.live_free_bytes)
    };
    for reserve_mib in [RESERVE_MIB, 128] {
        let (usable, free) = allowed(None, reserve_mib);
        assert_eq!(usable, free - reserve_mib * MIB);
    }
    assert_eq!(allowed(Some(1000 * MIB), 128).0, 1000 * MIB);
}

fn load(path: &PathBuf, limit: Option<usize>, kv: Option<KvDType>) -> LoadedModel {
    load_with(&CudaContext::new(DeviceOrdinal(0)).unwrap(), path, VramRequest::from(limit), kv)
}

fn load_with(ctx: &CudaContext, path: &PathBuf, vram: VramRequest, kv: Option<KvDType>) -> LoadedModel {
    LoadedModel::load_beside(ctx, path, Some(LONG_CONTEXT), vram, kv, None, None).unwrap()
}

#[test]
fn an_automatic_cache_drops_to_8_bits_only_to_keep_layers_on_the_gpu() {
    let _gpu = take_gpu();
    let Some(path) = model("qwen2.5-0.5b-instruct-q4_k_m.gguf") else { return };
    let roomy = load(&path, None, None);
    assert_eq!((roomy.kv_dtype, roomy.is_hybrid()), (KvDType::F16, false));
    let tight = Some(roomy.planned_vram_bytes() - 130 * MIB);
    drop(roomy);

    let chosen = load(&path, tight, None);
    assert_eq!((chosen.kv_dtype, chosen.is_hybrid()), (KvDType::Q8_0, false));
    assert!(chosen.weights.token_embd.is_on_gpu());
    drop(chosen);

    let all_of_it = VramRequest { full_context: true, ..VramRequest::from(tight) };
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let forced = load_with(&ctx, &path, all_of_it, Some(KvDType::F16));
    assert_eq!((forced.kv_dtype, forced.is_hybrid()), (KvDType::F16, true));
    assert_eq!((forced.config.max_context_length, forced.short_context), (LONG_CONTEXT, None));
}

#[test]
fn a_context_that_does_not_fit_is_shortened_instead_of_moving_layers_to_the_cpu() {
    let _gpu = take_gpu();
    let Some(path) = model("qwen2.5-0.5b-instruct-q4_k_m.gguf") else { return };
    let roomy = load(&path, None, Some(KvDType::F16)).planned_vram_bytes();
    let limit = roomy - 130 * MIB;
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let short = load_with(&ctx, &path, Some(limit).into(), Some(KvDType::F16));
    let fits = short.config.max_context_length;
    assert!(!short.is_hybrid());
    assert!((LONG_CONTEXT / 2..LONG_CONTEXT).contains(&fits), "{fits} tokens");
    assert_eq!(short.short_context.map(|short| (short.fits, short.requested)), Some((fits, LONG_CONTEXT)));
    assert_eq!(short.kv_manager.total_blocks() * KV_BLOCK_SIZE, fits);
    assert!(short.planned_vram_bytes() <= limit, "{} of {limit} bytes", short.planned_vram_bytes());
    assert!(short.mapped_vram_bytes() < short.planned_vram_bytes(), "the unused cache takes GPU memory");

    let mut engine = InferenceEngine::new(ctx, short).unwrap();
    let options = GenerateOptions {
        prompt: "one two three four five six seven eight ".repeat(fits / 8 + 1),
        max_tokens: 1,
        sampler: SamplerConfig::default(),
        stop_on_eos: true,
        add_bos: None,
    };
    let reason = engine.generate(&options).err().expect("the prompt is too long").to_string();
    assert!(reason.contains(&format!("{fits} of the {LONG_CONTEXT} tokens")), "{reason}");
    assert!(reason.contains("--full-context"), "{reason}");
}

#[test]
fn an_automatic_cache_stays_16_bit_when_8_bits_would_not_move_a_layer() {
    let _gpu = take_gpu();
    let Some(path) = model("qwen2.5-0.5b-instruct-q4_k_m.gguf") else { return };
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let split = LoadedModel::load_with_options(&ctx, &path, Some(LONG_CONTEXT), None, None, Some(12)).unwrap();
    assert_eq!((split.kv_dtype, split.split_plan.gpu_layers), (KvDType::F16, 12));
}

#[test]
fn the_reported_budget_is_what_the_load_was_allowed() {
    let _gpu = take_gpu();
    let Some(path) = model("qwen2.5-0.5b-instruct-q4_k_m.gguf") else { return };
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let loaded = LoadedModel::load_with_options(&ctx, &path, Some(512), None, None, None).unwrap();
    let allowed_mib = loaded.budget.usable_bytes as f64 / MIB as f64;
    let mut engine = InferenceEngine::new(ctx, loaded).unwrap();
    let options = GenerateOptions {
        prompt: "Hello".to_string(),
        max_tokens: 1,
        sampler: SamplerConfig::default(),
        stop_on_eos: true,
        add_bos: None,
    };
    let reported_mib = engine.generate(&options).unwrap().metrics.vram_budget_mib;
    assert!((reported_mib - allowed_mib).abs() < 0.01, "reported {reported_mib}, allowed {allowed_mib}");
}
