mod common;

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use tandem::kv_cache::{KV_BLOCK_SIZE, PagedKvManager};
use tandem::model::KvDType;
use tandem::model::forward::{BatchRow, RowOutput};
use tandem::prefix_store::{KvBlockIo, SegmentWindow};
use tandem::{BlockId, CudaContext, DeviceOrdinal, InferenceEngine, LoadedModel};

static GPU_LOCK: Mutex<()> = Mutex::new(());

const MODEL: &str = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf";
const CONTEXT_TOKENS: usize = 32_768;
const TOKENS_READY_AT_LOAD: usize = 4096;
const FILLER: u64 = 1;
const CHAT: u64 = 2;
const PROMPT_TOKENS: usize = 40;
const STEPS: usize = 60;

#[derive(Clone, Copy, PartialEq)]
enum Mapping {
    AtLoad,
    OnFirstUse,
}

fn take_gpu() -> MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn engine(kv_dtype: KvDType, mapping: Mapping) -> Option<InferenceEngine> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(MODEL);
    if !common::has_model(&path) {
        return None;
    }
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let mut model = LoadedModel::load_with_options(&ctx, &path, Some(CONTEXT_TOKENS), None, kv_dtype, None).unwrap();
    let capacity = capacity(&model.kv_manager);
    assert_eq!(capacity, [model.config.max_context_length; 2]);
    let ready_tokens = model.kv_manager.ready_blocks() * KV_BLOCK_SIZE;
    assert!((TOKENS_READY_AT_LOAD..model.config.max_context_length).contains(&ready_tokens));
    if mapping == Mapping::AtLoad {
        model.kv_manager.allocate_sequence(FILLER, model.config.max_context_length).unwrap();
        model.kv_manager.release_sequence(FILLER);
        assert_eq!(model.mapped_vram_bytes(), model.planned_vram_bytes());
    }
    Some(InferenceEngine::new(ctx, model).unwrap())
}

fn capacity(kv: &PagedKvManager) -> [usize; 2] {
    [kv.total_blocks(), kv.allocatable_blocks() + kv.active_blocks()].map(|blocks| blocks * KV_BLOCK_SIZE)
}

fn chat_across_a_border(engine: &mut InferenceEngine) -> Vec<Vec<u32>> {
    let filler = first_border(engine) - PROMPT_TOKENS.div_ceil(KV_BLOCK_SIZE);
    engine.kv_mut().allocate_sequence(FILLER, filler * KV_BLOCK_SIZE).unwrap();
    engine.kv_mut().allocate_sequence(CHAT, PROMPT_TOKENS).unwrap();
    let row = |token, pos, output| BatchRow { seq: CHAT, token, pos, output };
    let prompt: Vec<BatchRow> = (0..PROMPT_TOKENS)
        .map(|pos| {
            let output = if pos + 1 == PROMPT_TOKENS { RowOutput::Logits } else { RowOutput::Nothing };
            row(1000 + 37 * pos as u32, pos, output)
        })
        .collect();
    engine.forward_rows(&prompt).unwrap();
    let mut seen = vec![bits(engine.logits(0))];
    for pos in PROMPT_TOKENS..PROMPT_TOKENS + STEPS {
        let token = best(seen.last().unwrap());
        engine.kv_mut().append_token_slot(CHAT, pos + 1).unwrap();
        engine.forward_rows(&[row(token, pos, RowOutput::Logits)]).unwrap();
        seen.push(bits(engine.logits(0)));
    }
    seen
}

fn first_border(engine: &InferenceEngine) -> usize {
    let block_bytes = engine.kv().bytes_per_block() / (2 * engine.config().num_layers);
    (2 << 20) / block_bytes
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|value| value.to_bits()).collect()
}

fn best(logits: &[u32]) -> u32 {
    let value = |index: usize| f32::from_bits(logits[index]);
    (0..logits.len()).max_by(|&a, &b| value(a).total_cmp(&value(b))).unwrap() as u32
}

#[test]
fn answers_are_bit_identical_whether_memory_was_mapped_at_load_or_while_decoding() {
    let _gpu = take_gpu();
    for kv_dtype in [KvDType::F16, KvDType::Q8_0] {
        let Some(mut whole) = engine(kv_dtype, Mapping::AtLoad) else { return };
        let expected = chat_across_a_border(&mut whole);
        let whole_bytes = whole.mapped_vram_bytes();
        drop(whole);

        let mut growing = engine(kv_dtype, Mapping::OnFirstUse).unwrap();
        let before = growing.mapped_vram_bytes();
        let got = chat_across_a_border(&mut growing);
        assert!(before < growing.mapped_vram_bytes(), "the chat never crossed a border");
        assert_eq!(capacity(growing.kv()), [CONTEXT_TOKENS; 2], "growth never changes what can fit");
        assert!(growing.mapped_vram_bytes() < whole_bytes);
        assert_eq!(growing.kv().block_table(CHAT).unwrap().last().unwrap().0 as usize / first_border(&growing), 1);
        assert!(got == expected, "{kv_dtype:?}: the logits depend on when memory was mapped");
        assert_eq!(growing.failure(), None);
    }
}

#[test]
fn saved_blocks_are_restored_into_memory_that_was_never_mapped() {
    let _gpu = take_gpu();
    let Some(mut engine) = engine(KvDType::F16, Mapping::OnFirstUse) else { return };
    let before = engine.mapped_vram_bytes();
    let far = 3 * first_border(&engine) + 2;
    engine.kv_mut().allocate_sequence(CHAT, far * KV_BLOCK_SIZE).unwrap();
    let blocks = engine.kv().block_table(CHAT).unwrap()[far - 3..].to_vec();
    let mut random = common::Rng::new(0x6A0F);
    let payload: Vec<u8> = (0..blocks.len() * engine.block_bytes()).map(|_| random.next_u8()).collect();
    let window = SegmentWindow { segment_blocks: blocks.len(), first: 0 };
    engine.copy_in(window, &blocks, &payload).unwrap();
    let mut read = vec![0u8; payload.len()];
    engine.copy_out(window, &blocks, &mut read).unwrap();
    assert!(read == payload);
    assert!(before < engine.mapped_vram_bytes());

    let unmapped = [BlockId(engine.kv().ready_blocks() as u32)];
    let window = SegmentWindow { segment_blocks: 1, first: 0 };
    let one = &mut read[..payload.len() / blocks.len()];
    assert!(engine.copy_in(window, &unmapped, one).is_err() && engine.copy_out(window, &unmapped, one).is_err());
    assert_eq!(engine.failure(), None);
}

#[test]
fn a_loaded_model_gives_all_its_gpu_memory_back() {
    let _gpu = take_gpu();
    let free = || CudaContext::new(DeviceOrdinal(0)).unwrap().mem_info().unwrap().free_bytes;
    let load = || engine(KvDType::Q8_0, Mapping::AtLoad).is_some();
    if !load() {
        return;
    }
    let before = free();
    for _ in 0..3 {
        load();
    }
    let lost = before.saturating_sub(free());
    assert!(lost < 32 << 20, "{} MiB are gone", lost >> 20);
}
