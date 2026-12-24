mod config;
mod pass;

use std::path::{Path, PathBuf};

use crate::cuda::{CudaContext, DevicePtr, PinnedHostBuffer};
use crate::error::{Result, TandemError};
use crate::gguf::GgufFile;
use crate::kv_cache::KV_BLOCK_SIZE;
use crate::memory::vram_arena::align_up;
use crate::memory::{GPU_ALIGNMENT_BYTES, VramArena, VramBudget};
use crate::model::scratch::MAX_BATCH_ROWS;
use crate::model::upload::{MatrixWeight, WeightUploader, gpu_tensor_bytes};
use crate::model::{LoadedModel, ModelConfig};
use crate::ops::dflash::{DflashOps, DraftRows, SELECTOR_TOP_K};
use crate::ops::{AttentionTile, PackedOps, PackedWeight, packed_acts_bytes};
use crate::tensor::TensorView;

pub use config::DflashConfig;
pub(super) use pass::DraftPass;

const CONTEXT: &str = "DraftModel::load";
const WORD_BYTES: usize = 4;
const F16_BYTES: usize = 2;
const REQUEST_WORDS: usize = 4;
const STAGING_BYTES: usize = 32 * 1024 * 1024;
const RESERVE_HELD_BY_THE_MAIN_MODEL: usize = 0;

#[derive(Debug, Clone, PartialEq)]
pub struct DraftBlock {
    pub tokens: Vec<u32>,
    pub chances: Vec<f32>,
}

pub struct DraftFile {
    path: PathBuf,
    gguf: GgufFile,
    config: DflashConfig,
}

impl DraftFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let gguf = GgufFile::open(&path)?;
        gguf.validate_supported_tensors()?;
        let config = DflashConfig::from_gguf(&gguf)?;
        Ok(Self { path, gguf, config })
    }

    pub fn config(&self) -> &DflashConfig {
        &self.config
    }

    pub fn vram_bytes(&self, target: &ModelConfig, kv_blocks: usize) -> Result<usize> {
        self.config.check_target(target)?;
        let sizes = Sizes::of(self, kv_blocks)?;
        Ok(sizes.weights + sizes.kv + sizes.scratch)
    }
}

struct Sizes {
    weights: usize,
    kv: usize,
    plane: usize,
    scratch: usize,
}

impl Sizes {
    fn of(file: &DraftFile, kv_blocks: usize) -> Result<Self> {
        let config = &file.config;
        let weights = file.gguf.tensors.iter().try_fold(0usize, |total, info| {
            Ok::<_, TandemError>(total + align_up(gpu_tensor_bytes(info)?, GPU_ALIGNMENT_BYTES)?)
        })?;
        let plane = align_up(kv_blocks * KV_BLOCK_SIZE * config.kv_dim() * F16_BYTES, GPU_ALIGNMENT_BYTES)?;
        let mut scratch = 0usize;
        DraftBuffers::build(config, |bytes| {
            scratch += align_up(bytes, GPU_ALIGNMENT_BYTES)?;
            Ok(DevicePtr(0))
        })?;
        Ok(Self { weights, kv: 2 * config.num_layers * plane, plane, scratch })
    }
}

struct DraftBuffers {
    features: DevicePtr,
    dynamic: DevicePtr,
    rows: DraftRows,
    candidates: DevicePtr,
    values: DevicePtr,
    previous: DevicePtr,
    next: DevicePtr,
    gate: DevicePtr,
}

impl DraftBuffers {
    fn build(config: &DflashConfig, mut alloc: impl FnMut(usize) -> Result<DevicePtr>) -> Result<Self> {
        let rows = config.block_size;
        let choices = config.draft_steps() * SELECTOR_TOP_K;
        let features = alloc(packed_acts_bytes(MAX_BATCH_ROWS, config.feature_dim()))?;
        let mut words = |count: usize| alloc(count * WORD_BYTES);
        let dynamic = words(rows * config.conv_dim())?;
        let anchor = words(1 + choices)?;
        Ok(Self {
            features,
            dynamic,
            rows: DraftRows {
                token_ids: words(rows)?,
                positions: words(rows)?,
                seq_lens: words(rows)?,
                row_table: words(rows)?,
                tile: words(AttentionTile::WORDS)?,
                anchor,
                count: rows as u32,
            },
            candidates: anchor.byte_add(WORD_BYTES),
            values: words(choices)?,
            previous: words((1 + choices) * config.selector_rank)?,
            next: words(choices * config.selector_rank)?,
            gate: words(rows * config.selector_rank)?,
        })
    }
}

struct DraftPart {
    first_out: usize,
    weight: PackedWeight,
}

struct DraftLayer {
    attn_norm: TensorView,
    attn_q: PackedWeight,
    attn_kv: Vec<DraftPart>,
    attn_q_norm: TensorView,
    attn_k_norm: TensorView,
    attn_output: PackedWeight,
    attn_conv_proj: PackedWeight,
    attn_conv_base: TensorView,
    ffn_norm: TensorView,
    ffn_gate_up: Vec<DraftPart>,
    ffn_down: PackedWeight,
    ffn_conv_proj: PackedWeight,
    ffn_conv_base: TensorView,
}

struct DraftWeights {
    fc: PackedWeight,
    feature_norm: TensorView,
    output_norm: TensorView,
    selector_hidden: PackedWeight,
    selector_previous: PackedWeight,
    selector_next: PackedWeight,
    layers: Vec<DraftLayer>,
}

pub struct DraftModel {
    pub(super) config: DflashConfig,
    ops: DflashOps,
    arena: VramArena,
    weights: DraftWeights,
    pools: Vec<(DevicePtr, DevicePtr)>,
    buffers: DraftBuffers,
    host: PinnedHostBuffer,
    lm_head: PackedWeight,
}

fn packed(weight: MatrixWeight, name: &str) -> Result<PackedWeight> {
    match weight {
        MatrixWeight::Packed(weight) => Ok(weight),
        MatrixWeight::Dense(_) => Err(TandemError::invalid_input(
            CONTEXT,
            format!("tensor '{name}' must be quantized as Q4_K, Q5_0, Q6_K or Q8_0"),
        )),
    }
}

struct DraftReader<'a, 'b>(&'b mut WeightUploader<'a>);

impl DraftReader<'_, '_> {
    fn matrix(&mut self, name: &str) -> Result<PackedWeight> {
        packed(self.0.matrix(name)?, name)
    }

    fn stack(&mut self, names: &[String]) -> Result<Vec<DraftPart>> {
        let parts = self.0.stack(names)?.parts;
        parts
            .into_iter()
            .map(|part| Ok(DraftPart { first_out: part.first_out, weight: packed(part.weight, &names[0])? }))
            .collect()
    }

    fn layer(&mut self, index: usize) -> Result<DraftLayer> {
        let name = |tensor: &str| format!("blk.{index}.{tensor}");
        Ok(DraftLayer {
            attn_norm: self.0.vector(&name("attn_norm.weight"))?,
            attn_q: self.matrix(&name("attn_q.weight"))?,
            attn_kv: self.stack(&["attn_k.weight", "attn_v.weight"].map(name))?,
            attn_q_norm: self.0.vector(&name("attn_q_norm.weight"))?,
            attn_k_norm: self.0.vector(&name("attn_k_norm.weight"))?,
            attn_output: self.matrix(&name("attn_output.weight"))?,
            attn_conv_proj: self.matrix(&name("attn_conv_proj.weight"))?,
            attn_conv_base: self.0.vector(&name("attn_conv_base"))?,
            ffn_norm: self.0.vector(&name("ffn_norm.weight"))?,
            ffn_gate_up: self.stack(&["ffn_gate.weight", "ffn_up.weight"].map(name))?,
            ffn_down: self.matrix(&name("ffn_down.weight"))?,
            ffn_conv_proj: self.matrix(&name("ffn_conv_proj.weight"))?,
            ffn_conv_base: self.0.vector(&name("ffn_conv_base"))?,
        })
    }

    fn weights(&mut self, layers: usize) -> Result<DraftWeights> {
        Ok(DraftWeights {
            fc: self.matrix("fc.weight")?,
            feature_norm: self.0.vector("enc.output_norm.weight")?,
            output_norm: self.0.vector("output_norm.weight")?,
            selector_hidden: self.matrix("selector_hidden.weight")?,
            selector_previous: self.matrix("selector_predecessor.weight")?,
            selector_next: self.matrix("selector_successor.weight")?,
            layers: (0..layers).map(|index| self.layer(index)).collect::<Result<_>>()?,
        })
    }
}

impl DraftModel {
    pub fn load(ctx: &CudaContext, file: &DraftFile, target: &LoadedModel) -> Result<Self> {
        let kv_blocks = target.kv_manager.total_blocks();
        let required = file.vram_bytes(&target.config, kv_blocks)?;
        if target.is_hybrid() {
            return Err(TandemError::invalid_input(CONTEXT, "the main model must run on the GPU in full"));
        }
        let lm_head = packed(target.weights.output_weight, "output.weight")?;
        let config = file.config.clone();
        let sizes = Sizes::of(file, kv_blocks)?;
        let planned = &target.budget;
        let left = planned.usable_bytes.saturating_sub(target.planned_vram_bytes());
        let budget =
            VramBudget::compute(left, planned.live_total_bytes, required, RESERVE_HELD_BY_THE_MAIN_MODEL)?;
        let mut arena = VramArena::new(ctx, &budget, sizes.weights, sizes.kv, sizes.scratch)?;
        let weights = read_weights(ctx, file, &mut arena)?;
        arena.freeze_weights();
        let kv_base = arena.kv_region().ptr;
        let plane = |index: usize| kv_base.byte_add(index * sizes.plane);
        let pools = (0..config.num_layers).map(|layer| (plane(2 * layer), plane(2 * layer + 1))).collect();
        let buffers = DraftBuffers::build(&config, |bytes| Ok(arena.alloc_scratch(bytes)?.ptr))?;
        let host_words = REQUEST_WORDS + 2 * config.draft_steps();
        Ok(Self {
            ops: DflashOps::new(ctx)?,
            host: ctx.alloc_pinned(host_words * WORD_BYTES)?,
            config,
            arena,
            weights,
            pools,
            buffers,
            lm_head,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.arena.total_bytes()
    }

    pub fn block_size(&self) -> usize {
        self.config.block_size
    }

    fn host_ptr(&self, word: usize) -> DevicePtr {
        self.host.device_ptr().byte_add(word * WORD_BYTES)
    }

    pub(super) fn block_tokens(&self, token: u32) -> Vec<u32> {
        let mut tokens = vec![self.config.mask_token; self.config.block_size];
        tokens[0] = token;
        tokens
    }

    pub(super) fn write_request(&mut self, token: u32, position: u32) {
        let request = [token, position, 0, self.config.mask_token];
        let bytes = self.host.as_mut_slice();
        for (slot, word) in bytes.chunks_exact_mut(WORD_BYTES).zip(request) {
            slot.copy_from_slice(&word.to_le_bytes());
        }
    }

    pub(super) fn read_block(&self) -> Result<DraftBlock> {
        let steps = self.config.draft_steps();
        let words: Vec<[u8; WORD_BYTES]> = self.host.as_slice()[REQUEST_WORDS * WORD_BYTES..]
            .chunks_exact(WORD_BYTES)
            .map(|word| [word[0], word[1], word[2], word[3]])
            .collect();
        let tokens: Vec<u32> = words[..steps].iter().map(|word| u32::from_le_bytes(*word)).collect();
        let chances = words[steps..2 * steps].iter().map(|word| f32::from_le_bytes(*word)).collect();
        match tokens.iter().find(|&&token| token as usize >= self.config.vocab_size) {
            Some(token) => Err(TandemError::verification_failed(
                "DraftModel::read_block",
                format!("drafted token {token} is outside the vocabulary"),
            )),
            None => Ok(DraftBlock { tokens, chances }),
        }
    }
}

fn read_weights(ctx: &CudaContext, file: &DraftFile, arena: &mut VramArena) -> Result<DraftWeights> {
    let packer = PackedOps::new(ctx)?;
    let mut uploader = WeightUploader::new(ctx, packer, &file.gguf, arena, &file.path, STAGING_BYTES);
    let weights = DraftReader(&mut uploader).weights(file.config.num_layers)?;
    uploader.finish_during(|| Ok(()))?;
    Ok(weights)
}
