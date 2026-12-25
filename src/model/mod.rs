mod batch_graphs;
mod config;
mod cpu_attention;
mod cpu_pass;
pub mod dflash;
pub mod forward;
mod generate;
mod gpu_pass;
mod kv_transfer;
mod layout;
pub mod scratch;
mod shapes;
mod short_context;
mod stream;
mod token_table;
mod upload;
mod upload_ring;
mod weight_copy;

use std::path::Path;

use crate::cpu::can_dequantize;
use crate::cuda::{CudaContext, DevicePtr};
use crate::error::{Result, TandemError};
use crate::gguf::{ChunkedWeightReader, GgufFile};
use crate::kv_cache::{KV_BLOCK_SIZE, PagedKvManager};
pub use crate::kv_cache::KvDType;
use crate::memory::vram_arena::align_up;
use crate::memory::{
    DEFAULT_PINNED_POOL_BYTES, DEFAULT_STAGING_CHUNK_BYTES,
    DenseSplitPlan, GPU_ALIGNMENT_BYTES, GrowingKv, HostRamBudget,
    HostRamSnapshot, MIN_FREE_HOST_RAM_FLOOR_BYTES, VramArena, VramBudget, VramRequest,
    plan_staging_ring_bytes,
};
use crate::ops::AttentionOps;
use crate::tensor::{DType, Device, TensorView};
use crate::tokenizer::Tokenizer;

pub use config::{ModelArch, ModelConfig};
pub use cpu_pass::CpuKvCache;
use dflash::DraftFile;
pub use stream::StreamSlots;
pub(crate) use generate::verify_round;
pub use generate::{DraftStats, GenerateOptions, GenerateResult, StopReason};
use layout::{BlockCosts, Layout, LayoutRequest, MovableTable, TablePlace};
use scratch::{ScratchLayout, ScratchOptions};
pub use short_context::ShortContext;
pub use token_table::TokenTable;
pub use upload::{MatrixWeight, StackedPart, StackedWeight};
use upload::{WeightUploader, gpu_tensor_bytes, is_packed, open_model};

pub const DEFAULT_CONTEXT_CAP: usize = 2048;
const TOKEN_TABLE: &str = "token_embd.weight";

/// Host RAM held back for the runtime, the tokenizer and I/O staging on top of the free floor.
const HOST_RUNTIME_RESERVE_BYTES: usize = 256 * 1024 * 1024;
const TOKENS_READY_AT_LOAD: usize = 4096;

#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub attn_norm: TensorView,
    pub attn_qkv: StackedWeight,
    pub attn_qkv_bias: Option<TensorView>,
    pub attn_q_norm: Option<TensorView>,
    pub attn_k_norm: Option<TensorView>,
    pub attn_output: MatrixWeight,
    pub ffn_norm: TensorView,
    pub ffn_gate_up: StackedWeight,
    pub ffn_down: MatrixWeight,
}

#[derive(Debug, Clone)]
pub struct ModelWeights {
    pub token_embd: TokenTable,
    pub output_norm: TensorView,
    pub output_weight: MatrixWeight,
    pub layers: Vec<LayerWeights>,
}

#[derive(Debug, Clone)]
pub struct CpuTensor {
    pub data: Vec<u8>,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
}

impl CpuTensor {
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        if self.dtype != DType::F32 {
            return Err(TandemError::invalid_input(
                "CpuTensor::as_f32_slice",
                format!("expected F32 tensor, got {}", self.dtype),
            ));
        }
        if self.data.len() % 4 != 0 {
            return Err(TandemError::invalid_input(
                "CpuTensor::as_f32_slice",
                format!("F32 byte length {} is not divisible by 4", self.data.len()),
            ));
        }
        let (prefix, floats, suffix) = unsafe { self.data.align_to::<f32>() };
        if !prefix.is_empty() || !suffix.is_empty() {
            return Err(TandemError::invalid_input(
                "CpuTensor::as_f32_slice",
                "F32 buffer is not 4-byte aligned",
            ));
        }
        Ok(floats)
    }
}

#[derive(Debug, Clone)]
pub struct CpuLayerWeights {
    pub attn_norm: Vec<f32>,
    pub attn_q: CpuTensor,
    pub attn_q_bias: Option<Vec<f32>>,
    pub attn_k: CpuTensor,
    pub attn_k_bias: Option<Vec<f32>>,
    pub attn_v: CpuTensor,
    pub attn_v_bias: Option<Vec<f32>>,
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub attn_output: CpuTensor,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: CpuTensor,
    pub ffn_up: CpuTensor,
    pub ffn_down: CpuTensor,
}

pub struct LoadedModel {
    pub config: ModelConfig,
    pub short_context: Option<ShortContext>,
    pub tokenizer: Tokenizer,
    pub budget: VramBudget,
    pub host_budget: HostRamBudget,
    pub split_plan: DenseSplitPlan,
    pub arena: VramArena,
    pub weights: ModelWeights,
    pub cpu_layers: Vec<CpuLayerWeights>,
    pub cpu_kv_cache: Option<CpuKvCache>,
    pub stream_slots: Option<StreamSlots>,
    pub kv_manager: PagedKvManager,
    pub kv_dtype: KvDType,
    pub narrowed_by_drafter: bool,
    pub kv_layer_plane_bytes: usize,
    pub kv_planned_bytes: usize,
    pub k_pools: Vec<DevicePtr>,
    pub v_pools: Vec<DevicePtr>,
    pub scratch: ScratchLayout,
    pub total_weight_bytes_loaded: u64,
}

impl LoadedModel {
    pub fn load(
        ctx: &CudaContext,
        model_path: impl AsRef<Path>,
        ctx_override: Option<usize>,
        vram_ceiling_bytes: Option<usize>,
    ) -> Result<Self> {
        Self::load_with_options(
            ctx,
            model_path,
            ctx_override,
            vram_ceiling_bytes,
            KvDType::F16,
            None,
        )
    }

    pub fn load_with_kv_dtype(
        ctx: &CudaContext,
        model_path: impl AsRef<Path>,
        ctx_override: Option<usize>,
        vram_ceiling_bytes: Option<usize>,
        kv_dtype: KvDType,
    ) -> Result<Self> {
        Self::load_with_options(
            ctx,
            model_path,
            ctx_override,
            vram_ceiling_bytes,
            kv_dtype,
            None,
        )
    }

    pub fn load_with_options(
        ctx: &CudaContext,
        model_path: impl AsRef<Path>,
        ctx_override: Option<usize>,
        vram_ceiling_bytes: Option<usize>,
        kv_dtype: impl Into<Option<KvDType>>,
        requested_gpu_layers: Option<usize>,
    ) -> Result<Self> {
        Self::load_beside(ctx, model_path, ctx_override, vram_ceiling_bytes, kv_dtype, requested_gpu_layers, None)
    }

    pub fn load_beside(
        ctx: &CudaContext,
        model_path: impl AsRef<Path>,
        ctx_override: Option<usize>,
        vram: impl Into<VramRequest>,
        kv_dtype: impl Into<Option<KvDType>>,
        requested_gpu_layers: Option<usize>,
        drafter: Option<&DraftFile>,
    ) -> Result<Self> {
        let path_ref = model_path.as_ref();
        let (gguf, packer) = open_model(ctx, path_ref)?;
        gguf.validate_supported_tensors()?;
        let mut config = ModelConfig::from_gguf(&gguf, ctx_override)?;
        shapes::validate_tensor_shapes(&gguf, &config)?;

        let shared_weights_bytes = compute_shared_weights_bytes(&gguf, &config)?;
        let layer_byte_sizes = compute_per_layer_weights_bytes(&gguf, &config)?;
        let shared_gpu_bytes = shared_weights_bytes.checked_add(AttentionOps::DEVICE_BYTES).ok_or_else(|| {
            TandemError::invalid_input("LoadedModel::load_with_options", "shared GPU bytes overflow")
        })?;

        let all_packed = all_weights_packed(&gguf, &config);
        let ffn_gated = all_ffn_gated(&gguf, &config);
        let draft_logits_bytes = drafter.map_or(0, |file| {
            dflash::MOST_USERS_IN_A_PASS * file.config().block_size * file.config().vocab_size * size_of::<f32>()
        });
        let scratch_options = |kv_dtype: KvDType| ScratchOptions {
            kv_dtype,
            all_packed,
            has_drafter: drafter.is_some(),
            draft_logits_bytes,
            ffn_gated,
        };
        let movable_table = movable_table(&gguf, &config)?;
        let costs_of = |blocks, kv_dtype| {
            Ok(BlockCosts {
                scratch_bytes: ScratchLayout::required_bytes_for(&config, blocks, scratch_options(kv_dtype))?,
                drafter_bytes: drafter.map_or(Ok(0), |file| file.vram_bytes(&config, blocks))?,
            })
        };
        let VramRequest { limit_bytes, reserve_bytes, full_context } = vram.into();
        let budget = VramBudget::query(ctx, limit_bytes.unwrap_or(usize::MAX), reserve_bytes)?;

        let host_snapshot = HostRamSnapshot::query()?;
        let staging_ring_bytes = plan_staging_ring_bytes(
            host_snapshot.available_physical_bytes,
            MIN_FREE_HOST_RAM_FLOOR_BYTES,
            DEFAULT_STAGING_CHUNK_BYTES,
            DEFAULT_PINNED_POOL_BYTES,
        )?;
        let host_budget = HostRamBudget::compute(
            host_snapshot,
            MIN_FREE_HOST_RAM_FLOOR_BYTES,
            staging_ring_bytes,
            HOST_RUNTIME_RESERVE_BYTES,
        )?;
        let request = LayoutRequest {
            config: &config,
            layer_byte_sizes: &layer_byte_sizes,
            shared_gpu_bytes,
            movable_table,
            costs_of: &costs_of,
            context_blocks: PagedKvManager::blocks_for_tokens(config.max_context_length).max(1),
            budget: &budget,
            host_budget: &host_budget,
            gpu_layers: requested_gpu_layers,
            full_context,
        };
        let layout = match drafter {
            Some(_) => request.choose_beside_drafter(kv_dtype.into())?,
            None => request.choose(kv_dtype.into())?,
        };
        let Layout { kv_dtype, kv_planes, slot_weight_bytes, slot_plane_bytes, stream_bytes, .. } = layout;
        let Layout { split_plan, narrowed_by_drafter, table_place, kv_blocks, scratch_bytes, .. } = layout;
        let requested_context = config.max_context_length;
        config.max_context_length = requested_context.min(kv_blocks * KV_BLOCK_SIZE);
        let short_context = ShortContext::of(config.max_context_length, requested_context, drafter.is_some());
        let moved_table = movable_table.filter(|_| table_place == TablePlace::MainMemory);
        let shared_weights_bytes = shared_weights_bytes - moved_table.map_or(0, |table| table.gpu_bytes);

        let gpu_weights_bytes = align_up(
            shared_weights_bytes
                .checked_add(split_plan.gpu_weight_bytes)
                .and_then(|bytes| bytes.checked_add(stream_bytes))
                .ok_or_else(|| {
                    TandemError::invalid_input("LoadedModel::load_with_options", "GPU weights overflow")
                })?,
            GPU_ALIGNMENT_BYTES,
        )?;
        budget.admit(gpu_weights_bytes + scratch_bytes + kv_planes.mapped_bytes(kv_blocks))?;
        let mut arena = VramArena::new(ctx, &budget, gpu_weights_bytes, 0, scratch_bytes)?;

        let mut uploader = WeightUploader::new(ctx, packer, &gguf, &mut arena, path_ref, staging_ring_bytes);

        let gpu_table = moved_table.is_none().then(|| uploader.matrix(TOKEN_TABLE)).transpose()?;
        let output_norm = uploader.vector("output_norm.weight")?;
        let output_weight = match gpu_table {
            Some(table) if config.tie_word_embeddings => table,
            _ => uploader.matrix("output.weight")?,
        };

        let mut layers = Vec::with_capacity(split_plan.gpu_layers);
        for l in 0..split_plan.gpu_layers {
            let name = |tensor: &str| format!("blk.{l}.{tensor}");
            layers.push(LayerWeights {
                attn_norm: uploader.vector(&name("attn_norm.weight"))?,
                attn_qkv: uploader.stack(&["attn_q.weight", "attn_k.weight", "attn_v.weight"].map(name))?,
                attn_qkv_bias: uploader
                    .optional_vector_stack(&["attn_q.bias", "attn_k.bias", "attn_v.bias"].map(name))?,
                attn_q_norm: uploader.optional_vector(&name("attn_q_norm.weight"))?,
                attn_k_norm: uploader.optional_vector(&name("attn_k_norm.weight"))?,
                attn_output: uploader.matrix(&name("attn_output.weight"))?,
                ffn_norm: uploader.vector(&name("ffn_norm.weight"))?,
                ffn_gate_up: uploader.stack(&["ffn_gate.weight", "ffn_up.weight"].map(name))?,
                ffn_down: uploader.matrix(&name("ffn_down.weight"))?,
            });
        }

        let (mut total_loaded, tokenizer) = uploader.finish_during(|| Tokenizer::from_gguf(&gguf))?;
        let stream_slots = (stream_bytes > 0)
            .then(|| StreamSlots::allocate(&mut arena, slot_weight_bytes, slot_plane_bytes))
            .transpose()?;
        arena.freeze_weights();

        // Load CPU overflow layers via ChunkedWeightReader (never mmap!).
        let mut reader = ChunkedWeightReader::open(path_ref, &gguf, DEFAULT_STAGING_CHUNK_BYTES)?;
        let token_embd = match gpu_table {
            Some(table) => TokenTable::Gpu(table),
            None => TokenTable::MainMemory(read_cpu_tensor(&gguf, &mut reader, TOKEN_TABLE, true, &mut total_loaded)?),
        };
        let mut cpu_layers = Vec::with_capacity(split_plan.cpu_layers);
        for l in split_plan.gpu_layers..config.num_layers {
            let attn_norm = read_cpu_f32_vec(&gguf, &mut reader, &format!("blk.{l}.attn_norm.weight"), &mut total_loaded)?;
            let attn_q = read_cpu_tensor(&gguf, &mut reader, &format!("blk.{l}.attn_q.weight"), true, &mut total_loaded)?;
            let attn_k = read_cpu_tensor(&gguf, &mut reader, &format!("blk.{l}.attn_k.weight"), true, &mut total_loaded)?;
            let attn_v = read_cpu_tensor(&gguf, &mut reader, &format!("blk.{l}.attn_v.weight"), true, &mut total_loaded)?;
            let attn_output = read_cpu_tensor(&gguf, &mut reader, &format!("blk.{l}.attn_output.weight"), true, &mut total_loaded)?;
            let ffn_norm = read_cpu_f32_vec(&gguf, &mut reader, &format!("blk.{l}.ffn_norm.weight"), &mut total_loaded)?;
            let ffn_gate = read_cpu_tensor(&gguf, &mut reader, &format!("blk.{l}.ffn_gate.weight"), true, &mut total_loaded)?;
            let ffn_up = read_cpu_tensor(&gguf, &mut reader, &format!("blk.{l}.ffn_up.weight"), true, &mut total_loaded)?;
            let ffn_down = read_cpu_tensor(&gguf, &mut reader, &format!("blk.{l}.ffn_down.weight"), true, &mut total_loaded)?;

            let mut read_opt_f32 = |name: String| -> Result<Option<Vec<f32>>> {
                if gguf.tensor(&name).is_some() {
                    Ok(Some(read_cpu_f32_vec(&gguf, &mut reader, &name, &mut total_loaded)?))
                } else {
                    Ok(None)
                }
            };

            let attn_q_bias = read_opt_f32(format!("blk.{l}.attn_q.bias"))?;
            let attn_k_bias = read_opt_f32(format!("blk.{l}.attn_k.bias"))?;
            let attn_v_bias = read_opt_f32(format!("blk.{l}.attn_v.bias"))?;
            let attn_q_norm = read_opt_f32(format!("blk.{l}.attn_q_norm.weight"))?;
            let attn_k_norm = read_opt_f32(format!("blk.{l}.attn_k_norm.weight"))?;

            cpu_layers.push(CpuLayerWeights {
                attn_norm,
                attn_q,
                attn_q_bias,
                attn_k,
                attn_k_bias,
                attn_v,
                attn_v_bias,
                attn_q_norm,
                attn_k_norm,
                attn_output,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let cpu_kv_cache = (split_plan.cpu_layers > 0)
            .then(|| CpuKvCache::new(&config, split_plan.cpu_layers, kv_blocks));

        let first_blocks = PagedKvManager::blocks_for_tokens(TOKENS_READY_AT_LOAD);
        let kv_memory = (kv_planes.count > 0)
            .then(|| GrowingKv::reserve(ctx, kv_planes, first_blocks, kv_blocks))
            .transpose()?;
        let planes: Vec<DevicePtr> =
            kv_memory.iter().flat_map(|kv| (0..kv_planes.count).map(|index| kv.plane(index))).collect();
        let (k_pools, v_pools) = planes.chunks_exact(2).map(|pair| (pair[0], pair[1])).unzip();

        let kv_manager = PagedKvManager::new(config.kv_config_for(kv_dtype), kv_blocks)?;
        let kv_manager = match kv_memory {
            Some(memory) => kv_manager.backed_by(Box::new(memory)),
            None => kv_manager,
        };
        let scratch = ScratchLayout::allocate_for(&mut arena, &config, kv_blocks, scratch_options(kv_dtype))?;

        Ok(Self {
            config,
            short_context,
            tokenizer,
            budget,
            host_budget,
            split_plan,
            arena,
            weights: ModelWeights {
                token_embd,
                output_norm,
                output_weight,
                layers,
            },
            cpu_layers,
            cpu_kv_cache,
            stream_slots,
            kv_manager,
            kv_dtype,
            narrowed_by_drafter,
            kv_layer_plane_bytes: kv_planes.stride_bytes,
            kv_planned_bytes: kv_planes.mapped_bytes(kv_blocks),
            k_pools,
            v_pools,
            scratch,
            total_weight_bytes_loaded: total_loaded,
        })
    }

    pub fn is_hybrid(&self) -> bool {
        self.split_plan.is_hybrid()
    }

    pub fn planned_vram_bytes(&self) -> usize {
        self.arena.total_bytes() + self.kv_planned_bytes
    }

    pub fn mapped_vram_bytes(&self) -> usize {
        self.arena.total_bytes() + self.kv_manager.mapped_bytes()
    }

    pub fn kv_layer_bytes(&self) -> usize {
        self.kv_layer_plane_bytes
    }

    pub fn device(&self) -> Device {
        self.arena.device()
    }
}

fn read_cpu_tensor<R: std::io::Read + std::io::Seek>(
    gguf: &GgufFile,
    reader: &mut ChunkedWeightReader<R>,
    name: &str,
    is_matrix_weight: bool,
    total_loaded: &mut u64,
) -> Result<CpuTensor> {
    let info = gguf.tensor(name).ok_or_else(|| {
        TandemError::invalid_input(
            "read_cpu_tensor",
            format!("missing required tensor '{name}'"),
        )
    })?;
    let dtype = info.dtype.ok_or_else(|| {
        TandemError::invalid_input(
            "read_cpu_tensor",
            format!("tensor '{}' has unsupported dtype {}", info.name, info.type_name()),
        )
    })?;
    let mut data = vec![0u8; info.byte_len];
    let mut offset = 0usize;
    while offset < info.byte_len {
        let to_read = (info.byte_len - offset).min(DEFAULT_STAGING_CHUNK_BYTES);
        let read_n = reader.read_tensor_chunk(info, offset, &mut data[offset..offset + to_read])?;
        if read_n != to_read {
            return Err(TandemError::invalid_input(
                "read_cpu_tensor",
                format!(
                    "short read for CPU tensor '{}': expected {to_read} bytes at offset {offset}, got {read_n}",
                    info.name
                ),
            ));
        }
        offset += read_n;
        *total_loaded = total_loaded.saturating_add(read_n as u64);
    }

    let (rows, cols) = if is_matrix_weight && info.dims.len() == 2 {
        (info.dims[1] as usize, info.dims[0] as usize)
    } else if info.dims.len() == 1 {
        (1, info.dims[0] as usize)
    } else {
        (1, info.dims.iter().map(|&d| d as usize).product())
    };

    Ok(CpuTensor {
        data,
        dtype,
        rows,
        cols,
    })
}

fn read_cpu_f32_vec<R: std::io::Read + std::io::Seek>(
    gguf: &GgufFile,
    reader: &mut ChunkedWeightReader<R>,
    name: &str,
    total_loaded: &mut u64,
) -> Result<Vec<f32>> {
    let t = read_cpu_tensor(gguf, reader, name, false, total_loaded)?;
    match t.dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(t.data.len() / 4);
            for chunk in t.data.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(t.data.len() / 2);
            for chunk in t.data.chunks_exact(2) {
                out.push(crate::cpu::f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        other => Err(TandemError::invalid_input(
            "read_cpu_f32_vec",
            format!("CPU norm/bias tensor '{name}' has unsupported dtype {other} (expected F32 or F16)"),
        )),
    }
}

fn all_weights_packed(gguf: &GgufFile, config: &ModelConfig) -> bool {
    let packed_tensor = |name: &str| {
        gguf.tensor(name)
            .and_then(|info| info.dtype)
            .is_some_and(is_packed)
    };
    if !config.tie_word_embeddings && !packed_tensor("output.weight") {
        return false;
    }
    if config.tie_word_embeddings && !packed_tensor(TOKEN_TABLE) {
        return false;
    }
    (0..config.num_layers).all(|l| {
        [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ]
        .into_iter()
        .all(|suffix| packed_tensor(&format!("blk.{l}.{suffix}")))
    })
}

fn all_ffn_gated(gguf: &GgufFile, config: &ModelConfig) -> bool {
    let ffn = config.ffn_dim;
    if ffn == 0 || ffn % 128 != 0 || (2 * ffn).div_ceil(crate::ops::packed::GROUP_OUTS) <= 128 {
        return false;
    }
    let dtype_of = |name: &str| gguf.tensor(name).and_then(|info| info.dtype);
    (0..config.num_layers).all(|l| {
        let gate = dtype_of(&format!("blk.{l}.ffn_gate.weight"));
        let up = dtype_of(&format!("blk.{l}.ffn_up.weight"));
        let down = dtype_of(&format!("blk.{l}.ffn_down.weight"));
        matches!(gate, Some(DType::Q4K | DType::Q5_0 | DType::Q8_0))
            && gate == up
            && down.is_some_and(is_packed)
    })
}

fn movable_table(gguf: &GgufFile, config: &ModelConfig) -> Result<Option<MovableTable>> {
    let table = gguf.tensor(TOKEN_TABLE).filter(|info| info.dtype.is_some_and(can_dequantize));
    let Some(info) = table.filter(|_| !config.tie_word_embeddings) else {
        return Ok(None);
    };
    let gpu_bytes = align_up(gpu_tensor_bytes(info)?, GPU_ALIGNMENT_BYTES)?;
    Ok(Some(MovableTable { gpu_bytes, host_bytes: info.byte_len }))
}

fn compute_shared_weights_bytes(gguf: &GgufFile, config: &ModelConfig) -> Result<usize> {
    let mut total = 0usize;
    let add_name = |total: &mut usize, name: &str| -> Result<()> {
        let info = gguf.tensor(name).ok_or_else(|| {
            TandemError::invalid_input(
                "compute_shared_weights_bytes",
                format!("missing required tensor '{name}'"),
            )
        })?;
        let aligned = align_up(gpu_tensor_bytes(info)?, GPU_ALIGNMENT_BYTES)?;
        *total = total.checked_add(aligned).ok_or_else(|| {
            TandemError::invalid_input("compute_shared_weights_bytes", "weight size overflow")
        })?;
        Ok(())
    };

    add_name(&mut total, TOKEN_TABLE)?;
    add_name(&mut total, "output_norm.weight")?;
    if !config.tie_word_embeddings {
        add_name(&mut total, "output.weight")?;
    }
    align_up(total, GPU_ALIGNMENT_BYTES)
}

fn compute_per_layer_weights_bytes(gguf: &GgufFile, config: &ModelConfig) -> Result<Vec<usize>> {
    let mut sizes = Vec::with_capacity(config.num_layers);
    for l in 0..config.num_layers {
        let mut layer_total = 0usize;
        let add_name = |total: &mut usize, name: &str| -> Result<()> {
            let info = gguf.tensor(name).ok_or_else(|| {
                TandemError::invalid_input(
                    "compute_per_layer_weights_bytes",
                    format!("missing required tensor '{name}'"),
                )
            })?;
            let aligned = align_up(gpu_tensor_bytes(info)?, GPU_ALIGNMENT_BYTES)?;
            *total = total.checked_add(aligned).ok_or_else(|| {
                TandemError::invalid_input(
                    "compute_per_layer_weights_bytes",
                    "layer weight size overflow",
                )
            })?;
            Ok(())
        };
        let add_opt = |total: &mut usize, name: String| -> Result<()> {
            if gguf.tensor(&name).is_some() {
                add_name(total, &name)?;
            }
            Ok(())
        };

        add_name(&mut layer_total, &format!("blk.{l}.attn_norm.weight"))?;
        add_name(&mut layer_total, &format!("blk.{l}.attn_q.weight"))?;
        add_name(&mut layer_total, &format!("blk.{l}.attn_k.weight"))?;
        add_name(&mut layer_total, &format!("blk.{l}.attn_v.weight"))?;
        add_name(&mut layer_total, &format!("blk.{l}.attn_output.weight"))?;
        add_name(&mut layer_total, &format!("blk.{l}.ffn_norm.weight"))?;
        add_name(&mut layer_total, &format!("blk.{l}.ffn_gate.weight"))?;
        add_name(&mut layer_total, &format!("blk.{l}.ffn_up.weight"))?;
        add_name(&mut layer_total, &format!("blk.{l}.ffn_down.weight"))?;
        add_opt(&mut layer_total, format!("blk.{l}.attn_q.bias"))?;
        add_opt(&mut layer_total, format!("blk.{l}.attn_k.bias"))?;
        add_opt(&mut layer_total, format!("blk.{l}.attn_v.bias"))?;
        add_opt(&mut layer_total, format!("blk.{l}.attn_q_norm.weight"))?;
        add_opt(&mut layer_total, format!("blk.{l}.attn_k_norm.weight"))?;
        sizes.push(layer_total);
    }
    Ok(sizes)
}
