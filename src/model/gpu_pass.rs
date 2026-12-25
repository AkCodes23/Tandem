//! Launch order of one forward pass on the GPU. The captured decode graph runs it with one row,
//! and the batched path runs it with many.

use crate::cuda::{CudaContext, CudaStream, DevicePtr};
use crate::error::Result;
use crate::model::{KvDType, LayerWeights, LoadedModel, MatrixWeight, StackedPart, StackedWeight};
use crate::ops::{
    AttentionOps, FusedOps, GpuOps, HeadKvOut, HeadProjection, HeadShape, KvTables, PackedOps, Rope,
    RowBuffer,
};
use crate::tensor::TensorView;

const F32_BYTES: usize = size_of::<f32>();
const F16_BYTES: usize = 2;

pub(super) struct GpuKernels {
    pub ops: GpuOps,
    pub packed: PackedOps,
    pub attn: AttentionOps,
    pub fused: FusedOps,
}

impl GpuKernels {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        Ok(Self {
            ops: GpuOps::new(ctx)?,
            packed: PackedOps::new(ctx)?,
            attn: AttentionOps::new(ctx)?,
            fused: FusedOps::new(ctx)?,
        })
    }
}

/// Device addresses of the per-row inputs a pass reads.
#[derive(Clone, Copy)]
pub(super) struct RowInputs {
    pub count: u32,
    pub token_ids: DevicePtr,
    pub positions: DevicePtr,
    pub seq_lens: DevicePtr,
    pub tables: KvTables,
    pub tiles: DevicePtr,
    pub tile_count: u32,
    /// Leading rows that `tiles` covers. Every later row attends on its own.
    pub tiled_rows: u32,
}

pub(super) struct GpuPass<'a> {
    pub kernels: &'a GpuKernels,
    pub stream: &'a CudaStream,
    pub model: &'a LoadedModel,
    pub rows: RowInputs,
    pub greedy_out: DevicePtr,
}

pub(super) struct GpuLayer<'a> {
    pub weights: &'a LayerWeights,
    pub kv_dtype: KvDType,
    pub k_pool: DevicePtr,
    pub v_pool: DevicePtr,
    pub residual_pending: bool,
}

fn reads_acts(weight: &MatrixWeight) -> bool {
    matches!(weight, MatrixWeight::Packed(_))
}

impl GpuPass<'_> {
    /// Embeds every row and runs all GPU layers. The last layer's FFN output stays in `proj_f32`,
    /// not yet added to `x_f32`.
    pub fn embed_and_run_layers(&self) -> Result<()> {
        self.embed_and_tap_layers(|_| Ok(()))
    }

    pub fn embed_and_tap_layers(&self, tap: impl Fn(usize) -> Result<()>) -> Result<()> {
        let RowInputs { count, token_ids, .. } = self.rows;
        let model = self.model;
        model.weights.token_embd.launch_lookup(self.kernels, self.stream, token_ids, model.scratch.x_f32, count)?;
        for (index, weights) in model.weights.layers.iter().enumerate() {
            let layer = GpuLayer {
                weights,
                kv_dtype: model.kv_dtype,
                k_pool: model.k_pools[index],
                v_pool: model.v_pools[index],
                residual_pending: index > 0,
            };
            self.normalize_attention_input(&layer)?;
            tap(index)?;
            self.finish_layer(&layer)?;
        }
        Ok(())
    }

    pub fn run_layer(&self, layer: &GpuLayer<'_>) -> Result<()> {
        self.normalize_attention_input(layer)?;
        self.finish_layer(layer)
    }

    fn finish_layer(&self, layer: &GpuLayer<'_>) -> Result<()> {
        self.project_heads(layer)?;
        self.attend(layer)?;
        self.feed_forward(layer)
    }

    /// Adds the last layer's FFN output to the residual stream of every row.
    pub fn finish_residual(&self) -> Result<()> {
        let sc = &self.model.scratch;
        let elements = self.rows.count * self.model.config.hidden_dim as u32;
        self.kernels.ops.add_residual_f32(self.stream, sc.x_f32, sc.proj_f32, elements)
    }

    /// Writes logits for `count` rows starting at `first_row` into `logits_f32`, and the token of
    /// each row's largest logit into `greedy_out`.
    /// `residual_pending` says whether the last FFN output still has to be added.
    pub fn compute_logits(&self, first_row: u32, count: u32, residual_pending: bool) -> Result<()> {
        let sc = &self.model.scratch;
        let weights = &self.model.weights;
        let skip = first_row as usize * self.model.config.hidden_dim * F32_BYTES;
        let residual = residual_pending.then(|| sc.proj_f32.byte_add(skip));
        let readers = std::iter::once(&weights.output_weight);
        self.normalize(sc.x_f32.byte_add(skip), residual, &weights.output_norm, readers, count)?;
        let vocab = self.model.config.vocab_size as u32;
        let logits = RowBuffer { ptr: sc.logits_f32, stride: vocab };
        self.linear(&weights.output_weight, self.hidden_rows(sc.norm_f32), logits, count)?;
        self.kernels.ops.greedy_tokens_f32(self.stream, sc.logits_f32, self.greedy_out, count, vocab)
    }

    fn normalize_attention_input(&self, layer: &GpuLayer<'_>) -> Result<()> {
        let sc = &self.model.scratch;
        let lw = layer.weights;
        let residual = layer.residual_pending.then_some(sc.proj_f32);
        self.normalize(sc.x_f32, residual, &lw.attn_norm, lw.attn_qkv.weights(), self.rows.count)
    }

    fn normalize<'w>(
        &self,
        x: DevicePtr,
        residual: Option<DevicePtr>,
        weight: &TensorView,
        mut readers: impl Iterator<Item = &'w MatrixWeight> + Clone,
        rows: u32,
    ) -> Result<()> {
        let GpuKernels { ops, fused, .. } = self.kernels;
        let (s, sc) = (self.stream, &self.model.scratch);
        let hidden = self.model.config.hidden_dim as u32;
        let eps = self.model.config.rms_eps;
        let weight = weight.device_ptr()?;
        if readers.clone().all(reads_acts) {
            return match residual {
                Some(r) => fused.fused_add_rmsnorm_acts(s, x, r, weight, sc.acts, rows, hidden, eps),
                None => fused.fused_rmsnorm_acts(s, x, weight, sc.acts, rows, hidden, eps),
            };
        }
        match residual {
            Some(r) => fused.fused_add_rmsnorm_f32(s, x, r, weight, sc.norm_f32, rows, hidden, eps)?,
            None => ops.rmsnorm_f32(s, x, weight, sc.norm_f32, rows, hidden, eps)?,
        }
        if readers.any(reads_acts) {
            self.quantize(sc.norm_f32, hidden, rows)?;
        }
        Ok(())
    }

    fn project_heads(&self, layer: &GpuLayer<'_>) -> Result<()> {
        let sc = &self.model.scratch;
        let cfg = &self.model.config;
        let RowInputs { positions, tables, .. } = self.rows;
        let GpuLayer { weights: lw, kv_dtype, k_pool, v_pool, .. } = *layer;
        self.multiply_stack(&lw.attn_qkv, sc.heads_f32)?;

        let address = |tensor: &Option<TensorView>| tensor.as_ref().map(TensorView::device_ptr).transpose();
        let kv_out = match kv_dtype {
            KvDType::F16 => HeadKvOut::CacheF16 { k_cache: k_pool, v_cache: v_pool },
            KvDType::Q8_0 => HeadKvOut::RowsF32 { k: sc.k_f32, v: sc.v_f32 },
        };
        self.kernels.fused.fused_heads(
            self.stream,
            &HeadProjection {
                heads: sc.heads_f32,
                bias: address(&lw.attn_qkv_bias)?,
                q_norm: address(&lw.attn_q_norm)?,
                k_norm: address(&lw.attn_k_norm)?,
                eps: cfg.rms_eps,
                q_out: sc.q_f16,
                kv_out,
                tables,
                positions,
                shape: HeadShape {
                    num_q_heads: cfg.num_heads as u32,
                    num_kv_heads: cfg.num_kv_heads as u32,
                    head_dim: cfg.head_dim as u32,
                },
                rope: Rope { theta: cfg.rope_theta, layout: cfg.arch.rope_layout() },
            },
        )?;
        if kv_dtype == KvDType::Q8_0 {
            self.kernels.attn.kv_cache_write_q8_0(
                self.stream, sc.k_f32, sc.v_f32, k_pool, v_pool, tables, positions,
                cfg.num_kv_heads as i32, cfg.head_dim as i32,
            )?;
        }
        Ok(())
    }

    /// Every row's K/V is already in the cache, which is what lets later rows of a sequence see
    /// earlier rows of the same batch.
    fn attend(&self, layer: &GpuLayer<'_>) -> Result<()> {
        let sc = &self.model.scratch;
        let count = self.rows.count;
        let q_dim = self.model.config.q_dim() as u32;
        self.attention(layer)?;

        let weight = &layer.weights.attn_output;
        if reads_acts(weight) {
            self.kernels.packed.quantize_f16(self.stream, sc.attn_f16, sc.acts, count, q_dim)?;
        } else {
            self.kernels.ops.f16_to_f32_vec(self.stream, sc.attn_f16, sc.attn_f32, count * q_dim)?;
        }
        self.linear(weight, RowBuffer { ptr: sc.attn_f32, stride: q_dim }, self.hidden_rows(sc.proj_f32), count)
    }

    /// Reads `q_f16` and the K/V pools, and writes `attn_f16`.
    fn attention(&self, layer: &GpuLayer<'_>) -> Result<()> {
        let attn = &self.kernels.attn;
        let sc = &self.model.scratch;
        let cfg = &self.model.config;
        let GpuLayer { kv_dtype, k_pool, v_pool, .. } = *layer;
        let RowInputs { count, seq_lens, tables, tiles, tile_count, tiled_rows, .. } = self.rows;
        let (heads, kv_heads, head_dim) =
            (cfg.num_heads as i32, cfg.num_kv_heads as i32, cfg.head_dim as i32);
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        if tile_count > 0 {
            attn.paged_gqa_tiles(
                self.stream, kv_dtype, sc.q_f16, k_pool, v_pool, tables, tiles, tile_count, seq_lens,
                sc.attn_f16, heads, kv_heads, head_dim, scale,
            )?;
        }
        if tiled_rows == count {
            return Ok(());
        }
        let skip = tiled_rows as usize * cfg.q_dim() * F16_BYTES;
        let decode = match kv_dtype {
            KvDType::F16 => AttentionOps::paged_gqa_decode_f16,
            KvDType::Q8_0 => AttentionOps::paged_gqa_decode_q8_0,
        };
        decode(
            attn,
            self.stream,
            sc.q_f16.byte_add(skip),
            k_pool,
            v_pool,
            tables.slice_rows(tiled_rows, count - tiled_rows),
            seq_lens.byte_add(tiled_rows as usize * size_of::<u32>()),
            sc.attn_f16.byte_add(skip),
            heads,
            kv_heads,
            head_dim,
            scale,
            0.0,
        )
    }

    fn feed_forward(&self, layer: &GpuLayer<'_>) -> Result<()> {
        let fused = &self.kernels.fused;
        let sc = &self.model.scratch;
        let lw = layer.weights;
        let rows = self.rows.count;
        let ffn = self.model.config.ffn_dim as u32;

        self.normalize(sc.x_f32, Some(sc.proj_f32), &lw.ffn_norm, lw.ffn_gate_up.weights(), rows)?;
        if let ([StackedPart { weight: MatrixWeight::Packed(gate_up), .. }], MatrixWeight::Packed(down)) =
            (lw.ffn_gate_up.parts.as_slice(), &lw.ffn_down)
            && self.kernels.packed.can_gate(gate_up, rows)
        {
            let gated_acts = sc.gate_up_f32;
            self.kernels.packed.multiply_gated(self.stream, gate_up, sc.acts, gated_acts, rows)?;
            return self.kernels.packed.multiply(self.stream, down, gated_acts, self.hidden_rows(sc.proj_f32), rows);
        }
        let unfused_bytes = (rows as usize)
            .checked_mul(2)
            .and_then(|n| n.checked_mul(ffn as usize))
            .and_then(|n| n.checked_mul(F32_BYTES));
        if unfused_bytes.is_none_or(|n| n > sc.workspace.byte_len) {
            return Err(crate::error::TandemError::invalid_input(
                "GpuPass::feed_forward",
                format!(
                    "unfused FFN output for {rows} rows (ffn_dim={ffn}) exceeds workspace size {} bytes",
                    sc.workspace.byte_len
                ),
            ));
        }
        self.multiply_stack(&lw.ffn_gate_up, sc.gate_up_f32)?;
        if reads_acts(&lw.ffn_down) {
            fused.fused_swiglu_acts(self.stream, sc.gate_up_f32, sc.acts, rows, ffn)?;
        } else {
            fused.fused_swiglu_f32(self.stream, sc.gate_up_f32, rows, ffn)?;
        }
        let gated = RowBuffer { ptr: sc.gate_up_f32, stride: 2 * ffn };
        self.linear(&lw.ffn_down, gated, self.hidden_rows(sc.proj_f32), rows)
    }

    fn multiply_stack(&self, stack: &StackedWeight, y: DevicePtr) -> Result<()> {
        let x = self.hidden_rows(self.model.scratch.norm_f32);
        stack.parts.iter().try_for_each(|part| {
            let ptr = y.byte_add(part.first_out * F32_BYTES);
            let y = RowBuffer { ptr, stride: stack.out_dim as u32 };
            self.linear(&part.weight, x, y, self.rows.count)
        })
    }

    fn hidden_rows(&self, ptr: DevicePtr) -> RowBuffer {
        RowBuffer { ptr, stride: self.model.config.hidden_dim as u32 }
    }

    fn quantize(&self, x_f32: DevicePtr, dim: u32, rows: u32) -> Result<()> {
        self.kernels.packed.quantize(self.stream, x_f32, self.model.scratch.acts, rows, dim)
    }

    fn linear(&self, weight: &MatrixWeight, x: RowBuffer, y: RowBuffer, rows: u32) -> Result<()> {
        let acts = self.model.scratch.acts;
        match weight {
            MatrixWeight::Dense(w) => self.kernels.ops.multiply_dense(self.stream, w, x, y, rows),
            MatrixWeight::Packed(w) => self.kernels.packed.multiply(self.stream, w, acts, y, rows),
        }
    }
}
