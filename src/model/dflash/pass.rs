use crate::cuda::{CudaStream, DevicePtr};
use crate::error::Result;
use crate::model::dflash::{DraftLayer, DraftModel, DraftPart, RESULTS_WORD, WORD_BYTES};
use crate::model::gpu_pass::{GpuKernels, RowInputs};
use crate::model::{KvDType, LoadedModel};
use crate::ops::dflash::{BlockConv, CaptureSlot, SelectorWalk, choices_per_user};
use crate::ops::{HeadKvOut, HeadProjection, HeadShape, KvTables, PackedWeight, Rope, RowBuffer};
use crate::tensor::TensorView;

pub(in crate::model) struct DraftPass<'a> {
    pub kernels: &'a GpuKernels,
    pub stream: &'a CudaStream,
    pub target: &'a LoadedModel,
    pub draft: &'a DraftModel,
}

struct HalfLayer<'a> {
    norm: &'a TensorView,
    conv_proj: &'a PackedWeight,
    conv_base: &'a TensorView,
}

impl DraftPass<'_> {
    pub fn capture(&self, layer: usize, rows: u32) -> Result<()> {
        let config = &self.draft.config;
        let Some(index) = config.target_layers.iter().position(|&target| target == layer) else {
            return Ok(());
        };
        let slot = CaptureSlot { index: index as u32, count: config.target_layers.len() as u32 };
        let (x, out) = (self.target.scratch.x_f32, self.draft.buffers.features);
        self.draft.ops.capture(self.stream, x, out, rows, config.hidden_dim as u32, slot)
    }

    pub fn inject(&self, rows: &RowInputs) -> Result<()> {
        let (config, weights) = (&self.draft.config, &self.draft.weights);
        let (packed, fused) = (&self.kernels.packed, &self.kernels.fused);
        let sc = &self.target.scratch;
        let hidden = config.hidden_dim as u32;
        let fused_rows = RowBuffer::packed(sc.x_f32, hidden);
        packed.multiply(self.stream, &weights.fc, self.draft.buffers.features, fused_rows, rows.count)?;
        let norm = weights.feature_norm.device_ptr()?;
        fused.fused_rmsnorm_acts(self.stream, sc.x_f32, norm, sc.acts, rows.count, hidden, config.rms_eps)?;
        for (index, layer) in weights.layers.iter().enumerate() {
            let stride = 2 * config.kv_dim() as u32;
            self.multiply_parts(&layer.attn_kv, sc.heads_f32, stride, rows.count)?;
            self.project_heads(index, layer, 0, rows.positions, rows.tables)?;
        }
        Ok(())
    }

    pub fn draft_blocks(&self, users: u32) -> Result<()> {
        let buffers = &self.draft.buffers;
        let sc = &self.target.scratch;
        self.draft.ops.begin(self.stream, self.draft.host_ptr(0), &buffers.rows, users)?;
        let rows = users * buffers.rows.block;
        let tokens = buffers.rows.token_ids;
        self.target.weights.token_embd.launch_lookup(self.kernels, self.stream, tokens, sc.x_f32, rows)?;
        for (index, layer) in self.draft.weights.layers.iter().enumerate() {
            self.attend(index, layer, users)?;
            self.feed_forward(layer, rows)?;
        }
        self.select(users)
    }

    fn block_tables(&self, rows: u32) -> KvTables {
        let inputs = &self.target.scratch.inputs;
        let row_table = self.draft.buffers.rows.row_table;
        KvTables::batched(inputs.tables(), row_table, inputs.table_stride as u32, rows)
    }

    fn multiply_parts(&self, parts: &[DraftPart], y: DevicePtr, stride: u32, rows: u32) -> Result<()> {
        let acts = self.target.scratch.acts;
        parts.iter().try_for_each(|part| {
            let y = RowBuffer { ptr: y.byte_add(part.first_out * WORD_BYTES), stride };
            self.kernels.packed.multiply(self.stream, &part.weight, acts, y, rows)
        })
    }

    fn conv(&self, half: &HalfLayer<'_>, hidden: DevicePtr, rows: u32) -> Result<BlockConv> {
        let config = &self.draft.config;
        Ok(BlockConv {
            hidden,
            dynamic: self.draft.buffers.dynamic,
            base: half.conv_base.device_ptr()?,
            rows,
            cols: config.hidden_dim as u32,
            taps: config.conv_taps as u32,
            group: config.conv_group as u32,
            block: config.block_size as u32,
        })
    }

    fn enter(&self, half: &HalfLayer<'_>, rows: u32) -> Result<()> {
        let config = &self.draft.config;
        let sc = &self.target.scratch;
        let hidden = config.hidden_dim as u32;
        let packed = &self.kernels.packed;
        let norm = half.norm.device_ptr()?;
        self.kernels.ops.rmsnorm_f32(self.stream, sc.x_f32, norm, sc.norm_f32, rows, hidden, config.rms_eps)?;
        packed.quantize(self.stream, sc.norm_f32, sc.acts, rows, hidden)?;
        let dynamic = RowBuffer::packed(self.draft.buffers.dynamic, config.conv_dim() as u32);
        packed.multiply(self.stream, half.conv_proj, sc.acts, dynamic, rows)?;
        self.draft.ops.conv_acts(self.stream, &self.conv(half, sc.norm_f32, rows)?, sc.acts)
    }

    fn leave(&self, half: &HalfLayer<'_>, weight: &PackedWeight, rows: u32) -> Result<()> {
        let sc = &self.target.scratch;
        let projected = RowBuffer::packed(sc.proj_f32, self.draft.config.hidden_dim as u32);
        self.kernels.packed.multiply(self.stream, weight, sc.acts, projected, rows)?;
        self.draft.ops.conv_add(self.stream, &self.conv(half, sc.proj_f32, rows)?, sc.x_f32)
    }

    fn attend(&self, index: usize, layer: &DraftLayer, users: u32) -> Result<()> {
        let config = &self.draft.config;
        let sc = &self.target.scratch;
        let block = &self.draft.buffers.rows;
        let rows = users * block.block;
        let half = HalfLayer {
            norm: &layer.attn_norm,
            conv_proj: &layer.attn_conv_proj,
            conv_base: &layer.attn_conv_base,
        };
        self.enter(&half, rows)?;
        let stride = (config.q_dim() + 2 * config.kv_dim()) as u32;
        let queries = RowBuffer { ptr: sc.heads_f32, stride };
        self.kernels.packed.multiply(self.stream, &layer.attn_q, sc.acts, queries, rows)?;
        self.multiply_parts(&layer.attn_kv, sc.heads_f32.byte_add(config.q_dim() * WORD_BYTES), stride, rows)?;
        self.project_heads(index, layer, config.num_heads as u32, block.positions, self.block_tables(rows))?;
        let (k_pool, v_pool) = self.draft.pools[index];
        self.kernels.attn.paged_gqa_tiles(
            self.stream,
            KvDType::F16,
            sc.q_f16,
            k_pool,
            v_pool,
            self.block_tables(rows),
            block.tiles,
            users,
            block.seq_lens,
            sc.attn_f16,
            config.num_heads as i32,
            config.num_kv_heads as i32,
            config.head_dim as i32,
            1.0 / (config.head_dim as f32).sqrt(),
        )?;
        self.kernels.packed.quantize_f16(self.stream, sc.attn_f16, sc.acts, rows, config.q_dim() as u32)?;
        self.leave(&half, &layer.attn_output, rows)
    }

    fn project_heads(
        &self,
        index: usize,
        layer: &DraftLayer,
        num_q_heads: u32,
        positions: DevicePtr,
        tables: KvTables,
    ) -> Result<()> {
        let config = &self.draft.config;
        let sc = &self.target.scratch;
        let (k_cache, v_cache) = self.draft.pools[index];
        self.kernels.fused.fused_heads(
            self.stream,
            &HeadProjection {
                heads: sc.heads_f32,
                bias: None,
                q_norm: Some(layer.attn_q_norm.device_ptr()?),
                k_norm: Some(layer.attn_k_norm.device_ptr()?),
                eps: config.rms_eps,
                q_out: sc.q_f16,
                kv_out: HeadKvOut::CacheF16 { k_cache, v_cache },
                tables,
                positions,
                shape: HeadShape {
                    num_q_heads,
                    num_kv_heads: config.num_kv_heads as u32,
                    head_dim: config.head_dim as u32,
                },
                rope: Rope { theta: config.rope_theta, layout: self.target.config.arch.rope_layout() },
            },
        )
    }

    fn feed_forward(&self, layer: &DraftLayer, rows: u32) -> Result<()> {
        let sc = &self.target.scratch;
        let ffn = self.draft.config.ffn_dim as u32;
        let half = HalfLayer {
            norm: &layer.ffn_norm,
            conv_proj: &layer.ffn_conv_proj,
            conv_base: &layer.ffn_conv_base,
        };
        self.enter(&half, rows)?;
        self.multiply_parts(&layer.ffn_gate_up, sc.gate_up_f32, 2 * ffn, rows)?;
        self.kernels.fused.fused_swiglu_acts(self.stream, sc.gate_up_f32, sc.acts, rows, ffn)?;
        self.leave(&half, &layer.ffn_down, rows)
    }

    fn select(&self, users: u32) -> Result<()> {
        let DraftModel { config, ops, weights, buffers, lm_head, .. } = self.draft;
        let packed = &self.kernels.packed;
        let sc = &self.target.scratch;
        let block = buffers.rows.block;
        let (hidden, vocab, rank) = (config.hidden_dim as u32, config.vocab_size as u32, config.selector_rank as u32);
        let norm = weights.output_norm.device_ptr()?;
        let logits = sc.draft_logits_f32;
        if users == 1 {
            // Skip unused anchor row 0 for single-user drafting; write into row 1..block so
            // dflash_candidates / dflash_walk indexing (user * block + 1 + step) stays aligned.
            let steps = block - 1;
            let x_steps = sc.x_f32.byte_add((hidden as usize) * WORD_BYTES);
            let logits_steps = logits.byte_add((vocab as usize) * WORD_BYTES);
            let gate_steps = buffers.gate.byte_add((rank as usize) * WORD_BYTES);
            self.kernels.fused.fused_rmsnorm_acts(self.stream, x_steps, norm, sc.acts, steps, hidden, config.rms_eps)?;
            packed.multiply(self.stream, lm_head, sc.acts, RowBuffer::packed(logits_steps, vocab), steps)?;
            packed.multiply(self.stream, &weights.selector_hidden, sc.acts, RowBuffer::packed(gate_steps, rank), steps)?;
        } else {
            let rows = users * block;
            self.kernels.fused.fused_rmsnorm_acts(self.stream, sc.x_f32, norm, sc.acts, rows, hidden, config.rms_eps)?;
            packed.multiply(self.stream, lm_head, sc.acts, RowBuffer::packed(logits, vocab), rows)?;
            let gate = RowBuffer::packed(buffers.gate, rank);
            packed.multiply(self.stream, &weights.selector_hidden, sc.acts, gate, rows)?;
        }

        let choices = buffers.rows.choices;
        let count = users * choices_per_user(config.block_size) as u32;
        ops.candidates(self.stream, logits, choices, buffers.values, [block, users], vocab)?;
        packed.embed(self.stream, &weights.selector_previous, choices, buffers.previous, count)?;
        packed.embed(self.stream, &weights.selector_next, choices, buffers.next, count)?;
        let walk = SelectorWalk {
            choices,
            values: buffers.values,
            previous: buffers.previous,
            next: buffers.next,
            gate: buffers.gate,
            out: self.draft.host_ptr(RESULTS_WORD),
            block,
            rank,
        };
        ops.walk(self.stream, &walk, users)
    }
}
