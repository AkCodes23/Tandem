//! Scratch (Region C) layout. Every activation buffer holds `MAX_BATCH_ROWS` rows. The captured
//! single-token graph uses row 0 of the same buffers.

use crate::cuda::DevicePtr;
use crate::error::Result;
use crate::memory::vram_arena::{ArenaSlice, align_up};
use crate::memory::{GPU_ALIGNMENT_BYTES, VramArena};
use crate::model::ModelConfig;
use crate::ops::{AttentionTile, packed_acts_bytes};

/// Rows one forward pass may carry. Bounds launch time under the 2 s WDDM limit.
pub const MAX_BATCH_ROWS: usize = 640;
/// Distinct sequences one forward pass may touch.
pub const MAX_BATCH_SEQS: usize = 32;
/// Rows one forward pass may return logits for.
pub const MAX_LOGIT_ROWS: usize = 32;

const U32_BYTES: usize = std::mem::size_of::<u32>();
const F32_BYTES: usize = std::mem::size_of::<f32>();
const F16_BYTES: usize = 2;

pub struct ScratchLayout {
    pub x_f32: DevicePtr,
    pub x_f32_offset: usize,
    pub norm_f32: DevicePtr,
    pub heads_f32: DevicePtr,
    pub k_f32: DevicePtr,
    pub v_f32: DevicePtr,
    pub q_f16: DevicePtr,
    pub attn_f16: DevicePtr,
    pub attn_f32: DevicePtr,
    pub proj_f32: DevicePtr,
    pub gate_up_f32: DevicePtr,
    pub acts: DevicePtr,
    pub logits_offset: usize,
    pub logits_f32: DevicePtr,
    pub inputs: BatchInputs,
}

/// Per-row inputs in one contiguous region: `token_ids`, `positions`, `seq_lens` and `row_table`,
/// each `[MAX_BATCH_ROWS]` u32, then `MAX_TILES` attention tiles, then `MAX_BATCH_SEQS` block tables
/// of `table_stride` i32.
#[derive(Debug, Clone, Copy)]
pub struct BatchInputs {
    slice: ArenaSlice,
    pub table_stride: usize,
}

impl BatchInputs {
    const COLUMNS: usize = 4;
    /// Every sequence can end with one partly filled tile.
    pub const MAX_TILES: usize = MAX_BATCH_ROWS / AttentionTile::MAX_ROWS + MAX_BATCH_SEQS;
    /// Index of the first attention-tile word.
    pub const TILES_WORD: usize = Self::COLUMNS * MAX_BATCH_ROWS;
    /// Index of the first block-table word.
    pub const TABLES_WORD: usize = Self::TILES_WORD + Self::MAX_TILES * AttentionTile::WORDS;

    fn byte_len(table_stride: usize) -> usize {
        (Self::TABLES_WORD + MAX_BATCH_SEQS * table_stride) * U32_BYTES
    }

    fn word_ptr(&self, word: usize) -> DevicePtr {
        self.slice.ptr.byte_add(word * U32_BYTES)
    }

    pub fn byte_offset(&self, word: usize) -> usize {
        self.slice.byte_offset + word * U32_BYTES
    }

    pub fn token_ids(&self) -> DevicePtr {
        self.word_ptr(0)
    }

    pub fn positions(&self) -> DevicePtr {
        self.word_ptr(MAX_BATCH_ROWS)
    }

    pub fn seq_lens(&self) -> DevicePtr {
        self.word_ptr(2 * MAX_BATCH_ROWS)
    }

    pub fn row_table(&self) -> DevicePtr {
        self.word_ptr(3 * MAX_BATCH_ROWS)
    }

    pub fn tiles(&self) -> DevicePtr {
        self.word_ptr(Self::TILES_WORD)
    }

    pub fn tables(&self) -> DevicePtr {
        self.word_ptr(Self::TABLES_WORD)
    }
}

impl ScratchLayout {
    /// Bytes `allocate` will take from the arena.
    pub fn required_bytes(config: &ModelConfig, table_stride: usize) -> Result<usize> {
        let mut total = 0usize;
        Self::build(config, table_stride, |byte_len| {
            total += align_up(byte_len, GPU_ALIGNMENT_BYTES)?;
            Ok(ArenaSlice { ptr: DevicePtr(0), byte_offset: 0, byte_len })
        })?;
        Ok(total)
    }

    pub fn allocate(
        arena: &mut VramArena,
        config: &ModelConfig,
        table_stride: usize,
    ) -> Result<Self> {
        Self::build(config, table_stride, |byte_len| arena.alloc_scratch(byte_len))
    }

    fn build(
        config: &ModelConfig,
        table_stride: usize,
        mut alloc: impl FnMut(usize) -> Result<ArenaSlice>,
    ) -> Result<Self> {
        let hidden = config.hidden_dim;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let ffn = config.ffn_dim;

        let mut rows = |row_bytes: usize| alloc(MAX_BATCH_ROWS * row_bytes);
        let x = rows(hidden * F32_BYTES)?;
        let norm_f32 = rows(hidden * F32_BYTES)?.ptr;
        let heads_f32 = rows((q_dim + 2 * kv_dim) * F32_BYTES)?.ptr;
        let k_f32 = rows(kv_dim * F32_BYTES)?.ptr;
        let v_f32 = rows(kv_dim * F32_BYTES)?.ptr;
        let q_f16 = rows(q_dim * F16_BYTES)?.ptr;
        let attn_f16 = rows(q_dim * F16_BYTES)?.ptr;
        let attn_f32 = rows(q_dim * F32_BYTES)?.ptr;
        let proj_f32 = rows(hidden * F32_BYTES)?.ptr;
        let gate_up_f32 = rows(2 * ffn * F32_BYTES)?.ptr;
        let acts = alloc(packed_acts_bytes(MAX_BATCH_ROWS, hidden.max(ffn).max(q_dim)))?.ptr;
        let logits = alloc(MAX_LOGIT_ROWS * config.vocab_size * F32_BYTES)?;
        let inputs = BatchInputs {
            slice: alloc(BatchInputs::byte_len(table_stride))?,
            table_stride,
        };

        Ok(Self {
            x_f32: x.ptr,
            x_f32_offset: x.byte_offset,
            norm_f32,
            heads_f32,
            k_f32,
            v_f32,
            q_f16,
            attn_f16,
            attn_f32,
            proj_f32,
            gate_up_f32,
            acts,
            logits_offset: logits.byte_offset,
            logits_f32: logits.ptr,
            inputs,
        })
    }
}
