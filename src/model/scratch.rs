//! Scratch (Region C) layout. Persistent activation buffers hold `MAX_BATCH_ROWS` rows; one
//! explicitly typed workspace union is aliased across disjoint phases (attention, FFN, target
//! logits, and DFlash2 draft logits). The captured single-token graph uses row 0 of the same
//! buffers.

use crate::cuda::DevicePtr;
use crate::error::Result;
use crate::kv_cache::KvDType;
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
/// Maximum rows that may write unfused FP32 `gate_up_f32` when `ScratchOptions::ffn_gated` is true
/// (covers `SPLIT_KERNELS` up to 32 rows and DFlash2 `4 * block_size <= 64` rows).
pub const FFN_UNFUSED_MAX_ROWS: usize = 64;

const U32_BYTES: usize = std::mem::size_of::<u32>();
const F32_BYTES: usize = std::mem::size_of::<f32>();
const F16_BYTES: usize = 2;

/// Controls optional buffers and workspace arms in [`ScratchLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchOptions {
    pub kv_dtype: KvDType,
    /// True when every GPU linear weight (attention, FFN, and output head) is packed Q4_K/Q5_0/Q6_K/Q8_0.
    /// Allows skipping `attn_f32`, and also `norm_f32` when `has_drafter` is false.
    pub all_packed: bool,
    /// True when a DFlash2 draft model shares this scratch layout (`DraftPass::enter` reads `norm_f32`).
    pub has_drafter: bool,
    /// Minimum bytes required for DFlash2 draft logits (`users * block * vocab * 4`),
    /// explicitly aliasing the shared workspace union across disjoint execution phases.
    pub draft_logits_bytes: usize,
    /// True when every layer uses a packed gated FFN (`Q4K`/`Q5_0`/`Q8_0`, `ffn_dim % 128 == 0`,
    /// `(2 * ffn_dim).div_ceil(GROUP_OUTS) > 128`), so rows > 32 always take `multiply_gated`.
    pub ffn_gated: bool,
}

impl Default for ScratchOptions {
    fn default() -> Self {
        Self {
            kv_dtype: KvDType::Q8_0,
            all_packed: false,
            has_drafter: false,
            draft_logits_bytes: 0,
            ffn_gated: false,
        }
    }
}

/// Explicitly typed aliased workspace union shared across disjoint execution phases:
/// - Attention: `heads_f32`, `k_f32`/`v_f32` (only for `KvDType::Q8_0`), `q_f16`, `attn_f16`,
///   and optional `attn_f32` (only when dense weights exist).
/// - FFN: `gate_up_f32` (offset 0).
/// - Target logits: `logits_f32` (offset 0 when `!has_drafter`; allocated separately when
///   `has_drafter` because `DraftPass::inject` writes `heads_f32` after `compute_logits` and
///   before `read_logits`).
/// - DFlash2 draft logits: `draft_logits_f32` (`users * block * vocab * 4`, offset 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkspaceLayout {
    pub offset: usize,
    pub byte_len: usize,
    pub attention_bytes: usize,
    pub ffn_bytes: usize,
    pub logits_bytes: usize,
    pub draft_logits_bytes: usize,
}

pub struct ScratchLayout {
    // Persistent buffers (live across phases within a pass).
    pub x_f32: DevicePtr,
    pub x_f32_offset: usize,
    pub norm_f32: DevicePtr,
    pub proj_f32: DevicePtr,
    pub acts: DevicePtr,
    pub inputs: BatchInputs,

    // Aliased workspace union metadata + phase pointers (all non-null phase views start at `workspace.offset`).
    pub workspace: WorkspaceLayout,
    pub heads_f32: DevicePtr,
    pub k_f32: DevicePtr,
    pub v_f32: DevicePtr,
    pub q_f16: DevicePtr,
    pub attn_f16: DevicePtr,
    pub attn_f32: DevicePtr,
    pub gate_up_f32: DevicePtr,
    pub logits_offset: usize,
    pub logits_f32: DevicePtr,
    /// DFlash2 draft logits (`users * block * vocab * 4`), aliasing `workspace` offset 0.
    pub draft_logits_f32: DevicePtr,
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

struct AttentionOffsets {
    heads: usize,
    #[cfg(test)]
    heads_len: usize,
    k: Option<(usize, usize)>,
    v: Option<(usize, usize)>,
    q_f16: usize,
    #[cfg(test)]
    q_f16_len: usize,
    attn_f16: usize,
    #[cfg(test)]
    attn_f16_len: usize,
    attn_f32: Option<(usize, usize)>,
    total_bytes: usize,
}

fn plan_attention_offsets(config: &ModelConfig, options: ScratchOptions) -> Result<AttentionOffsets> {
    let mut cursor = 0usize;
    let mut place = |len: usize| -> Result<usize> {
        let start = cursor;
        cursor = cursor
            .checked_add(align_up(len, GPU_ALIGNMENT_BYTES)?)
            .ok_or_else(|| {
                crate::error::TandemError::invalid_input(
                    "ScratchLayout::build",
                    "attention workspace size overflow",
                )
            })?;
        Ok(start)
    };
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();

    let heads_len = MAX_BATCH_ROWS * (q_dim + 2 * kv_dim) * F32_BYTES;
    let heads = place(heads_len)?;
    let kv_row_len = MAX_BATCH_ROWS * kv_dim * F32_BYTES;
    let (k, v) = match options.kv_dtype {
        KvDType::Q8_0 => (Some((place(kv_row_len)?, kv_row_len)), Some((place(kv_row_len)?, kv_row_len))),
        KvDType::F16 => (None, None),
    };
    let q_f16_len = MAX_BATCH_ROWS * q_dim * F16_BYTES;
    let q_f16 = place(q_f16_len)?;
    let attn_f16_len = MAX_BATCH_ROWS * q_dim * F16_BYTES;
    let attn_f16 = place(attn_f16_len)?;
    let attn_f32_len = MAX_BATCH_ROWS * q_dim * F32_BYTES;
    let attn_f32 = (!options.all_packed)
        .then(|| place(attn_f32_len).map(|off| (off, attn_f32_len)))
        .transpose()?;

    Ok(AttentionOffsets {
        heads,
        #[cfg(test)]
        heads_len,
        k,
        v,
        q_f16,
        #[cfg(test)]
        q_f16_len,
        attn_f16,
        #[cfg(test)]
        attn_f16_len,
        attn_f32,
        total_bytes: cursor,
    })
}

impl ScratchLayout {
    /// Bytes `allocate` will take from the arena using conservative default options.
    pub fn required_bytes(config: &ModelConfig, table_stride: usize) -> Result<usize> {
        Self::required_bytes_for(config, table_stride, ScratchOptions::default())
    }

    /// Bytes `allocate_for` will take from the arena for the given model options.
    pub fn required_bytes_for(
        config: &ModelConfig,
        table_stride: usize,
        options: ScratchOptions,
    ) -> Result<usize> {
        let mut total = 0usize;
        Self::build(config, table_stride, options, |byte_len| {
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
        Self::allocate_for(arena, config, table_stride, ScratchOptions::default())
    }

    pub fn allocate_for(
        arena: &mut VramArena,
        config: &ModelConfig,
        table_stride: usize,
        options: ScratchOptions,
    ) -> Result<Self> {
        Self::build(config, table_stride, options, |byte_len| arena.alloc_scratch(byte_len))
    }

    fn build(
        config: &ModelConfig,
        table_stride: usize,
        options: ScratchOptions,
        mut alloc: impl FnMut(usize) -> Result<ArenaSlice>,
    ) -> Result<Self> {
        let hidden = config.hidden_dim;
        let q_dim = config.q_dim();
        let ffn = config.ffn_dim;

        // Persistent buffers.
        let x = alloc(MAX_BATCH_ROWS * hidden * F32_BYTES)?;
        let need_norm = !options.all_packed || options.has_drafter;
        let norm_f32 = match need_norm {
            true => alloc(MAX_BATCH_ROWS * hidden * F32_BYTES)?.ptr,
            false => DevicePtr::null(),
        };
        let proj_f32 = alloc(MAX_BATCH_ROWS * hidden * F32_BYTES)?.ptr;
        let acts = alloc(packed_acts_bytes(MAX_BATCH_ROWS, hidden.max(ffn).max(q_dim)))?.ptr;
        let inputs = BatchInputs {
            slice: alloc(BatchInputs::byte_len(table_stride))?,
            table_stride,
        };

        // Aliased workspace union shared across disjoint phases.
        let attn = plan_attention_offsets(config, options)?;
        let attention_bytes = attn.total_bytes;
        let ffn_bytes = if options.ffn_gated {
            let gated_acts = packed_acts_bytes(MAX_BATCH_ROWS, ffn);
            let unfused_split = FFN_UNFUSED_MAX_ROWS * 2 * ffn * F32_BYTES;
            align_up(gated_acts.max(unfused_split), GPU_ALIGNMENT_BYTES)?
        } else {
            align_up(MAX_BATCH_ROWS * 2 * ffn * F32_BYTES, GPU_ALIGNMENT_BYTES)?
        };
        let logits_bytes = align_up(MAX_LOGIT_ROWS * config.vocab_size * F32_BYTES, GPU_ALIGNMENT_BYTES)?;
        let draft_logits_bytes = if options.draft_logits_bytes == 0 {
            0
        } else {
            align_up(options.draft_logits_bytes, GPU_ALIGNMENT_BYTES)?
        };
        let separate_logits = options.has_drafter.then(|| alloc(logits_bytes)).transpose()?;
        let aliased_logits_bytes = if options.has_drafter { 0 } else { logits_bytes };
        let workspace_len = attention_bytes
            .max(ffn_bytes)
            .max(aliased_logits_bytes)
            .max(draft_logits_bytes);
        let ws = alloc(workspace_len)?;
        let ws_ptr = |off: usize| ws.ptr.byte_add(off);
        let (logits_offset, logits_f32) = match separate_logits {
            Some(slice) => (slice.byte_offset, slice.ptr),
            None => (ws.byte_offset, ws.ptr),
        };

        let workspace = WorkspaceLayout {
            offset: ws.byte_offset,
            byte_len: workspace_len,
            attention_bytes,
            ffn_bytes,
            logits_bytes,
            draft_logits_bytes,
        };

        Ok(Self {
            x_f32: x.ptr,
            x_f32_offset: x.byte_offset,
            norm_f32,
            proj_f32,
            acts,
            inputs,
            workspace,
            heads_f32: ws_ptr(attn.heads),
            k_f32: attn.k.map_or(DevicePtr::null(), |(off, _)| ws_ptr(off)),
            v_f32: attn.v.map_or(DevicePtr::null(), |(off, _)| ws_ptr(off)),
            q_f16: ws_ptr(attn.q_f16),
            attn_f16: ws_ptr(attn.attn_f16),
            attn_f32: attn.attn_f32.map_or(DevicePtr::null(), |(off, _)| ws_ptr(off)),
            gate_up_f32: ws.ptr,
            logits_offset,
            logits_f32,
            draft_logits_f32: ws.ptr,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_builder::GgufBuilder;
    use crate::gguf::{GgufFile, GgufValue};

    fn qwen3_8b_config() -> ModelConfig {
        let number = GgufValue::U32;
        let raw = GgufBuilder::new(3)
            .kv("general.architecture", GgufValue::String("qwen3".into()))
            .kv("qwen3.block_count", number(36))
            .kv("qwen3.embedding_length", number(4096))
            .kv("qwen3.feed_forward_length", number(12288))
            .kv("qwen3.attention.head_count", number(32))
            .kv("qwen3.attention.head_count_kv", number(8))
            .kv("qwen3.attention.key_length", number(128))
            .kv("qwen3.vocab_size", number(151_936))
            .build();
        ModelConfig::from_gguf(&GgufFile::from_bytes(&raw).expect("GGUF"), Some(8192)).expect("config")
    }

    fn alloc_fake(base: &mut usize) -> impl FnMut(usize) -> Result<ArenaSlice> + '_ {
        move |byte_len| {
            let start = *base;
            let aligned = align_up(byte_len, GPU_ALIGNMENT_BYTES)?;
            *base += aligned;
            Ok(ArenaSlice {
                ptr: DevicePtr(0x1000_0000 + start as u64),
                byte_offset: start,
                byte_len,
            })
        }
    }

    fn assert_disjoint(ranges: &[(usize, usize)]) {
        for (i, &(s1, l1)) in ranges.iter().enumerate() {
            for &(s2, l2) in &ranges[i + 1..] {
                assert!(
                    s1 + l1 <= s2 || s2 + l2 <= s1,
                    "overlapping ranges [{s1}, {}) and [{s2}, {})",
                    s1 + l1,
                    s2 + l2
                );
            }
        }
    }

    fn legacy_unaliased_bytes(config: &ModelConfig, table_stride: usize) -> usize {
        let hidden = config.hidden_dim;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let ffn = config.ffn_dim;
        let sizes = [
            MAX_BATCH_ROWS * hidden * F32_BYTES,
            MAX_BATCH_ROWS * hidden * F32_BYTES,
            MAX_BATCH_ROWS * (q_dim + 2 * kv_dim) * F32_BYTES,
            MAX_BATCH_ROWS * kv_dim * F32_BYTES,
            MAX_BATCH_ROWS * kv_dim * F32_BYTES,
            MAX_BATCH_ROWS * q_dim * F16_BYTES,
            MAX_BATCH_ROWS * q_dim * F16_BYTES,
            MAX_BATCH_ROWS * q_dim * F32_BYTES,
            MAX_BATCH_ROWS * hidden * F32_BYTES,
            MAX_BATCH_ROWS * 2 * ffn * F32_BYTES,
            packed_acts_bytes(MAX_BATCH_ROWS, hidden.max(ffn).max(q_dim)),
            MAX_LOGIT_ROWS * config.vocab_size * F32_BYTES,
            BatchInputs::byte_len(table_stride),
        ];
        sizes.into_iter().map(|s| align_up(s, GPU_ALIGNMENT_BYTES).unwrap()).sum()
    }

    #[test]
    fn attention_phase_buffers_have_zero_overlap_and_skip_unused_slots() {
        let cfg = qwen3_8b_config();
        let opts_q8_dense = ScratchOptions {
            kv_dtype: KvDType::Q8_0,
            all_packed: false,
            has_drafter: false,
            draft_logits_bytes: 0,
            ffn_gated: false,
        };
        let attn = plan_attention_offsets(&cfg, opts_q8_dense).unwrap();
        let mut ranges = vec![
            (attn.heads, attn.heads_len),
            (attn.q_f16, attn.q_f16_len),
            (attn.attn_f16, attn.attn_f16_len),
        ];
        ranges.push(attn.k.expect("k_f32 for Q8_0"));
        ranges.push(attn.v.expect("v_f32 for Q8_0"));
        ranges.push(attn.attn_f32.expect("attn_f32 for dense"));
        assert_disjoint(&ranges);

        let opts_f16_packed = ScratchOptions {
            kv_dtype: KvDType::F16,
            all_packed: true,
            has_drafter: false,
            draft_logits_bytes: 0,
            ffn_gated: false,
        };
        let mut base = 0usize;
        let layout = ScratchLayout::build(&cfg, 512, opts_f16_packed, alloc_fake(&mut base)).unwrap();
        assert!(layout.norm_f32.is_null(), "norm_f32 must be skipped when all_packed && !has_drafter");
        assert!(layout.k_f32.is_null(), "k_f32 must be skipped for FP16 KV");
        assert!(layout.v_f32.is_null(), "v_f32 must be skipped for FP16 KV");
        assert!(layout.attn_f32.is_null(), "attn_f32 must be skipped when all_packed");
        // Disjoint phases share workspace offset 0.
        assert_eq!(layout.heads_f32, layout.gate_up_f32);
        assert_eq!(layout.gate_up_f32, layout.logits_f32);
        assert_eq!(layout.logits_f32, layout.draft_logits_f32);
        assert_eq!(layout.logits_offset, layout.workspace.offset);
    }

    #[test]
    fn aliased_workspace_reduces_total_bytes_on_8b_config() {
        let cfg = qwen3_8b_config();
        let legacy = legacy_unaliased_bytes(&cfg, 512);
        let packed_f16 = ScratchLayout::required_bytes_for(
            &cfg,
            512,
            ScratchOptions {
                kv_dtype: KvDType::F16,
                all_packed: true,
                has_drafter: false,
                draft_logits_bytes: 0,
                ffn_gated: false,
            },
        )
        .unwrap();
        let packed_q8 = ScratchLayout::required_bytes_for(
            &cfg,
            512,
            ScratchOptions {
                kv_dtype: KvDType::Q8_0,
                all_packed: true,
                has_drafter: false,
                draft_logits_bytes: 0,
                ffn_gated: false,
            },
        )
        .unwrap();
        assert!(packed_f16 < legacy, "expected {packed_f16} < {legacy}");
        assert!(packed_q8 < legacy, "expected {packed_q8} < {legacy}");
        // Saving should be substantial (> 40 MiB on 8B).
        assert!(legacy - packed_f16 > 40 * 1024 * 1024);

        // Large DFlash2 draft logits expand workspace while aliasing offset 0.
        let big_draft = 128 * 1024 * 1024;
        let mut base = 0usize;
        let layout = ScratchLayout::build(
            &cfg,
            512,
            ScratchOptions {
                kv_dtype: KvDType::F16,
                all_packed: true,
                has_drafter: true,
                draft_logits_bytes: big_draft,
                ffn_gated: true,
            },
            alloc_fake(&mut base),
        )
        .unwrap();
        assert!(!layout.norm_f32.is_null(), "drafter requires norm_f32");
        assert_eq!(layout.workspace.byte_len, big_draft);
        assert_eq!(layout.draft_logits_f32, layout.gate_up_f32);
        // With a drafter loaded, target logits must not alias workspace (DraftPass::inject writes
        // heads_f32 after compute_logits and before read_logits).
        assert_disjoint(&[
            (layout.logits_offset, layout.workspace.logits_bytes),
            (layout.workspace.offset, layout.workspace.byte_len),
        ]);
    }

    #[test]
    fn ffn_gated_shrinks_workspace_and_preserves_four_user_draft_logits() {
        let cfg = qwen3_8b_config();
        let unfused_q8 = ScratchLayout::required_bytes_for(
            &cfg,
            512,
            ScratchOptions {
                kv_dtype: KvDType::Q8_0,
                all_packed: true,
                has_drafter: false,
                draft_logits_bytes: 0,
                ffn_gated: false,
            },
        )
        .unwrap();
        let gated_q8 = ScratchLayout::required_bytes_for(
            &cfg,
            512,
            ScratchOptions {
                kv_dtype: KvDType::Q8_0,
                all_packed: true,
                has_drafter: false,
                draft_logits_bytes: 0,
                ffn_gated: true,
            },
        )
        .unwrap();
        assert!(unfused_q8 - gated_q8 > 20 * 1024 * 1024, "expected >20 MiB saved, got {}", unfused_q8 - gated_q8);

        let four_user_draft = 4 * 16 * cfg.vocab_size * F32_BYTES;
        let mut base = 0usize;
        let drafted = ScratchLayout::build(
            &cfg,
            512,
            ScratchOptions {
                kv_dtype: KvDType::Q8_0,
                all_packed: true,
                has_drafter: true,
                draft_logits_bytes: four_user_draft,
                ffn_gated: true,
            },
            alloc_fake(&mut base),
        )
        .unwrap();
        assert!(drafted.workspace.byte_len >= four_user_draft);
        assert!(drafted.workspace.ffn_bytes < 16 * 1024 * 1024);
    }
}
