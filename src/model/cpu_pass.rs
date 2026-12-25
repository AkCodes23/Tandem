//! Forward pass of the layers that do not fit in VRAM. It runs one layer at a time over every row
//! of a batch, in the same order as `gpu_pass`.

use std::arch::x86_64::*;
use std::ops::Range;

use crate::cpu::{
    CpuThreadPool, MatmulInput, QuantizedRows, SimdLevel, detect_simd_level, f32_to_f16, gemm_cpu,
};
use crate::error::{Result, TandemError};
use crate::kv_cache::{BlockId, KV_BLOCK_SIZE};
use crate::model::cpu_attention::{GROUP_HEADS, KvHead};
use crate::model::scratch::MAX_BATCH_ROWS;
use crate::model::stream::STREAM_MIN_ROWS;
use crate::model::{CpuLayerWeights, CpuTensor, ModelConfig};
use crate::ops::RopeLayout;
use crate::tensor::DType;

/// Elements per work item when an elementwise loop is split across workers.
const ELEMENTWISE_CHUNK: usize = 1024;
/// A single row is limited by memory speed, which this many cores already use up. More cores only
/// take power from the GPU.
const ONE_ROW_THREADS: usize = 6;

/// FP16 KV cache of the CPU layers. Planes use the GPU pool's `[block, kv_head, slot, head_dim]`
/// layout, so both halves of a hybrid model share one block table.
pub struct CpuKvCache {
    planes: Vec<KvPlanes>,
    block_len: usize,
}

struct KvPlanes {
    k: Vec<u16>,
    v: Vec<u16>,
}

impl CpuKvCache {
    pub fn byte_len(config: &ModelConfig, layers: usize, blocks: usize) -> Option<usize> {
        [2, blocks, KV_BLOCK_SIZE, config.kv_dim(), size_of::<u16>()]
            .into_iter()
            .try_fold(layers, usize::checked_mul)
    }

    pub fn new(config: &ModelConfig, layers: usize, blocks: usize) -> Self {
        let block_len = KV_BLOCK_SIZE * config.kv_dim();
        let plane = || vec![0u16; blocks * block_len];
        Self {
            planes: (0..layers).map(|_| KvPlanes { k: plane(), v: plane() }).collect(),
            block_len,
        }
    }

    pub(super) fn block_byte_len(config: &ModelConfig) -> usize {
        KV_BLOCK_SIZE * config.kv_dim() * size_of::<u16>()
    }

    pub(super) const fn block_bytes(&self) -> usize {
        self.block_len * size_of::<u16>()
    }

    pub(super) fn blocks_mut(&mut self, layer: usize, blocks: Range<usize>) -> [&mut [u16]; 2] {
        let KvPlanes { k, v } = &mut self.planes[layer];
        let span = blocks.start * self.block_len..blocks.end * self.block_len;
        [&mut k[span.clone()], &mut v[span]]
    }
}

/// One batch row as the CPU layers see it.
#[derive(Clone, Copy)]
pub(super) struct CpuRow<'a> {
    pub pos: usize,
    pub blocks: &'a [BlockId],
}

pub(super) struct CpuPass {
    pool: CpuThreadPool,
    simd: SimdLevel,
    max_rows: usize,
    inv_freq: Vec<f32>,
    scratch: CpuScratch,
}

/// Row-major activation buffers sized for `max_rows` rows (`STREAM_MIN_ROWS - 1` when GPU
/// streaming handles larger batches, otherwise `MAX_BATCH_ROWS`).
struct CpuScratch {
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    quantized: QuantizedRows,
    /// `(sin, cos)` for each row and rotary frequency. Every layer reuses it.
    rotation: Vec<(f32, f32)>,
}

impl CpuPass {
    pub fn max_rows_for_streaming(streaming_enabled: bool) -> usize {
        if streaming_enabled {
            STREAM_MIN_ROWS.saturating_sub(1).max(1)
        } else {
            MAX_BATCH_ROWS
        }
    }

    pub fn new(cfg: &ModelConfig, streaming_enabled: bool) -> Result<Self> {
        Self::new_with_max_rows(cfg, Self::max_rows_for_streaming(streaming_enabled))
    }

    pub fn new_with_max_rows(cfg: &ModelConfig, max_rows: usize) -> Result<Self> {
        if max_rows == 0 || max_rows > MAX_BATCH_ROWS {
            return Err(TandemError::invalid_input(
                "CpuPass::new_with_max_rows",
                format!("max_rows ({max_rows}) must be in 1..={MAX_BATCH_ROWS}"),
            ));
        }
        let rows = |dim: usize| vec![0.0f32; max_rows * dim];
        let half_dim = cfg.head_dim / 2;
        let inv_head_dim = 1.0 / cfg.head_dim as f32;
        Ok(Self {
            pool: CpuThreadPool::new_default()?,
            simd: detect_simd_level(),
            max_rows,
            inv_freq: (0..half_dim)
                .map(|i| cfg.rope_theta.powf(-((2 * i) as f32) * inv_head_dim))
                .collect(),
            scratch: CpuScratch {
                x: rows(cfg.hidden_dim),
                norm: rows(cfg.hidden_dim),
                q: rows(cfg.q_dim()),
                k: rows(cfg.kv_dim()),
                v: rows(cfg.kv_dim()),
                attn: rows(cfg.q_dim()),
                proj: rows(cfg.hidden_dim),
                gate: rows(cfg.ffn_dim),
                up: rows(cfg.ffn_dim),
                quantized: QuantizedRows::default(),
                rotation: Vec::with_capacity(max_rows * half_dim),
            },
        })
    }

    pub fn pool(&self) -> &CpuThreadPool {
        &self.pool
    }

    /// Ensures `CpuScratch` holds at least `rows` rows (up to `MAX_BATCH_ROWS`).
    pub fn ensure_rows(&mut self, cfg: &ModelConfig, rows: usize) -> Result<()> {
        if rows > MAX_BATCH_ROWS {
            return Err(TandemError::invalid_input(
                "CpuPass::ensure_rows",
                format!("batch has {rows} rows exceeding MAX_BATCH_ROWS ({MAX_BATCH_ROWS})"),
            ));
        }
        if rows <= self.max_rows {
            return Ok(());
        }
        let grow = |buf: &mut Vec<f32>, dim: usize| buf.resize(rows * dim, 0.0);
        grow(&mut self.scratch.x, cfg.hidden_dim);
        grow(&mut self.scratch.norm, cfg.hidden_dim);
        grow(&mut self.scratch.q, cfg.q_dim());
        grow(&mut self.scratch.k, cfg.kv_dim());
        grow(&mut self.scratch.v, cfg.kv_dim());
        grow(&mut self.scratch.attn, cfg.q_dim());
        grow(&mut self.scratch.proj, cfg.hidden_dim);
        grow(&mut self.scratch.gate, cfg.ffn_dim);
        grow(&mut self.scratch.up, cfg.ffn_dim);
        let half_dim = cfg.head_dim / 2;
        if self.scratch.rotation.capacity() < rows * half_dim {
            self.scratch.rotation.reserve(rows * half_dim - self.scratch.rotation.capacity());
        }
        self.max_rows = rows;
        Ok(())
    }

    /// Residual stream of the batch, `[rows, hidden_dim]`. The caller fills it before `run` and
    /// reads it afterwards.
    pub fn residual_mut(&mut self) -> &mut [f32] {
        &mut self.scratch.x
    }

    pub fn run(
        &mut self,
        cfg: &ModelConfig,
        layers: &[CpuLayerWeights],
        kv: &mut CpuKvCache,
        rows: &[CpuRow<'_>],
    ) -> Result<()> {
        self.ensure_rows(cfg, rows.len())?;
        self.pool.set_width(if rows.len() == 1 { ONE_ROW_THREADS } else { self.pool.num_threads() });
        self.scratch.rotation.clear();
        for row in rows {
            let angles = self.inv_freq.iter().map(|freq| (row.pos as f32 * freq).sin_cos());
            self.scratch.rotation.extend(angles);
        }
        for (weights, planes) in layers.iter().zip(&mut kv.planes) {
            LayerPass { pool: &self.pool, simd: self.simd, cfg, weights, rows }
                .run(&mut self.scratch, planes)?;
        }
        Ok(())
    }
}

struct LayerPass<'a> {
    pool: &'a CpuThreadPool,
    simd: SimdLevel,
    cfg: &'a ModelConfig,
    weights: &'a CpuLayerWeights,
    rows: &'a [CpuRow<'a>],
}

impl LayerPass<'_> {
    fn run(&self, sc: &mut CpuScratch, kv: &mut KvPlanes) -> Result<()> {
        let (cfg, lw) = (self.cfg, self.weights);

        self.rmsnorm(&sc.x, &lw.attn_norm, &mut sc.norm);
        self.quantize_for(&[&lw.attn_q, &lw.attn_k, &lw.attn_v], &sc.norm, &mut sc.quantized)?;
        let projections = [
            (&lw.attn_q, &lw.attn_q_bias, &lw.attn_q_norm, &mut sc.q),
            (&lw.attn_k, &lw.attn_k_bias, &lw.attn_k_norm, &mut sc.k),
            (&lw.attn_v, &lw.attn_v_bias, &None, &mut sc.v),
        ];
        for (weight, bias, head_norm, out) in projections {
            self.linear(weight, &sc.norm, &sc.quantized, out)?;
            if let Some(bias) = bias {
                for row in out.chunks_exact_mut(bias.len()).take(self.rows.len()) {
                    add_assign(row, bias);
                }
            }
            if let Some(norm) = head_norm {
                for head in out[..self.rows.len() * weight.rows].chunks_exact_mut(cfg.head_dim) {
                    let scale = inverse_rms(head, cfg.rms_eps);
                    head.iter_mut().zip(norm).for_each(|(v, w)| *v *= scale * w);
                }
            }
        }

        self.rotate(&mut sc.q, cfg.q_dim(), &sc.rotation);
        self.rotate(&mut sc.k, cfg.kv_dim(), &sc.rotation);
        self.store_kv(&sc.k, &sc.v, kv);
        self.attend(&sc.q, kv, &mut sc.attn);
        self.quantize_for(&[&lw.attn_output], &sc.attn, &mut sc.quantized)?;
        self.linear(&lw.attn_output, &sc.attn, &sc.quantized, &mut sc.proj)?;
        add_assign(&mut sc.x[..self.rows.len() * cfg.hidden_dim], &sc.proj);

        self.rmsnorm(&sc.x, &lw.ffn_norm, &mut sc.norm);
        self.quantize_for(&[&lw.ffn_gate, &lw.ffn_up], &sc.norm, &mut sc.quantized)?;
        self.linear(&lw.ffn_gate, &sc.norm, &sc.quantized, &mut sc.gate)?;
        self.linear(&lw.ffn_up, &sc.norm, &sc.quantized, &mut sc.up)?;
        self.swiglu(&mut sc.gate, &sc.up);
        self.quantize_for(&[&lw.ffn_down], &sc.gate, &mut sc.quantized)?;
        self.linear(&lw.ffn_down, &sc.gate, &sc.quantized, &mut sc.proj)?;
        add_assign(&mut sc.x[..self.rows.len() * cfg.hidden_dim], &sc.proj);
        Ok(())
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], out: &mut [f32]) {
        let dim = self.cfg.hidden_dim;
        self.pool.for_each_chunk(&mut out[..self.rows.len() * dim], dim, |row, out| {
            let x = &x[row * dim..(row + 1) * dim];
            let scale = inverse_rms(x, self.cfg.rms_eps);
            for ((out, x), w) in out.iter_mut().zip(x).zip(weight) {
                *out = x * scale * w;
            }
        });
    }

    /// Quantizes the input of `weights` when any of them needs `Q8_1`. They share one input width.
    fn quantize_for(&self, weights: &[&CpuTensor], x: &[f32], out: &mut QuantizedRows) -> Result<()> {
        if weights.iter().all(|w| w.dtype == DType::F16) {
            return Ok(());
        }
        let n_rows = self.rows.len();
        out.fill(&x[..n_rows * weights[0].cols], n_rows, self.pool)
    }

    fn linear(&self, w: &CpuTensor, x: &[f32], quantized: &QuantizedRows, y: &mut [f32]) -> Result<()> {
        let input = match w.dtype {
            DType::F16 => MatmulInput::F32(x),
            _ => MatmulInput::Rows(quantized),
        };
        let pool = Some(self.pool);
        gemm_cpu(w.dtype, &w.data, input, y, w.rows, w.cols, self.rows.len(), pool, self.simd)
    }

    /// Computes `gate = silu(gate) * up`.
    fn swiglu(&self, gate: &mut [f32], up: &[f32]) {
        let gate = &mut gate[..self.rows.len() * self.cfg.ffn_dim];
        self.pool.for_each_chunk(gate, ELEMENTWISE_CHUNK, |chunk, gate| {
            for (g, u) in gate.iter_mut().zip(&up[chunk * ELEMENTWISE_CHUNK..]) {
                *g = *g / (1.0 + (-*g).exp()) * u;
            }
        });
    }

    fn rotate(&self, heads: &mut [f32], row_dim: usize, rotation: &[(f32, f32)]) {
        let head_dim = self.cfg.head_dim;
        let half_dim = head_dim / 2;
        let layout = self.cfg.arch.rope_layout();
        let rows = heads.chunks_exact_mut(row_dim).zip(rotation.chunks_exact(half_dim));
        for (row, rotation) in rows.take(self.rows.len()) {
            for head in row.chunks_exact_mut(head_dim) {
                for (i, &(sin, cos)) in rotation.iter().enumerate() {
                    let (a, b) = match layout {
                        RopeLayout::Interleaved => (2 * i, 2 * i + 1),
                        RopeLayout::NeoX => (i, i + half_dim),
                    };
                    let (x0, x1) = (head[a], head[b]);
                    head[a] = x0 * cos - x1 * sin;
                    head[b] = x0 * sin + x1 * cos;
                }
            }
        }
    }

    fn store_kv(&self, k: &[f32], v: &[f32], kv: &mut KvPlanes) {
        let head_dim = self.cfg.head_dim;
        let kv_heads = self.cfg.num_kv_heads;
        for (n, row) in self.rows.iter().enumerate() {
            let block = row.blocks[row.pos / KV_BLOCK_SIZE].0 as usize;
            for head in 0..kv_heads {
                let slot = (block * kv_heads + head) * KV_BLOCK_SIZE + row.pos % KV_BLOCK_SIZE;
                let to = slot * head_dim..(slot + 1) * head_dim;
                let from = (n * kv_heads + head) * head_dim;
                narrow(self.simd, &k[from..from + head_dim], &mut kv.k[to.clone()]);
                narrow(self.simd, &v[from..from + head_dim], &mut kv.v[to]);
            }
        }
    }

    fn attend(&self, q: &[f32], kv: &KvPlanes, out: &mut [f32]) {
        let (heads, kv_heads) = (self.cfg.num_heads, self.cfg.num_kv_heads);
        let head_dim = self.cfg.head_dim;
        let block_len = KV_BLOCK_SIZE * head_dim;
        let sharing = heads / kv_heads;
        let group = if sharing.is_multiple_of(GROUP_HEADS) { GROUP_HEADS } else { sharing };
        let group_len = group * head_dim;
        let out = &mut out[..self.rows.len() * self.cfg.q_dim()];
        self.pool.for_each_chunk_zigzag(out, group_len, |index, out| {
            let head = index * group;
            let row = &self.rows[head / heads];
            let kv_head = head % heads / sharing;
            let slots = row
                .blocks
                .iter()
                .map(|block| (block.0 as usize * kv_heads + kv_head) * block_len)
                .flat_map(|block| (0..KV_BLOCK_SIZE).map(move |slot| block + slot * head_dim))
                .take(row.pos + 1);
            let queries = &q[index * group_len..(index + 1) * group_len];
            KvHead { simd: self.simd, k: &kv.k, v: &kv.v, head_dim }.attend(queries, slots, out);
        });
    }
}

fn add_assign(dst: &mut [f32], src: &[f32]) {
    dst.iter_mut().zip(src).for_each(|(d, s)| *d += s);
}

fn inverse_rms(x: &[f32], eps: f32) -> f32 {
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    1.0 / (sum_sq / x.len() as f32 + eps).sqrt()
}

fn narrow(simd: SimdLevel, x: &[f32], out: &mut [u16]) {
    match simd {
        // SAFETY: `simd` comes from `detect_simd_level`, so the host has these features.
        SimdLevel::Avx512Vnni | SimdLevel::Avx2Fma => unsafe { narrow_f16c(x, out) },
        SimdLevel::Scalar => out.iter_mut().zip(x).for_each(|(out, x)| *out = f32_to_f16(*x)),
    }
}

#[target_feature(enable = "avx,f16c")]
fn narrow_f16c(x: &[f32], out: &mut [u16]) {
    let (x_chunks, x_tail) = x.as_chunks::<8>();
    let (out_chunks, out_tail) = out.as_chunks_mut::<8>();
    for (x, out) in x_chunks.iter().zip(out_chunks) {
        unsafe {
            let half = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(x.as_ptr()));
            _mm_storeu_si128(out.as_mut_ptr().cast(), half);
        }
    }
    out_tail.iter_mut().zip(x_tail).for_each(|(out, x)| *out = f32_to_f16(*x));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_narrowing_matches_the_scalar_one() {
        let simd = crate::cpu::detect_simd_level();
        let wide: Vec<f32> = (0..37).map(|i| (i as f32 - 18.0) * 0.137 + 1.0 / (i as f32 + 3.0)).collect();
        let mut half = vec![0u16; wide.len()];
        narrow(simd, &wide, &mut half);
        let expected: Vec<u16> = wide.iter().map(|x| f32_to_f16(*x)).collect();
        assert_eq!(half, expected);

    }

    #[test]
    fn cpu_scratch_shrinks_when_gpu_streaming_handles_wide_batches() {
        assert_eq!(CpuPass::max_rows_for_streaming(true), STREAM_MIN_ROWS - 1);
        assert_eq!(CpuPass::max_rows_for_streaming(false), MAX_BATCH_ROWS);
        assert!(CpuPass::max_rows_for_streaming(true) < CpuPass::max_rows_for_streaming(false));
    }
}
