use std::arch::x86_64::*;

use crate::cpu::batched::BATCHED_MIN_ROWS;
use crate::cpu::simd_avx512::{Q8_1_BLOCK_BYTES, QK8_1, read_u32_le};
use crate::cpu::thread_pool::{CpuThreadPool, SharedMutPtr};
use crate::cpu::{SimdLevel, detect_simd_level, quantize_row_q8_1_cpu};
use crate::error::{Result, TandemError};

#[derive(Clone, Copy, Default)]
pub(super) struct ActBlock {
    pub values: [i32; 8],
    pub scale: f32,
    pub scaled_sum: f32,
    pub half_sums: [i32; 2],
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
fn read_act_block(block: &[u8]) -> ActBlock {
    let mut out = ActBlock::default();
    unsafe {
        let values = _mm256_loadu_si256(block[4..Q8_1_BLOCK_BYTES].as_ptr().cast());
        _mm256_storeu_si256(out.values.as_mut_ptr().cast(), values);
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(1), values);
        let pairs = _mm256_hadd_epi32(sums, sums);
        let halves = _mm256_hadd_epi32(pairs, pairs);
        out.half_sums = [_mm256_extract_epi32::<0>(halves), _mm256_extract_epi32::<4>(halves)];
    }
    let head = _mm_cvtph_ps(_mm_cvtsi32_si128(read_u32_le(block, 0) as i32));
    out.scale = _mm_cvtss_f32(head);
    out.scaled_sum = _mm_cvtss_f32(_mm_movehdup_ps(head));
    out
}

#[derive(Default)]
pub struct QuantizedRows {
    bytes: Vec<u8>,
    blocks: Vec<ActBlock>,
    n_rows: usize,
    row_blocks: usize,
}

impl QuantizedRows {
    pub fn fill(&mut self, x: &[f32], n_rows: usize, pool: &CpuThreadPool) -> Result<()> {
        if n_rows == 0 || x.is_empty() || !x.len().is_multiple_of(n_rows * QK8_1) {
            return Err(TandemError::invalid_input(
                "QuantizedRows::fill",
                format!("{} values do not make {n_rows} rows of whole blocks", x.len()),
            ));
        }
        let blocks = x.len() / QK8_1;
        (self.n_rows, self.row_blocks) = (n_rows, blocks / n_rows);
        if self.blocks.len() < blocks {
            self.blocks.resize(blocks, ActBlock::default());
            self.bytes.resize(blocks * Q8_1_BLOCK_BYTES, 0);
        }
        let wants_blocks = n_rows >= BATCHED_MIN_ROWS && detect_simd_level() == SimdLevel::Avx512Vnni;
        let bytes = SharedMutPtr(self.bytes.as_mut_ptr());
        let out = SharedMutPtr(self.blocks.as_mut_ptr());
        let row_blocks = self.row_blocks;
        pool.parallel_for_rows(n_rows, |_, first, last| {
            let (first, last) = (first * row_blocks, last * row_blocks);
            let (bytes, out) = unsafe {
                (
                    std::slice::from_raw_parts_mut(
                        bytes.get().add(first * Q8_1_BLOCK_BYTES),
                        (last - first) * Q8_1_BLOCK_BYTES,
                    ),
                    std::slice::from_raw_parts_mut(out.get().add(first), last - first),
                )
            };
            quantize_row_q8_1_cpu(&x[first * QK8_1..last * QK8_1], bytes).expect("sizes match");
            if wants_blocks {
                unsafe { read_act_blocks(bytes, out) };
            }
        });
        Ok(())
    }

    pub(super) fn has_shape(&self, n_rows: usize, in_dim: usize) -> bool {
        self.n_rows == n_rows && self.row_blocks * QK8_1 == in_dim
    }

    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes[..self.n_rows * self.row_blocks * Q8_1_BLOCK_BYTES]
    }

    pub(super) fn blocks(&self) -> &[ActBlock] {
        &self.blocks[..self.n_rows * self.row_blocks]
    }
}

pub(super) fn act_blocks(bytes: &[u8]) -> Vec<ActBlock> {
    let mut out = vec![ActBlock::default(); bytes.len() / Q8_1_BLOCK_BYTES];
    assert!(detect_simd_level() == SimdLevel::Avx512Vnni);
    unsafe { read_act_blocks(bytes, &mut out) };
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
fn read_act_blocks(bytes: &[u8], out: &mut [ActBlock]) {
    for (out, block) in out.iter_mut().zip(bytes.chunks_exact(Q8_1_BLOCK_BYTES)) {
        *out = read_act_block(block);
    }
}
