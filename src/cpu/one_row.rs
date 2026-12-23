use std::arch::x86_64::*;

use crate::cpu::simd_avx512::{
    Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_1_BLOCK_BYTES, read_u16_le, read_u32_le,
};
use crate::cpu::thread_pool::{CpuThreadPool, SharedMutPtr};
use crate::tensor::DType;

const GROUP_BLOCKS: usize = 8;
const GROUP_VALUES: usize = GROUP_BLOCKS * 32;
const Q5_0_GROUP_BYTES: usize = GROUP_BLOCKS * Q5_0_BLOCK_BYTES;

pub(super) fn supports_one_row(dtype: DType, in_dim: usize) -> bool {
    matches!(dtype, DType::Q4K | DType::Q5_0 | DType::Q6K) && in_dim % GROUP_VALUES == 0
}

#[repr(C, align(64))]
struct ActGroup {
    values: [i8; GROUP_VALUES],
    half_sums: [i32; 2 * GROUP_BLOCKS],
    block_sums: [i32; GROUP_BLOCKS],
    scale: [f32; GROUP_BLOCKS],
    scaled_sum: [f32; GROUP_BLOCKS],
}

impl ActGroup {
    #[target_feature(enable = "avx,f16c")]
    fn read(blocks: &[u8]) -> Self {
        let mut group = Self {
            values: [0; GROUP_VALUES],
            half_sums: [0; 2 * GROUP_BLOCKS],
            block_sums: [0; GROUP_BLOCKS],
            scale: [0.0; GROUP_BLOCKS],
            scaled_sum: [0.0; GROUP_BLOCKS],
        };
        let (mut scale, mut scaled_sum) = ([0u16; GROUP_BLOCKS], [0u16; GROUP_BLOCKS]);
        for (b, block) in blocks.chunks_exact(Q8_1_BLOCK_BYTES).enumerate() {
            scale[b] = read_u16_le(block, 0);
            scaled_sum[b] = read_u16_le(block, 2);
            for (i, value) in block[4..].iter().enumerate() {
                let value = *value as i8;
                group.values[b * 32 + i] = value;
                group.half_sums[b * 2 + i / 16] += i32::from(value);
                group.block_sums[b] += i32::from(value);
            }
        }
        unsafe {
            _mm256_storeu_ps(group.scale.as_mut_ptr(), halves(&scale));
            _mm256_storeu_ps(group.scaled_sum.as_mut_ptr(), halves(&scaled_sum));
        }
        group
    }

    #[target_feature(enable = "avx512f")]
    fn vector(&self, index: usize) -> __m512i {
        unsafe { _mm512_loadu_si512(self.values.as_ptr().add(index * 64).cast()) }
    }
}

#[target_feature(enable = "avx,f16c")]
fn halves(values: &[u16; 8]) -> __m256 {
    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(values.as_ptr().cast())) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
pub(super) unsafe fn gemv_one_row_avx512(
    dtype: DType,
    w: &[u8],
    x_q8_1: &[u8],
    y: &mut [f32],
    out_dim: usize,
    row_bytes: usize,
    pool: Option<&CpuThreadPool>,
) {
    let acts: Vec<ActGroup> =
        x_q8_1.chunks_exact(GROUP_BLOCKS * Q8_1_BLOCK_BYTES).map(|blocks| ActGroup::read(blocks)).collect();
    let y = SharedMutPtr(y[..out_dim].as_mut_ptr());
    let run = |_: usize, first: usize, last: usize| {
        for row in first..last {
            let weights = &w[row * row_bytes..(row + 1) * row_bytes];
            let value = match dtype {
                DType::Q4K => dot_q4_k(weights, &acts),
                DType::Q5_0 => dot_q5_0(weights, &acts),
                _ => dot_q6_k(weights, &acts),
            };
            // SAFETY: `y` holds `out_dim` values and each weight row belongs to one worker.
            unsafe { *y.get().add(row) = value };
        }
    };
    match pool {
        Some(pool) => pool.parallel_for_rows(out_dim, run),
        None => run(0, 0, out_dim),
    }
}

#[target_feature(enable = "avx512f")]
fn lane_sums(dots: [__m512i; 4]) -> __m512i {
    let [a, b, c, d] = dots;
    let ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    let cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd))
}

#[target_feature(enable = "avx512f")]
fn half_sums(dots: [__m512i; 4]) -> __m512i {
    let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    _mm512_permutexvar_epi32(order, lane_sums(dots))
}

#[target_feature(enable = "avx512f")]
fn block_sums(dots: [__m512i; 4]) -> __m256i {
    let sums = lane_sums(dots);
    let first = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 0, 0, 0, 0, 0, 0, 0, 0);
    let second = _mm512_setr_epi32(4, 12, 5, 13, 6, 14, 7, 15, 0, 0, 0, 0, 0, 0, 0, 0);
    let both = _mm512_add_epi32(_mm512_permutexvar_epi32(first, sums), _mm512_permutexvar_epi32(second, sums));
    _mm512_castsi512_si256(both)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn nibbles(packed: __m256i) -> __m512i {
    let low = _mm512_castsi256_si512(packed);
    let both = _mm512_inserti64x4::<1>(low, _mm256_srli_epi16::<4>(packed));
    _mm512_and_si512(both, _mm512_set1_epi8(0x0F))
}

#[target_feature(enable = "avx")]
fn add_in_order(mut total: f32, terms: __m256) -> f32 {
    let mut values = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(values.as_mut_ptr(), terms) };
    for value in values {
        total += value;
    }
    total
}

#[target_feature(enable = "avx2")]
fn scales_and_mins(packed: &[u8]) -> (__m256, __m256) {
    let [low, high, top] = [0, 4, 8].map(|at| read_u32_le(packed, at));
    let scales = [low & 0x3F3F_3F3F, (top & 0x0F0F_0F0F) | ((low >> 6) & 0x0303_0303) << 4];
    let mins = [high & 0x3F3F_3F3F, ((top >> 4) & 0x0F0F_0F0F) | ((high >> 6) & 0x0303_0303) << 4];
    let widen = |[a, b]: [u32; 2]| {
        let bytes = _mm_set_epi32(0, 0, b as i32, a as i32);
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes))
    };
    (widen(scales), widen(mins))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
fn dot_q4_k(weights: &[u8], acts: &[ActGroup]) -> f32 {
    let mut total = 0.0f32;
    for (block, group) in weights.chunks_exact(Q4_K_BLOCK_BYTES).zip(acts) {
        let dots = std::array::from_fn(|i| {
            let packed = unsafe { _mm256_loadu_si256(block[16 + i * 32..].as_ptr().cast()) };
            _mm512_dpbusd_epi32(_mm512_setzero_si512(), nibbles(packed), group.vector(i))
        });
        let dots = _mm256_cvtepi32_ps(block_sums(dots));
        let (scales, mins) = scales_and_mins(&block[4..16]);
        let head = _mm256_castps256_ps128(halves(&[read_u16_le(block, 0), read_u16_le(block, 2), 0, 0, 0, 0, 0, 0]));
        let (scale, min) = (_mm256_broadcastss_ps(head), _mm256_broadcastss_ps(_mm_movehdup_ps(head)));
        let (act_scale, act_sum) =
            unsafe { (_mm256_loadu_ps(group.scale.as_ptr()), _mm256_loadu_ps(group.scaled_sum.as_ptr())) };
        let product = _mm256_mul_ps(_mm256_mul_ps(scale, scales), _mm256_mul_ps(act_scale, dots));
        let offset = _mm256_mul_ps(_mm256_mul_ps(min, mins), act_sum);
        total = add_in_order(total, _mm256_sub_ps(product, offset));
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
fn dot_q6_k(weights: &[u8], acts: &[ActGroup]) -> f32 {
    let top_bits = _mm512_set1_epi8(0x30);
    let mut total = 0.0f32;
    for (block, group) in weights.chunks_exact(Q6_K_BLOCK_BYTES).zip(acts) {
        let mut dots = [_mm512_setzero_si512(); 4];
        for half in 0..2 {
            let (low, high) = unsafe {
                (
                    _mm512_loadu_si512(block[half * 64..].as_ptr().cast()),
                    _mm256_loadu_si256(block[128 + half * 32..].as_ptr().cast()),
                )
            };
            let high = _mm512_broadcast_i64x4(high);
            let first = _mm512_sllv_epi64(high, _mm512_setr_epi64(4, 4, 4, 4, 2, 2, 2, 2));
            let second = _mm512_srlv_epi64(high, _mm512_setr_epi64(0, 0, 0, 0, 2, 2, 2, 2));
            let nibble = _mm512_set1_epi8(0x0F);
            let codes = [
                _mm512_or_si512(_mm512_and_si512(low, nibble), _mm512_and_si512(first, top_bits)),
                _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(low), nibble),
                    _mm512_and_si512(second, top_bits),
                ),
            ];
            for (i, codes) in codes.into_iter().enumerate() {
                let at = half * 2 + i;
                dots[at] = _mm512_dpbusd_epi32(_mm512_setzero_si512(), codes, group.vector(at));
            }
        }
        let bias = unsafe { _mm512_slli_epi32::<5>(_mm512_loadu_si512(group.half_sums.as_ptr().cast())) };
        let scales = unsafe { _mm512_cvtepi8_epi32(_mm_loadu_si128(block[192..].as_ptr().cast())) };
        let signed = _mm512_cvtepi32_ps(_mm512_sub_epi32(half_sums(dots), bias));
        let scaled = _mm512_mul_ps(_mm512_cvtepi32_ps(scales), signed);
        let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0);
        let odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0);
        let pairs = _mm256_add_ps(
            _mm512_castps512_ps256(_mm512_permutexvar_ps(even, scaled)),
            _mm512_castps512_ps256(_mm512_permutexvar_ps(odd, scaled)),
        );
        let head = _mm256_castps256_ps128(halves(&[read_u16_le(block, 208), 0, 0, 0, 0, 0, 0, 0]));
        let act_scale = unsafe { _mm256_loadu_ps(group.scale.as_ptr()) };
        let scale = _mm256_mul_ps(_mm256_broadcastss_ps(head), act_scale);
        total = add_in_order(total, _mm256_mul_ps(scale, pairs));
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
fn dot_q5_0(weights: &[u8], acts: &[ActGroup]) -> f32 {
    let spread = _mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3);
    let shift = _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4);
    let mut total = 0.0f32;
    for (blocks, group) in weights.chunks_exact(Q5_0_GROUP_BYTES).zip(acts) {
        let mut scales = [0u16; GROUP_BLOCKS];
        for (scale, block) in scales.iter_mut().zip(blocks.chunks_exact(Q5_0_BLOCK_BYTES)) {
            *scale = read_u16_le(block, 0);
        }
        let dots = std::array::from_fn(|i| {
            let [first, second] = [2 * i, 2 * i + 1].map(|b| &blocks[b * Q5_0_BLOCK_BYTES..][..Q5_0_BLOCK_BYTES]);
            let packed = unsafe {
                _mm256_loadu2_m128i(second[6..].as_ptr().cast(), first[6..].as_ptr().cast())
            };
            let packed = _mm512_permutexvar_epi64(spread, _mm512_castsi256_si512(packed));
            let low = _mm512_and_si512(_mm512_srlv_epi64(packed, shift), _mm512_set1_epi8(0x0F));
            let top = u64::from(read_u32_le(first, 2)) | u64::from(read_u32_le(second, 2)) << 32;
            let codes = _mm512_or_si512(low, _mm512_maskz_set1_epi8(top, 0x10));
            _mm512_dpbusd_epi32(_mm512_setzero_si512(), codes, group.vector(i))
        });
        let (act_scale, sums) = unsafe {
            (_mm256_loadu_ps(group.scale.as_ptr()), _mm256_loadu_si256(group.block_sums.as_ptr().cast()))
        };
        let signed = _mm256_cvtepi32_ps(_mm256_sub_epi32(block_sums(dots), _mm256_slli_epi32::<4>(sums)));
        let terms = _mm256_mul_ps(_mm256_mul_ps(halves(&scales), act_scale), signed);
        let mut values = [0.0f32; GROUP_BLOCKS];
        unsafe { _mm256_storeu_ps(values.as_mut_ptr(), terms) };
        for pair in values.chunks_exact(2) {
            total += pair[0] + pair[1];
        }
    }
    total
}
