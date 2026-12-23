use std::arch::x86_64::*;
use std::cell::RefCell;

use crate::cpu::repack::{WeightTile, unpack_q4_k, unpack_q5_0, unpack_q6_k, unpack_q8_0};
use crate::cpu::simd_avx512::{
    Q8_1_BLOCK_BYTES, f16_to_f32, f32_to_f16, quantize_row_q8_1_scalar, read_u32_le,
};
use crate::cpu::thread_pool::{CpuThreadPool, SharedMutPtr};
use crate::tensor::DType;

pub(super) const TILE_ROWS: usize = 16;
pub(super) const UNIT_ELEMS: usize = 64;
pub(super) const UNIT_VECS: usize = 16;
pub(super) const UNIT_BLOCKS: usize = UNIT_ELEMS / 32;
const UNITS_PER_CHUNK: usize = 16;
const CHUNK_ELEMS: usize = UNITS_PER_CHUNK * UNIT_ELEMS;
const MAX_SCALES_PER_UNIT: usize = 5;

pub(super) const BATCHED_MIN_ROWS: usize = 2;

pub(super) fn supports_batched(dtype: DType, in_dim: usize) -> bool {
    match dtype {
        DType::Q8_0 | DType::Q5_0 => in_dim % UNIT_ELEMS == 0,
        DType::Q4K | DType::Q6K => in_dim % 256 == 0,
        _ => false,
    }
}

#[derive(Clone, Copy, Default)]
struct ActBlock {
    values: [i32; 8],
    scale: f32,
    scaled_sum: f32,
    half_sums: [i32; 2],
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
fn read_act_block(block: &[u8]) -> ActBlock {
    let mut out = ActBlock::default();
    // SAFETY: a Q8_1 block holds two FP16 values and then 32 bytes, which is what `values` holds.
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

struct Scratch {
    codes: Vec<__m512i>,
    scales: Vec<__m512>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = const { RefCell::new(Scratch { codes: Vec::new(), scales: Vec::new() }) };
}

struct Shape {
    out_dim: usize,
    in_dim: usize,
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
pub(super) unsafe fn gemm_batched_avx512(
    dtype: DType,
    w: &[u8],
    x: &[u8],
    y: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    n_rows: usize,
    row_bytes: usize,
    pool: Option<&CpuThreadPool>,
) {
    let blocks = in_dim / 32;
    let read = |at: usize| read_act_block(&x[at * Q8_1_BLOCK_BYTES..][..Q8_1_BLOCK_BYTES]);
    let acts: Vec<ActBlock> = (0..n_rows * blocks).map(read).collect();
    let y = SharedMutPtr(y[..n_rows * out_dim].as_mut_ptr());
    let shape = Shape { out_dim, in_dim };
    let run = |_: usize, first: usize, last: usize| {
        SCRATCH.with_borrow_mut(|scratch| {
            scratch.codes.resize(UNITS_PER_CHUNK * UNIT_VECS, _mm512_setzero_si512());
            scratch.scales.resize(UNITS_PER_CHUNK * MAX_SCALES_PER_UNIT, _mm512_setzero_ps());
            for tile in first..last {
                let first_row = tile * TILE_ROWS;
                let rows = TILE_ROWS.min(out_dim - first_row);
                let tile = WeightTile { w, row_bytes, first_row, rows };
                // SAFETY: each tile of output rows belongs to one worker.
                unsafe {
                    match dtype {
                        DType::Q8_0 => tile_pass::<KIND_Q8_0>(&tile, &acts, &y, scratch, &shape),
                        DType::Q5_0 => tile_pass::<KIND_Q5_0>(&tile, &acts, &y, scratch, &shape),
                        DType::Q4K => tile_pass::<KIND_Q4_K>(&tile, &acts, &y, scratch, &shape),
                        _ => tile_pass::<KIND_Q6_K>(&tile, &acts, &y, scratch, &shape),
                    }
                }
            }
        });
    };
    let tiles = out_dim.div_ceil(TILE_ROWS);
    match pool {
        Some(pool) => pool.parallel_for_rows(tiles, run),
        None => run(0, 0, tiles),
    }
}

const KIND_Q8_0: usize = 0;
const KIND_Q5_0: usize = 1;
const KIND_Q4_K: usize = 2;
const KIND_Q6_K: usize = 3;

const fn scales_per_unit(kind: usize) -> usize {
    match kind {
        KIND_Q8_0 | KIND_Q5_0 => 2,
        KIND_Q4_K => 4,
        _ => MAX_SCALES_PER_UNIT,
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn tile_pass<const KIND: usize>(
    tile: &WeightTile<'_>,
    acts: &[ActBlock],
    y: &SharedMutPtr<f32>,
    scratch: &mut Scratch,
    shape: &Shape,
) {
    let mask = ((1u32 << tile.rows) - 1) as __mmask16;
    let blocks = shape.in_dim / 32;
    let n_rows = acts.len() / blocks;
    for base in (0..shape.in_dim).step_by(CHUNK_ELEMS) {
        let units = (shape.in_dim - base).min(CHUNK_ELEMS) / UNIT_ELEMS;
        let codes = &mut scratch.codes[..units * UNIT_VECS];
        let scales = &mut scratch.scales[..units * scales_per_unit(KIND)];
        match KIND {
            KIND_Q8_0 => unpack_q8_0(tile, base, codes, scales),
            KIND_Q5_0 => unpack_q5_0(tile, base, codes, scales),
            KIND_Q4_K => unpack_q4_k(tile, base, codes, scales),
            _ => unpack_q6_k(tile, base, codes, scales),
        }
        let row = |n: usize| &acts[n * blocks + base / 32..][..units * UNIT_BLOCKS];
        // SAFETY: `y` holds `out_dim` values for each of the `n_rows` rows.
        let out = |n: usize| unsafe { y.get().add(n * shape.out_dim + tile.first_row) };
        let mut n = 0;
        while n < n_rows {
            let left = n_rows - n;
            unsafe {
                n += match left {
                    1 => add_rows::<KIND, 1>(codes, scales, [row(n)], [out(n)], mask, base == 0),
                    2 | 3 => add_rows::<KIND, 2>(
                        codes, scales, [0, 1].map(|i| row(n + i)), [0, 1].map(|i| out(n + i)), mask, base == 0,
                    ),
                    _ => add_rows::<KIND, 4>(
                        codes, scales, [0, 1, 2, 3].map(|i| row(n + i)), [0, 1, 2, 3].map(|i| out(n + i)), mask, base == 0,
                    ),
                };
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn add_rows<const KIND: usize, const R: usize>(
    codes: &[__m512i],
    scales: &[__m512],
    acts: [&[ActBlock]; R],
    out: [*mut f32; R],
    mask: __mmask16,
    is_first: bool,
) -> usize {
    let start = if is_first { 0 } else { mask };
    // SAFETY: the caller gives room for the rows in `mask` behind each pointer.
    let mut totals = out.map(|out| unsafe { _mm512_maskz_loadu_ps(start, out) });
    let units = codes.chunks_exact(UNIT_VECS).zip(scales.chunks_exact(scales_per_unit(KIND)));
    for (unit, (codes, scales)) in units.enumerate() {
        let acts = acts.map(|row| &row[unit * UNIT_BLOCKS..][..UNIT_BLOCKS]);
        let first = block_dots(&codes[..8], acts.map(|a| &a[0]));
        let second = block_dots(&codes[8..], acts.map(|a| &a[1]));
        for r in 0..R {
            let (a, b) = (&acts[r][0], &acts[r][1]);
            totals[r] = match KIND {
                KIND_Q8_0 | KIND_Q5_0 => {
                    let offset = if KIND == KIND_Q8_0 { 128 } else { 16 };
                    let a = q32_term(scales[0], first[r], a, offset);
                    let b = q32_term(scales[1], second[r], b, offset);
                    _mm512_add_ps(totals[r], _mm512_add_ps(a, b))
                }
                KIND_Q4_K => {
                    let total = _mm512_add_ps(totals[r], q4_k_term(&scales[..2], first[r], a));
                    _mm512_add_ps(total, q4_k_term(&scales[2..4], second[r], b))
                }
                _ => {
                    let total = _mm512_add_ps(totals[r], q6_k_term(scales[0], &scales[1..3], first[r], a));
                    _mm512_add_ps(total, q6_k_term(scales[0], &scales[3..5], second[r], b))
                }
            };
        }
    }
    for (out, total) in out.into_iter().zip(totals) {
        unsafe { _mm512_mask_storeu_ps(out, mask, total) };
    }
    R
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
fn block_dots<const R: usize>(codes: &[__m512i], acts: [&ActBlock; R]) -> [[__m512i; 2]; R] {
    let mut dots = [[_mm512_setzero_si512(); 2]; R];
    for g in 0..4 {
        let (low, high) = (codes[g], codes[g + 4]);
        for (dots, act) in dots.iter_mut().zip(acts) {
            dots[0] = _mm512_dpbusd_epi32(dots[0], low, _mm512_set1_epi32(act.values[g]));
            dots[1] = _mm512_dpbusd_epi32(dots[1], high, _mm512_set1_epi32(act.values[g + 4]));
        }
    }
    dots
}

#[inline]
#[target_feature(enable = "avx512f")]
fn q32_term(scale: __m512, dots: [__m512i; 2], act: &ActBlock, offset: i32) -> __m512 {
    let bias = _mm512_set1_epi32(offset * (act.half_sums[0] + act.half_sums[1]));
    let dot = _mm512_sub_epi32(_mm512_add_epi32(dots[0], dots[1]), bias);
    _mm512_mul_ps(_mm512_mul_ps(scale, _mm512_set1_ps(act.scale)), _mm512_cvtepi32_ps(dot))
}

#[inline]
#[target_feature(enable = "avx512f")]
fn q4_k_term(scales: &[__m512], dots: [__m512i; 2], act: &ActBlock) -> __m512 {
    let dot = _mm512_cvtepi32_ps(_mm512_add_epi32(dots[0], dots[1]));
    let product = _mm512_mul_ps(scales[0], _mm512_mul_ps(_mm512_set1_ps(act.scale), dot));
    _mm512_sub_ps(product, _mm512_mul_ps(scales[1], _mm512_set1_ps(act.scaled_sum)))
}

#[inline]
#[target_feature(enable = "avx512f")]
fn q6_k_term(head: __m512, scales: &[__m512], dots: [__m512i; 2], act: &ActBlock) -> __m512 {
    let half = |i: usize| {
        let bias = _mm512_set1_epi32(32 * act.half_sums[i]);
        _mm512_mul_ps(scales[i], _mm512_cvtepi32_ps(_mm512_sub_epi32(dots[i], bias)))
    };
    _mm512_mul_ps(_mm512_mul_ps(head, _mm512_set1_ps(act.scale)), _mm512_add_ps(half(0), half(1)))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn quantize_row_q8_1_avx512(x: &[f32], out_bytes: &mut [u8]) {
    unsafe {
        let whole = x.len() / 32;
        for b in 0..whole {
            let src = x.as_ptr().add(b * 32);
            let v0 = _mm512_loadu_ps(src);
            let v1 = _mm512_loadu_ps(src.add(16));
            let a0 = _mm512_abs_ps(v0);
            let a1 = _mm512_abs_ps(v1);
            let inf = _mm512_set1_ps(f32::INFINITY);
            let wild = _mm512_cmp_ps_mask(a0, inf, _CMP_NLT_UQ)
                | _mm512_cmp_ps_mask(a1, inf, _CMP_NLT_UQ);
            let dst = out_bytes.as_mut_ptr().add(b * Q8_1_BLOCK_BYTES);
            let amax =
                _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(a0, a1), _mm512_setzero_ps()));
            let d = amax / 127.0f32;
            let id = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
            if wild != 0 || !id.is_finite() {
                quantize_row_q8_1_scalar(
                    &x[b * 32..(b + 1) * 32],
                    std::slice::from_raw_parts_mut(dst, Q8_1_BLOCK_BYTES),
                );
                continue;
            }
            let idv = _mm512_set1_ps(id);
            let lo = _mm512_set1_epi32(-127);
            let hi = _mm512_set1_epi32(127);
            let q0 = _mm512_min_epi32(
                _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, idv)), lo),
                hi,
            );
            let q1 = _mm512_min_epi32(
                _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, idv)), lo),
                hi,
            );
            let sum_q = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
            _mm_storeu_si128(dst.add(4) as *mut __m128i, _mm512_cvtepi32_epi8(q0));
            _mm_storeu_si128(dst.add(20) as *mut __m128i, _mm512_cvtepi32_epi8(q1));
            let d_h = f32_to_f16(d);
            let s_h = f32_to_f16(f16_to_f32(d_h) * (sum_q as f32));
            dst.cast::<u16>().write_unaligned(d_h.to_le());
            dst.add(2).cast::<u16>().write_unaligned(s_h.to_le());
        }
        if whole * 32 < x.len() {
            quantize_row_q8_1_scalar(
                &x[whole * 32..],
                &mut out_bytes[whole * Q8_1_BLOCK_BYTES..],
            );
        }
    }
}
