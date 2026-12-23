use std::arch::x86_64::*;
use std::cell::RefCell;

use crate::cpu::{SimdLevel, f16_to_f32};

pub(super) const GROUP_HEADS: usize = 4;
const SCORE_SLOTS: usize = 4;
const VALUE_SLOTS: usize = 16;
const VALUE_WIDTH: usize = 64;
const PREFETCH_SLOTS: usize = 16;
const CACHE_LINE_HALVES: usize = 32;

thread_local! {
    static SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static OFFSETS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

pub(super) struct KvHead<'a> {
    pub simd: SimdLevel,
    pub k: &'a [u16],
    pub v: &'a [u16],
    pub head_dim: usize,
}

impl KvHead<'_> {
    pub fn attend(&self, queries: &[f32], slots: impl Iterator<Item = usize>, out: &mut [f32]) {
        let heads = queries.len() / self.head_dim;
        OFFSETS.with_borrow_mut(|offsets| {
            offsets.clear();
            offsets.extend(slots);
            SCORES.with_borrow_mut(|scores| {
                scores.clear();
                scores.resize(heads * offsets.len(), 0.0);
                self.score(queries, offsets, scores);
                for scores in scores.chunks_exact_mut(offsets.len()) {
                    softmax(scores, 1.0 / (self.head_dim as f32).sqrt());
                }
                out.fill(0.0);
                self.mix(scores, offsets, out);
            });
        });
    }

    fn vectorized(&self, offsets: &[usize], plane: &[u16]) -> bool {
        self.simd == SimdLevel::Avx512Vnni
            && self.head_dim.is_multiple_of(VALUE_WIDTH)
            && offsets.iter().all(|at| at + self.head_dim <= plane.len())
    }

    fn prefetch<'o>(&self, plane: &[u16], offsets: impl Iterator<Item = &'o usize>) {
        for at in offsets {
            for line in (0..self.head_dim).step_by(CACHE_LINE_HALVES) {
                // SAFETY: a prefetch never faults, whatever the address.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(plane.as_ptr().wrapping_add(at + line).cast()) };
            }
        }
    }

    fn score(&self, queries: &[f32], offsets: &[usize], scores: &mut [f32]) {
        let (head_dim, slots) = (self.head_dim, offsets.len());
        let (groups, _) = offsets.as_chunks::<SCORE_SLOTS>();
        let mut done = 0;
        if self.vectorized(offsets, self.k) {
            for group in groups {
                self.prefetch(self.k, offsets.iter().skip(done + PREFETCH_SLOTS).take(SCORE_SLOTS));
                let queries = queries.chunks(GROUP_HEADS * head_dim);
                for (queries, scores) in queries.zip(scores.chunks_mut(GROUP_HEADS * slots)) {
                    // SAFETY: `vectorized` checked the CPU and that every offset fits in `k`.
                    let sums = unsafe { score_group(queries, head_dim, self.k, group) };
                    for (scores, sums) in scores.chunks_exact_mut(slots).zip(sums.as_chunks::<SCORE_SLOTS>().0) {
                        scores[done..done + SCORE_SLOTS].copy_from_slice(sums);
                    }
                }
                done += SCORE_SLOTS;
            }
        }
        for (query, scores) in queries.chunks_exact(head_dim).zip(scores.chunks_exact_mut(slots)) {
            for (at, score) in offsets[done..].iter().zip(&mut scores[done..]) {
                *score = dot(self.simd, query, &self.k[*at..*at + head_dim]);
            }
        }
    }

    fn mix(&self, weights: &[f32], offsets: &[usize], out: &mut [f32]) {
        let (head_dim, slots) = (self.head_dim, offsets.len());
        if !self.vectorized(offsets, self.v) {
            for (out, weights) in out.chunks_exact_mut(head_dim).zip(weights.chunks_exact(slots)) {
                for (weight, at) in weights.iter().zip(offsets) {
                    add_scaled(self.simd, *weight, &self.v[*at..*at + head_dim], out);
                }
            }
            return;
        }
        for (group, group_offsets) in offsets.chunks(VALUE_SLOTS).enumerate() {
            let first = group * VALUE_SLOTS;
            self.prefetch(self.v, offsets.iter().skip(first + PREFETCH_SLOTS).take(VALUE_SLOTS));
            let outs = out.chunks_mut(GROUP_HEADS * head_dim);
            for (out, weights) in outs.zip(weights.chunks(GROUP_HEADS * slots)) {
                // SAFETY: `vectorized` checked the CPU and that every offset fits in `v`.
                unsafe {
                    match out.len() / head_dim {
                        1 => mix_group::<1>(weights, slots, first, self.v, group_offsets, out),
                        2 => mix_group::<2>(weights, slots, first, self.v, group_offsets, out),
                        3 => mix_group::<3>(weights, slots, first, self.v, group_offsets, out),
                        _ => mix_group::<4>(weights, slots, first, self.v, group_offsets, out),
                    }
                }
            }
        }
    }
}

fn softmax(scores: &mut [f32], scale: f32) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for score in scores.iter_mut() {
        *score = ((*score - max) * scale).exp();
        total += *score;
    }
    for score in scores.iter_mut() {
        *score /= total;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn score_group(
    queries: &[f32],
    head_dim: usize,
    keys: &[u16],
    offsets: &[usize; SCORE_SLOTS],
) -> [f32; GROUP_HEADS * SCORE_SLOTS] {
    let mut acc = [_mm512_setzero_ps(); GROUP_HEADS * SCORE_SLOTS];
    let mut sums = [0.0; GROUP_HEADS * SCORE_SLOTS];
    unsafe {
        for at in (0..head_dim).step_by(16) {
            let keys: [__m512; SCORE_SLOTS] = std::array::from_fn(|slot| load_half(keys.as_ptr().add(offsets[slot] + at)));
            for (query, acc) in queries.chunks_exact(head_dim).zip(acc.as_chunks_mut::<SCORE_SLOTS>().0) {
                let query = _mm512_loadu_ps(query.as_ptr().add(at));
                for (acc, key) in acc.iter_mut().zip(keys) {
                    *acc = _mm512_add_ps(*acc, _mm512_mul_ps(query, key));
                }
            }
        }
        let mut lanes = acc.map(|acc| _mm512_castps_si512(acc));
        crate::cpu::repack::transpose16x16(&mut lanes);
        let total = lanes.iter().fold(_mm512_setzero_ps(), |sum, lane| _mm512_add_ps(sum, _mm512_castsi512_ps(*lane)));
        _mm512_storeu_ps(sums.as_mut_ptr(), total);
    }
    sums
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn mix_group<const HEADS: usize>(
    weights: &[f32],
    slots: usize,
    first: usize,
    values: &[u16],
    offsets: &[usize],
    out: &mut [f32],
) {
    let head_dim = out.len() / HEADS;
    let weights: [&[f32]; HEADS] = std::array::from_fn(|head| &weights[head * slots + first..][..offsets.len()]);
    for at in (0..head_dim).step_by(VALUE_WIDTH) {
        unsafe {
            let mut acc: [[__m512; 4]; HEADS] = std::array::from_fn(|head| {
                std::array::from_fn(|i| _mm512_loadu_ps(out.as_ptr().add(head * head_dim + at + i * 16)))
            });
            for (n, offset) in offsets.iter().enumerate() {
                let value: [__m512; 4] = std::array::from_fn(|i| load_half(values.as_ptr().add(offset + at + i * 16)));
                for head in 0..HEADS {
                    let weight = _mm512_set1_ps(weights[head][n]);
                    for i in 0..4 {
                        acc[head][i] = _mm512_add_ps(acc[head][i], _mm512_mul_ps(weight, value[i]));
                    }
                }
            }
            for head in 0..HEADS {
                for i in 0..4 {
                    _mm512_storeu_ps(out.as_mut_ptr().add(head * head_dim + at + i * 16), acc[head][i]);
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn load_half(at: *const u16) -> __m512 {
    unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(at.cast())) }
}

fn dot(simd: SimdLevel, query: &[f32], key: &[u16]) -> f32 {
    match simd {
        // SAFETY: `simd` comes from `detect_simd_level`, so the host has these features.
        SimdLevel::Avx512Vnni => unsafe { dot_avx512(query, key) },
        SimdLevel::Avx2Fma => unsafe { dot_avx2(query, key) },
        SimdLevel::Scalar => dot_lanes(query, key, |h| h.map(f16_to_f32)),
    }
}

fn add_scaled(simd: SimdLevel, scale: f32, x: &[u16], out: &mut [f32]) {
    match simd {
        // SAFETY: `simd` comes from `detect_simd_level`, so the host has these features.
        SimdLevel::Avx512Vnni => unsafe { add_scaled_avx512(scale, x, out) },
        SimdLevel::Avx2Fma => unsafe { add_scaled_avx2(scale, x, out) },
        SimdLevel::Scalar => add_scaled_lanes(scale, x, out, |h| h.map(f16_to_f32)),
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
fn widen_avx512(half: &[u16; 16]) -> [f32; 16] {
    let mut wide = [0.0; 16];
    unsafe { _mm512_storeu_ps(wide.as_mut_ptr(), _mm512_cvtph_ps(_mm256_loadu_si256(half.as_ptr().cast()))) };
    wide
}

#[target_feature(enable = "avx2,f16c")]
fn widen_avx2(half: &[u16; 16]) -> [f32; 16] {
    let mut wide = [0.0; 16];
    for at in [0, 8] {
        unsafe {
            let value = _mm256_cvtph_ps(_mm_loadu_si128(half.as_ptr().add(at).cast()));
            _mm256_storeu_ps(wide.as_mut_ptr().add(at), value);
        }
    }
    wide
}

#[target_feature(enable = "avx512f,avx512vl")]
fn dot_avx512(query: &[f32], key: &[u16]) -> f32 {
    dot_lanes(query, key, |h| widen_avx512(h))
}

#[target_feature(enable = "avx2,f16c")]
fn dot_avx2(query: &[f32], key: &[u16]) -> f32 {
    dot_lanes(query, key, |h| widen_avx2(h))
}

#[target_feature(enable = "avx512f,avx512vl")]
fn add_scaled_avx512(scale: f32, x: &[u16], out: &mut [f32]) {
    add_scaled_lanes(scale, x, out, |h| widen_avx512(h))
}

#[target_feature(enable = "avx2,f16c")]
fn add_scaled_avx2(scale: f32, x: &[u16], out: &mut [f32]) {
    add_scaled_lanes(scale, x, out, |h| widen_avx2(h))
}

/// Sums in 16 independent lanes, which lets the compiler use the caller's vector width.
#[inline(always)]
fn dot_lanes(query: &[f32], key: &[u16], widen: impl Fn(&[u16; 16]) -> [f32; 16]) -> f32 {
    let mut lanes = [0.0f32; 16];
    let (q_chunks, q_tail) = query.as_chunks::<16>();
    let (k_chunks, k_tail) = key.as_chunks::<16>();
    for (q, k) in q_chunks.iter().zip(k_chunks) {
        let k = widen(k);
        for i in 0..16 {
            lanes[i] += q[i] * k[i];
        }
    }
    let tail: f32 = q_tail.iter().zip(k_tail).map(|(q, k)| q * f16_to_f32(*k)).sum();
    lanes.iter().sum::<f32>() + tail
}

#[inline(always)]
fn add_scaled_lanes(scale: f32, x: &[u16], out: &mut [f32], widen: impl Fn(&[u16; 16]) -> [f32; 16]) {
    let (x_chunks, x_tail) = x.as_chunks::<16>();
    let (out_chunks, out_tail) = out.as_chunks_mut::<16>();
    for (x, out) in x_chunks.iter().zip(out_chunks) {
        let x = widen(x);
        for i in 0..16 {
            out[i] += scale * x[i];
        }
    }
    out_tail.iter_mut().zip(x_tail).for_each(|(out, x)| *out += scale * f16_to_f32(*x));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{detect_simd_level, f32_to_f16};

    fn noise(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed;
        std::iter::repeat_with(|| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.25
        })
        .take(len)
        .collect()
    }

    fn halves(seed: u64, len: usize) -> Vec<u16> {
        noise(seed, len).iter().map(|x| f32_to_f16(*x)).collect()
    }

    #[test]
    fn grouped_heads_match_one_head_at_a_time_bit_for_bit() {
        let simd = detect_simd_level();
        for head_dim in [64usize, 128, 48] {
            for slots in [1usize, 3, 4, 5, 16, 17, 33, 100] {
                let (k, v) = (halves(1, 2 * slots * head_dim), halves(2, 2 * slots * head_dim));
                let head = KvHead { simd, k: &k, v: &v, head_dim };
                let offsets = || (0..slots).map(|slot| (2 * slot + slot % 2) * head_dim);
                for heads in 1..=8 {
                    let queries = noise(3, heads * head_dim);
                    let mut together = vec![0.0; queries.len()];
                    head.attend(&queries, offsets(), &mut together);
                    let mut alone = vec![0.0; queries.len()];
                    for (query, out) in queries.chunks_exact(head_dim).zip(alone.chunks_exact_mut(head_dim)) {
                        head.attend(query, offsets(), out);
                    }
                    assert_eq!(together, alone, "head_dim={head_dim} slots={slots} heads={heads}");
                }
            }
        }
    }

    #[test]
    fn vector_attention_matches_the_scalar_path_bit_for_bit() {
        let (head_dim, slots, heads) = (128, 37, 4);
        let (k, v) = (halves(4, slots * head_dim), halves(5, slots * head_dim));
        let queries = noise(6, heads * head_dim);
        let attend = |simd| {
            let mut out = vec![0.0; queries.len()];
            let offsets = (0..slots).map(|slot| slot * head_dim);
            KvHead { simd, k: &k, v: &v, head_dim }.attend(&queries, offsets, &mut out);
            out
        };
        assert_eq!(attend(detect_simd_level()), attend(SimdLevel::Scalar));
        assert_eq!(attend(SimdLevel::Avx2Fma), attend(SimdLevel::Scalar));
    }
}
