use std::arch::x86_64::*;

use crate::cpu::batched::{TILE_ROWS, UNIT_BLOCKS, UNIT_ELEMS, UNIT_VECS};
use crate::cpu::simd_avx512::{
    Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, expand_qh_q5_0_avx2,
    f16_to_f32, read_u16_le, read_u32_le,
};

const GROUP_UNITS: usize = 4;
const CACHE_LINE: usize = 64;

pub(super) struct WeightTile<'a> {
    pub w: &'a [u8],
    pub row_bytes: usize,
    pub first_row: usize,
    pub rows: usize,
}

impl<'a> WeightTile<'a> {
    fn blocks<const BYTES: usize>(&self, index: usize, count: usize) -> impl Iterator<Item = (usize, &'a [u8])> {
        let first = self.first_row * self.row_bytes + index * BYTES;
        let next_tile = ((self.first_row + TILE_ROWS) * self.row_bytes + index * BYTES * TILE_ROWS) / CACHE_LINE;
        let lines = (count * BYTES).div_ceil(CACHE_LINE);
        let (w, row_bytes) = (self.w, self.row_bytes);
        (0..self.rows).map(move |r| {
            for line in 0..lines {
                let at = next_tile * CACHE_LINE + r * count * BYTES + line * CACHE_LINE;
                // SAFETY: a prefetch never faults, whatever the address.
                unsafe { _mm_prefetch::<_MM_HINT_T1>(w.as_ptr().wrapping_add(at).cast()) };
            }
            (r, &w[first + r * row_bytes..][..count * BYTES])
        })
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
pub(super) fn unpack_q4_k(tile: &WeightTile<'_>, base: usize, codes: &mut [__m512i], scales: &mut [__m512]) {
    let nibble = _mm512_set1_epi8(0x0F);
    let groups = codes.chunks_exact_mut(GROUP_UNITS * UNIT_VECS).zip(scales.chunks_exact_mut(GROUP_UNITS * 4));
    for (group, (codes, scales)) in groups.enumerate() {
        let mut packed = [[_mm512_setzero_si512(); TILE_ROWS]; 2];
        let mut factors = [_mm512_setzero_si512(); TILE_ROWS];
        for (r, block) in tile.blocks::<Q4_K_BLOCK_BYTES>(base / 256 + group, 1) {
            packed[0][r] = load(&block[16..]);
            packed[1][r] = load(&block[80..]);
            factors[r] = _mm512_castps_si512(q4_k_factors(block));
        }
        transpose16x16(&mut factors);
        for (scale, factor) in scales.iter_mut().zip(factors) {
            *scale = _mm512_castsi512_ps(factor);
        }
        for (packed, codes) in packed.iter_mut().zip(codes.chunks_exact_mut(2 * UNIT_VECS)) {
            transpose16x16(packed);
            for (packed, codes) in packed.chunks_exact(UNIT_VECS / 2).zip(codes.chunks_exact_mut(UNIT_VECS)) {
                let (low, high) = codes.split_at_mut(UNIT_VECS / 2);
                for ((low, high), packed) in low.iter_mut().zip(high).zip(packed) {
                    *low = _mm512_and_si512(*packed, nibble);
                    *high = _mm512_and_si512(_mm512_srli_epi16::<4>(*packed), nibble);
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
fn q4_k_factors(block: &[u8]) -> __m512 {
    let [low, high, top] = [4, 8, 12].map(|at| read_u32_le(block, at));
    let join = |first: u32, second: u32| _mm_cvtsi64_si128((u64::from(first) | u64::from(second) << 32) as i64);
    let scales = join(low & 0x3F3F_3F3F, (top & 0x0F0F_0F0F) | ((low >> 6) & 0x0303_0303) << 4);
    let mins = join(high & 0x3F3F_3F3F, ((top >> 4) & 0x0F0F_0F0F) | ((high >> 6) & 0x0303_0303) << 4);
    let pairs = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(scales, mins)));
    let head = _mm_castps_si128(_mm_cvtph_ps(_mm_cvtsi32_si128(read_u32_le(block, 0) as i32)));
    _mm512_mul_ps(_mm512_castsi512_ps(_mm512_broadcastq_epi64(head)), pairs)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
pub(super) fn unpack_q6_k(tile: &WeightTile<'_>, base: usize, codes: &mut [__m512i], scales: &mut [__m512]) {
    let nibble = _mm512_set1_epi8(0x0F);
    let top = _mm512_set1_epi8(0x30);
    let groups = codes.chunks_exact_mut(GROUP_UNITS * UNIT_VECS).zip(scales.chunks_exact_mut(GROUP_UNITS * 5));
    for (group, (codes, scales)) in groups.enumerate() {
        let mut low = [[_mm512_setzero_si512(); TILE_ROWS]; 2];
        let mut high = [_mm512_setzero_si512(); TILE_ROWS];
        let mut factors = [_mm512_setzero_si512(); TILE_ROWS];
        let mut heads = [0.0f32; TILE_ROWS];
        for (r, block) in tile.blocks::<Q6_K_BLOCK_BYTES>(base / 256 + group, 1) {
            low[0][r] = load(block);
            low[1][r] = load(&block[64..]);
            high[r] = load(&block[128..]);
            // SAFETY: 16 scale bytes start at 192 in a 210-byte block.
            let bytes = unsafe { _mm_loadu_si128(block[192..].as_ptr().cast()) };
            factors[r] = _mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes)));
            heads[r] = f16_to_f32(read_u16_le(block, 208));
        }
        transpose16x16(&mut factors);
        transpose16x16(&mut high);
        // SAFETY: `heads` holds 16 floats.
        let head = unsafe { _mm512_loadu_ps(heads.as_ptr()) };
        for (scales, factors) in scales.chunks_exact_mut(5).zip(factors.chunks_exact(4)) {
            scales[0] = head;
            for (scale, factor) in scales[1..].iter_mut().zip(factors) {
                *scale = _mm512_castsi512_ps(*factor);
            }
        }
        let halves = low.iter_mut().zip(high.chunks_exact(8)).zip(codes.chunks_exact_mut(2 * UNIT_VECS));
        for ((low, high), codes) in halves {
            transpose16x16(low);
            let (first, second) = codes.split_at_mut(UNIT_VECS);
            for g in 0..8 {
                let (a, b, h) = (low[g], low[g + 8], high[g]);
                let bits = |v| _mm512_and_si512(v, top);
                first[g] = _mm512_or_si512(_mm512_and_si512(a, nibble), bits(_mm512_slli_epi16::<4>(h)));
                first[g + 8] = _mm512_or_si512(_mm512_and_si512(b, nibble), bits(_mm512_slli_epi16::<2>(h)));
                let (a, b) = (_mm512_srli_epi16::<4>(a), _mm512_srli_epi16::<4>(b));
                second[g] = _mm512_or_si512(_mm512_and_si512(a, nibble), bits(h));
                second[g + 8] = _mm512_or_si512(_mm512_and_si512(b, nibble), bits(_mm512_srli_epi16::<2>(h)));
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn unpack_q8_0(tile: &WeightTile<'_>, base: usize, codes: &mut [__m512i], scales: &mut [__m512]) {
    unpack_pairs::<Q8_0_BLOCK_BYTES>(tile, base, codes, scales, |blocks| {
        // SAFETY: each block holds a 2-byte scale and 32 values.
        let [low, high] = [2, Q8_0_BLOCK_BYTES + 2]
            .map(|at| unsafe { _mm256_loadu_si256(blocks[at..at + 32].as_ptr().cast()) });
        let values = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
        _mm512_xor_si512(values, _mm512_set1_epi8(i8::MIN))
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) fn unpack_q5_0(tile: &WeightTile<'_>, base: usize, codes: &mut [__m512i], scales: &mut [__m512]) {
    unpack_pairs::<Q5_0_BLOCK_BYTES>(tile, base, codes, scales, |blocks| {
        let [low, high] = [0, Q5_0_BLOCK_BYTES].map(|at| {
            let block = &blocks[at..at + Q5_0_BLOCK_BYTES];
            // SAFETY: 16 packed bytes start at 6 in a 22-byte block, and the host has AVX2.
            unsafe {
                let packed = _mm_loadu_si128(block[6..].as_ptr().cast());
                let both = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
                let nibbles = _mm256_and_si256(both, _mm256_set1_epi8(0x0F));
                _mm256_or_si256(nibbles, expand_qh_q5_0_avx2(read_u32_le(block, 2)))
            }
        });
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high)
    });
}

#[target_feature(enable = "avx512f")]
fn unpack_pairs<const BYTES: usize>(
    tile: &WeightTile<'_>,
    base: usize,
    codes: &mut [__m512i],
    scales: &mut [__m512],
    decode: impl Fn(&[u8]) -> __m512i,
) {
    let units = codes.chunks_exact_mut(UNIT_VECS).zip(scales.chunks_exact_mut(UNIT_BLOCKS));
    for (unit, (codes, scales)) in units.enumerate() {
        let mut lanes = [_mm512_setzero_si512(); TILE_ROWS];
        let mut heads = [[0.0f32; TILE_ROWS]; UNIT_BLOCKS];
        for (r, blocks) in tile.blocks::<BYTES>((base / UNIT_ELEMS + unit) * UNIT_BLOCKS, UNIT_BLOCKS) {
            for (heads, block) in heads.iter_mut().zip(blocks.chunks_exact(BYTES)) {
                heads[r] = f16_to_f32(read_u16_le(block, 0));
            }
            lanes[r] = decode(blocks);
        }
        transpose16x16(&mut lanes);
        codes.copy_from_slice(&lanes);
        for (scale, heads) in scales.iter_mut().zip(&heads) {
            // SAFETY: `heads` holds 16 floats.
            *scale = unsafe { _mm512_loadu_ps(heads.as_ptr()) };
        }
    }
}

#[target_feature(enable = "avx512f")]
fn load(bytes: &[u8]) -> __m512i {
    // SAFETY: the slice index checks that 64 bytes are there.
    unsafe { _mm512_loadu_si512(bytes[..64].as_ptr().cast()) }
}

#[target_feature(enable = "avx512f")]
pub(crate) fn transpose16x16(v: &mut [__m512i; 16]) {
    let mut t = [_mm512_setzero_si512(); 16];
    for i in 0..8 {
        t[2 * i] = _mm512_unpacklo_epi32(v[2 * i], v[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(v[2 * i], v[2 * i + 1]);
    }
    let mut u = [_mm512_setzero_si512(); 16];
    for i in 0..4 {
        u[4 * i] = _mm512_unpacklo_epi64(t[4 * i], t[4 * i + 2]);
        u[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        u[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        u[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for i in 0..4 {
        t[i] = _mm512_shuffle_i32x4::<0x88>(u[i], u[i + 4]);
        t[i + 4] = _mm512_shuffle_i32x4::<0xdd>(u[i], u[i + 4]);
        t[i + 8] = _mm512_shuffle_i32x4::<0x88>(u[i + 8], u[i + 12]);
        t[i + 12] = _mm512_shuffle_i32x4::<0xdd>(u[i + 8], u[i + 12]);
    }
    for i in 0..8 {
        v[i] = _mm512_shuffle_i32x4::<0x88>(t[i], t[i + 8]);
        v[i + 8] = _mm512_shuffle_i32x4::<0xdd>(t[i], t[i + 8]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{SimdLevel, detect_simd_level};

    #[test]
    fn transpose16x16_moves_each_dword_to_its_mirrored_slot() {
        if detect_simd_level() != SimdLevel::Avx512Vnni {
            return;
        }
        let mut src = [[0i32; 16]; 16];
        for (r, row) in src.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = (r * 16 + c) as i32;
            }
        }
        let mut got = [[0i32; 16]; 16];
        unsafe {
            let mut v = [_mm512_setzero_si512(); 16];
            for (slot, row) in v.iter_mut().zip(&src) {
                *slot = _mm512_loadu_si512(row.as_ptr().cast());
            }
            transpose16x16(&mut v);
            for (slot, row) in v.iter().zip(&mut got) {
                _mm512_storeu_si512(row.as_mut_ptr().cast(), *slot);
            }
        }
        for r in 0..16 {
            for c in 0..16 {
                assert_eq!(got[r][c], src[c][r], "cell ({r}, {c})");
            }
        }
    }
}
