#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const QK8_0: usize = 32;
pub const QK8_1: usize = 32;
pub const QK5_0: usize = 32;
pub const QK_K: usize = 256;

pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q8_1_BLOCK_BYTES: usize = 36;
pub const Q5_0_BLOCK_BYTES: usize = 22;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q2_K_BLOCK_BYTES: usize = 84;

/// Self-contained IEEE-754 half-to-float matching `kernels/quant_gemv.cu`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mut mant = (h & 0x03FF) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut shift = 0u32;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                shift += 1;
            }
            mant &= 0x03FF;
            let f_exp = (127 - 14 - shift) << 23;
            sign | f_exp | (mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Self-contained IEEE-754 float-to-half (round-to-nearest-even) matching `kernels/quant_gemv.cu`.
#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let abs_bits = bits & 0x7FFF_FFFF;

    if abs_bits > 0x7F80_0000 {
        let nan_payload = ((abs_bits >> 13) & 0x03FF) | 0x0200;
        return (sign | 0x7C00 | nan_payload) as u16;
    }
    if abs_bits >= 0x4780_0000 {
        return (sign | 0x7C00) as u16;
    }
    if abs_bits < 0x3880_0000 {
        if abs_bits < 0x3300_0000 {
            return sign as u16;
        }
        let exp_f32 = abs_bits >> 23;
        let mant = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
        let shift = 126 - exp_f32;
        let mut sub = mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (sub & 1) != 0) {
            sub += 1;
        }
        return (sign | sub) as u16;
    }

    let val = abs_bits - 0x3800_0000;
    let lsb = (val >> 13) & 1;
    let rounded = (val + 0x0FFF + lsb) >> 13;
    (sign | rounded) as u16
}

#[inline(always)]
pub(crate) fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline(always)]
pub(crate) fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline(always)]
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Scalar `Q8_1` activation quantization using `round_ties_even()` matching CUDA `__float2int_rn`.
pub fn quantize_row_q8_1_scalar(x: &[f32], out_bytes: &mut [u8]) {
    let num_blocks = x.len().div_ceil(QK8_1);
    for b in 0..num_blocks {
        let start = b * QK8_1;
        let end = (start + QK8_1).min(x.len());

        // A running max silently drops NaN, which would quantize a poisoned block to zeros and
        // hide the fault. The flag carries it into the block scale instead.
        let mut amax = 0.0f32;
        let mut saw_nan = false;
        for &val in &x[start..end] {
            let av = val.abs();
            saw_nan |= av.is_nan();
            if av > amax {
                amax = av;
            }
        }

        let d = if saw_nan { f32::NAN } else { amax / 127.0f32 };
        let id = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };

        let dst = &mut out_bytes[b * Q8_1_BLOCK_BYTES..(b + 1) * Q8_1_BLOCK_BYTES];
        let mut sum_q = 0i32;
        for lane in 0..QK8_1 {
            let xi = if start + lane < end {
                x[start + lane]
            } else {
                0.0f32
            };
            let q = (xi * id).round_ties_even().clamp(-127.0f32, 127.0f32) as i32;
            sum_q += q;
            dst[4 + lane] = q as i8 as u8;
        }

        let d_h = f32_to_f16(d);
        let s_h = f32_to_f16(f16_to_f32(d_h) * (sum_q as f32));
        dst[0..2].copy_from_slice(&d_h.to_le_bytes());
        dst[2..4].copy_from_slice(&s_h.to_le_bytes());
    }
}

// ============================================================================
// Scalar reference row dot products
// ============================================================================

pub fn dot_f16_f32_scalar(w_row: &[u8], x: &[f32], in_dim: usize) -> f32 {
    let mut acc = 0.0f32;
    for col in 0..in_dim {
        acc += f16_to_f32(read_u16_le(w_row, col * 2)) * x[col];
    }
    acc
}

pub fn dot_q8_0_q8_1_scalar(w_row: &[u8], x_q8_1: &[u8], num_blocks: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..num_blocks {
        let wb = &w_row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let xb = &x_q8_1[b * Q8_1_BLOCK_BYTES..(b + 1) * Q8_1_BLOCK_BYTES];

        let dw = f16_to_f32(read_u16_le(wb, 0));
        let dx = f16_to_f32(read_u16_le(xb, 0));
        let mut dot_i = 0i32;
        for j in 0..QK8_0 {
            dot_i += (wb[2 + j] as i8 as i32) * (xb[4 + j] as i8 as i32);
        }
        acc += dw * dx * (dot_i as f32);
    }
    acc
}

pub fn dot_q4_k_q8_1_scalar(w_row: &[u8], x_q8_1: &[u8], num_super_blocks: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..num_super_blocks {
        let wb = &w_row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
        let d = f16_to_f32(read_u16_le(wb, 0));
        let dmin = f16_to_f32(read_u16_le(wb, 2));
        let scales = &wb[4..16];
        let qs = &wb[16..144];

        for sb in 0..8 {
            let chunk = sb >> 1;
            let is_high = sb & 1;
            let q_ptr = &qs[chunk * 32..(chunk + 1) * 32];
            let xb = &x_q8_1[(b * 8 + sb) * Q8_1_BLOCK_BYTES..(b * 8 + sb + 1) * Q8_1_BLOCK_BYTES];
            let (sc, mn) = get_scale_min_k4(sb, scales);

            let mut dot_i = 0i32;
            for j in 0..32 {
                let q = if is_high == 0 {
                    q_ptr[j] & 0x0F
                } else {
                    q_ptr[j] >> 4
                };
                dot_i += (q as i32) * (xb[4 + j] as i8 as i32);
            }

            let dx = f16_to_f32(read_u16_le(xb, 0));
            let sx = f16_to_f32(read_u16_le(xb, 2));
            acc += (d * (sc as f32)) * (dx * (dot_i as f32)) - (dmin * (mn as f32)) * sx;
        }
    }
    acc
}

pub fn dot_q6_k_q8_1_scalar(w_row: &[u8], x_q8_1: &[u8], num_super_blocks: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..num_super_blocks {
        let wb = &w_row[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
        let ql_all = &wb[0..128];
        let qh_all = &wb[128..192];
        let sc_all = &wb[192..208];
        let d = f16_to_f32(read_u16_le(wb, 208));

        for g in 0..8 {
            let half_idx = g >> 2;
            let q_group = g & 3;
            let ql = &ql_all[half_idx * 64 + (q_group & 1) * 32..];
            let qh = &qh_all[half_idx * 32..];
            let sc0 = sc_all[half_idx * 8 + q_group * 2] as i8 as f32;
            let sc1 = sc_all[half_idx * 8 + q_group * 2 + 1] as i8 as f32;
            let qh_shift = (q_group * 2) as u32;
            let is_high_nibble = q_group >> 1;

            let xb = &x_q8_1[(b * 8 + g) * Q8_1_BLOCK_BYTES..(b * 8 + g + 1) * Q8_1_BLOCK_BYTES];
            let dx = f16_to_f32(read_u16_le(xb, 0));

            let mut dot_lo = 0i32;
            for j in 0..16 {
                let ql_v = if is_high_nibble == 0 {
                    ql[j] & 0x0F
                } else {
                    ql[j] >> 4
                };
                let qh_v = (qh[j] >> qh_shift) & 3;
                let q_signed = ((ql_v | (qh_v << 4)) as i32) - 32;
                dot_lo += q_signed * (xb[4 + j] as i8 as i32);
            }

            let mut dot_hi = 0i32;
            for j in 16..32 {
                let ql_v = if is_high_nibble == 0 {
                    ql[j] & 0x0F
                } else {
                    ql[j] >> 4
                };
                let qh_v = (qh[j] >> qh_shift) & 3;
                let q_signed = ((ql_v | (qh_v << 4)) as i32) - 32;
                dot_hi += q_signed * (xb[4 + j] as i8 as i32);
            }

            acc += d * dx * (sc0 * (dot_lo as f32) + sc1 * (dot_hi as f32));
        }
    }
    acc
}

pub fn dot_q2_k_q8_1_scalar(w_row: &[u8], x_q8_1: &[u8], num_super_blocks: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..num_super_blocks {
        let wb = &w_row[b * Q2_K_BLOCK_BYTES..(b + 1) * Q2_K_BLOCK_BYTES];
        let scales = &wb[0..16];
        let qs_all = &wb[16..80];
        let d = f16_to_f32(read_u16_le(wb, 80));
        let dmin = f16_to_f32(read_u16_le(wb, 82));

        for g in 0..8 {
            let half_idx = g >> 2;
            let j = g & 3;
            let shift = (j * 2) as u32;
            let q_ptr = &qs_all[half_idx * 32..(half_idx + 1) * 32];
            let sb0 = scales[half_idx * 8 + j * 2];
            let sb1 = scales[half_idx * 8 + j * 2 + 1];

            let xb = &x_q8_1[(b * 8 + g) * Q8_1_BLOCK_BYTES..(b * 8 + g + 1) * Q8_1_BLOCK_BYTES];
            let dx = f16_to_f32(read_u16_le(xb, 0));

            let mut dot_lo = 0i32;
            let mut sum_x_lo = 0i32;
            for l in 0..16 {
                let qv = ((q_ptr[l] >> shift) & 3) as i32;
                let xv = xb[4 + l] as i8 as i32;
                dot_lo += qv * xv;
                sum_x_lo += xv;
            }

            let mut dot_hi = 0i32;
            let mut sum_x_hi = 0i32;
            for l in 16..32 {
                let qv = ((q_ptr[l] >> shift) & 3) as i32;
                let xv = xb[4 + l] as i8 as i32;
                dot_hi += qv * xv;
                sum_x_hi += xv;
            }

            let dl0 = d * ((sb0 & 0x0F) as f32);
            let ml0 = dmin * ((sb0 >> 4) as f32);
            let dl1 = d * ((sb1 & 0x0F) as f32);
            let ml1 = dmin * ((sb1 >> 4) as f32);

            acc += dx
                * (dl0 * (dot_lo as f32) - ml0 * (sum_x_lo as f32)
                    + dl1 * (dot_hi as f32)
                    - ml1 * (sum_x_hi as f32));
        }
    }
    acc
}

pub fn dot_q5_0_q8_1_scalar(w_row: &[u8], x_q8_1: &[u8], num_blocks: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..num_blocks {
        let wb = &w_row[b * Q5_0_BLOCK_BYTES..(b + 1) * Q5_0_BLOCK_BYTES];
        let xb = &x_q8_1[b * Q8_1_BLOCK_BYTES..(b + 1) * Q8_1_BLOCK_BYTES];

        let dw = f16_to_f32(read_u16_le(wb, 0));
        let qh = read_u32_le(wb, 2);
        let qs = &wb[6..22];
        let dx = f16_to_f32(read_u16_le(xb, 0));

        let mut dot_i = 0i32;
        for j in 0..16 {
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = (((qs[j] & 0x0F) as u32) | xh0) as i32 - 16;
            let q1 = (((qs[j] >> 4) as u32) | xh1) as i32 - 16;
            dot_i += q0 * (xb[4 + j] as i8 as i32) + q1 * (xb[4 + j + 16] as i8 as i32);
        }
        acc += dw * dx * (dot_i as f32);
    }
    acc
}

// ============================================================================
// x86_64 AVX2 + FMA kernels (strictly unaligned loads, runtime-guarded)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_m256(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let s1 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
    let s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b00_00_00_01));
    _mm_cvtsi128_si32(s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_m128(v: __m128i) -> i32 {
    let s1 = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
    let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b00_00_00_01));
    _mm_cvtsi128_si32(s2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum_f32_m256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s1 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_u8_i8_32_avx2(u: __m256i, x: __m256i, ones_i16: __m256i) -> i32 {
    // Callers guarantee u fits in [0, 63], so max pair sum is 63 * 128 * 2 = 16128 < i16::MAX.
    unsafe {
        let p16 = _mm256_maddubs_epi16(u, x);
        let p32 = _mm256_madd_epi16(p16, ones_i16);
        hsum_i32_m256(p32)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_u8_i8_32_split16_avx2(
    u: __m256i,
    x: __m256i,
    ones_i16: __m256i,
) -> (i32, i32) {
    unsafe {
        let p16 = _mm256_maddubs_epi16(u, x);
        let p32 = _mm256_madd_epi16(p16, ones_i16);
        let lo = _mm256_castsi256_si128(p32);
        let hi = _mm256_extracti128_si256(p32, 1);
        (hsum_i32_m128(lo), hsum_i32_m128(hi))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sum_i8_32_split16_avx2(x: __m256i, ones_u8: __m256i, ones_i16: __m256i) -> (i32, i32) {
    unsafe {
        let s16 = _mm256_maddubs_epi16(ones_u8, x);
        let s32 = _mm256_madd_epi16(s16, ones_i16);
        let lo = _mm256_castsi256_si128(s32);
        let hi = _mm256_extracti128_si256(s32, 1);
        (hsum_i32_m128(lo), hsum_i32_m128(hi))
    }
}

/// # Safety
/// Caller must verify `avx2`, `fma`, and `f16c` CPU features at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f16_f32_avx2_f16c(w_row: &[u8], x: &[f32], in_dim: usize) -> f32 {
    unsafe {
        let mut vacc = _mm256_setzero_ps();
        let mut col = 0usize;
        while col + 8 <= in_dim {
            let wh = _mm_loadu_si128(w_row.as_ptr().add(col * 2) as *const __m128i);
            let wf = _mm256_cvtph_ps(wh);
            let xf = _mm256_loadu_ps(x.as_ptr().add(col));
            vacc = _mm256_fmadd_ps(wf, xf, vacc);
            col += 8;
        }
        let mut acc = hsum_f32_m256(vacc);
        while col < in_dim {
            acc += f16_to_f32(read_u16_le(w_row, col * 2)) * x[col];
            col += 1;
        }
        acc
    }
}

/// # Safety
/// Caller must verify `avx2` and `fma` CPU features at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0_q8_1_avx2(w_row: &[u8], x_q8_1: &[u8], num_blocks: usize) -> f32 {
    unsafe {
        let mut acc = 0.0f32;

        for b in 0..num_blocks {
            let wb = &w_row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            let xb = &x_q8_1[b * Q8_1_BLOCK_BYTES..(b + 1) * Q8_1_BLOCK_BYTES];

            let dw = f16_to_f32(read_u16_le(wb, 0));
            let dx = f16_to_f32(read_u16_le(xb, 0));

            let w = _mm256_loadu_si256(wb.as_ptr().add(2) as *const __m256i);
            let x = _mm256_loadu_si256(xb.as_ptr().add(4) as *const __m256i);

            // Exact 16-bit widening avoids i16 saturation even when (w, x) == (-128, -128).
            let w_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
            let w_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
            let x_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x));
            let x_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1));
            let p_lo = _mm256_madd_epi16(w_lo, x_lo);
            let p_hi = _mm256_madd_epi16(w_hi, x_hi);
            let dot_i = hsum_i32_m256(_mm256_add_epi32(p_lo, p_hi));

            acc += dw * dx * (dot_i as f32);
        }
        acc
    }
}

/// # Safety
/// Caller must verify `avx2` and `fma` CPU features at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_k_q8_1_avx2(w_row: &[u8], x_q8_1: &[u8], num_super_blocks: usize) -> f32 {
    unsafe {
        let mask_lo4 = _mm256_set1_epi8(0x0F);
        let ones_i16 = _mm256_set1_epi16(1);
        let mut acc = 0.0f32;

        for b in 0..num_super_blocks {
            let wb = &w_row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
            let d = f16_to_f32(read_u16_le(wb, 0));
            let dmin = f16_to_f32(read_u16_le(wb, 2));
            let scales = &wb[4..16];
            let qs = &wb[16..144];

            for chunk in 0..4 {
                let raw = _mm256_loadu_si256(qs.as_ptr().add(chunk * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(raw, mask_lo4);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo4);

                let sb0 = chunk * 2;
                let sb1 = sb0 + 1;
                let xb0 = &x_q8_1[(b * 8 + sb0) * Q8_1_BLOCK_BYTES..];
                let xb1 = &x_q8_1[(b * 8 + sb1) * Q8_1_BLOCK_BYTES..];

                let x0 = _mm256_loadu_si256(xb0.as_ptr().add(4) as *const __m256i);
                let x1 = _mm256_loadu_si256(xb1.as_ptr().add(4) as *const __m256i);

                let dot0 = dot_u8_i8_32_avx2(q_lo, x0, ones_i16);
                let dot1 = dot_u8_i8_32_avx2(q_hi, x1, ones_i16);

                let (sc0, mn0) = get_scale_min_k4(sb0, scales);
                let (sc1, mn1) = get_scale_min_k4(sb1, scales);

                let dx0 = f16_to_f32(read_u16_le(xb0, 0));
                let sx0 = f16_to_f32(read_u16_le(xb0, 2));
                let dx1 = f16_to_f32(read_u16_le(xb1, 0));
                let sx1 = f16_to_f32(read_u16_le(xb1, 2));

                acc += (d * (sc0 as f32)) * (dx0 * (dot0 as f32)) - (dmin * (mn0 as f32)) * sx0;
                acc += (d * (sc1 as f32)) * (dx1 * (dot1 as f32)) - (dmin * (mn1 as f32)) * sx1;
            }
        }
        acc
    }
}

/// # Safety
/// Caller must verify `avx2` and `fma` CPU features at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q6_k_q8_1_avx2(w_row: &[u8], x_q8_1: &[u8], num_super_blocks: usize) -> f32 {
    unsafe {
        let mask_lo4 = _mm256_set1_epi8(0x0F);
        let mask_hi2 = _mm256_set1_epi8(0x30);
        let ones_u8 = _mm256_set1_epi8(1);
        let ones_i16 = _mm256_set1_epi16(1);
        let mut acc = 0.0f32;

        for b in 0..num_super_blocks {
            let wb = &w_row[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
            let ql_all = &wb[0..128];
            let qh_all = &wb[128..192];
            let sc_all = &wb[192..208];
            let d = f16_to_f32(read_u16_le(wb, 208));

            for g in 0..8 {
                let half_idx = g >> 2;
                let q_group = g & 3;
                let ql_off = half_idx * 64 + (q_group & 1) * 32;
                let qh_off = half_idx * 32;

                let ql_vec = _mm256_loadu_si256(ql_all.as_ptr().add(ql_off) as *const __m256i);
                let qh_vec = _mm256_loadu_si256(qh_all.as_ptr().add(qh_off) as *const __m256i);

                let ql_nib = if (q_group >> 1) == 0 {
                    _mm256_and_si256(ql_vec, mask_lo4)
                } else {
                    _mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_lo4)
                };

                let qh_bits = match q_group {
                    0 => _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), mask_hi2),
                    1 => _mm256_and_si256(_mm256_slli_epi16(qh_vec, 2), mask_hi2),
                    2 => _mm256_and_si256(qh_vec, mask_hi2),
                    _ => _mm256_and_si256(_mm256_srli_epi16(qh_vec, 2), mask_hi2),
                };
                let q_u6 = _mm256_or_si256(ql_nib, qh_bits);

                let xb = &x_q8_1[(b * 8 + g) * Q8_1_BLOCK_BYTES..];
                let x = _mm256_loadu_si256(xb.as_ptr().add(4) as *const __m256i);

                let (dot_u_lo, dot_u_hi) = dot_u8_i8_32_split16_avx2(q_u6, x, ones_i16);
                let (sum_x_lo, sum_x_hi) = sum_i8_32_split16_avx2(x, ones_u8, ones_i16);
                let dot_lo = dot_u_lo - 32 * sum_x_lo;
                let dot_hi = dot_u_hi - 32 * sum_x_hi;

                let sc0 = sc_all[half_idx * 8 + q_group * 2] as i8 as f32;
                let sc1 = sc_all[half_idx * 8 + q_group * 2 + 1] as i8 as f32;
                let dx = f16_to_f32(read_u16_le(xb, 0));
                acc += d * dx * (sc0 * (dot_lo as f32) + sc1 * (dot_hi as f32));
            }
        }
        acc
    }
}

/// # Safety
/// Caller must verify `avx2` and `fma` CPU features at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q2_k_q8_1_avx2(w_row: &[u8], x_q8_1: &[u8], num_super_blocks: usize) -> f32 {
    unsafe {
        let mask_2 = _mm256_set1_epi8(0x03);
        let ones_u8 = _mm256_set1_epi8(1);
        let ones_i16 = _mm256_set1_epi16(1);
        let mut acc = 0.0f32;

        for b in 0..num_super_blocks {
            let wb = &w_row[b * Q2_K_BLOCK_BYTES..(b + 1) * Q2_K_BLOCK_BYTES];
            let scales = &wb[0..16];
            let qs_all = &wb[16..80];
            let d = f16_to_f32(read_u16_le(wb, 80));
            let dmin = f16_to_f32(read_u16_le(wb, 82));

            for half_idx in 0..2 {
                let raw = _mm256_loadu_si256(qs_all.as_ptr().add(half_idx * 32) as *const __m256i);
                for j in 0..4 {
                    let q_u2 = match j {
                        0 => _mm256_and_si256(raw, mask_2),
                        1 => _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_2),
                        2 => _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_2),
                        _ => _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_2),
                    };

                    let g = half_idx * 4 + j;
                    let xb = &x_q8_1[(b * 8 + g) * Q8_1_BLOCK_BYTES..];
                    let x = _mm256_loadu_si256(xb.as_ptr().add(4) as *const __m256i);

                    let (dot_lo, dot_hi) = dot_u8_i8_32_split16_avx2(q_u2, x, ones_i16);
                    let (sum_x_lo, sum_x_hi) = sum_i8_32_split16_avx2(x, ones_u8, ones_i16);

                    let sb0 = scales[half_idx * 8 + j * 2];
                    let sb1 = scales[half_idx * 8 + j * 2 + 1];
                    let dx = f16_to_f32(read_u16_le(xb, 0));

                    let dl0 = d * ((sb0 & 0x0F) as f32);
                    let ml0 = dmin * ((sb0 >> 4) as f32);
                    let dl1 = d * ((sb1 & 0x0F) as f32);
                    let ml1 = dmin * ((sb1 >> 4) as f32);

                    acc += dx
                        * (dl0 * (dot_lo as f32) - ml0 * (sum_x_lo as f32)
                            + dl1 * (dot_hi as f32)
                            - ml1 * (sum_x_hi as f32));
                }
            }
        }
        acc
    }
}

/// Expands the 32-bit `Q5_0` `qh` mask into 32 bytes each holding `0x10` (bit set) or `0x00`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn expand_qh_q5_0_avx2(qh: u32) -> __m256i {
    let v = _mm256_set1_epi32(qh as i32);
    let byte_sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,
        3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bytes = _mm256_shuffle_epi8(v, byte_sel);
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let hit = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit_mask), bit_mask);
    _mm256_and_si256(hit, _mm256_set1_epi8(0x10))
}

/// # Safety
/// Caller must verify `avx2` and `fma` CPU features at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q5_0_q8_1_avx2(w_row: &[u8], x_q8_1: &[u8], num_blocks: usize) -> f32 {
    unsafe {
        let mask_lo4 = _mm_set1_epi8(0x0F);
        let ones_u8 = _mm256_set1_epi8(1);
        let ones_i16 = _mm256_set1_epi16(1);
        let mut acc = 0.0f32;

        for b in 0..num_blocks {
            let wb = &w_row[b * Q5_0_BLOCK_BYTES..(b + 1) * Q5_0_BLOCK_BYTES];
            let xb = &x_q8_1[b * Q8_1_BLOCK_BYTES..(b + 1) * Q8_1_BLOCK_BYTES];

            let dw = f16_to_f32(read_u16_le(wb, 0));
            let qh = read_u32_le(wb, 2);
            let dx = f16_to_f32(read_u16_le(xb, 0));

            let qs_16 = _mm_loadu_si128(wb.as_ptr().add(6) as *const __m128i);
            let lo = _mm_and_si128(qs_16, mask_lo4);
            let hi = _mm_and_si128(_mm_srli_epi16(qs_16, 4), mask_lo4);
            let nibs = _mm256_set_m128i(hi, lo);
            let q_u5 = _mm256_or_si256(nibs, expand_qh_q5_0_avx2(qh));

            let x = _mm256_loadu_si256(xb.as_ptr().add(4) as *const __m256i);
            let dot_u = dot_u8_i8_32_avx2(q_u5, x, ones_i16);
            let (sx_lo, sx_hi) = sum_i8_32_split16_avx2(x, ones_u8, ones_i16);
            let dot_i = dot_u - 16 * (sx_lo + sx_hi);
            acc += dw * dx * (dot_i as f32);
        }
        acc
    }
}

// ============================================================================
// x86_64 AVX-512 (F + BW + VL + VNNI) kernels using vpdpbusd
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn hsum_i32_split256_m512(v: __m512i) -> (i32, i32) {
    unsafe {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64(v, 1);
        (hsum_i32_m256(lo), hsum_i32_m256(hi))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn hsum_i32_split128_m512(v: __m512i) -> (i32, i32, i32, i32) {
    unsafe {
        let l0 = _mm512_extracti32x4_epi32(v, 0);
        let l1 = _mm512_extracti32x4_epi32(v, 1);
        let l2 = _mm512_extracti32x4_epi32(v, 2);
        let l3 = _mm512_extracti32x4_epi32(v, 3);
        (
            hsum_i32_m128(l0),
            hsum_i32_m128(l1),
            hsum_i32_m128(l2),
            hsum_i32_m128(l3),
        )
    }
}

/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, `avx512vnni` at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_f16_f32_avx512(w_row: &[u8], x: &[f32], in_dim: usize) -> f32 {
    unsafe {
        let mut vacc = _mm512_setzero_ps();
        let mut col = 0usize;
        while col + 16 <= in_dim {
            let wh = _mm256_loadu_si256(w_row.as_ptr().add(col * 2) as *const __m256i);
            let wf = _mm512_cvtph_ps(wh);
            let xf = _mm512_loadu_ps(x.as_ptr().add(col));
            vacc = _mm512_fmadd_ps(wf, xf, vacc);
            col += 16;
        }
        let mut acc = _mm512_reduce_add_ps(vacc);
        while col < in_dim {
            acc += f16_to_f32(read_u16_le(w_row, col * 2)) * x[col];
            col += 1;
        }
        acc
    }
}

/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, `avx512vnni` at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q8_0_q8_1_avx512_vnni(w_row: &[u8], x_q8_1: &[u8], num_blocks: usize) -> f32 {
    unsafe {
        let flip = _mm512_set1_epi8(0x80u8 as i8);
        let ones_u8 = _mm512_set1_epi8(1);
        let zero = _mm512_setzero_si512();
        let mut acc = 0.0f32;
        let mut b = 0usize;

        while b + 2 <= num_blocks {
            let wb0 = &w_row[b * Q8_0_BLOCK_BYTES..];
            let wb1 = &w_row[(b + 1) * Q8_0_BLOCK_BYTES..];
            let xb0 = &x_q8_1[b * Q8_1_BLOCK_BYTES..];
            let xb1 = &x_q8_1[(b + 1) * Q8_1_BLOCK_BYTES..];

            let w0 = _mm256_loadu_si256(wb0.as_ptr().add(2) as *const __m256i);
            let w1 = _mm256_loadu_si256(wb1.as_ptr().add(2) as *const __m256i);
            let x0 = _mm256_loadu_si256(xb0.as_ptr().add(4) as *const __m256i);
            let x1 = _mm256_loadu_si256(xb1.as_ptr().add(4) as *const __m256i);

            let w512 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
            let x512 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);
            let w_u = _mm512_xor_si512(w512, flip);

            // Exact identity: sum((w + 128) * x) - 128 * sum(x) = sum(w * x) for all i8.
            let dot_u = _mm512_dpbusd_epi32(zero, w_u, x512);
            let sum_x = _mm512_dpbusd_epi32(zero, ones_u8, x512);

            let (du0, du1) = hsum_i32_split256_m512(dot_u);
            let (sx0, sx1) = hsum_i32_split256_m512(sum_x);

            let d0 = f16_to_f32(read_u16_le(wb0, 0)) * f16_to_f32(read_u16_le(xb0, 0));
            let d1 = f16_to_f32(read_u16_le(wb1, 0)) * f16_to_f32(read_u16_le(xb1, 0));
            acc += d0 * ((du0 - 128 * sx0) as f32) + d1 * ((du1 - 128 * sx1) as f32);
            b += 2;
        }

        if b < num_blocks {
            let wb = &w_row[b * Q8_0_BLOCK_BYTES..];
            let xb = &x_q8_1[b * Q8_1_BLOCK_BYTES..];
            let w = _mm256_loadu_si256(wb.as_ptr().add(2) as *const __m256i);
            let x = _mm256_loadu_si256(xb.as_ptr().add(4) as *const __m256i);
            let w_u = _mm256_xor_si256(w, _mm512_castsi512_si256(flip));
            let dot_u = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_u, x);
            let sum_x = _mm256_dpbusd_epi32(
                _mm256_setzero_si256(),
                _mm512_castsi512_si256(ones_u8),
                x,
            );
            let dot_i = hsum_i32_m256(dot_u) - 128 * hsum_i32_m256(sum_x);
            let d = f16_to_f32(read_u16_le(wb, 0)) * f16_to_f32(read_u16_le(xb, 0));
            acc += d * (dot_i as f32);
        }
        acc
    }
}

/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, `avx512vnni` at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q4_k_q8_1_avx512_vnni(w_row: &[u8], x_q8_1: &[u8], num_super_blocks: usize) -> f32 {
    unsafe {
        let mask_lo4 = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();
        let mut acc = 0.0f32;

        for b in 0..num_super_blocks {
            let wb = &w_row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
            let d = f16_to_f32(read_u16_le(wb, 0));
            let dmin = f16_to_f32(read_u16_le(wb, 2));
            let scales = &wb[4..16];
            let qs = &wb[16..144];

            for chunk in 0..4 {
                let raw = _mm256_loadu_si256(qs.as_ptr().add(chunk * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(raw, mask_lo4);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo4);
                let q512 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);

                let sb0 = chunk * 2;
                let sb1 = sb0 + 1;
                let xb0 = &x_q8_1[(b * 8 + sb0) * Q8_1_BLOCK_BYTES..];
                let xb1 = &x_q8_1[(b * 8 + sb1) * Q8_1_BLOCK_BYTES..];

                let x0 = _mm256_loadu_si256(xb0.as_ptr().add(4) as *const __m256i);
                let x1 = _mm256_loadu_si256(xb1.as_ptr().add(4) as *const __m256i);
                let x512 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);

                let dot_vec = _mm512_dpbusd_epi32(zero, q512, x512);
                let (dot0, dot1) = hsum_i32_split256_m512(dot_vec);

                let (sc0, mn0) = get_scale_min_k4(sb0, scales);
                let (sc1, mn1) = get_scale_min_k4(sb1, scales);

                let dx0 = f16_to_f32(read_u16_le(xb0, 0));
                let sx0 = f16_to_f32(read_u16_le(xb0, 2));
                let dx1 = f16_to_f32(read_u16_le(xb1, 0));
                let sx1 = f16_to_f32(read_u16_le(xb1, 2));

                acc += (d * (sc0 as f32)) * (dx0 * (dot0 as f32)) - (dmin * (mn0 as f32)) * sx0;
                acc += (d * (sc1 as f32)) * (dx1 * (dot1 as f32)) - (dmin * (mn1 as f32)) * sx1;
            }
        }
        acc
    }
}

/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, `avx512vnni` at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q6_k_q8_1_avx512_vnni(w_row: &[u8], x_q8_1: &[u8], num_super_blocks: usize) -> f32 {
    unsafe {
        let mask_lo4 = _mm512_set1_epi8(0x0F);
        let mask_hi2 = _mm512_set1_epi8(0x30);
        let ones_u8 = _mm512_set1_epi8(1);
        let zero = _mm512_setzero_si512();
        let mut acc = 0.0f32;

        for b in 0..num_super_blocks {
            let wb = &w_row[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
            let ql_all = &wb[0..128];
            let qh_all = &wb[128..192];
            let sc_all = &wb[192..208];
            let d = f16_to_f32(read_u16_le(wb, 208));

            for half_idx in 0..2 {
                // Process 2 groups at a time (64 bytes = 512 bits) with vpdpbusd.
                let ql_64 = _mm512_loadu_si512(ql_all.as_ptr().add(half_idx * 64) as *const __m512i);
                let qh_32 = _mm256_loadu_si256(qh_all.as_ptr().add(half_idx * 32) as *const __m256i);

                // Groups (0, 1): low nibbles of ql_64, qh shifts (4 left, 2 left).
                let ql_lo = _mm512_and_si512(ql_64, mask_lo4);
                let qh_0 = _mm256_and_si256(
                    _mm256_slli_epi16(qh_32, 4),
                    _mm512_castsi512_si256(mask_hi2),
                );
                let qh_1 = _mm256_and_si256(
                    _mm256_slli_epi16(qh_32, 2),
                    _mm512_castsi512_si256(mask_hi2),
                );
                let q01 = _mm512_or_si512(
                    ql_lo,
                    _mm512_inserti64x4(_mm512_castsi256_si512(qh_0), qh_1, 1),
                );

                let g0 = half_idx * 4;
                let g1 = g0 + 1;
                let xb0 = &x_q8_1[(b * 8 + g0) * Q8_1_BLOCK_BYTES..];
                let xb1 = &x_q8_1[(b * 8 + g1) * Q8_1_BLOCK_BYTES..];
                let x0 = _mm256_loadu_si256(xb0.as_ptr().add(4) as *const __m256i);
                let x1 = _mm256_loadu_si256(xb1.as_ptr().add(4) as *const __m256i);
                let x01 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);

                let (du0a, du0b, du1a, du1b) =
                    hsum_i32_split128_m512(_mm512_dpbusd_epi32(zero, q01, x01));
                let (sx0a, sx0b, sx1a, sx1b) =
                    hsum_i32_split128_m512(_mm512_dpbusd_epi32(zero, ones_u8, x01));

                let sc_base = half_idx * 8;
                let dx0 = f16_to_f32(read_u16_le(xb0, 0));
                let dx1 = f16_to_f32(read_u16_le(xb1, 0));
                acc += d * dx0
                    * ((sc_all[sc_base] as i8 as f32) * ((du0a - 32 * sx0a) as f32)
                        + (sc_all[sc_base + 1] as i8 as f32) * ((du0b - 32 * sx0b) as f32));
                acc += d * dx1
                    * ((sc_all[sc_base + 2] as i8 as f32) * ((du1a - 32 * sx1a) as f32)
                        + (sc_all[sc_base + 3] as i8 as f32) * ((du1b - 32 * sx1b) as f32));

                // Groups (2, 3): high nibbles of ql_64, qh shifts (0, 2 right).
                let ql_hi = _mm512_and_si512(_mm512_srli_epi16(ql_64, 4), mask_lo4);
                let qh_2 = _mm256_and_si256(qh_32, _mm512_castsi512_si256(mask_hi2));
                let qh_3 = _mm256_and_si256(
                    _mm256_srli_epi16(qh_32, 2),
                    _mm512_castsi512_si256(mask_hi2),
                );
                let q23 = _mm512_or_si512(
                    ql_hi,
                    _mm512_inserti64x4(_mm512_castsi256_si512(qh_2), qh_3, 1),
                );

                let g2 = g0 + 2;
                let g3 = g0 + 3;
                let xb2 = &x_q8_1[(b * 8 + g2) * Q8_1_BLOCK_BYTES..];
                let xb3 = &x_q8_1[(b * 8 + g3) * Q8_1_BLOCK_BYTES..];
                let x2 = _mm256_loadu_si256(xb2.as_ptr().add(4) as *const __m256i);
                let x3 = _mm256_loadu_si256(xb3.as_ptr().add(4) as *const __m256i);
                let x23 = _mm512_inserti64x4(_mm512_castsi256_si512(x2), x3, 1);

                let (du2a, du2b, du3a, du3b) =
                    hsum_i32_split128_m512(_mm512_dpbusd_epi32(zero, q23, x23));
                let (sx2a, sx2b, sx3a, sx3b) =
                    hsum_i32_split128_m512(_mm512_dpbusd_epi32(zero, ones_u8, x23));

                let dx2 = f16_to_f32(read_u16_le(xb2, 0));
                let dx3 = f16_to_f32(read_u16_le(xb3, 0));
                acc += d * dx2
                    * ((sc_all[sc_base + 4] as i8 as f32) * ((du2a - 32 * sx2a) as f32)
                        + (sc_all[sc_base + 5] as i8 as f32) * ((du2b - 32 * sx2b) as f32));
                acc += d * dx3
                    * ((sc_all[sc_base + 6] as i8 as f32) * ((du3a - 32 * sx3a) as f32)
                        + (sc_all[sc_base + 7] as i8 as f32) * ((du3b - 32 * sx3b) as f32));
            }
        }
        acc
    }
}

/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, `avx512vnni` at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q2_k_q8_1_avx512_vnni(w_row: &[u8], x_q8_1: &[u8], num_super_blocks: usize) -> f32 {
    unsafe {
        let mask_2 = _mm512_set1_epi8(0x03);
        let ones_u8 = _mm512_set1_epi8(1);
        let zero = _mm512_setzero_si512();
        let mut acc = 0.0f32;

        for b in 0..num_super_blocks {
            let wb = &w_row[b * Q2_K_BLOCK_BYTES..(b + 1) * Q2_K_BLOCK_BYTES];
            let scales = &wb[0..16];
            let qs_all = &wb[16..80];
            let d = f16_to_f32(read_u16_le(wb, 80));
            let dmin = f16_to_f32(read_u16_le(wb, 82));

            // Load both 32-byte halves of the Q2_K super-block in one 512-bit unaligned load.
            let qs_64 = _mm512_loadu_si512(qs_all.as_ptr() as *const __m512i);

            for j in 0..4 {
                let q512 = match j {
                    0 => _mm512_and_si512(qs_64, mask_2),
                    1 => _mm512_and_si512(_mm512_srli_epi16(qs_64, 2), mask_2),
                    2 => _mm512_and_si512(_mm512_srli_epi16(qs_64, 4), mask_2),
                    _ => _mm512_and_si512(_mm512_srli_epi16(qs_64, 6), mask_2),
                };

                let xb0 = &x_q8_1[(b * 8 + j) * Q8_1_BLOCK_BYTES..];
                let xb1 = &x_q8_1[(b * 8 + 4 + j) * Q8_1_BLOCK_BYTES..];
                let x0 = _mm256_loadu_si256(xb0.as_ptr().add(4) as *const __m256i);
                let x1 = _mm256_loadu_si256(xb1.as_ptr().add(4) as *const __m256i);
                let x512 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);

                let (d0a, d0b, d1a, d1b) =
                    hsum_i32_split128_m512(_mm512_dpbusd_epi32(zero, q512, x512));
                let (s0a, s0b, s1a, s1b) =
                    hsum_i32_split128_m512(_mm512_dpbusd_epi32(zero, ones_u8, x512));

                let sb0a = scales[j * 2];
                let sb0b = scales[j * 2 + 1];
                let sb1a = scales[8 + j * 2];
                let sb1b = scales[8 + j * 2 + 1];

                let dx0 = f16_to_f32(read_u16_le(xb0, 0));
                let dx1 = f16_to_f32(read_u16_le(xb1, 0));

                acc += dx0
                    * (d * ((sb0a & 0x0F) as f32) * (d0a as f32)
                        - dmin * ((sb0a >> 4) as f32) * (s0a as f32)
                        + d * ((sb0b & 0x0F) as f32) * (d0b as f32)
                        - dmin * ((sb0b >> 4) as f32) * (s0b as f32));
                acc += dx1
                    * (d * ((sb1a & 0x0F) as f32) * (d1a as f32)
                        - dmin * ((sb1a >> 4) as f32) * (s1a as f32)
                        + d * ((sb1b & 0x0F) as f32) * (d1b as f32)
                        - dmin * ((sb1b >> 4) as f32) * (s1b as f32));
            }
        }
        acc
    }
}

/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, `avx512vnni` at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q5_0_q8_1_avx512_vnni(w_row: &[u8], x_q8_1: &[u8], num_blocks: usize) -> f32 {
    unsafe {
        let mask_lo4 = _mm_set1_epi8(0x0F);
        let ones_u8 = _mm512_set1_epi8(1);
        let zero = _mm512_setzero_si512();
        let mut acc = 0.0f32;
        let mut b = 0usize;

        while b + 2 <= num_blocks {
            let wb0 = &w_row[b * Q5_0_BLOCK_BYTES..];
            let wb1 = &w_row[(b + 1) * Q5_0_BLOCK_BYTES..];
            let xb0 = &x_q8_1[b * Q8_1_BLOCK_BYTES..];
            let xb1 = &x_q8_1[(b + 1) * Q8_1_BLOCK_BYTES..];

            let qs0 = _mm_loadu_si128(wb0.as_ptr().add(6) as *const __m128i);
            let q0 = _mm256_or_si256(
                _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(qs0, 4), mask_lo4),
                    _mm_and_si128(qs0, mask_lo4),
                ),
                expand_qh_q5_0_avx2(read_u32_le(wb0, 2)),
            );

            let qs1 = _mm_loadu_si128(wb1.as_ptr().add(6) as *const __m128i);
            let q1 = _mm256_or_si256(
                _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(qs1, 4), mask_lo4),
                    _mm_and_si128(qs1, mask_lo4),
                ),
                expand_qh_q5_0_avx2(read_u32_le(wb1, 2)),
            );

            let q512 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
            let x0 = _mm256_loadu_si256(xb0.as_ptr().add(4) as *const __m256i);
            let x1 = _mm256_loadu_si256(xb1.as_ptr().add(4) as *const __m256i);
            let x512 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);

            let (du0, du1) = hsum_i32_split256_m512(_mm512_dpbusd_epi32(zero, q512, x512));
            let (sx0, sx1) = hsum_i32_split256_m512(_mm512_dpbusd_epi32(zero, ones_u8, x512));

            let d0 = f16_to_f32(read_u16_le(wb0, 0)) * f16_to_f32(read_u16_le(xb0, 0));
            let d1 = f16_to_f32(read_u16_le(wb1, 0)) * f16_to_f32(read_u16_le(xb1, 0));
            acc += d0 * ((du0 - 16 * sx0) as f32) + d1 * ((du1 - 16 * sx1) as f32);
            b += 2;
        }

        if b < num_blocks {
            let wb = &w_row[b * Q5_0_BLOCK_BYTES..];
            let xb = &x_q8_1[b * Q8_1_BLOCK_BYTES..];
            let qs = _mm_loadu_si128(wb.as_ptr().add(6) as *const __m128i);
            let q = _mm256_or_si256(
                _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo4),
                    _mm_and_si128(qs, mask_lo4),
                ),
                expand_qh_q5_0_avx2(read_u32_le(wb, 2)),
            );
            let x = _mm256_loadu_si256(xb.as_ptr().add(4) as *const __m256i);
            let du = hsum_i32_m256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), q, x));
            let sx = hsum_i32_m256(_mm256_dpbusd_epi32(
                _mm256_setzero_si256(),
                _mm512_castsi512_si256(ones_u8),
                x,
            ));
            let d = f16_to_f32(read_u16_le(wb, 0)) * f16_to_f32(read_u16_le(xb, 0));
            acc += d * ((du - 16 * sx) as f32);
        }
        acc
    }
}
