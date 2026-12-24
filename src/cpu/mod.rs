pub(crate) mod batched;
mod dequantize;
mod input;
pub(crate) mod logits;
mod one_row;
mod q4_k;
pub(crate) mod repack;
pub mod simd_avx512;
pub mod thread_pool;

use crate::error::{Result, TandemError};
use crate::tensor::DType;

pub use dequantize::{can_dequantize, dequantize_row};
pub use input::QuantizedRows;
use input::ActBlock;
pub use simd_avx512::{
    Q2_K_BLOCK_BYTES, Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
    Q8_1_BLOCK_BYTES, QK_K, QK5_0, QK8_0, QK8_1, f16_to_f32, f32_to_f16,
};
pub use thread_pool::{CpuThreadPool, DEFAULT_PHYSICAL_CORES, default_physical_core_count};

/// CPU SIMD tier, ordered from least to most capable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SimdLevel {
    Scalar,
    Avx2Fma,
    Avx512Vnni,
}

pub fn detect_simd_level() -> SimdLevel {
    use std::arch::is_x86_feature_detected as has;
    if has!("avx512f") && has!("avx512bw") && has!("avx512vl") && has!("avx512vnni") {
        SimdLevel::Avx512Vnni
    } else if has!("avx2") && has!("fma") && has!("f16c") {
        SimdLevel::Avx2Fma
    } else {
        SimdLevel::Scalar
    }
}

/// Activations of a CPU matmul. Quantized weights take `Q8_1` rows and `F16` weights take `F32`.
#[derive(Clone, Copy)]
pub enum MatmulInput<'a> {
    F32(&'a [f32]),
    Q8_1(&'a [u8]),
    Rows(&'a QuantizedRows),
}

type F16Dot = unsafe fn(&[u8], &[f32], usize) -> f32;
type QuantDot = unsafe fn(&[u8], &[u8], usize) -> f32;

fn f16_dot(level: SimdLevel) -> F16Dot {
    match level {
        SimdLevel::Avx512Vnni => simd_avx512::dot_f16_f32_avx512,
        SimdLevel::Avx2Fma => simd_avx512::dot_f16_f32_avx2_f16c,
        SimdLevel::Scalar => simd_avx512::dot_f16_f32_scalar,
    }
}

fn quant_dot(dtype: DType, level: SimdLevel) -> Result<QuantDot> {
    use simd_avx512 as k;
    let [scalar, avx2, avx512]: [QuantDot; 3] = match dtype {
        DType::Q8_0 => [k::dot_q8_0_q8_1_scalar, k::dot_q8_0_q8_1_avx2, k::dot_q8_0_q8_1_avx512_vnni],
        DType::Q5_0 => [k::dot_q5_0_q8_1_scalar, k::dot_q5_0_q8_1_avx2, k::dot_q5_0_q8_1_avx512_vnni],
        DType::Q4K => [k::dot_q4_k_q8_1_scalar, k::dot_q4_k_q8_1_avx2, k::dot_q4_k_q8_1_avx512_vnni],
        DType::Q6K => [k::dot_q6_k_q8_1_scalar, k::dot_q6_k_q8_1_avx2, k::dot_q6_k_q8_1_avx512_vnni],
        DType::Q2K => [k::dot_q2_k_q8_1_scalar, k::dot_q2_k_q8_1_avx2, k::dot_q2_k_q8_1_avx512_vnni],
        other => {
            return Err(TandemError::invalid_input(
                "gemm_cpu",
                format!("unsupported weight dtype {other} for CPU matmul"),
            ));
        }
    };
    Ok(match level {
        SimdLevel::Scalar => scalar,
        SimdLevel::Avx2Fma => avx2,
        SimdLevel::Avx512Vnni => avx512,
    })
}

/// Weight rows handled together, so one pass over DRAM serves every input row of a batch.
const WEIGHT_ROWS_PER_TILE: usize = 16;

/// Computes `y[n_rows, out_dim] = x[n_rows, in_dim] * w[out_dim, in_dim]^T`.
///
/// `level` is capped at what the host supports.
#[allow(clippy::too_many_arguments)]
pub fn gemm_cpu(
    dtype: DType,
    w: &[u8],
    x: MatmulInput<'_>,
    y: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    n_rows: usize,
    pool: Option<&CpuThreadPool>,
    level: SimdLevel,
) -> Result<()> {
    const CONTEXT: &str = "gemm_cpu";
    let refuse = |reason: String| Err(TandemError::invalid_input(CONTEXT, reason));
    let level = level.min(detect_simd_level());
    if out_dim == 0 || in_dim == 0 || n_rows == 0 {
        return refuse(format!("dimensions must be positive, got out={out_dim} in={in_dim} rows={n_rows}"));
    }
    let row_bytes = dtype.byte_size_for_elements(in_dim)?;
    ensure_len(CONTEXT, "w", w.len(), out_dim, row_bytes)?;
    ensure_len(CONTEXT, "y", y.len(), n_rows, out_dim)?;
    let shape = GemmShape { out_dim, in_dim, n_rows, row_bytes };
    match (dtype, x) {
        (DType::F16, MatmulInput::F32(x)) => {
            ensure_len(CONTEXT, "x", x.len(), n_rows, in_dim)?;
            let dot = f16_dot(level);
            // SAFETY: the host supports `level`, and both slices hold `in_dim` elements.
            matmul_tiles(w, row_bytes, y, out_dim, n_rows, pool, |w_row, n| unsafe {
                dot(w_row, &x[n * in_dim..(n + 1) * in_dim], in_dim)
            });
            Ok(())
        }
        (_, MatmulInput::Q8_1(x)) => {
            let x_row_bytes = in_dim.div_ceil(QK8_1) * Q8_1_BLOCK_BYTES;
            ensure_len(CONTEXT, "x", x.len(), n_rows, x_row_bytes)?;
            gemm_quantized(dtype, w, &x[..n_rows * x_row_bytes], None, y, &shape, pool, level)
        }
        (_, MatmulInput::Rows(rows)) if rows.has_shape(n_rows, in_dim) => {
            gemm_quantized(dtype, w, rows.bytes(), Some(rows.blocks()), y, &shape, pool, level)
        }
        (_, MatmulInput::Rows(_)) => refuse(format!("the prepared input is not {n_rows} rows of {in_dim} values")),
        (_, MatmulInput::F32(_)) => refuse(format!("weight dtype {dtype} needs Q8_1 input")),
    }
}

struct GemmShape {
    out_dim: usize,
    in_dim: usize,
    n_rows: usize,
    row_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn gemm_quantized(
    dtype: DType,
    w: &[u8],
    x: &[u8],
    prepared: Option<&[ActBlock]>,
    y: &mut [f32],
    shape: &GemmShape,
    pool: Option<&CpuThreadPool>,
    level: SimdLevel,
) -> Result<()> {
    let &GemmShape { out_dim, in_dim, n_rows, row_bytes } = shape;
    let dot = quant_dot(dtype, level)?;
    let has_vnni = level == SimdLevel::Avx512Vnni;
    if has_vnni && n_rows == 1 && one_row::supports_one_row(dtype, in_dim) {
        // SAFETY: the host supports `level`, and the slices were checked against the shape.
        unsafe { one_row::gemv_one_row_avx512(dtype, w, x, y, out_dim, row_bytes, pool) };
        return Ok(());
    }
    if has_vnni && n_rows >= batched::BATCHED_MIN_ROWS && batched::supports_batched(dtype, in_dim) {
        let own = match prepared {
            Some(_) => Vec::new(),
            None => input::act_blocks(x),
        };
        let acts = prepared.unwrap_or(&own);
        unsafe { batched::gemm_batched_avx512(dtype, w, acts, y, out_dim, in_dim, row_bytes, pool) };
        return Ok(());
    }
    let blocks = in_dim / dtype.block_elements();
    let x_row_bytes = x.len() / n_rows;
    // SAFETY: the host supports `level`, and both slices hold `blocks` blocks.
    matmul_tiles(w, row_bytes, y, out_dim, n_rows, pool, |w_row, n| unsafe {
        dot(w_row, &x[n * x_row_bytes..(n + 1) * x_row_bytes], blocks)
    });
    Ok(())
}

fn ensure_len(
    context: &'static str,
    name: &str,
    len: usize,
    rows: usize,
    row_len: usize,
) -> Result<()> {
    match rows.checked_mul(row_len) {
        Some(needed) if len >= needed => Ok(()),
        _ => Err(TandemError::invalid_input(
            context,
            format!("{name} is too short: got {len}, need {rows} x {row_len}"),
        )),
    }
}

fn matmul_tiles(
    w: &[u8],
    row_bytes: usize,
    y: &mut [f32],
    out_dim: usize,
    n_rows: usize,
    pool: Option<&CpuThreadPool>,
    dot: impl Fn(&[u8], usize) -> f32 + Sync,
) {
    let y = thread_pool::SharedMutPtr(y.as_mut_ptr());
    let run = |_: usize, first: usize, last: usize| {
        for tile in (first..last).step_by(WEIGHT_ROWS_PER_TILE) {
            let tile_end = (tile + WEIGHT_ROWS_PER_TILE).min(last);
            for n in 0..n_rows {
                for row in tile..tile_end {
                    let value = dot(&w[row * row_bytes..(row + 1) * row_bytes], n);
                    // SAFETY: `y` holds n_rows * out_dim values, and each weight row belongs to
                    // one worker, so no two workers write the same element.
                    unsafe { *y.get().add(n * out_dim + row) = value };
                }
            }
        }
    };
    match pool {
        Some(pool) => pool.parallel_for_rows(out_dim, run),
        None => run(0, 0, out_dim),
    }
}

/// Quantizes `x` (length `k`) into GGML `block_q8_1` (36 bytes/block) using `round_ties_even()`
/// matching CUDA `__float2int_rn`.
pub fn quantize_row_q8_1_cpu(x: &[f32], out_bytes: &mut [u8]) -> Result<()> {
    if x.is_empty() {
        return Err(TandemError::invalid_input(
            "quantize_row_q8_1_cpu",
            "input slice x must not be empty",
        ));
    }
    let required = x
        .len()
        .div_ceil(QK8_1)
        .checked_mul(Q8_1_BLOCK_BYTES)
        .ok_or_else(|| {
            TandemError::invalid_input("quantize_row_q8_1_cpu", "Q8_1 buffer size overflow")
        })?;
    if out_bytes.len() < required {
        return Err(TandemError::invalid_input(
            "quantize_row_q8_1_cpu",
            format!("out_bytes too short: got {}, need at least {required}", out_bytes.len()),
        ));
    }
    if detect_simd_level() == SimdLevel::Avx512Vnni {
        unsafe { batched::quantize_row_q8_1_avx512(x, out_bytes) };
    } else {
        simd_avx512::quantize_row_q8_1_scalar(x, out_bytes);
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nan_activation_reaches_the_q8_1_block_scale_instead_of_quantizing_to_zero() {
        let mut clean = vec![0.5f32; QK8_1];
        let mut out = vec![0u8; Q8_1_BLOCK_BYTES];
        quantize_row_q8_1_cpu(&clean, &mut out).unwrap();
        let scale = f16_to_f32(u16::from_le_bytes([out[0], out[1]]));
        assert!(scale.is_finite() && scale > 0.0, "clean row scale {scale}");

        clean[7] = f32::NAN;
        let mut tainted = vec![0u8; Q8_1_BLOCK_BYTES];
        quantize_row_q8_1_cpu(&clean, &mut tainted).unwrap();
        let tainted_scale = f16_to_f32(u16::from_le_bytes([tainted[0], tainted[1]]));
        assert!(tainted_scale.is_nan(), "a NaN input must taint the scale, got {tainted_scale}");
    }
}
