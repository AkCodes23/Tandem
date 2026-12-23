use crate::cpu::simd_avx512::{f16_to_f32, get_scale_min_k4, read_u16_le, read_u32_le};
use crate::error::{Result, TandemError};
use crate::tensor::DType;

const CONTEXT: &str = "dequantize_row";

pub fn can_dequantize(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::Q4K | DType::Q5_0 | DType::Q6K | DType::Q8_0)
}

pub fn dequantize_row(dtype: DType, row: &[u8], out: &mut [f32]) -> Result<()> {
    if row.len() != dtype.byte_size_for_elements(out.len())? {
        return Err(TandemError::invalid_input(
            CONTEXT,
            format!("{} bytes of {dtype} do not hold {} values", row.len(), out.len()),
        ));
    }
    match dtype {
        DType::F32 => each_block(dtype, row, out, |b, v| v[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        DType::F16 => each_block(dtype, row, out, |b, v| v[0] = f16_to_f32(read_u16_le(b, 0))),
        DType::Q4K => each_block(dtype, row, out, q4_k),
        DType::Q5_0 => each_block(dtype, row, out, q5_0),
        DType::Q6K => each_block(dtype, row, out, q6_k),
        DType::Q8_0 => each_block(dtype, row, out, q8_0),
        other => return Err(TandemError::invalid_input(CONTEXT, format!("{other} rows cannot be read"))),
    }
    Ok(())
}

#[inline(always)]
fn each_block(dtype: DType, row: &[u8], out: &mut [f32], decode: impl Fn(&[u8], &mut [f32])) {
    let blocks = row.chunks_exact(dtype.block_bytes());
    blocks.zip(out.chunks_exact_mut(dtype.block_elements())).for_each(|(block, values)| decode(block, values));
}

fn nibble(byte: u8, high: bool) -> u8 {
    if high { byte >> 4 } else { byte & 15 }
}

fn q4_k(block: &[u8], values: &mut [f32]) {
    let (step, min_step) = (f16_to_f32(read_u16_le(block, 0)), f16_to_f32(read_u16_le(block, 2)));
    for (part, values) in values.chunks_exact_mut(32).enumerate() {
        let (scale, min) = get_scale_min_k4(part, &block[4..16]);
        let (scale, min) = (step * f32::from(scale), min_step * f32::from(min));
        let codes = &block[16 + part / 2 * 32..][..32];
        for (value, &code) in values.iter_mut().zip(codes) {
            *value = scale * f32::from(nibble(code, part % 2 == 1)) - min;
        }
    }
}

fn q5_0(block: &[u8], values: &mut [f32]) {
    let (step, fifth_bits) = (f16_to_f32(read_u16_le(block, 0)), read_u32_le(block, 2));
    for (index, value) in values.iter_mut().enumerate() {
        let low = nibble(block[6 + index % 16], index >= 16);
        let code = u32::from(low) | (((fifth_bits >> index) & 1) << 4);
        *value = step * (code as i32 - 16) as f32;
    }
}

fn q6_k(block: &[u8], values: &mut [f32]) {
    let step = f16_to_f32(read_u16_le(block, 208));
    for (part, values) in values.chunks_exact_mut(16).enumerate() {
        let (half, group, skip) = (part / 8, part / 2 % 4, part % 2 * 16);
        let scale = step * f32::from(block[192 + part] as i8);
        let low = &block[half * 64 + group % 2 * 32 + skip..][..16];
        let high = &block[128 + half * 32 + skip..][..16];
        for ((value, &low), &high) in values.iter_mut().zip(low).zip(high) {
            let code = nibble(low, group >= 2) | (((high >> (group * 2)) & 3) << 4);
            *value = scale * (i32::from(code) - 32) as f32;
        }
    }
}

fn q8_0(block: &[u8], values: &mut [f32]) {
    let step = f16_to_f32(read_u16_le(block, 0));
    for (value, &code) in values.iter_mut().zip(&block[2..]) {
        *value = step * f32::from(code as i8);
    }
}
