#![allow(dead_code)]

use tandem::cpu::{
    CpuThreadPool, MatmulInput, SimdLevel, f16_to_f32, f32_to_f16, gemm_cpu,
    quantize_row_q8_1_cpu,
};
use tandem::ops::{PackedOps, PackedWeight, packed_acts_bytes, packed_weight_bytes, q8_1_buffer_bytes};
use tandem::tensor::DType;
use tandem::{CudaContext, CudaStream, DeviceBuffer};

pub const ACT_UNIT_BYTES: usize = 1152;
pub const ACT_SCALES: usize = 1024;
pub const ACT_SUMS: usize = 1088;
pub const ACT_UNIT_VALUES: usize = 128;
pub const Q8_1_BLOCK_BYTES: usize = 36;
pub const GROUP_OUTS: usize = 16;
pub const GUARD_BYTES: usize = 256;
pub const GUARD_FILL: u8 = 0xAB;
pub const ACT_FILL: u8 = 0xFF;

pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    pub fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 33) as u8
    }

    pub fn unit(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

pub fn act_units(cols: usize) -> usize {
    cols.div_ceil(ACT_UNIT_VALUES)
}

pub fn act_blocks(cols: usize) -> usize {
    act_units(cols) * 4
}

pub fn q8_1_blocks(cols: usize) -> usize {
    cols.div_ceil(32)
}

pub fn decode_acts(raw: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let units = act_units(cols);
    let blocks = units * 4;
    let mut out = vec![0u8; rows * blocks * Q8_1_BLOCK_BYTES];
    for row in 0..rows {
        for block in 0..blocks {
            let unit = ((row >> 3) * units + (block >> 2)) * ACT_UNIT_BYTES;
            let part = block & 3;
            let col = row & 7;
            let dst = (row * blocks + block) * Q8_1_BLOCK_BYTES;
            let scale = unit + ACT_SCALES + 2 * ((col >> 1) * 8 + part * 2 + (col & 1));
            let sum = unit + ACT_SUMS + 2 * (col * 4 + part);
            out[dst..dst + 2].copy_from_slice(&raw[scale..scale + 2]);
            out[dst + 2..dst + 4].copy_from_slice(&raw[sum..sum + 2]);
            for lane in 0..32usize {
                let slot = ((part >> 1) * 32 + col * 4 + ((lane >> 2) & 3)) * 4
                    + (part & 1) * 2
                    + (lane >> 4);
                out[dst + 4 + lane] = raw[unit + slot * 4 + (lane & 3)];
            }
        }
    }
    out
}

pub fn used_blocks(decoded: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let blocks = act_blocks(cols);
    let used = q8_1_blocks(cols);
    let mut out = Vec::with_capacity(rows * used * Q8_1_BLOCK_BYTES);
    for row in 0..rows {
        let base = row * blocks * Q8_1_BLOCK_BYTES;
        out.extend_from_slice(&decoded[base..base + used * Q8_1_BLOCK_BYTES]);
    }
    out
}

pub fn padding_blocks(decoded: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let blocks = act_blocks(cols);
    let used = q8_1_blocks(cols);
    let mut out = Vec::new();
    for row in 0..rows {
        let base = row * blocks * Q8_1_BLOCK_BYTES;
        out.extend_from_slice(
            &decoded[base + used * Q8_1_BLOCK_BYTES..base + blocks * Q8_1_BLOCK_BYTES],
        );
    }
    out
}

pub fn q8_1_rows(x: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let stride = q8_1_buffer_bytes(cols as u32).unwrap();
    let mut out = vec![0u8; rows * stride];
    for row in 0..rows {
        quantize_row_q8_1_cpu(
            &x[row * cols..(row + 1) * cols],
            &mut out[row * stride..(row + 1) * stride],
        )
        .unwrap();
    }
    out
}

pub fn assert_acts_match_q8_1(raw: &[u8], x: &[f32], rows: usize, cols: usize, label: &str) {
    let decoded = decode_acts(raw, rows, cols);
    let expected = q8_1_rows(x, rows, cols);
    let got = used_blocks(&decoded, rows, cols);
    assert_eq!(got.len(), expected.len(), "{label}: decoded activation length");
    let mismatch = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
    assert_eq!(mismatch, 0, "{label}: {mismatch} activation bytes differ from CPU Q8_1");
    let padding = padding_blocks(&decoded, rows, cols);
    assert!(
        padding.iter().all(|&b| b == 0),
        "{label}: activation padding past {cols} columns is not zero"
    );
}

pub fn cpu_reference(
    dtype: DType,
    w: &[u8],
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
    n_rows: usize,
) -> Vec<f32> {
    let quantized = q8_1_rows(x, n_rows, in_dim);
    let mut y = vec![0.0f32; n_rows * out_dim];
    let pool = CpuThreadPool::new_default().ok();
    gemm_cpu(
        dtype,
        w,
        MatmulInput::Q8_1(&quantized),
        &mut y,
        out_dim,
        in_dim,
        n_rows,
        pool.as_ref(),
        SimdLevel::Scalar,
    )
    .unwrap();
    y
}

pub fn upload(ctx: &CudaContext, data: &[u8]) -> DeviceBuffer {
    let mut buffer = ctx.alloc(data.len()).unwrap();
    buffer.copy_from_host(data).unwrap();
    buffer
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn guarded(ctx: &CudaContext, bytes: usize, fill: u8) -> DeviceBuffer {
    let mut host = vec![fill; bytes];
    host.extend(std::iter::repeat_n(GUARD_FILL, GUARD_BYTES));
    upload(ctx, &host)
}

pub fn assert_guard_intact(buffer: &DeviceBuffer, bytes: usize, label: &str) {
    let mut host = vec![0u8; buffer.len_bytes()];
    buffer.copy_to_host(&mut host).unwrap();
    assert!(
        host[bytes..].iter().all(|&b| b == GUARD_FILL),
        "{label}: wrote past its {bytes}-byte buffer"
    );
}

pub fn pack_weight(
    ctx: &CudaContext,
    stream: &CudaStream,
    packer: &PackedOps,
    dtype: DType,
    gguf: &[u8],
    out_dim: usize,
    in_dim: usize,
    chunk_rows: usize,
) -> (DeviceBuffer, PackedWeight) {
    let bytes = packed_weight_bytes(dtype, out_dim, in_dim).unwrap();
    let packed = guarded(ctx, bytes, 0);
    let weight = PackedWeight::new(packed.ptr(), dtype, out_dim, in_dim).unwrap();
    let source = upload(ctx, gguf);
    let row_bytes = gguf.len() / out_dim;
    let step = chunk_rows.max(GROUP_OUTS) / GROUP_OUTS * GROUP_OUTS;
    for first_row in (0..out_dim).step_by(step) {
        let rows = step.min(out_dim - first_row);
        packer
            .pack_rows(stream, source.ptr().byte_add(first_row * row_bytes), &weight, first_row, rows)
            .unwrap();
    }
    stream.synchronize().unwrap();
    assert_guard_intact(&packed, bytes, "pack_rows");
    (packed, weight)
}

pub fn quantize_acts(
    ctx: &CudaContext,
    stream: &CudaStream,
    packer: &PackedOps,
    x: &[f32],
    rows: usize,
    cols: usize,
) -> DeviceBuffer {
    let bytes = packed_acts_bytes(rows, cols);
    let acts = guarded(ctx, bytes, ACT_FILL);
    let x_dev = upload(ctx, &f32_bytes(&x[..rows * cols]));
    packer.quantize(stream, x_dev.ptr(), acts.ptr(), rows as u32, cols as u32).unwrap();
    stream.synchronize().unwrap();
    assert_guard_intact(&acts, bytes, "quantize_acts");
    acts
}

pub fn read_acts(acts: &DeviceBuffer, rows: usize, cols: usize) -> Vec<u8> {
    let mut host = vec![0u8; acts.len_bytes()];
    acts.copy_to_host(&mut host).unwrap();
    host.truncate(packed_acts_bytes(rows, cols));
    host
}

pub fn download_f32(stream: &CudaStream, buffer: &DeviceBuffer, len: usize) -> Vec<f32> {
    stream.synchronize().unwrap();
    let mut host = vec![0u8; buffer.len_bytes()];
    buffer.copy_to_host(&mut host).unwrap();
    host.chunks_exact(4)
        .take(len)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn block_bytes(dtype: DType) -> usize {
    match dtype {
        DType::Q4K => 144,
        DType::Q6K => 210,
        DType::Q5_0 => 22,
        DType::Q8_0 => 34,
        other => panic!("not a block format: {other}"),
    }
}

fn scale_offsets(dtype: DType) -> &'static [usize] {
    match dtype {
        DType::Q4K => &[0, 2],
        DType::Q6K => &[208],
        _ => &[0],
    }
}

pub fn random_weight(rng: &mut Rng, dtype: DType, out_dim: usize, in_dim: usize) -> Vec<u8> {
    if dtype == DType::F16 {
        return (0..out_dim * in_dim)
            .flat_map(|_| f32_to_f16(rng.unit() * 0.1).to_le_bytes())
            .collect();
    }
    let len = dtype.byte_size_for_elements(out_dim * in_dim).unwrap();
    let mut data: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
    for block in data.chunks_exact_mut(block_bytes(dtype)) {
        for &offset in scale_offsets(dtype) {
            let scale = f32_to_f16(0.002 + rng.unit().abs() * 0.001);
            block[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    data
}

fn half_at(row: &[u8], offset: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([row[offset], row[offset + 1]]))
}

fn q4_k_scale_min(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

pub fn dequant_row(dtype: DType, row: &[u8], in_dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(in_dim);
    for block in row.chunks_exact(block_bytes(dtype)).take(in_dim / dtype.block_elements()) {
        match dtype {
            DType::Q8_0 => {
                let d = half_at(block, 0);
                out.extend((0..32).map(|i| d * (block[2 + i] as i8 as f32)));
            }
            DType::Q5_0 => {
                let d = half_at(block, 0);
                let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
                let qs = &block[6..22];
                let mut hi = [0.0f32; 16];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    out.push(d * ((((qs[j] & 0x0F) as u32 | xh0) as i32 - 16) as f32));
                    hi[j] = d * ((((qs[j] >> 4) as u32 | xh1) as i32 - 16) as f32);
                }
                out.extend_from_slice(&hi);
            }
            DType::Q4K => {
                let d = half_at(block, 0);
                let dmin = half_at(block, 2);
                let scales = &block[4..16];
                let qs = &block[16..144];
                for pair in 0..4 {
                    let (sc0, m0) = q4_k_scale_min(scales, pair * 2);
                    let (sc1, m1) = q4_k_scale_min(scales, pair * 2 + 1);
                    let chunk = &qs[pair * 32..pair * 32 + 32];
                    for &q in chunk {
                        out.push(d * sc0 as f32 * ((q & 0x0F) as f32) - dmin * m0 as f32);
                    }
                    for &q in chunk {
                        out.push(d * sc1 as f32 * ((q >> 4) as f32) - dmin * m1 as f32);
                    }
                }
            }
            DType::Q6K => {
                let d = half_at(block, 208);
                let ql = &block[0..128];
                let qh = &block[128..192];
                let sc = &block[192..208];
                for half in 0..2 {
                    let ql = &ql[half * 64..half * 64 + 64];
                    let qh = &qh[half * 32..half * 32 + 32];
                    let sc = &sc[half * 8..half * 8 + 8];
                    let mut values = [0.0f32; 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q = |low: u8, shift: u32| {
                            ((low as i32) | (((qh[l] >> shift) & 3) as i32) << 4) - 32
                        };
                        values[l] = d * (sc[is] as i8 as f32) * q(ql[l] & 0x0F, 0) as f32;
                        values[l + 32] = d * (sc[is + 2] as i8 as f32) * q(ql[l + 32] & 0x0F, 2) as f32;
                        values[l + 64] = d * (sc[is + 4] as i8 as f32) * q(ql[l] >> 4, 4) as f32;
                        values[l + 96] = d * (sc[is + 6] as i8 as f32) * q(ql[l + 32] >> 4, 6) as f32;
                    }
                    out.extend_from_slice(&values);
                }
            }
            other => panic!("not a block format: {other}"),
        }
    }
    out
}

pub fn has_model(path: &std::path::Path) -> bool {
    let is_present = path.is_file();
    let may_skip = std::env::var_os("TANDEM_SKIP_MISSING_MODELS").is_some();
    assert!(is_present || may_skip, "{} is missing; set TANDEM_SKIP_MISSING_MODELS=1 to skip", path.display());
    is_present
}
