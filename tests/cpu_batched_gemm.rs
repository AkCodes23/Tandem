use tandem::cpu::simd_avx512 as k;
use tandem::cpu::{
    CpuThreadPool, MatmulInput, Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES, Q8_1_BLOCK_BYTES, SimdLevel, detect_simd_level, f32_to_f16, gemm_cpu,
    quantize_row_q8_1_cpu,
};
use tandem::tensor::DType;

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    fn byte(&mut self) -> u8 {
        self.next_u32() as u8
    }

    fn unit(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}

fn block_bytes(dtype: DType) -> usize {
    match dtype {
        DType::Q8_0 => Q8_0_BLOCK_BYTES,
        DType::Q5_0 => Q5_0_BLOCK_BYTES,
        DType::Q4K => Q4_K_BLOCK_BYTES,
        DType::Q6K => Q6_K_BLOCK_BYTES,
        other => panic!("unsupported {other}"),
    }
}

fn block_elements(dtype: DType) -> usize {
    match dtype {
        DType::Q8_0 | DType::Q5_0 => 32,
        _ => 256,
    }
}

fn make_weights(dtype: DType, out_dim: usize, in_dim: usize, rng: &mut Rng) -> Vec<u8> {
    let blocks = in_dim / block_elements(dtype);
    let bb = block_bytes(dtype);
    let mut w = vec![0u8; out_dim * blocks * bb];
    for block in w.chunks_exact_mut(bb) {
        for byte in block.iter_mut() {
            *byte = rng.byte();
        }
        let scale = f32_to_f16(rng.unit() * 0.05);
        let min = f32_to_f16(rng.unit() * 0.05);
        match dtype {
            DType::Q8_0 | DType::Q5_0 => block[0..2].copy_from_slice(&scale.to_le_bytes()),
            DType::Q4K => {
                block[0..2].copy_from_slice(&scale.to_le_bytes());
                block[2..4].copy_from_slice(&min.to_le_bytes());
            }
            _ => block[208..210].copy_from_slice(&scale.to_le_bytes()),
        }
    }
    w
}

fn quantize_rows(x: &[f32], in_dim: usize, n_rows: usize) -> Vec<u8> {
    let row_bytes = in_dim / 32 * Q8_1_BLOCK_BYTES;
    let mut q = vec![0u8; n_rows * row_bytes];
    for n in 0..n_rows {
        quantize_row_q8_1_cpu(
            &x[n * in_dim..(n + 1) * in_dim],
            &mut q[n * row_bytes..(n + 1) * row_bytes],
        )
        .unwrap();
    }
    q
}

fn reference(
    dtype: DType,
    level: SimdLevel,
    w: &[u8],
    xq: &[u8],
    out_dim: usize,
    in_dim: usize,
    n_rows: usize,
) -> Vec<f32> {
    let bb = block_bytes(dtype);
    let blocks = in_dim / block_elements(dtype);
    let row_bytes = blocks * bb;
    let x_row_bytes = in_dim / 32 * Q8_1_BLOCK_BYTES;
    let mut y = vec![0.0f32; n_rows * out_dim];
    for n in 0..n_rows {
        let xrow = &xq[n * x_row_bytes..(n + 1) * x_row_bytes];
        for row in 0..out_dim {
            let wrow = &w[row * row_bytes..(row + 1) * row_bytes];
            y[n * out_dim + row] = unsafe {
                match (dtype, level) {
                    (DType::Q8_0, SimdLevel::Avx512Vnni) => {
                        k::dot_q8_0_q8_1_avx512_vnni(wrow, xrow, blocks)
                    }
                    (DType::Q5_0, SimdLevel::Avx512Vnni) => {
                        k::dot_q5_0_q8_1_avx512_vnni(wrow, xrow, blocks)
                    }
                    (DType::Q4K, SimdLevel::Avx512Vnni) => {
                        k::dot_q4_k_q8_1_avx512_vnni(wrow, xrow, blocks)
                    }
                    (DType::Q6K, SimdLevel::Avx512Vnni) => {
                        k::dot_q6_k_q8_1_avx512_vnni(wrow, xrow, blocks)
                    }
                    (DType::Q8_0, _) => k::dot_q8_0_q8_1_scalar(wrow, xrow, blocks),
                    (DType::Q5_0, _) => k::dot_q5_0_q8_1_scalar(wrow, xrow, blocks),
                    (DType::Q4K, _) => k::dot_q4_k_q8_1_scalar(wrow, xrow, blocks),
                    _ => k::dot_q6_k_q8_1_scalar(wrow, xrow, blocks),
                }
            };
        }
    }
    y
}

fn check_shape(dtype: DType, out_dim: usize, in_dim: usize, n_rows: usize, pool: &CpuThreadPool) {
    let level = detect_simd_level();
    let mut rng = Rng(0x5eed_0000 ^ ((out_dim * 131 + in_dim * 17 + n_rows) as u64));
    let w = make_weights(dtype, out_dim, in_dim, &mut rng);
    let x: Vec<f32> = (0..n_rows * in_dim).map(|_| rng.unit()).collect();
    let xq = quantize_rows(&x, in_dim, n_rows);

    let mut y = vec![0.0f32; n_rows * out_dim];
    gemm_cpu(
        dtype,
        &w,
        MatmulInput::Q8_1(&xq),
        &mut y,
        out_dim,
        in_dim,
        n_rows,
        Some(pool),
        level,
    )
    .unwrap();

    let want = reference(dtype, level, &w, &xq, out_dim, in_dim, n_rows);
    for (i, (got, want)) in y.iter().zip(&want).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{dtype} out={out_dim} in={in_dim} rows={n_rows} index {i}: {got} vs {want}"
        );
    }

    let loose = reference(dtype, SimdLevel::Scalar, &w, &xq, out_dim, in_dim, n_rows);
    for (got, want) in y.iter().zip(&loose) {
        let tol = 1e-3 + want.abs() * 1e-4;
        assert!(
            (got - want).abs() <= tol,
            "{dtype} out={out_dim} in={in_dim} rows={n_rows}: {got} vs scalar {want}"
        );
    }
}

fn shapes_for(dtype: DType) -> Vec<usize> {
    match dtype {
        DType::Q8_0 | DType::Q5_0 => vec![32, 64, 96, 128, 896],
        _ => vec![256, 512, 1024, 1280, 4864],
    }
}

fn run_all(dtype: DType) {
    let pool = CpuThreadPool::new_default().unwrap();
    for in_dim in shapes_for(dtype) {
        for out_dim in [1usize, 15, 16, 17, 33, 64] {
            for n_rows in [1usize, 2, 3, 4, 5, 8, 17] {
                check_shape(dtype, out_dim, in_dim, n_rows, &pool);
            }
        }
    }
}

#[test]
fn batched_q5_0_gemm_matches_the_per_row_dot_bit_for_bit() {
    run_all(DType::Q5_0);
}

#[test]
fn batched_q8_0_gemm_matches_the_per_row_dot_bit_for_bit() {
    run_all(DType::Q8_0);
}

#[test]
fn batched_q4_k_gemm_matches_the_per_row_dot_bit_for_bit() {
    run_all(DType::Q4K);
}

#[test]
fn batched_q6_k_gemm_matches_the_per_row_dot_bit_for_bit() {
    run_all(DType::Q6K);
}

#[test]
fn a_rows_result_does_not_depend_on_how_many_rows_share_the_batch() {
    let pool = CpuThreadPool::new_default().unwrap();
    let level = detect_simd_level();
    for dtype in [DType::Q5_0, DType::Q8_0, DType::Q4K, DType::Q6K] {
        let (out_dim, in_dim, n_rows) = (37usize, shapes_for(dtype)[1], 9usize);
        let mut rng = Rng(0xabcd_0001);
        let w = make_weights(dtype, out_dim, in_dim, &mut rng);
        let x: Vec<f32> = (0..n_rows * in_dim).map(|_| rng.unit()).collect();
        let xq = quantize_rows(&x, in_dim, n_rows);
        let x_row_bytes = in_dim / 32 * Q8_1_BLOCK_BYTES;

        let mut full = vec![0.0f32; n_rows * out_dim];
        gemm_cpu(
            dtype,
            &w,
            MatmulInput::Q8_1(&xq),
            &mut full,
            out_dim,
            in_dim,
            n_rows,
            Some(&pool),
            level,
        )
        .unwrap();

        for n in 0..n_rows {
            let mut one = vec![0.0f32; out_dim];
            gemm_cpu(
                dtype,
                &w,
                MatmulInput::Q8_1(&xq[n * x_row_bytes..(n + 1) * x_row_bytes]),
                &mut one,
                out_dim,
                in_dim,
                1,
                Some(&pool),
                level,
            )
            .unwrap();
            for (col, value) in one.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    full[n * out_dim + col].to_bits(),
                    "{dtype} row {n} column {col}"
                );
            }
        }
    }
}
