use std::time::Instant;

use tandem::cpu::{
    CpuThreadPool, MatmulInput, Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES, Q8_1_BLOCK_BYTES, detect_simd_level, f32_to_f16, gemm_cpu,
    quantize_row_q8_1_cpu,
};
use tandem::tensor::DType;

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn parts(dtype: DType) -> (usize, usize) {
    match dtype {
        DType::Q8_0 => (Q8_0_BLOCK_BYTES, 32),
        DType::Q5_0 => (Q5_0_BLOCK_BYTES, 32),
        DType::Q4K => (Q4_K_BLOCK_BYTES, 256),
        _ => (Q6_K_BLOCK_BYTES, 256),
    }
}

fn bench(dtype: DType, out_dim: usize, in_dim: usize, n_rows: usize, pool: &CpuThreadPool) {
    let (bb, be) = parts(dtype);
    let mut rng = Rng(12345);
    let mut w = vec![0u8; out_dim * (in_dim / be) * bb];
    for byte in w.iter_mut() {
        *byte = rng.next_u32() as u8;
    }
    for block in w.chunks_exact_mut(bb) {
        let scale = f32_to_f16(0.01).to_le_bytes();
        match dtype {
            DType::Q6K => block[208..210].copy_from_slice(&scale),
            _ => block[0..2].copy_from_slice(&scale),
        }
    }
    let x: Vec<f32> = (0..n_rows * in_dim)
        .map(|_| rng.next_u32() as f32 / u32::MAX as f32 - 0.5)
        .collect();
    let xrb = in_dim / 32 * Q8_1_BLOCK_BYTES;
    let mut xq = vec![0u8; n_rows * xrb];
    for n in 0..n_rows {
        quantize_row_q8_1_cpu(&x[n * in_dim..(n + 1) * in_dim], &mut xq[n * xrb..(n + 1) * xrb])
            .unwrap();
    }
    let mut y = vec![0.0f32; n_rows * out_dim];
    let level = detect_simd_level();
    let run = || {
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
    };
    let mut run = run;
    for _ in 0..3 {
        run();
    }
    let iters = 20;
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..iters {
            run();
        }
        best = best.min(t.elapsed().as_secs_f64() / iters as f64);
    }
    let macs = (out_dim * in_dim * n_rows) as f64;
    println!(
        "{dtype:>5} out={out_dim:<5} in={in_dim:<5} rows={n_rows:<4} {:8.3} ms  {:8.1} GMAC/s",
        best * 1e3,
        macs / best / 1e9
    );
}

#[test]
#[ignore]
fn gemm_throughput() {
    let pool = CpuThreadPool::new_default().unwrap();
    for rows in [1usize, 32, 128, 256] {
        for (dtype, out_dim, in_dim) in [
            (DType::Q5_0, 896, 896),
            (DType::Q5_0, 4864, 896),
            (DType::Q8_0, 4864, 896),
            (DType::Q4K, 896, 4864),
            (DType::Q6K, 896, 4864),
        ] {
            bench(dtype, out_dim, in_dim, rows, &pool);
        }
        println!();
    }
}
