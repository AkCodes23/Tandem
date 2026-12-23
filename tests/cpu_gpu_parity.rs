use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use tandem::cpu::{
    CpuThreadPool, Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
    MatmulInput, SimdLevel, detect_simd_level, f16_to_f32, f32_to_f16, gemm_cpu,
    quantize_row_q8_1_cpu,
};
use tandem::memory::{
    DEFAULT_ENGINE_VRAM_CEILING_BYTES, DEFAULT_PINNED_POOL_BYTES, DEFAULT_WDDM_RESERVE_BYTES,
    HostRamBudget, HostRamSnapshot, MIN_FREE_HOST_RAM_FLOOR_BYTES, VramBudget, plan_dense_split,
};
use tandem::model::KvDType;
use tandem::tensor::DType;
use tandem::ops::{GpuOps, PackedOps, RowBuffer, q8_1_buffer_bytes};
use tandem::{
    CudaContext, DeviceOrdinal, GenerateOptions, InferenceEngine, LoadedModel, SamplerConfig,
    TandemError,
};

mod common;

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn model_path_0_5b() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen2.5-0.5b-instruct-q4_k_m.gguf")
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 33) as u8
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn cpu_avx512_vs_gpu_parity_across_all_quant_formats() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let stream = ctx.create_stream().expect("stream");
    let ops = GpuOps::new(&ctx).expect("GpuOps");
    let packer = PackedOps::new(&ctx).expect("PackedOps");
    let pool = CpuThreadPool::new_default().expect("CpuThreadPool");
    let level = detect_simd_level();
    eprintln!(
        "CPU SIMD level detected: {level:?}, pool threads: {}, pinned CPUs: {:?}",
        pool.num_threads(),
        pool.pinned_logical_cpus()
    );

    let out_dim: usize = 64;
    let in_dim: usize = 512;
    let mut rng = Rng(0xCAFE_BABE_1234_5678);

    let x: Vec<f32> = (0..in_dim).map(|_| rng.next_f32(1.5)).collect();
    let q8_bytes = q8_1_buffer_bytes(in_dim as u32).unwrap();

    let acts = common::quantize_acts(&ctx, &stream, &packer, &x, 1, in_dim);
    let raw_acts = common::read_acts(&acts, 1, in_dim);
    let decoded = common::decode_acts(&raw_acts, 1, in_dim);
    let q8_gpu = common::used_blocks(&decoded, 1, in_dim);
    let mut q8_cpu = vec![0u8; q8_bytes];
    quantize_row_q8_1_cpu(&x, &mut q8_cpu).unwrap();
    let q8_mismatches = q8_gpu.iter().zip(&q8_cpu).filter(|(a, b)| a != b).count();
    eprintln!("Q8_1 CPU vs packed GPU byte mismatches: {q8_mismatches}/{q8_bytes}");
    assert_eq!(q8_mismatches, 0, "packed activation quantization CPU vs GPU mismatch");
    assert!(
        common::padding_blocks(&decoded, 1, in_dim).iter().all(|&b| b == 0),
        "packed activation padding past {in_dim} columns is not zero"
    );

    let levels: Vec<SimdLevel> = if level == SimdLevel::Avx512Vnni {
        vec![SimdLevel::Scalar, SimdLevel::Avx2Fma, SimdLevel::Avx512Vnni]
    } else {
        vec![SimdLevel::Scalar, level]
    };

    let mut w_q8_0 = Vec::with_capacity(out_dim * (in_dim / 32) * Q8_0_BLOCK_BYTES);
    for _ in 0..(out_dim * (in_dim / 32)) {
        w_q8_0.extend_from_slice(&f32_to_f16(rng.next_f32(0.05)).to_le_bytes());
        for _ in 0..32 {
            w_q8_0.push(rng.next_u8());
        }
    }

    let mut w_q4_k = Vec::with_capacity(out_dim * (in_dim / 256) * Q4_K_BLOCK_BYTES);
    for _ in 0..(out_dim * (in_dim / 256)) {
        w_q4_k.extend_from_slice(&f32_to_f16(rng.next_f32(0.004).abs() + 0.0005).to_le_bytes());
        w_q4_k.extend_from_slice(&f32_to_f16(rng.next_f32(0.002).abs() + 0.0002).to_le_bytes());
        for _ in 0..12 {
            w_q4_k.push(rng.next_u8() & 0x3F);
        }
        for _ in 0..128 {
            w_q4_k.push(rng.next_u8());
        }
    }

    let mut w_q6_k = Vec::with_capacity(out_dim * (in_dim / 256) * Q6_K_BLOCK_BYTES);
    for _ in 0..(out_dim * (in_dim / 256)) {
        for _ in 0..192 {
            w_q6_k.push(rng.next_u8());
        }
        for _ in 0..16 {
            w_q6_k.push(((rng.next_u8() as i8).clamp(-32, 32)) as u8);
        }
        w_q6_k.extend_from_slice(&f32_to_f16(rng.next_f32(0.0008)).to_le_bytes());
    }

    let mut w_q5_0 = Vec::with_capacity(out_dim * (in_dim / 32) * Q5_0_BLOCK_BYTES);
    for _ in 0..(out_dim * (in_dim / 32)) {
        w_q5_0.extend_from_slice(&f32_to_f16(rng.next_f32(0.01)).to_le_bytes());
        for _ in 0..20 {
            w_q5_0.push(rng.next_u8());
        }
    }

    let formats: [(&str, DType, &[u8], f32); 4] = [
        ("Q8_0", DType::Q8_0, &w_q8_0, 2e-5),
        ("Q4_K", DType::Q4K, &w_q4_k, 1e-5),
        ("Q6_K", DType::Q6K, &w_q6_k, 1e-5),
        ("Q5_0", DType::Q5_0, &w_q5_0, 1e-5),
    ];
    for (label, dtype, w, scalar_tol) in formats {
        let (_buffer, weight) =
            common::pack_weight(&ctx, &stream, &packer, dtype, w, out_dim, in_dim, out_dim);
        let d_y = common::guarded(&ctx, out_dim * 4, 0);
        packer.multiply(&stream, &weight, acts.ptr(), RowBuffer::packed(d_y.ptr(), out_dim as u32), 1).unwrap();
        stream.synchronize().unwrap();
        common::assert_guard_intact(&d_y, out_dim * 4, label);
        let y_gpu = common::download_f32(&stream, &d_y, out_dim);

        let exact = exact_reference(dtype, w, &q8_cpu, out_dim, in_dim);
        let scale = exact.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let gpu_vs_exact = max_abs_diff_f64(&y_gpu, &exact);
        if dtype == DType::Q8_0 {
            assert!(gpu_vs_exact < 1e-5, "{label} gpu_vs_exact {gpu_vs_exact:.3e} >= 1e-5");
        }
        let mut y_cpu = vec![0.0f32; out_dim];
        for &lv in &levels {
            gemm_cpu(dtype, w, MatmulInput::Q8_1(&q8_cpu), &mut y_cpu, out_dim, in_dim, 1, Some(&pool), lv)
                .unwrap();
            let cpu_vs_exact = max_abs_diff_f64(&y_cpu, &exact);
            let diff = max_abs_diff(&y_gpu, &y_cpu) as f64;
            let tol = if lv == SimdLevel::Avx512Vnni { 1e-5 } else { scalar_tol as f64 };
            eprintln!(
                "{label} ({lv:?}): max|y|={scale:.4} gpu_vs_cpu={diff:.3e} gpu_vs_exact={gpu_vs_exact:.3e} cpu_vs_exact={cpu_vs_exact:.3e} tol={tol:.1e}"
            );
            assert!(diff < tol, "{label} ({lv:?}) gpu_vs_cpu {diff:.3e} >= {tol:.1e}");
            assert!(
                gpu_vs_exact < 2.0 * cpu_vs_exact.max(1e-7 * scale),
                "{label} ({lv:?}) packed kernel is less accurate than the CPU reference: {gpu_vs_exact:.3e} vs {cpu_vs_exact:.3e}"
            );
        }
    }

    let mut d_x = ctx.alloc(in_dim * 4).unwrap();
    d_x.copy_f32_from_host(&x).unwrap();
    let d_y = ctx.alloc(out_dim * 4).unwrap();
    let mut w_f16 = Vec::with_capacity(out_dim * in_dim * 2);
    for _ in 0..(out_dim * in_dim) {
        w_f16.extend_from_slice(&f32_to_f16(rng.next_f32(0.25)).to_le_bytes());
    }
    let mut d_w = ctx.alloc(w_f16.len()).unwrap();
    d_w.copy_from_host(&w_f16).unwrap();
    ops.gemv_f16_f32(&stream, d_w.ptr(), d_x.ptr(), d_y.ptr(), out_dim as u32, in_dim as u32)
        .unwrap();
    stream.synchronize().unwrap();
    let mut y_gpu = vec![0.0f32; out_dim];
    let mut y_cpu = vec![0.0f32; out_dim];
    d_y.copy_f32_to_host(&mut y_gpu).unwrap();
    let f16_max_y = y_gpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    for &lv in &levels {
        gemm_cpu(DType::F16, &w_f16, MatmulInput::F32(&x), &mut y_cpu, out_dim, in_dim, 1, Some(&pool), lv).unwrap();
        let diff = max_abs_diff(&y_gpu, &y_cpu);
        let rel = diff / f16_max_y.max(1.0);
        eprintln!("F16 ({lv:?}) vs GPU max_abs_diff={diff:.6e} (max_|y|={f16_max_y:.3}, rel={rel:.3e})");
        assert!(diff < 1e-5, "F16 ({lv:?}) max_abs_diff {diff} >= 1e-5");
    }
}

fn max_abs_diff_f64(a: &[f32], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0f64, f64::max)
}

fn exact_reference(dtype: DType, w: &[u8], xq: &[u8], out_dim: usize, in_dim: usize) -> Vec<f64> {
    let mut x = Vec::with_capacity(in_dim);
    for b in 0..(in_dim / 32) {
        let blk = &xq[b * 36..(b + 1) * 36];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        for i in 0..32 {
            x.push(d * (blk[4 + i] as i8 as f64));
        }
    }
    let row_bytes = w.len() / out_dim;
    (0..out_dim)
        .map(|r| {
            common::dequant_row(dtype, &w[r * row_bytes..(r + 1) * row_bytes], in_dim)
                .iter()
                .zip(&x)
                .map(|(a, b)| *a as f64 * b)
                .sum()
        })
        .collect()
}

#[test]
fn hybrid_split_12gpu_12cpu_matches_full_gpu_with_activation_only_pcie() {
    let path = model_path_0_5b();
    if !common::has_model(&path) {
        return;
    }

    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let opts = GenerateOptions {
        prompt: "The capital of France is".to_string(),
        max_tokens: 16,
        sampler: SamplerConfig::greedy(),
        stop_on_eos: true,
        add_bos: None,
    };

    let ctx_full = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context full");
    let loaded_full = LoadedModel::load_with_options(
        &ctx_full,
        &path,
        Some(256),
        None,
        KvDType::F16,
        None,
    )
    .expect("load full GPU");
    assert_eq!(loaded_full.split_plan.gpu_layers, 24);
    assert_eq!(loaded_full.split_plan.cpu_layers, 0);
    let mut eng_full = InferenceEngine::new(ctx_full, loaded_full).expect("init full GPU engine");
    let res_full = eng_full.generate(&opts).expect("full GPU generate");
    drop(eng_full);

    let snap = HostRamSnapshot::query().expect("GlobalMemoryStatusEx");
    let host_budget = HostRamBudget::compute(
        snap,
        MIN_FREE_HOST_RAM_FLOOR_BYTES,
        DEFAULT_PINNED_POOL_BYTES,
        256 * 1024 * 1024,
    )
    .expect("host budget");
    eprintln!(
        "Live host RAM before hybrid test: avail={:.2} MiB admissible={:.2} MiB",
        snap.available_physical_bytes as f64 / (1024.0 * 1024.0),
        host_budget.admissible_weight_bytes as f64 / (1024.0 * 1024.0)
    );

    let ctx_hyb = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context hybrid");
    let loaded_hyb = LoadedModel::load_with_options(
        &ctx_hyb,
        &path,
        Some(256),
        None,
        KvDType::F16,
        Some(12),
    )
    .expect("load hybrid 12+12");
    assert_eq!(loaded_hyb.split_plan.gpu_layers, 12);
    assert_eq!(loaded_hyb.split_plan.cpu_layers, 12);
    let mut eng_hyb = InferenceEngine::new(ctx_hyb, loaded_hyb).expect("init hybrid engine");
    let total_blocks = eng_hyb.total_kv_blocks();
    let res_hyb = eng_hyb.generate(&opts).expect("hybrid generate");

    let min_len = res_full.generated_tokens.len().min(res_hyb.generated_tokens.len());
    let exact_matches = res_full
        .generated_tokens
        .iter()
        .zip(&res_hyb.generated_tokens)
        .filter(|(a, b)| a == b)
        .count();
    let prefix_match = res_full
        .generated_tokens
        .iter()
        .zip(&res_hyb.generated_tokens)
        .take_while(|(a, b)| a == b)
        .count();

    let pcie_per_tok = eng_hyb.pcie_traffic().bytes_per_token();
    let free_ram_mib = res_hyb.metrics.free_os_ram_mib;

    eprintln!(
        "Hybrid 12gpu+12cpu: exact_matches={exact_matches}/{min_len} prefix_match={prefix_match}/{min_len} pcie_d2h={}B pcie_h2d={}B pcie_per_tok={pcie_per_tok:.1}B decode={:.2}tok/s free_ram={free_ram_mib:.2}MiB",
        eng_hyb.pcie_traffic().d2h_bytes,
        eng_hyb.pcie_traffic().h2d_bytes,
        res_hyb.metrics.decode_tps,
    );
    eprintln!("  full text:   {:?}", res_full.text);
    eprintln!("  hybrid text: {:?}", res_hyb.text);

    assert!(
        exact_matches >= 14,
        "hybrid greedy output matched only {exact_matches}/{min_len} tokens (expected >= 14/16)"
    );
    assert!(
        pcie_per_tok < (1024.0 * 1024.0),
        "PCIe activation transfer {pcie_per_tok} B/tok exceeded 1 MiB"
    );
    let row_bytes = 896 * 4;
    let sampled = res_hyb.generated_tokens.len() as u64;
    let run = res_hyb.prompt_tokens.len() as u64 + sampled - 1;
    let traffic = eng_hyb.pcie_traffic();
    assert_eq!(traffic.d2h_bytes, run * row_bytes, "one activation row per token goes to the CPU");
    assert_eq!(traffic.h2d_bytes, sampled * row_bytes, "only sampled rows come back");
    assert!(
        free_ram_mib >= 1024.0,
        "free OS RAM {free_ram_mib:.2} MiB dropped below 1024.0 MiB floor"
    );
    assert_eq!(eng_hyb.active_kv_blocks(), 0, "hybrid KV blocks leaked");
    assert_eq!(eng_hyb.free_kv_blocks(), total_blocks);
}

#[test]
fn plan_dense_split_rejects_unsafe_14b_overflow_at_1_01_gib_ram() {
    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * 1024 * 1024;

    let layer_sizes = vec![160 * MIB; 48];
    let shared_gpu = 900 * MIB;
    let vram_budget = VramBudget::compute(
        6245 * MIB,
        8151 * MIB,
        DEFAULT_ENGINE_VRAM_CEILING_BYTES,
        DEFAULT_WDDM_RESERVE_BYTES,
    )
    .unwrap();
    let desktop_snap = HostRamSnapshot {
        total_physical_bytes: 16 * GIB,
        available_physical_bytes: GIB + 10 * MIB,
        total_pagefile_bytes: 24 * GIB,
        available_pagefile_bytes: 8 * GIB,
    };
    let host_budget = HostRamBudget::compute(
        desktop_snap,
        MIN_FREE_HOST_RAM_FLOOR_BYTES,
        DEFAULT_PINNED_POOL_BYTES,
        256 * MIB,
    )
    .unwrap();
    assert_eq!(host_budget.admissible_weight_bytes, 0);

    let err = plan_dense_split(&layer_sizes, shared_gpu, 0, &vram_budget, &host_budget, None)
        .expect_err("14B overflow must be rejected at 1.01 GiB RAM");
    assert!(matches!(err, TandemError::InvalidInput { .. }));
    eprintln!("14B rejection error: {err}");
}

#[test]
#[ignore]
fn bench_14b_q4_k_cpu_roofline() {
    let pool = CpuThreadPool::new_default().expect("CpuThreadPool");
    let level = detect_simd_level();
    let snap = HostRamSnapshot::query().expect("GlobalMemoryStatusEx");
    println!(
        "SYSTEM: simd={level:?} threads={} pinned_cpus={:?} total_ram_mib={:.2} avail_ram_mib={:.2} total_pf_mib={:.2} avail_pf_mib={:.2}",
        pool.num_threads(),
        pool.pinned_logical_cpus(),
        snap.total_physical_bytes as f64 / (1024.0 * 1024.0),
        snap.available_physical_bytes as f64 / (1024.0 * 1024.0),
        snap.total_pagefile_bytes as f64 / (1024.0 * 1024.0),
        snap.available_pagefile_bytes as f64 / (1024.0 * 1024.0),
    );

    let shapes: &[(&str, usize, usize)] = &[
        ("q_proj/o_proj [5120, 5120]", 5120, 5120),
        ("gate_proj/up_proj [13824, 5120]", 13824, 5120),
    ];

    for &(label, out_dim, in_dim) in shapes {
        let blocks_per_row = in_dim / 256;
        let w_bytes = out_dim * blocks_per_row * Q4_K_BLOCK_BYTES;
        let mut rng = Rng(0xDEAD_BEEF_0001_0002);
        let mut w = vec![0u8; w_bytes];
        for b in 0..(out_dim * blocks_per_row) {
            let off = b * Q4_K_BLOCK_BYTES;
            let d = f32_to_f16(0.015).to_le_bytes();
            let dm = f32_to_f16(0.005).to_le_bytes();
            w[off..off + 2].copy_from_slice(&d);
            w[off + 2..off + 4].copy_from_slice(&dm);
            for j in 4..16 {
                w[off + j] = (rng.next_u8() & 0x3F).max(1);
            }
            for j in 16..144 {
                w[off + j] = rng.next_u8();
            }
        }
        let x: Vec<f32> = (0..in_dim).map(|_| rng.next_f32(1.0)).collect();
        let mut x_q8_1 = vec![0u8; q8_1_buffer_bytes(in_dim as u32).unwrap()];
        quantize_row_q8_1_cpu(&x, &mut x_q8_1).unwrap();
        let mut y = vec![0.0f32; out_dim];

        gemm_cpu(DType::Q4K, &w, MatmulInput::Q8_1(&x_q8_1), &mut y, out_dim, in_dim, 1, Some(&pool), level)
            .unwrap();

        let runs = 7usize;
        let mut ms_samples = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            gemm_cpu(DType::Q4K, &w, MatmulInput::Q8_1(&x_q8_1), &mut y, out_dim, in_dim, 1, Some(&pool), level)
                .unwrap();
            ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms_samples.sort_by(|a, b| a.total_cmp(b));
        let median_ms = ms_samples[runs / 2];
        let min_ms = ms_samples[0];
        let max_ms = ms_samples[runs - 1];
        let gb = w_bytes as f64 / 1e9;
        let med_gbs = gb / (median_ms / 1000.0);
        let max_gbs = gb / (min_ms / 1000.0);
        let min_gbs = gb / (max_ms / 1000.0);
        println!(
            "BENCH {label}: bytes={:.2} MiB median_ms={median_ms:.3} (min={min_ms:.3}, max={max_ms:.3}) median_gbs={med_gbs:.2} (range={min_gbs:.2}..{max_gbs:.2}) checksum={:.4}",
            w_bytes as f64 / (1024.0 * 1024.0),
            y[0] + y[out_dim - 1],
        );
    }
}
