use std::path::PathBuf;
use std::sync::Mutex;

use tandem::cuda::graph::DeviceStepState;
use tandem::model::KvDType;
use tandem::ops::{AttentionOps, FusedOps, GpuOps, KvTables, PackedOps, RowBuffer};
use tandem::{
    CudaContext, DType, DeviceOrdinal, GenerateOptions, InferenceEngine, LoadedModel, Sampler,
    SamplerConfig,
};

mod common;

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen2.5-0.5b-instruct-q4_k_m.gguf")
}

fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs >= 0x4780_0000 {
        return sign | 0x7C00;
    }
    if abs < 0x3880_0000 {
        return sign;
    }
    let v = abs - 0x3800_0000;
    let lsb = (v >> 13) & 1;
    let rounded = (v + 0x0FFF + lsb) >> 13;
    sign | (rounded as u16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut f = frac;
        let mut e = -14;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3FF;
        return f32::from_bits((sign << 31) | (((e + 127) as u32) << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits((sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}

fn build_synthetic_q5_0_blocks(num_blocks: usize) -> (Vec<u8>, Vec<f32>) {
    let mut raw = Vec::with_capacity(num_blocks * 22);
    let mut ref_vals = Vec::with_capacity(num_blocks * 32);

    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_u8 = || -> u8 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as u8
    };

    for b in 0..num_blocks {
        let d_f32 = 0.03125f32 * (((b % 7) as f32) + 1.0) * if b % 3 == 0 { -1.0 } else { 1.0 };
        let d_h = f32_to_f16(d_f32);
        let d_exact = f16_to_f32(d_h);
        raw.extend_from_slice(&d_h.to_le_bytes());

        let qh_bytes = [next_u8(), next_u8(), next_u8(), next_u8()];
        let qh = u32::from_le_bytes(qh_bytes);
        raw.extend_from_slice(&qh_bytes);

        let mut qs = [0u8; 16];
        for slot in &mut qs {
            *slot = next_u8();
        }
        raw.extend_from_slice(&qs);

        let mut lo = [0f32; 16];
        let mut hi = [0f32; 16];
        for j in 0..16 {
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let q0 = (((qs[j] & 0x0F) as u32) | xh_0) as i32 - 16;
            let q1 = (((qs[j] >> 4) as u32) | xh_1) as i32 - 16;
            lo[j] = d_exact * (q0 as f32);
            hi[j] = d_exact * (q1 as f32);
        }
        ref_vals.extend_from_slice(&lo);
        ref_vals.extend_from_slice(&hi);
    }

    (raw, ref_vals)
}

#[test]
fn sampler_determinism_and_single_occurrence_repeat_penalty() {
    let cfg = SamplerConfig {
        temperature: 0.85,
        top_k: 5,
        top_p: 0.9,
        repeat_penalty: 1.25,
        seed: 777,
    };
    let logits = [0.2, 1.5, 1.4, -0.7, 0.9, 1.1];
    let mut s1 = Sampler::new(cfg, logits.len()).unwrap();
    let mut s2 = Sampler::new(cfg, logits.len()).unwrap();
    let seq1: Vec<u32> = (0..24).map(|_| s1.sample(&logits, &[1, 1, 2]).unwrap()).collect();
    let seq2: Vec<u32> = (0..24).map(|_| s2.sample(&logits, &[1, 1, 2]).unwrap()).collect();
    assert_eq!(seq1, seq2);

    let greedy_pen = SamplerConfig {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        repeat_penalty: 1.5,
        seed: 1,
    };
    let mut gp = Sampler::new(greedy_pen, 3).unwrap();
    assert_eq!(gp.sample(&[2.0, 1.0, -5.0], &[0; 10]).unwrap(), 0);
}

#[test]
fn q5_0_dequant_gemv_and_embed_match_fp32_reference() {
    let _guard = GPU_LOCK.lock().unwrap();
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let stream = ctx.create_stream().expect("stream");
    let ops = GpuOps::new(&ctx).expect("GpuOps");

    let out_dim: usize = 7;
    let in_dim: usize = 256;
    let blocks_per_row = in_dim / 32;
    let total_blocks = out_dim * blocks_per_row;
    let (w_bytes, w_ref) = build_synthetic_q5_0_blocks(total_blocks);

    let mut x = vec![0.0f32; in_dim];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i as f32 * 0.173).sin() * 1.3) + ((i as f32 * 0.051).cos() * 0.4);
    }

    let mut d_w = ctx.alloc(w_bytes.len()).unwrap();
    d_w.copy_from_host(&w_bytes).unwrap();
    let d_deq = ctx.alloc(total_blocks * 32 * 2).unwrap();

    ops.dequant_q5_0_to_f16(&stream, d_w.ptr(), d_deq.ptr(), total_blocks as u32)
        .unwrap();
    stream.synchronize().unwrap();
    let mut deq_bytes = vec![0u8; total_blocks * 32 * 2];
    d_deq.copy_to_host(&mut deq_bytes).unwrap();
    let mut max_deq_diff = 0.0f32;
    for (i, chunk) in deq_bytes.chunks_exact(2).enumerate() {
        let got = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        max_deq_diff = max_deq_diff.max((got - w_ref[i]).abs());
    }
    assert!(
        max_deq_diff < 1e-3,
        "Q5_0 dequant max abs diff too large: {max_deq_diff}"
    );

    let packer = PackedOps::new(&ctx).expect("PackedOps");
    let (_packed, weight) =
        common::pack_weight(&ctx, &stream, &packer, DType::Q5_0, &w_bytes, out_dim, in_dim, out_dim);
    let acts = common::quantize_acts(&ctx, &stream, &packer, &x, 1, in_dim);
    common::assert_acts_match_q8_1(
        &common::read_acts(&acts, 1, in_dim),
        &x,
        1,
        in_dim,
        "q5_0 packed acts",
    );

    let d_y = common::guarded(&ctx, out_dim * 4, 0);
    packer.multiply(&stream, &weight, acts.ptr(), RowBuffer::packed(d_y.ptr(), out_dim as u32), 1).unwrap();
    stream.synchronize().unwrap();
    common::assert_guard_intact(&d_y, out_dim * 4, "q5_0 packed multiply");

    let y_got = common::download_f32(&stream, &d_y, out_dim);
    for row in 0..out_dim {
        let mut expected = 0.0f64;
        for col in 0..in_dim {
            expected += (w_ref[row * in_dim + col] as f64) * (x[col] as f64);
        }
        let abs_err = (y_got[row] - expected as f32).abs();
        let rel_err = abs_err / expected.abs().max(1.0) as f32;
        assert!(
            rel_err < 0.03,
            "Q5_0 packed multiply row {row} mismatch: got={} expected={expected} rel_err={rel_err}",
            y_got[row]
        );
    }

    let mut d_state = ctx.alloc(std::mem::size_of::<DeviceStepState>()).unwrap();
    let state = DeviceStepState {
        token_id: 5,
        ..DeviceStepState::default()
    };
    d_state.copy_from_host(&state.to_le_bytes()).unwrap();
    let d_emb = common::guarded(&ctx, in_dim * 4, 0);
    packer.embed(&stream, &weight, d_state.ptr(), d_emb.ptr(), 1).unwrap();
    stream.synchronize().unwrap();
    common::assert_guard_intact(&d_emb, in_dim * 4, "q5_0 packed embed");
    let emb_got = common::download_f32(&stream, &d_emb, in_dim);
    for col in 0..in_dim {
        let exp = w_ref[5 * in_dim + col];
        assert!(
            (emb_got[col] - exp).abs() < 1e-6,
            "packed embed q5_0 col {col}: got={} expected={exp}",
            emb_got[col]
        );
    }
}

#[test]
fn qwen2_5_0_5b_greedy_generation_and_zero_kv_leak() {
    let path = model_path();
    if !common::has_model(&path) {
        return;
    }

    let _guard = GPU_LOCK.lock().unwrap();
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let loaded = LoadedModel::load(&ctx, &path, Some(256), None).expect("load qwen2.5-0.5b");
    let mut engine = InferenceEngine::new(ctx, loaded).expect("init engine");

    let total_blocks = engine.total_kv_blocks();
    assert_eq!(engine.active_kv_blocks(), 0);
    assert_eq!(engine.free_kv_blocks(), total_blocks);

    let opts = GenerateOptions {
        prompt: "The capital of France is".to_string(),
        max_tokens: 16,
        sampler: SamplerConfig::greedy(),
        stop_on_eos: true,
        add_bos: None,
    };

    let r1 = engine.generate(&opts).expect("first generate");
    assert_eq!(r1.metrics.model_arch, "qwen2");
    assert_eq!(r1.metrics.graph_captures, 2);
    assert_eq!(
        r1.metrics.graph_replays,
        (r1.generated_tokens.len() - 1) as u64,
        "decode replays the graph and prefill does not"
    );
    assert!(
        r1.text.contains("Paris"),
        "expected completion to mention Paris, got {:?}",
        r1.text
    );
    assert_eq!(engine.active_kv_blocks(), 0, "KV blocks leaked after run 1");
    assert_eq!(engine.free_kv_blocks(), total_blocks);

    let r2 = engine.generate(&opts).expect("second generate");
    assert_eq!(r1.generated_tokens, r2.generated_tokens);
    assert_eq!(r2.metrics.graph_captures, 2);
    assert_eq!(engine.active_kv_blocks(), 0, "KV blocks leaked after run 2");
    assert_eq!(engine.free_kv_blocks(), total_blocks);
}

#[test]
fn fused_ops_match_unfused_within_1e3() {
    let _guard = GPU_LOCK.lock().unwrap();
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let stream = ctx.create_stream().expect("stream");
    let gpu = GpuOps::new(&ctx).expect("GpuOps");
    let fused = FusedOps::new(&ctx).expect("FusedOps");

    let rows: usize = 3;
    let cols: usize = 256;
    let total = rows * cols;
    let eps = 1e-6f32;

    let x_init: Vec<f32> = (0..total)
        .map(|i| ((i as f32 * 0.131).sin() * 1.7) - ((i as f32 * 0.043).cos() * 0.6))
        .collect();
    let res_init: Vec<f32> = (0..total)
        .map(|i| ((i as f32 * 0.097).cos() * 0.9) + ((i as f32 * 0.029).sin() * 0.3))
        .collect();
    let w_init: Vec<f32> = (0..cols)
        .map(|i| 0.5 + ((i as f32 * 0.19).sin() * 0.4))
        .collect();

    let mut d_x_unfused = ctx.alloc(total * 4).unwrap();
    let mut d_x_fused = ctx.alloc(total * 4).unwrap();
    let mut d_res = ctx.alloc(total * 4).unwrap();
    let mut d_w = ctx.alloc(cols * 4).unwrap();
    let d_out_unfused = ctx.alloc(total * 4).unwrap();
    let d_out_fused = ctx.alloc(total * 4).unwrap();
    d_x_unfused.copy_f32_from_host(&x_init).unwrap();
    d_x_fused.copy_f32_from_host(&x_init).unwrap();
    d_res.copy_f32_from_host(&res_init).unwrap();
    d_w.copy_f32_from_host(&w_init).unwrap();

    gpu.add_residual_f32(&stream, d_x_unfused.ptr(), d_res.ptr(), total as u32)
        .unwrap();
    gpu.rmsnorm_f32(
        &stream,
        d_x_unfused.ptr(),
        d_w.ptr(),
        d_out_unfused.ptr(),
        rows as u32,
        cols as u32,
        eps,
    )
    .unwrap();
    fused
        .fused_add_rmsnorm_f32(
            &stream,
            d_x_fused.ptr(),
            d_res.ptr(),
            d_w.ptr(),
            d_out_fused.ptr(),
            rows as u32,
            cols as u32,
            eps,
        )
        .unwrap();
    stream.synchronize().unwrap();

    let mut x_u = vec![0.0f32; total];
    let mut x_f = vec![0.0f32; total];
    let mut o_u = vec![0.0f32; total];
    let mut o_f = vec![0.0f32; total];
    d_x_unfused.copy_f32_to_host(&mut x_u).unwrap();
    d_x_fused.copy_f32_to_host(&mut x_f).unwrap();
    d_out_unfused.copy_f32_to_host(&mut o_u).unwrap();
    d_out_fused.copy_f32_to_host(&mut o_f).unwrap();
    let max_x_diff = x_u
        .iter()
        .zip(&x_f)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_o_diff = o_u
        .iter()
        .zip(&o_f)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_x_diff < 1e-3, "fused_add_rmsnorm_f32 x diff {max_x_diff}");
    assert!(max_o_diff < 1e-3, "fused_add_rmsnorm_f32 out diff {max_o_diff}");

    let packer = PackedOps::new(&ctx).expect("PackedOps");
    let acts_bytes = tandem::ops::packed_acts_bytes(rows, cols);
    let d_acts_unfused = common::guarded(&ctx, acts_bytes, common::ACT_FILL);
    let d_acts_fused = common::guarded(&ctx, acts_bytes, common::ACT_FILL);
    gpu.rmsnorm_f32(
        &stream,
        d_x_unfused.ptr(),
        d_w.ptr(),
        d_out_unfused.ptr(),
        rows as u32,
        cols as u32,
        eps,
    )
    .unwrap();
    packer
        .quantize(&stream, d_out_unfused.ptr(), d_acts_unfused.ptr(), rows as u32, cols as u32)
        .unwrap();
    fused
        .fused_rmsnorm_acts(
            &stream,
            d_x_unfused.ptr(),
            d_w.ptr(),
            d_acts_fused.ptr(),
            rows as u32,
            cols as u32,
            eps,
        )
        .unwrap();
    stream.synchronize().unwrap();
    common::assert_guard_intact(&d_acts_unfused, acts_bytes, "quantize_acts");
    common::assert_guard_intact(&d_acts_fused, acts_bytes, "fused_rmsnorm_acts");

    let q8_u = common::decode_acts(&common::read_acts(&d_acts_unfused, rows, cols), rows, cols);
    let q8_f = common::decode_acts(&common::read_acts(&d_acts_fused, rows, cols), rows, cols);
    let max_rmsnorm_q8_diff = max_q8_1_dequant_diff(&q8_u, &q8_f);
    assert!(
        max_rmsnorm_q8_diff < 1e-3,
        "fused_rmsnorm_acts max diff {max_rmsnorm_q8_diff}"
    );

    let n = 512usize;
    let gate: Vec<f32> = (0..n).map(|i| (i as f32 * 0.071).sin() * 2.5).collect();
    let up: Vec<f32> = (0..n).map(|i| (i as f32 * 0.113).cos() * 1.9).collect();
    let mut d_gate_up = ctx.alloc(2 * n * 4).unwrap();
    let d_mid = ctx.alloc(n * 4).unwrap();
    let swiglu_bytes = tandem::ops::packed_acts_bytes(1, n);
    let d_sq8_u = common::guarded(&ctx, swiglu_bytes, common::ACT_FILL);
    let d_sq8_f = common::guarded(&ctx, swiglu_bytes, common::ACT_FILL);
    d_gate_up.copy_f32_from_host(&[gate, up].concat()).unwrap();
    let d_up = d_gate_up.ptr().byte_add(n * 4);

    gpu.swiglu_f32(&stream, d_gate_up.ptr(), d_up, d_mid.ptr(), n as u32)
        .unwrap();
    packer.quantize(&stream, d_mid.ptr(), d_sq8_u.ptr(), 1, n as u32).unwrap();
    fused
        .fused_swiglu_acts(&stream, d_gate_up.ptr(), d_sq8_f.ptr(), 1, n as u32)
        .unwrap();
    stream.synchronize().unwrap();
    common::assert_guard_intact(&d_sq8_f, swiglu_bytes, "fused_swiglu_acts");

    let sq8_u = common::decode_acts(&common::read_acts(&d_sq8_u, 1, n), 1, n);
    let sq8_f = common::decode_acts(&common::read_acts(&d_sq8_f, 1, n), 1, n);
    let max_swiglu_q8_diff = max_q8_1_dequant_diff(&sq8_u, &sq8_f);
    assert!(
        max_swiglu_q8_diff < 1e-3,
        "fused_swiglu_acts max diff {max_swiglu_q8_diff}"
    );
}

fn max_f16_bytes_diff(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut max_diff = 0.0f32;
    for (ca, cb) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        let va = f16_to_f32(u16::from_le_bytes([ca[0], ca[1]]));
        let vb = f16_to_f32(u16::from_le_bytes([cb[0], cb[1]]));
        max_diff = max_diff.max((va - vb).abs());
    }
    max_diff
}

fn max_q8_1_dequant_diff(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % 36, 0);
    let mut max_diff = 0.0f32;
    for (ba, bb) in a.chunks_exact(36).zip(b.chunks_exact(36)) {
        let da = f16_to_f32(u16::from_le_bytes([ba[0], ba[1]]));
        let db = f16_to_f32(u16::from_le_bytes([bb[0], bb[1]]));
        let sa = f16_to_f32(u16::from_le_bytes([ba[2], ba[3]]));
        let sb = f16_to_f32(u16::from_le_bytes([bb[2], bb[3]]));
        max_diff = max_diff.max((da - db).abs()).max((sa - sb).abs());
        for i in 0..32 {
            let va = da * (ba[4 + i] as i8 as f32);
            let vb = db * (bb[4 + i] as i8 as f32);
            max_diff = max_diff.max((va - vb).abs());
        }
    }
    max_diff
}

#[test]
fn q8_0_kv_attention_matches_fp16_kv_numerically() {
    let _guard = GPU_LOCK.lock().unwrap();
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let stream = ctx.create_stream().expect("stream");
    let gpu = GpuOps::new(&ctx).expect("GpuOps");
    let attn = AttentionOps::new(&ctx).expect("AttentionOps");

    let nq = 8i32;
    let nkv = 2i32;
    let hd = 64i32;
    let seq_len = 23i32;
    let phys_blocks = 4usize;
    let q_len = (nq * hd) as usize;
    let kv_len = (nkv * hd) as usize;

    let f16_cache_bytes = phys_blocks * (nkv as usize) * 16 * (hd as usize) * 2;
    let q8_cache_bytes = phys_blocks * (nkv as usize) * 16 * ((hd / 32) as usize) * 34;

    let mut d_kf16_c = ctx.alloc(f16_cache_bytes).unwrap();
    let mut d_vf16_c = ctx.alloc(f16_cache_bytes).unwrap();
    let mut d_kq8_c = ctx.alloc(q8_cache_bytes).unwrap();
    let mut d_vq8_c = ctx.alloc(q8_cache_bytes).unwrap();
    d_kf16_c.copy_from_host(&vec![0u8; f16_cache_bytes]).unwrap();
    d_vf16_c.copy_from_host(&vec![0u8; f16_cache_bytes]).unwrap();
    d_kq8_c.copy_from_host(&vec![0u8; q8_cache_bytes]).unwrap();
    d_vq8_c.copy_from_host(&vec![0u8; q8_cache_bytes]).unwrap();

    let bt: Vec<i32> = vec![3, 1, 0, 2];
    let bt_bytes: Vec<u8> = bt.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut d_bt = ctx.alloc(bt_bytes.len()).unwrap();
    d_bt.copy_from_host(&bt_bytes).unwrap();

    let mut d_pos = ctx.alloc(4).unwrap();
    let mut d_k = ctx.alloc(kv_len * 4).unwrap();
    let mut d_v = ctx.alloc(kv_len * 4).unwrap();
    let d_k16 = ctx.alloc(kv_len * 2).unwrap();
    let d_v16 = ctx.alloc(kv_len * 2).unwrap();

    for p in 0..seq_len {
        let k_vals: Vec<f32> = (0..kv_len)
            .map(|i| ((p * 37 + i as i32) as f32 * 0.17).sin() * 1.3)
            .collect();
        let v_vals: Vec<f32> = (0..kv_len)
            .map(|i| ((p * 53 + i as i32) as f32 * 0.13).cos() * 1.1)
            .collect();
        d_pos.copy_from_host(&p.to_le_bytes()).unwrap();
        d_k.copy_f32_from_host(&k_vals).unwrap();
        d_v.copy_f32_from_host(&v_vals).unwrap();
        gpu.f32_to_f16_vec(&stream, d_k.ptr(), d_k16.ptr(), kv_len as u32)
            .unwrap();
        gpu.f32_to_f16_vec(&stream, d_v.ptr(), d_v16.ptr(), kv_len as u32)
            .unwrap();
        attn.kv_cache_write_f16(
            &stream, d_k16.ptr(), d_v16.ptr(), d_kf16_c.ptr(), d_vf16_c.ptr(),
            d_bt.ptr(), d_pos.ptr(), nkv, hd,
        )
        .unwrap();
        attn.kv_cache_write_q8_0(
            &stream, d_k.ptr(), d_v.ptr(), d_kq8_c.ptr(), d_vq8_c.ptr(),
            KvTables::single(d_bt.ptr()), d_pos.ptr(), nkv, hd,
        )
        .unwrap();
        stream.synchronize().unwrap();
    }

    let q_vals: Vec<f32> = (0..q_len)
        .map(|i| (i as f32 * 0.11).sin() * 1.2)
        .collect();
    let mut d_q = ctx.alloc(q_len * 4).unwrap();
    let d_q16 = ctx.alloc(q_len * 2).unwrap();
    let d_out_f16 = ctx.alloc(q_len * 2).unwrap();
    let d_out_q8 = ctx.alloc(q_len * 2).unwrap();
    let mut d_sl = ctx.alloc(4).unwrap();
    d_q.copy_f32_from_host(&q_vals).unwrap();
    d_sl.copy_from_host(&seq_len.to_le_bytes()).unwrap();
    gpu.f32_to_f16_vec(&stream, d_q.ptr(), d_q16.ptr(), q_len as u32)
        .unwrap();
    let scale = 1.0f32 / (hd as f32).sqrt();
    attn.paged_gqa_decode_f16(
        &stream, d_q16.ptr(), d_kf16_c.ptr(), d_vf16_c.ptr(), KvTables::single(d_bt.ptr()), d_sl.ptr(),
        d_out_f16.ptr(), nq, nkv, hd, scale, 0.0,
    )
    .unwrap();
    attn.paged_gqa_decode_q8_0(
        &stream, d_q16.ptr(), d_kq8_c.ptr(), d_vq8_c.ptr(), KvTables::single(d_bt.ptr()), d_sl.ptr(),
        d_out_q8.ptr(), nq, nkv, hd, scale, 0.0,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let mut out_f16_b = vec![0u8; q_len * 2];
    let mut out_q8_b = vec![0u8; q_len * 2];
    d_out_f16.copy_to_host(&mut out_f16_b).unwrap();
    d_out_q8.copy_to_host(&mut out_q8_b).unwrap();
    let max_diff = max_f16_bytes_diff(&out_f16_b, &out_q8_b);
    eprintln!("Q8_0 vs FP16 paged GQA attention max_abs_diff={max_diff:.6}");
    assert!(
        max_diff < 1e-2,
        "Q8_0 paged GQA attention max abs diff {max_diff} >= 1e-2"
    );
}

#[test]
fn qwen2_5_0_5b_q8_0_kv_greedy_parity() {
    let path = model_path();
    if !common::has_model(&path) {
        return;
    }

    let _guard = GPU_LOCK.lock().unwrap();
    let opts = GenerateOptions {
        prompt: "The capital of France is".to_string(),
        max_tokens: 32,
        sampler: SamplerConfig::greedy(),
        stop_on_eos: true,
        add_bos: None,
    };

    let ctx_f16 = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context fp16");
    let loaded_f16 =
        LoadedModel::load_with_kv_dtype(&ctx_f16, &path, Some(256), None, KvDType::F16)
            .expect("load fp16 kv");
    let mut eng_f16 = InferenceEngine::new(ctx_f16, loaded_f16).expect("init fp16 engine");
    let res_f16 = eng_f16.generate(&opts).expect("generate fp16");
    let logits_f16 = eng_f16
        .forward_logits_for_tokens(&res_f16.prompt_tokens)
        .expect("logits fp16");
    drop(eng_f16);

    let ctx_q8 = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context q8_0");
    let loaded_q8 =
        LoadedModel::load_with_kv_dtype(&ctx_q8, &path, Some(256), None, KvDType::Q8_0)
            .expect("load q8_0 kv");
    let kv_f16_bytes = 2 * 24 * 2 * 64 * 2;
    let kv_q8_bytes = loaded_q8.kv_manager.config().bytes_per_token().unwrap();
    assert!(kv_q8_bytes < kv_f16_bytes, "Q8_0 KV must be smaller than FP16 KV");
    let mut eng_q8 = InferenceEngine::new(ctx_q8, loaded_q8).expect("init q8_0 engine");
    let total_blocks = eng_q8.total_kv_blocks();
    let res_q8 = eng_q8.generate(&opts).expect("generate q8_0");
    let logits_q8 = eng_q8
        .forward_logits_for_tokens(&res_q8.prompt_tokens)
        .expect("logits q8_0");
    assert_eq!(res_q8.metrics.kv_dtype, "q8_0");
    assert_eq!(eng_q8.active_kv_blocks(), 0, "Q8_0 KV blocks leaked");
    assert_eq!(eng_q8.free_kv_blocks(), total_blocks);
    assert!(res_q8.metrics.arena_vram_mib > 0.0);
    assert!(res_q8.metrics.device_used_vram_mib >= res_q8.metrics.arena_vram_mib);

    let cosine = cosine_similarity(&logits_f16, &logits_q8);
    let top1_f16 = argmax(&logits_f16);
    let top1_q8 = argmax(&logits_q8);
    let min_len = res_f16.generated_tokens.len().min(res_q8.generated_tokens.len());
    let prefix_match = res_f16
        .generated_tokens
        .iter()
        .zip(&res_q8.generated_tokens)
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "0.5B Q8_0 vs FP16 KV: logits_cosine={cosine:.6} top1=({top1_f16},{top1_q8}) prefix_match={prefix_match}/{min_len}"
    );
    assert!(cosine > 0.99, "0.5B Q8_0 KV logits cosine {cosine} <= 0.99");
    assert_eq!(top1_f16, top1_q8, "0.5B Q8_0 KV top-1 token mismatch");
    assert!(prefix_match >= 8, "0.5B Q8_0 KV diverged too early: {prefix_match}/{min_len}");

    let path_3b = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen2.5-3b-instruct-q4_k_m.gguf");
    if common::has_model(&path_3b) {
        let ctx3_f16 = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context 3b fp16");
        let l3_f16 =
            LoadedModel::load_with_kv_dtype(&ctx3_f16, &path_3b, Some(256), None, KvDType::F16)
                .expect("load 3b fp16");
        let mut e3_f16 = InferenceEngine::new(ctx3_f16, l3_f16).expect("init 3b fp16");
        let r3_f16 = e3_f16.generate(&opts).expect("gen 3b fp16");
        drop(e3_f16);

        let ctx3_q8 = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context 3b q8_0");
        let l3_q8 =
            LoadedModel::load_with_kv_dtype(&ctx3_q8, &path_3b, Some(256), None, KvDType::Q8_0)
                .expect("load 3b q8_0");
        let mut e3_q8 = InferenceEngine::new(ctx3_q8, l3_q8).expect("init 3b q8_0");
        let r3_q8 = e3_q8.generate(&opts).expect("gen 3b q8_0");
        let m3 = r3_f16.generated_tokens.len().min(r3_q8.generated_tokens.len());
        let p3 = r3_f16
            .generated_tokens
            .iter()
            .zip(&r3_q8.generated_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "3B Q8_0 vs FP16 KV: prefix_match={p3}/{m3} ({:.1}%)",
            p3 as f64 / m3.max(1) as f64 * 100.0
        );
        assert!(
            p3 * 10 >= m3 * 9,
            "3B Q8_0 KV prefix match {p3}/{m3} < 90%"
        );
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
fn fused_activation_kernels_cover_partial_tiles_and_padding() {
    let _guard = GPU_LOCK.lock().unwrap();
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let stream = ctx.create_stream().expect("stream");
    let gpu = GpuOps::new(&ctx).expect("GpuOps");
    let fused = FusedOps::new(&ctx).expect("FusedOps");
    let packer = PackedOps::new(&ctx).expect("PackedOps");
    let eps = 1e-6f32;

    for (rows, cols) in [(3usize, 256usize), (9, 160), (1, 512), (17, 96)] {
        let total = rows * cols;
        let x: Vec<f32> = (0..total)
            .map(|i| ((i as f32 * 0.131).sin() * 1.7) - ((i as f32 * 0.043).cos() * 0.6))
            .collect();
        let w: Vec<f32> = (0..cols).map(|i| 0.5 + ((i as f32 * 0.19).sin() * 0.4)).collect();
        let up: Vec<f32> = (0..total).map(|i| (i as f32 * 0.113).cos() * 1.9).collect();

        let mut d_x = ctx.alloc(total * 4).unwrap();
        let mut d_w = ctx.alloc(cols * 4).unwrap();
        let mut d_up = ctx.alloc(total * 4).unwrap();
        let d_mid = ctx.alloc(total * 4).unwrap();
        d_x.copy_f32_from_host(&x).unwrap();
        d_w.copy_f32_from_host(&w).unwrap();
        d_up.copy_f32_from_host(&up).unwrap();
        let gate_up: Vec<f32> =
            x.chunks(cols).zip(up.chunks(cols)).flat_map(|(g, u)| [g, u].concat()).collect();
        let mut d_gate_up = ctx.alloc(2 * total * 4).unwrap();
        d_gate_up.copy_f32_from_host(&gate_up).unwrap();

        let bytes = tandem::ops::packed_acts_bytes(rows, cols);
        let d_ref = common::guarded(&ctx, bytes, common::ACT_FILL);
        let d_norm = common::guarded(&ctx, bytes, common::ACT_FILL);
        let d_swiglu = common::guarded(&ctx, bytes, common::ACT_FILL);

        gpu.rmsnorm_f32(&stream, d_x.ptr(), d_w.ptr(), d_mid.ptr(), rows as u32, cols as u32, eps)
            .unwrap();
        packer.quantize(&stream, d_mid.ptr(), d_ref.ptr(), rows as u32, cols as u32).unwrap();
        fused
            .fused_rmsnorm_acts(
                &stream,
                d_x.ptr(),
                d_w.ptr(),
                d_norm.ptr(),
                rows as u32,
                cols as u32,
                eps,
            )
            .unwrap();
        stream.synchronize().unwrap();
        common::assert_guard_intact(&d_norm, bytes, "fused_rmsnorm_acts");

        let want = common::decode_acts(&common::read_acts(&d_ref, rows, cols), rows, cols);
        let got = common::decode_acts(&common::read_acts(&d_norm, rows, cols), rows, cols);
        let diff = max_q8_1_dequant_diff(&want, &got);
        assert!(diff < 1e-3, "fused_rmsnorm_acts {rows}x{cols} max diff {diff}");
        assert!(
            common::padding_blocks(&got, rows, cols).iter().all(|&b| b == 0),
            "fused_rmsnorm_acts {rows}x{cols} left non-zero padding"
        );

        let mut mid = vec![0.0f32; total];
        d_mid.copy_f32_to_host(&mut mid).unwrap();
        gpu.swiglu_f32(&stream, d_x.ptr(), d_up.ptr(), d_mid.ptr(), total as u32).unwrap();
        packer.quantize(&stream, d_mid.ptr(), d_ref.ptr(), rows as u32, cols as u32).unwrap();
        fused
            .fused_swiglu_acts(&stream, d_gate_up.ptr(), d_swiglu.ptr(), rows as u32, cols as u32)
            .unwrap();
        stream.synchronize().unwrap();
        common::assert_guard_intact(&d_swiglu, bytes, "fused_swiglu_acts");

        let want = common::decode_acts(&common::read_acts(&d_ref, rows, cols), rows, cols);
        let got = common::decode_acts(&common::read_acts(&d_swiglu, rows, cols), rows, cols);
        let diff = max_q8_1_dequant_diff(&want, &got);
        assert!(diff < 1e-3, "fused_swiglu_acts {rows}x{cols} max diff {diff}");
        assert!(
            common::padding_blocks(&got, rows, cols).iter().all(|&b| b == 0),
            "fused_swiglu_acts {rows}x{cols} left non-zero padding"
        );
    }
}
