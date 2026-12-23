mod common;

use std::path::PathBuf;
use std::sync::Mutex;

use tandem::cuda::graph::DeviceStepState;
use tandem::ops::{AttentionOps, GpuOps, KvTables};
use tandem::{CudaContext, DType, DeviceOrdinal, KV_BLOCK_SIZE, KvConfig, PagedKvManager, Tokenizer, inspect_gguf};

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let full = mant | 0x0080_0000;
        let shift = 14 - new_exp;
        let half_bit = 1u32 << (shift - 1);
        let rem = full & ((1u32 << shift) - 1);
        let mut s = full >> shift;
        if rem > half_bit || (rem == half_bit && (s & 1) != 0) {
            s += 1;
        }
        return sign | (s as u16);
    }
    let rem = mant & 0x1FFF;
    let mut s = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (s & 1) != 0) {
        s += 1;
    }
    let mut e = new_exp;
    if s == 0x0400 {
        s = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
    }
    sign | ((e as u16) << 10) | (s as u16)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut m = mant;
        let mut e = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits((sign << 31) | (((e + 127) as u32) << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits((sign << 31) | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits((sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
    }
}

fn pseudo_rand(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let x = ((*seed >> 33) as u32) as f32 / (u32::MAX as f32);
    x - 0.5
}

fn u16_slice_to_bytes(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn i32_slice_to_bytes(v: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f16_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn cpu_gqa_ref(
    q_f32: &[f32],
    k_hist: &[f32],
    v_hist: &[f32],
    kv_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    softcap: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; num_q_heads * head_dim];
    for qh in 0..num_q_heads {
        let kvh = (qh * num_kv_heads) / num_q_heads;
        let q_vec = &q_f32[qh * head_dim..(qh + 1) * head_dim];
        let mut scores = vec![0.0f32; kv_len];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..kv_len {
            let k_vec = &k_hist[(t * num_kv_heads + kvh) * head_dim..(t * num_kv_heads + kvh + 1) * head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_vec[d] * k_vec[d];
            }
            let mut s = dot * scale;
            if softcap > 0.0 {
                s = softcap * (s / softcap).tanh();
            }
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_e = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for t in 0..kv_len {
                let v_val = v_hist[(t * num_kv_heads + kvh) * head_dim + d];
                acc += scores[t] * v_val;
            }
            out[qh * head_dim + d] = acc / sum_e;
        }
    }
    out
}

#[test]
fn paged_gqa_decode_and_prefill_match_fp32_ref_shuffled_blocks() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let attn = AttentionOps::new(&ctx).expect("AttentionOps");

    let num_q_heads: usize = 8;
    let num_kv_heads: usize = 2;
    let head_dim: usize = 64;
    let max_seq: usize = 4096;
    let num_blocks = max_seq.div_ceil(KV_BLOCK_SIZE);
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    // Deterministic shuffled physical block IDs (non-contiguous!)
    let mut block_table: Vec<i32> = (0..num_blocks as i32).collect();
    for i in (1..num_blocks).rev() {
        let j = (i * 17 + 13) % (i + 1);
        block_table.swap(i, j);
    }

    let kv_elems = num_blocks * num_kv_heads * KV_BLOCK_SIZE * head_dim;
    let mut d_k_cache = ctx.alloc(kv_elems * 2).unwrap();
    let mut d_v_cache = ctx.alloc(kv_elems * 2).unwrap();
    d_k_cache.memset_u8(0).unwrap();
    d_v_cache.memset_u8(0).unwrap();

    let mut d_bt = ctx.alloc(block_table.len() * 4).unwrap();
    d_bt.copy_from_host(&i32_slice_to_bytes(&block_table)).unwrap();

    let mut seed: u64 = 0xCAFE_BABE_1234_5678;
    let mut k_hist_f16 = vec![0u16; max_seq * num_kv_heads * head_dim];
    let mut v_hist_f16 = vec![0u16; max_seq * num_kv_heads * head_dim];
    let mut k_hist_f32 = vec![0.0f32; max_seq * num_kv_heads * head_dim];
    let mut v_hist_f32 = vec![0.0f32; max_seq * num_kv_heads * head_dim];

    // Pre-fill host cache matching device layout [phys_block, kv_head, slot, head_dim]
    let mut k_cache_host = vec![0u16; kv_elems];
    let mut v_cache_host = vec![0u16; kv_elems];
    for t in 0..max_seq {
        let phys = block_table[t / KV_BLOCK_SIZE] as usize;
        let slot = t % KV_BLOCK_SIZE;
        for h in 0..num_kv_heads {
            for d in 0..head_dim {
                let kv = f32_to_f16_bits(pseudo_rand(&mut seed) * 1.2);
                let vv = f32_to_f16_bits(pseudo_rand(&mut seed) * 1.2);
                let lin = (t * num_kv_heads + h) * head_dim + d;
                k_hist_f16[lin] = kv;
                v_hist_f16[lin] = vv;
                k_hist_f32[lin] = f16_bits_to_f32(kv);
                v_hist_f32[lin] = f16_bits_to_f32(vv);
                let dst = ((phys * num_kv_heads + h) * KV_BLOCK_SIZE + slot) * head_dim + d;
                k_cache_host[dst] = kv;
                v_cache_host[dst] = vv;
            }
        }
    }
    d_k_cache.copy_from_host(&u16_slice_to_bytes(&k_cache_host)).unwrap();
    d_v_cache.copy_from_host(&u16_slice_to_bytes(&v_cache_host)).unwrap();

    // Also test kv_cache_write_f16 at pos = 17 via device-side pos pointer
    let pos_test = 17usize;
    let mut d_state = ctx.alloc(DeviceStepState::BYTE_LEN).unwrap();
    let st = DeviceStepState {
        pos: pos_test as u32,
        seq_len: (pos_test + 1) as u32,
        ..DeviceStepState::default()
    };
    d_state.copy_from_host(&st.to_le_bytes()).unwrap();
    let pos_ptr = GpuOps::pos_ptr_from_step_state(d_state.ptr()).unwrap();
    let seq_ptr = GpuOps::seq_len_ptr_from_step_state(d_state.ptr()).unwrap();

    let kw_src = &k_hist_f16[pos_test * num_kv_heads * head_dim..(pos_test + 1) * num_kv_heads * head_dim];
    let vw_src = &v_hist_f16[pos_test * num_kv_heads * head_dim..(pos_test + 1) * num_kv_heads * head_dim];
    let mut d_kw = ctx.alloc(kw_src.len() * 2).unwrap();
    let mut d_vw = ctx.alloc(vw_src.len() * 2).unwrap();
    d_kw.copy_from_host(&u16_slice_to_bytes(kw_src)).unwrap();
    d_vw.copy_from_host(&u16_slice_to_bytes(vw_src)).unwrap();
    attn.kv_cache_write_f16(
        &stream,
        d_kw.ptr(),
        d_vw.ptr(),
        d_k_cache.ptr(),
        d_v_cache.ptr(),
        d_bt.ptr(),
        pos_ptr,
        num_kv_heads as i32,
        head_dim as i32,
    )
    .unwrap();

    let q_f16: Vec<u16> = (0..num_q_heads * head_dim)
        .map(|_| f32_to_f16_bits(pseudo_rand(&mut seed) * 1.5))
        .collect();
    let q_f32: Vec<f32> = q_f16.iter().map(|&b| f16_bits_to_f32(b)).collect();
    let mut d_q = ctx.alloc(q_f16.len() * 2).unwrap();
    let d_out = ctx.alloc(q_f16.len() * 2).unwrap();
    d_q.copy_from_host(&u16_slice_to_bytes(&q_f16)).unwrap();

    for &seq_len in &[1usize, 16, 17, 1024, 4096] {
        let st = DeviceStepState {
            seq_len: seq_len as u32,
            ..DeviceStepState::default()
        };
        d_state.copy_from_host(&st.to_le_bytes()).unwrap();
        attn.paged_gqa_decode_f16(
            &stream,
            d_q.ptr(),
            d_k_cache.ptr(),
            d_v_cache.ptr(),
            KvTables::single(d_bt.ptr()),
            seq_ptr,
            d_out.ptr(),
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            scale,
            0.0,
        )
        .unwrap();
        stream.synchronize().unwrap();

        let mut out_bytes = vec![0u8; q_f16.len() * 2];
        d_out.copy_to_host(&mut out_bytes).unwrap();
        let actual = bytes_to_f16_f32(&out_bytes);
        let expected = cpu_gqa_ref(&q_f32, &k_hist_f32, &v_hist_f32, seq_len, num_q_heads, num_kv_heads, head_dim, scale, 0.0);
        let max_diff = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 2e-3, "paged_gqa_decode seq_len={seq_len} max_diff={max_diff}");
    }

    // Several rows in one launch, each at its own length, with softcap=30.0.
    let prefill_len = 5usize;
    let start_pos = 14usize;
    let q_pre_f16: Vec<u16> = (0..prefill_len * num_q_heads * head_dim)
        .map(|_| f32_to_f16_bits(pseudo_rand(&mut seed) * 1.3))
        .collect();
    let q_pre_f32: Vec<f32> = q_pre_f16.iter().map(|&b| f16_bits_to_f32(b)).collect();
    let mut d_qp = ctx.alloc(q_pre_f16.len() * 2).unwrap();
    let d_op = ctx.alloc(q_pre_f16.len() * 2).unwrap();
    d_qp.copy_from_host(&u16_slice_to_bytes(&q_pre_f16)).unwrap();
    let seq_lens: Vec<i32> = (0..prefill_len).map(|qi| (start_pos + qi + 1) as i32).collect();
    let mut d_seq_lens = ctx.alloc(prefill_len * 4).unwrap();
    let mut d_row_table = ctx.alloc(prefill_len * 4).unwrap();
    d_seq_lens.copy_from_host(&i32_slice_to_bytes(&seq_lens)).unwrap();
    d_row_table.copy_from_host(&vec![0u8; prefill_len * 4]).unwrap();
    attn.paged_gqa_decode_f16(
        &stream,
        d_qp.ptr(),
        d_k_cache.ptr(),
        d_v_cache.ptr(),
        KvTables::batched(d_bt.ptr(), d_row_table.ptr(), 256, prefill_len as u32),
        d_seq_lens.ptr(),
        d_op.ptr(),
        num_q_heads as i32,
        num_kv_heads as i32,
        head_dim as i32,
        scale,
        30.0,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mut op_bytes = vec![0u8; q_pre_f16.len() * 2];
    d_op.copy_to_host(&mut op_bytes).unwrap();
    let actual_p = bytes_to_f16_f32(&op_bytes);
    for qi in 0..prefill_len {
        let q_slice = &q_pre_f32[qi * num_q_heads * head_dim..(qi + 1) * num_q_heads * head_dim];
        let a_slice = &actual_p[qi * num_q_heads * head_dim..(qi + 1) * num_q_heads * head_dim];
        let exp_slice = cpu_gqa_ref(
            q_slice,
            &k_hist_f32,
            &v_hist_f32,
            start_pos + qi + 1,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            30.0,
        );
        let max_diff = a_slice
            .iter()
            .zip(exp_slice.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 2e-3, "batched paged_gqa_decode qi={qi} max_diff={max_diff}");
    }
}

#[test]
fn real_qwen25_05b_gguf_inspect_and_kv_budget() {
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen2.5-0.5b-instruct-q4_k_m.gguf");
    if !common::has_model(&model_path) {
        return;
    }
    let (gguf, summary) = inspect_gguf(&model_path).expect("qwen2.5 GGUF must parse");
    assert_eq!(summary.architecture, "qwen2");
    assert_eq!(summary.num_layers, Some(24));
    assert_eq!(summary.num_heads, Some(14));
    assert_eq!(summary.num_kv_heads, Some(2));
    // Qwen2.5-0.5B Q4_K_M uses F32/Q4_K/Q5_0/Q6_K/Q8_0.
    assert!(
        summary.unsupported_types.is_empty(),
        "unexpected unsupported types: {:?}",
        summary.unsupported_types
    );
    assert!(gguf.validate_supported_tensors().is_ok());

    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer must load from real GGUF");
    for (prompt, expected_ids) in [
        ("Hello, world!", vec![9707u32, 11, 1879, 0]),
    ] {
        let ids = tok.encode(prompt, false);
        assert_eq!(ids, expected_ids, "llama-tokenize parity mismatch for {prompt:?}");
    }
    for prompt in [
        "Hello, world!",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)",
        "The capital of France is Paris.",
        "123 + 456 = 579",
    ] {
        let ids = tok.encode(prompt, false);
        assert!(!ids.is_empty(), "empty encoding for {prompt:?}");
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, prompt, "roundtrip mismatch for {prompt:?}");
    }

    let kv_cfg = KvConfig {
        num_layers: summary.num_layers.unwrap() as usize,
        num_kv_heads: summary.num_kv_heads.unwrap() as usize,
        head_dim: summary.head_dim.unwrap() as usize,
        dtype: DType::F16,
    };
    let max_blocks = kv_cfg.max_blocks_for_vram(64 * 1024 * 1024).unwrap();
    assert!(max_blocks > 100);
    let mut mgr = PagedKvManager::new(kv_cfg, max_blocks).unwrap();
    let _ = mgr.allocate_sequence(1, 64).unwrap();
    mgr.release_sequence(1);
    assert_eq!(mgr.active_blocks(), 0);
}
