use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use tandem::ops::{GpuOps, PackedOps, RopeLayout, RowBuffer};
use tandem::tensor::DType;
use tandem::{CudaContext, DeviceOrdinal};

mod common;

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn refs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(".cache")
        .join("refs")
}

fn read_bytes(name: &str) -> Vec<u8> {
    let path = refs_dir().join(name);
    fs::read(&path).unwrap_or_else(|e| panic!("missing reference fixture {}: {e}", path.display()))
}

fn bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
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
        let bits32 = (sign << 31) | (((e + 127) as u32) << 23) | (f << 13);
        f32::from_bits(bits32)
    } else if exp == 31 {
        let bits32 = (sign << 31) | (0xFF << 23) | (frac << 13);
        f32::from_bits(bits32)
    } else {
        let bits32 = (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13);
        f32::from_bits(bits32)
    }
}

fn bytes_to_f16_as_f32(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 2, 0);
    raw.chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn max_abs_diff(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut max_d = 0.0f32;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        assert!(!a.is_nan() && !a.is_infinite(), "non-finite actual value {a}");
        let d = (a - e).abs();
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

#[test]
fn rmsnorm_and_overflow_stress_match_pytorch() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let ops = GpuOps::new(&ctx).expect("GpuOps");

    for &(name, rows, cols, eps) in &[
        ("rmsnorm_aligned", 8u32, 256u32, 1e-5f32),
        ("rmsnorm_nonaligned", 5, 317, 1e-6),
        ("rmsnorm_overflow_stress", 4, 256, 1e-5),
    ] {
        let x_f32 = read_bytes(&format!("{name}_x_f32.bin"));
        let x_f16 = read_bytes(&format!("{name}_x_f16.bin"));
        let w_f32 = read_bytes(&format!("{name}_weight_f32.bin"));
        let ref_f32 = bytes_to_f32(&read_bytes(&format!("{name}_out_f32.bin")));
        let ref_f16 = bytes_to_f16_as_f32(&read_bytes(&format!("{name}_out_f16.bin")));

        let mut d_x32 = ctx.alloc(x_f32.len()).unwrap();
        let mut d_x16 = ctx.alloc(x_f16.len()).unwrap();
        let mut d_w = ctx.alloc(w_f32.len()).unwrap();
        let d_out32 = ctx.alloc(x_f32.len()).unwrap();
        let d_out16 = ctx.alloc(x_f16.len()).unwrap();
        d_x32.copy_from_host(&x_f32).unwrap();
        d_x16.copy_from_host(&x_f16).unwrap();
        d_w.copy_from_host(&w_f32).unwrap();

        ops.rmsnorm_f32(&stream, d_x32.ptr(), d_w.ptr(), d_out32.ptr(), rows, cols, eps)
            .unwrap();
        ops.rmsnorm_f16(&stream, d_x16.ptr(), d_w.ptr(), d_out16.ptr(), rows, cols, eps)
            .unwrap();
        stream.synchronize().unwrap();

        let mut out32 = vec![0u8; x_f32.len()];
        let mut out16 = vec![0u8; x_f16.len()];
        d_out32.copy_to_host(&mut out32).unwrap();
        d_out16.copy_to_host(&mut out16).unwrap();

        let diff32 = max_abs_diff(&bytes_to_f32(&out32), &ref_f32);
        let diff16 = max_abs_diff(&bytes_to_f16_as_f32(&out16), &ref_f16);
        assert!(diff32 < 1e-4, "{name} f32 diff={diff32}");
        assert!(diff16 < 1e-3, "{name} f16 diff={diff16}");
    }
}

#[test]
fn rope_swiglu_and_softmax_match_pytorch() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let ops = GpuOps::new(&ctx).expect("GpuOps");

    for &(name, num_tokens, pos, nq, nkv, hd, theta, layout) in &[
        ("rope_neox_pos137", 1u32, 137u32, 8u32, 2u32, 64u32, 10000.0f32, RopeLayout::NeoX),
        ("rope_neox_prefill_pos11", 5, 11, 6, 2, 128, 500000.0, RopeLayout::NeoX),
        ("rope_interleaved_pos42", 1, 42, 4, 2, 128, 500000.0, RopeLayout::Interleaved),
    ] {
        let q_in = read_bytes(&format!("{name}_q_in_f32.bin"));
        let k_in = read_bytes(&format!("{name}_k_in_f32.bin"));
        let q_ref = bytes_to_f32(&read_bytes(&format!("{name}_q_out_f32.bin")));
        let k_ref = bytes_to_f32(&read_bytes(&format!("{name}_k_out_f32.bin")));

        let mut d_q = ctx.alloc(q_in.len()).unwrap();
        let mut d_k = ctx.alloc(k_in.len()).unwrap();
        let mut d_positions = ctx.alloc(num_tokens as usize * 4).unwrap();
        d_q.copy_from_host(&q_in).unwrap();
        d_k.copy_from_host(&k_in).unwrap();
        let positions: Vec<u8> = (pos..pos + num_tokens).flat_map(u32::to_le_bytes).collect();
        d_positions.copy_from_host(&positions).unwrap();

        ops.rope_f32(
            &stream,
            d_q.ptr(),
            d_k.ptr(),
            d_positions.ptr(),
            num_tokens,
            nq,
            nkv,
            hd,
            theta,
            layout,
        )
        .unwrap();
        stream.synchronize().unwrap();

        let mut q_out = vec![0u8; q_in.len()];
        let mut k_out = vec![0u8; k_in.len()];
        d_q.copy_to_host(&mut q_out).unwrap();
        d_k.copy_to_host(&mut k_out).unwrap();

        assert!(max_abs_diff(&bytes_to_f32(&q_out), &q_ref) < 1e-4, "{name} q mismatch");
        assert!(max_abs_diff(&bytes_to_f32(&k_out), &k_ref) < 1e-4, "{name} k mismatch");
    }

    for &(name, n) in &[("swiglu_aligned", 1024u32), ("swiglu_nonaligned", 333u32)] {
        let g = read_bytes(&format!("{name}_gate_f32.bin"));
        let u = read_bytes(&format!("{name}_up_f32.bin"));
        let ref_out = bytes_to_f32(&read_bytes(&format!("{name}_out_f32.bin")));
        let mut d_g = ctx.alloc(g.len()).unwrap();
        let mut d_u = ctx.alloc(u.len()).unwrap();
        let d_o = ctx.alloc(g.len()).unwrap();
        d_g.copy_from_host(&g).unwrap();
        d_u.copy_from_host(&u).unwrap();
        ops.swiglu_f32(&stream, d_g.ptr(), d_u.ptr(), d_o.ptr(), n).unwrap();
        stream.synchronize().unwrap();
        let mut out = vec![0u8; g.len()];
        d_o.copy_to_host(&mut out).unwrap();
        assert!(max_abs_diff(&bytes_to_f32(&out), &ref_out) < 1e-5, "{name} mismatch");
    }

    for &(name, rows, cols) in &[("softmax_aligned", 8u32, 256u32), ("softmax_nonaligned_extreme", 7, 311)] {
        let x = read_bytes(&format!("{name}_x_f32.bin"));
        let ref_out = bytes_to_f32(&read_bytes(&format!("{name}_out_f32.bin")));
        let mut d_x = ctx.alloc(x.len()).unwrap();
        let d_o = ctx.alloc(x.len()).unwrap();
        d_x.copy_from_host(&x).unwrap();
        ops.softmax_rows_f32(&stream, d_x.ptr(), d_o.ptr(), rows, cols).unwrap();
        stream.synchronize().unwrap();
        let mut out = vec![0u8; x.len()];
        d_o.copy_to_host(&mut out).unwrap();
        assert!(max_abs_diff(&bytes_to_f32(&out), &ref_out) < 1e-5, "{name} mismatch");
    }
}

#[test]
fn quantized_multiply_matches_pytorch() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let packer = PackedOps::new(&ctx).expect("PackedOps");
    for &(name, kind, dtype, out_dim, in_dim, tol) in &[
        ("q8_0_aligned", "q8_0", DType::Q8_0, 64usize, 256usize, 5e-3f32),
        ("q8_0_nonaligned", "q8_0", DType::Q8_0, 37, 96, 5e-3),
        ("q4_k_aligned", "q4_k", DType::Q4K, 64, 512, 5e-2),
        ("q4_k_nonaligned", "q4_k", DType::Q4K, 37, 256, 5e-2),
        ("q6_k_aligned", "q6_k", DType::Q6K, 64, 512, 5e-3),
        ("q6_k_nonaligned", "q6_k", DType::Q6K, 37, 256, 5e-3),
    ] {
        let w = read_bytes(&format!("{name}_w_{kind}.bin"));
        let x = bytes_to_f32(&read_bytes(&format!("{name}_x_f32.bin")));
        let x_q8_ref = read_bytes(&format!("{name}_x_q8_1.bin"));
        let y_ref = bytes_to_f32(&read_bytes(&format!("{name}_y_q8_1_f32.bin")));

        let (_packed, weight) =
            common::pack_weight(&ctx, &stream, &packer, dtype, &w, out_dim, in_dim, out_dim);
        let acts = common::quantize_acts(&ctx, &stream, &packer, &x, 1, in_dim);
        let y_bytes = y_ref.len() * 4;
        let d_y = common::guarded(&ctx, y_bytes, 0);
        packer.multiply(&stream, &weight, acts.ptr(), RowBuffer::packed(d_y.ptr(), out_dim as u32), 1).unwrap();
        stream.synchronize().unwrap();
        common::assert_guard_intact(&d_y, y_bytes, name);

        let raw_acts = common::read_acts(&acts, 1, in_dim);
        let decoded = common::decode_acts(&raw_acts, 1, in_dim);
        assert_eq!(common::used_blocks(&decoded, 1, in_dim), x_q8_ref, "{name} Q8_1 byte mismatch");
        assert!(
            common::padding_blocks(&decoded, 1, in_dim).iter().all(|&b| b == 0),
            "{name} activation padding is not zero"
        );

        let y_out = common::download_f32(&stream, &d_y, y_ref.len());
        let diff = max_abs_diff(&y_out, &y_ref);
        eprintln!("{name} packed multiply diff={diff:.6e} (tol={tol:.1e})");
        assert!(diff < tol, "{name} packed multiply diff={diff} (tol={tol})");
    }
}
