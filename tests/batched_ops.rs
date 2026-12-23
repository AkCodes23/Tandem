use std::sync::Mutex;

use tandem::ops::{FusedOps, GpuOps, PackedOps, PackedWeight, RowBuffer, packed_acts_bytes, packed_weight_bytes};
use tandem::tensor::{DType, Device, TensorView};
use tandem::{CudaContext, DeviceOrdinal};

mod common;

use common::Rng;

static GPU_LOCK: Mutex<()> = Mutex::new(());

const MAX_ROWS: usize = 256;
const ROW_COUNTS: [usize; 16] = [256, 130, 129, 100, 65, 64, 33, 32, 31, 24, 9, 8, 7, 3, 2, 1];
const SENTINEL: f32 = -12345.0;
const TOL: f32 = 2e-6;

fn packed_shapes(dtype: DType) -> Vec<(usize, usize)> {
    match dtype {
        DType::Q4K | DType::Q6K => {
            vec![(128, 512), (201, 768), (2057, 256), (37, 2304), (2057, 2048)]
        }
        _ => vec![(128, 896), (201, 160), (37, 32), (2057, 96), (2057, 608)],
    }
}

fn check_packed_matches_cpu(dtype: DType, out_dim: usize, in_dim: usize) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let stream = ctx.create_stream().unwrap();
    let packer = PackedOps::new(&ctx).unwrap();
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15 ^ (out_dim * 31 + in_dim) as u64);

    let w = common::random_weight(&mut rng, dtype, out_dim, in_dim);
    let (_packed, weight) =
        common::pack_weight(&ctx, &stream, &packer, dtype, &w, out_dim, in_dim, 16);

    let x: Vec<f32> = (0..MAX_ROWS * in_dim).map(|_| rng.unit()).collect();
    let expected = common::cpu_reference(dtype, &w, &x, out_dim, in_dim, MAX_ROWS);
    let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);

    let y_len = (MAX_ROWS + 1) * out_dim;
    let y_bytes = y_len * 4;
    let mut full_batch: Option<Vec<f32>> = None;
    let mut worst = 0.0f32;
    for n_rows in ROW_COUNTS {
        let acts = common::quantize_acts(&ctx, &stream, &packer, &x, n_rows, in_dim);
        common::assert_acts_match_q8_1(
            &common::read_acts(&acts, n_rows, in_dim),
            &x,
            n_rows,
            in_dim,
            &format!("{dtype} {out_dim}x{in_dim} n_rows={n_rows}"),
        );

        let mut host = common::f32_bytes(&vec![SENTINEL; y_len]);
        host.extend(std::iter::repeat_n(common::GUARD_FILL, common::GUARD_BYTES));
        let y = common::upload(&ctx, &host);
        packer.multiply(&stream, &weight, acts.ptr(), RowBuffer::packed(y.ptr(), out_dim as u32), n_rows as u32).unwrap();
        stream.synchronize().unwrap();
        common::assert_guard_intact(&y, y_bytes, "PackedOps::multiply");

        let actual = common::download_f32(&stream, &y, y_len);
        let used = n_rows * out_dim;
        for i in 0..used {
            let error = (actual[i] - expected[i]).abs() / scale;
            worst = worst.max(error);
            assert!(
                error < TOL,
                "{dtype} {out_dim}x{in_dim} n_rows={n_rows} row={} out={} packed={} cpu={} rel={error:.3e}",
                i / out_dim,
                i % out_dim,
                actual[i],
                expected[i]
            );
        }
        assert!(
            actual[used..].iter().all(|&v| v == SENTINEL),
            "{dtype} {out_dim}x{in_dim} n_rows={n_rows} wrote past its rows"
        );
        let full = full_batch.get_or_insert_with(|| actual.clone());
        assert!(
            actual[..used].iter().zip(&full[..used]).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{dtype} {out_dim}x{in_dim} n_rows={n_rows}: a row's result depends on its batch"
        );
    }
    eprintln!("{dtype} {out_dim}x{in_dim}: max|y|={scale:.4} worst_rel={worst:.3e}");
}

fn check_all_shapes(dtype: DType) {
    for (out_dim, in_dim) in packed_shapes(dtype) {
        check_packed_matches_cpu(dtype, out_dim, in_dim);
    }
}

#[test]
fn packed_q4_k_matches_cpu_reference() {
    check_all_shapes(DType::Q4K);
}

#[test]
fn packed_q6_k_matches_cpu_reference() {
    check_all_shapes(DType::Q6K);
}

#[test]
fn packed_q5_0_matches_cpu_reference() {
    check_all_shapes(DType::Q5_0);
}

#[test]
fn packed_q8_0_matches_cpu_reference() {
    check_all_shapes(DType::Q8_0);
}

fn check_dense_f16(out_dim: usize, in_dim: usize) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let stream = ctx.create_stream().unwrap();
    let gpu = GpuOps::new(&ctx).unwrap();
    let mut rng = Rng::new(0x5DEE_CE66_D1AB_1EE5 ^ (out_dim * 31 + in_dim) as u64);

    let w = common::random_weight(&mut rng, DType::F16, out_dim, in_dim);
    let weight = common::upload(&ctx, &w);
    let view = TensorView::contiguous(
        weight.ptr().as_raw(),
        DType::F16,
        Device::Cuda(0),
        &[out_dim as u64, in_dim as u64],
        0,
        weight.len_bytes(),
    )
    .unwrap();

    let x: Vec<f32> = (0..MAX_ROWS * in_dim).map(|_| rng.unit()).collect();
    let x_dev = common::upload(&ctx, &common::f32_bytes(&x));

    let y_len = (MAX_ROWS + 1) * out_dim;
    let reference = ctx.alloc(y_len * 4).unwrap();
    for row in 0..MAX_ROWS {
        gpu.gemv_f16_f32(
            &stream,
            view.device_ptr().unwrap(),
            x_dev.ptr().byte_add(row * in_dim * 4),
            reference.ptr().byte_add(row * out_dim * 4),
            out_dim as u32,
            in_dim as u32,
        )
        .unwrap();
    }
    let expected = common::download_f32(&stream, &reference, y_len);
    let scale = expected[..MAX_ROWS * out_dim].iter().fold(0.0f32, |m, v| m.max(v.abs()));

    let mut full_batch: Option<Vec<f32>> = None;
    for n_rows in ROW_COUNTS {
        let y = common::upload(&ctx, &common::f32_bytes(&vec![SENTINEL; y_len]));
        gpu.multiply_dense(&stream, &view, RowBuffer::packed(x_dev.ptr(), in_dim as u32), RowBuffer::packed(y.ptr(), out_dim as u32), n_rows as u32).unwrap();
        let actual = common::download_f32(&stream, &y, y_len);
        let used = n_rows * out_dim;
        for i in 0..used {
            let error = (actual[i] - expected[i]).abs() / scale;
            assert!(
                error < TOL,
                "F16 {out_dim}x{in_dim} n_rows={n_rows} row={} out={} dense={} gemv={}",
                i / out_dim,
                i % out_dim,
                actual[i],
                expected[i]
            );
        }
        assert!(
            actual[used..].iter().all(|&v| v == SENTINEL),
            "F16 {out_dim}x{in_dim} n_rows={n_rows} wrote past its rows"
        );
        let full = full_batch.get_or_insert_with(|| actual.clone());
        assert!(
            actual[..used].iter().zip(&full[..used]).all(|(a, b)| a.to_bits() == b.to_bits()),
            "F16 {out_dim}x{in_dim} n_rows={n_rows}: a row's result depends on its batch"
        );
    }
}

#[test]
fn dense_f16_matches_gemv() {
    check_dense_f16(128, 256);
    check_dense_f16(37, 73);
}

#[test]
fn gated_product_gives_the_same_acts_as_swiglu_of_both_products() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let stream = ctx.create_stream().unwrap();
    let packer = PackedOps::new(&ctx).unwrap();
    let fused = FusedOps::new(&ctx).unwrap();
    for (dtype, ffn, in_dim) in [(DType::Q4K, 2176, 512), (DType::Q5_0, 4864, 96), (DType::Q8_0, 2048, 96)] {
        let mut rng = Rng::new(ffn as u64);
        let w = common::random_weight(&mut rng, dtype, 2 * ffn, in_dim);
        let (_packed, weight) = common::pack_weight(&ctx, &stream, &packer, dtype, &w, 2 * ffn, in_dim, 16);
        for n_rows in [33, 64, 65, 250, MAX_ROWS] {
            let x: Vec<f32> = (0..n_rows * in_dim).map(|_| rng.unit()).collect();
            let acts = common::quantize_acts(&ctx, &stream, &packer, &x, n_rows, in_dim);
            let rows = n_rows as u32;
            let gate_up = ctx.alloc(n_rows * 2 * ffn * 4).unwrap();
            let expected = common::guarded(&ctx, packed_acts_bytes(n_rows, ffn), common::ACT_FILL);
            packer.multiply(&stream, &weight, acts.ptr(), RowBuffer::packed(gate_up.ptr(), 2 * ffn as u32), rows).unwrap();
            fused.fused_swiglu_acts(&stream, gate_up.ptr(), expected.ptr(), rows, ffn as u32).unwrap();

            let actual = common::guarded(&ctx, packed_acts_bytes(n_rows, ffn), common::ACT_FILL);
            assert!(packer.can_gate(&weight, rows), "{dtype} {ffn} rows {n_rows}");
            packer.multiply_gated(&stream, &weight, acts.ptr(), actual.ptr(), rows).unwrap();
            stream.synchronize().unwrap();
            common::assert_guard_intact(&actual, packed_acts_bytes(n_rows, ffn), "PackedOps::multiply_gated");
            let [expected, actual] = [&expected, &actual].map(|acts| common::read_acts(acts, n_rows, ffn));
            assert!(expected == actual, "{dtype} {ffn} rows {n_rows}: activations differ");
        }
    }
}

#[test]
fn gated_product_rejects_shapes_it_cannot_pair() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let stream = ctx.create_stream().unwrap();
    let packer = PackedOps::new(&ctx).unwrap();
    for (dtype, ffn, rows) in [(DType::Q4K, 2064, 64), (DType::Q6K, 2048, 64), (DType::Q4K, 2048, 1)] {
        let mut rng = Rng::new(ffn as u64);
        let w = common::random_weight(&mut rng, dtype, 2 * ffn, 256);
        let (_packed, weight) = common::pack_weight(&ctx, &stream, &packer, dtype, &w, 2 * ffn, 256, 16);
        let buffer = ctx.alloc(packed_acts_bytes(rows, ffn)).unwrap();
        assert!(!packer.can_gate(&weight, rows as u32), "{dtype} {ffn} rows {rows}");
        let result = packer.multiply_gated(&stream, &weight, buffer.ptr(), buffer.ptr(), rows as u32);
        assert!(result.is_err(), "{dtype} {ffn} rows {rows}");
    }
}

#[test]
fn pack_rows_in_chunks_equals_one_call() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let stream = ctx.create_stream().unwrap();
    let packer = PackedOps::new(&ctx).unwrap();

    for (dtype, out_dim, in_dim) in [
        (DType::Q4K, 201usize, 512usize),
        (DType::Q6K, 48, 256),
        (DType::Q5_0, 201, 160),
        (DType::Q8_0, 37, 96),
    ] {
        let mut rng = Rng::new(0xA5A5_1234 ^ out_dim as u64);
        let w = common::random_weight(&mut rng, dtype, out_dim, in_dim);
        let bytes = packed_weight_bytes(dtype, out_dim, in_dim).unwrap();
        let source = common::upload(&ctx, &w);
        let row_bytes = w.len() / out_dim;

        let mut packed = Vec::new();
        for (fill, chunk) in [(0x00u8, out_dim), (0x5Au8, 16), (0xC3u8, 32)] {
            let buffer = common::guarded(&ctx, bytes, fill);
            let weight = PackedWeight::new(buffer.ptr(), dtype, out_dim, in_dim).unwrap();
            for first_row in (0..out_dim).step_by(chunk) {
                let rows = chunk.min(out_dim - first_row);
                packer
                    .pack_rows(
                        &stream,
                        source.ptr().byte_add(first_row * row_bytes),
                        &weight,
                        first_row,
                        rows,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            common::assert_guard_intact(&buffer, bytes, "pack_rows");
            let mut host = vec![0u8; buffer.len_bytes()];
            buffer.copy_to_host(&mut host).unwrap();
            host.truncate(bytes);
            packed.push(host);
        }
        for (i, other) in packed.iter().enumerate().skip(1) {
            let diff = packed[0].iter().zip(other).filter(|(a, b)| a != b).count();
            assert_eq!(diff, 0, "{dtype} {out_dim}x{in_dim}: chunked pack {i} differs in {diff} bytes");
        }
    }
}

#[test]
fn packed_embedding_matches_cpu_dequant() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let stream = ctx.create_stream().unwrap();
    let packer = PackedOps::new(&ctx).unwrap();

    for (dtype, vocab, dim) in [
        (DType::Q4K, 37usize, 768usize),
        (DType::Q6K, 37, 768),
        (DType::Q5_0, 37, 256),
        (DType::Q8_0, 37, 256),
        (DType::Q5_0, 37, 96),
        (DType::Q8_0, 37, 96),
    ] {
        let mut rng = Rng::new(0x1357_9BDF ^ (vocab * 1009 + dim) as u64);
        let w = common::random_weight(&mut rng, dtype, vocab, dim);
        let (_packed, table) =
            common::pack_weight(&ctx, &stream, &packer, dtype, &w, vocab, dim, 16);

        let tokens: Vec<u32> = vec![0, 1, 15, 16, 31, 32, 36, vocab as u32];
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let d_tokens = common::upload(&ctx, &token_bytes);
        let out_len = tokens.len() * dim;
        let mut host = common::f32_bytes(&vec![SENTINEL; out_len]);
        host.extend(std::iter::repeat_n(common::GUARD_FILL, common::GUARD_BYTES));
        let d_out = common::upload(&ctx, &host);

        packer.embed(&stream, &table, d_tokens.ptr(), d_out.ptr(), tokens.len() as u32).unwrap();
        stream.synchronize().unwrap();
        common::assert_guard_intact(&d_out, out_len * 4, "PackedOps::embed");

        let got = common::download_f32(&stream, &d_out, out_len);
        let row_bytes = w.len() / vocab;
        for (i, &token) in tokens.iter().enumerate() {
            let row = &got[i * dim..(i + 1) * dim];
            if token as usize >= vocab {
                assert!(
                    row.iter().all(|&v| v == SENTINEL),
                    "{dtype} vocab={vocab} dim={dim}: out-of-range token {token} wrote output"
                );
                continue;
            }
            let start = token as usize * row_bytes;
            let expected = common::dequant_row(dtype, &w[start..start + row_bytes], dim);
            for col in 0..dim {
                assert_eq!(
                    row[col].to_bits(),
                    expected[col].to_bits(),
                    "{dtype} vocab={vocab} dim={dim} token={token} col={col}: got={} expected={}",
                    row[col],
                    expected[col]
                );
            }
        }
    }
}

#[test]
fn packed_weights_reject_unsupported_shapes() {
    for dtype in [DType::Q4K, DType::Q6K] {
        for in_dim in [128usize, 255, 257, 512 + 32] {
            let err = packed_weight_bytes(dtype, 64, in_dim)
                .expect_err("a K-quant in_dim that is not a multiple of 256 must be rejected");
            let text = err.to_string();
            assert!(
                text.contains(&in_dim.to_string()) && text.contains("256"),
                "{dtype} in_dim={in_dim} error does not name the shape: {text}"
            );
        }
        assert!(packed_weight_bytes(dtype, 64, 256).is_ok());
    }
    for dtype in [DType::Q5_0, DType::Q8_0] {
        for in_dim in [31usize, 33, 96 + 1] {
            packed_weight_bytes(dtype, 64, in_dim)
                .expect_err("a non-multiple of 32 must be rejected");
        }
        assert!(packed_weight_bytes(dtype, 64, 96).is_ok());
    }
    assert!(packed_weight_bytes(DType::F16, 64, 256).is_err());
}

#[test]
fn pack_rows_rejects_misaligned_first_row() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = CudaContext::new(DeviceOrdinal(0)).unwrap();
    let stream = ctx.create_stream().unwrap();
    let packer = PackedOps::new(&ctx).unwrap();

    let (dtype, out_dim, in_dim) = (DType::Q8_0, 64usize, 96usize);
    let mut rng = Rng::new(0x2468_ACE0);
    let w = common::random_weight(&mut rng, dtype, out_dim, in_dim);
    let source = common::upload(&ctx, &w);
    let bytes = packed_weight_bytes(dtype, out_dim, in_dim).unwrap();
    let buffer = common::guarded(&ctx, bytes, 0);
    let weight = PackedWeight::new(buffer.ptr(), dtype, out_dim, in_dim).unwrap();

    for first_row in [1usize, 8, 15, 17, 31] {
        let err = packer
            .pack_rows(&stream, source.ptr(), &weight, first_row, 16)
            .expect_err("first_row must be a multiple of 16");
        let text = err.to_string();
        assert!(
            text.contains(&first_row.to_string()) && text.contains("16"),
            "first_row={first_row} error does not name the shape: {text}"
        );
    }
    for (first_row, rows) in [(0usize, 0usize), (48, 17), (64, 1), (0, 65)] {
        packer
            .pack_rows(&stream, source.ptr(), &weight, first_row, rows)
            .expect_err("rows outside the weight must be rejected");
    }
    assert!(packer.pack_rows(&stream, source.ptr(), &weight, 48, 16).is_ok());
    stream.synchronize().unwrap();
}

#[test]
fn packed_act_buffer_size_covers_every_row_and_column() {
    for rows in [1usize, 3, 8, 9, 24, 31, 32, 33, 64, 100, 129, 256] {
        for cols in [32usize, 96, 128, 160, 256, 288, 512, 896] {
            let bytes = packed_acts_bytes(rows, cols);
            assert_eq!(bytes, rows.div_ceil(8) * cols.div_ceil(128) * 1152);
            assert!(bytes >= rows.div_ceil(8) * 8 * cols.div_ceil(32) * 32);
        }
    }
}
