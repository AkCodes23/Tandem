use tandem::ops::{PackedOps, RowBuffer};
use tandem::tensor::DType;
use tandem::{CudaContext, DeviceOrdinal};

#[allow(dead_code)]
mod common;

use common::Rng;

const MAX_ROWS: usize = 640;
const ROW_COUNTS: [usize; 14] = [640, 639, 577, 576, 513, 512, 511, 385, 384, 320, 257, 256, 33, 1];

fn extreme_rows(rng: &mut Rng, cols: usize) -> Vec<f32> {
    let sizes = [1.0, 1e-30, 1e-6, 1e4, 0.0, 1e12];
    let mut values = Vec::with_capacity(MAX_ROWS * cols);
    for row in 0..MAX_ROWS {
        for at in 0..cols {
            let outlier = if (row + at) % 97 == 0 { 1000.0 } else { 1.0 };
            values.push(rng.unit() * sizes[(row + at / 32) % sizes.len()] * outlier);
        }
    }
    values
}

#[test]
#[ignore = "needs the GPU"]
fn fault_27_the_wide_multiply_gives_the_same_bytes_at_every_row_count_up_to_640() {
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("GPU");
    let stream = ctx.create_stream().expect("stream");
    let packer = PackedOps::new(&ctx).expect("kernels");
    for dtype in [DType::Q4K, DType::Q6K, DType::Q5_0, DType::Q8_0] {
        for (out_dim, in_dim) in [(201, 768), (2057, 256), (4096, 2048)] {
            let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15 ^ (out_dim * 31 + in_dim) as u64);
            let weights = common::random_weight(&mut rng, dtype, out_dim, in_dim);
            let (_packed, weight) = common::pack_weight(&ctx, &stream, &packer, dtype, &weights, out_dim, in_dim, 16);
            let rows = extreme_rows(&mut rng, in_dim);
            let mut widest: Option<Vec<f32>> = None;
            for count in ROW_COUNTS {
                let acts = common::quantize_acts(&ctx, &stream, &packer, &rows, count, in_dim);
                let bytes = count * out_dim * 4;
                let out = common::guarded(&ctx, bytes, 0);
                let target = RowBuffer::packed(out.ptr(), out_dim as u32);
                packer.multiply(&stream, &weight, acts.ptr(), target, count as u32).expect("multiply");
                stream.synchronize().expect("sync");
                common::assert_guard_intact(&out, bytes, "PackedOps::multiply");
                let answer = common::download_f32(&stream, &out, count * out_dim);
                let widest = widest.get_or_insert_with(|| answer.clone());
                let differs = (0..answer.len()).find(|&at| answer[at].to_bits() != widest[at].to_bits());
                assert!(
                    differs.is_none(),
                    "{dtype} {out_dim}x{in_dim}: row {} differs between {count} and {MAX_ROWS} rows",
                    differs.unwrap_or(0) / out_dim
                );
            }
        }
    }
}
