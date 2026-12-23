use tandem::cpu::simd_avx512::quantize_row_q8_1_scalar;
use tandem::cpu::{Q8_1_BLOCK_BYTES, quantize_row_q8_1_cpu};

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn check(x: &[f32], label: &str) {
    let bytes = x.len().div_ceil(32) * Q8_1_BLOCK_BYTES;
    let mut got = vec![0u8; bytes];
    let mut want = vec![0u8; bytes];
    quantize_row_q8_1_cpu(x, &mut got).unwrap();
    quantize_row_q8_1_scalar(x, &mut want);
    assert_eq!(got, want, "{label} len={}", x.len());
}

#[test]
fn the_vector_quantizer_matches_the_scalar_one_byte_for_byte() {
    let mut rng = Rng(99);
    for len in [1usize, 7, 31, 32, 33, 64, 96, 127, 896, 4864] {
        let x: Vec<f32> = (0..len)
            .map(|_| (rng.next_u32() as f32 / u32::MAX as f32 - 0.5) * 20.0)
            .collect();
        check(&x, "random");
        check(&vec![0.0f32; len], "zeros");
        check(&vec![-0.0f32; len], "negative zeros");
        check(&vec![1e-40f32; len], "subnormal");
        check(&vec![3.0e38f32; len], "huge");
        let ties: Vec<f32> = (0..len).map(|i| (i as f32 % 5.0 - 2.0) * 0.5).collect();
        check(&ties, "ties");
    }
}

#[test]
fn a_nan_block_keeps_the_scalar_taint_and_leaves_its_neighbours_alone() {
    let mut x: Vec<f32> = (0..96).map(|i| (i as f32 - 48.0) * 0.25).collect();
    x[40] = f32::NAN;
    check(&x, "nan in the middle block");
    x[0] = f32::INFINITY;
    check(&x, "infinity");
    x[95] = f32::NEG_INFINITY;
    check(&x, "negative infinity");
}
