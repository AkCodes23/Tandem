const LANES: usize = 16;
pub const PEAK_BLOCK: usize = 64;
pub const CHUNK: usize = 1024;
pub const MIN_LOG_WEIGHT: f32 = -30.0;
const LN2_HIGH: f32 = 0.693_359_4;
const LN2_LOW: f32 = -2.121_944_4e-4;
const POLYNOMIAL: [f32; 7] = [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0];

macro_rules! dispatch {
    ($name:ident, $wide:path, $portable:path, ($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {
        pub fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: the CPU has the one feature that `$wide` enables.
                return unsafe { $wide($($arg),*) };
            }
            $portable($($arg),*)
        }
    };
}

dispatch!(block_peaks, wide::block_peaks, block_peaks_portable, (logits: &[f32], peaks: &mut Vec<f32>) -> Option<f32>);
dispatch!(chunk_weights, wide::chunk_weights, chunk_weights_portable,
    (logits: &[f32], max: f32, temperature: f32, totals: &mut Vec<f64>));
dispatch!(gather_at_least, wide::gather_at_least, gather_portable,
    (logits: &[f32], peaks: &[f32], cutoff: f32, out: &mut Vec<(u32, f32)>));

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::{CHUNK, LANES, LN2_HIGH, LN2_LOW, MIN_LOG_WEIGHT, PEAK_BLOCK, POLYNOMIAL, gather_block, peak, weight};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    fn load(block: &[f32; LANES]) -> __m512 {
        // SAFETY: the block holds exactly the 16 floats that are read.
        unsafe { _mm512_loadu_ps(block.as_ptr()) }
    }

    #[target_feature(enable = "avx512f")]
    pub fn block_peaks(logits: &[f32], peaks: &mut Vec<f32>) -> Option<f32> {
        let (blocks, tail) = logits.as_chunks::<PEAK_BLOCK>();
        let mut nan = 0;
        peaks.clear();
        for block in blocks {
            let mut best = _mm512_set1_ps(f32::NEG_INFINITY);
            for lanes in block.as_chunks::<LANES>().0 {
                let values = load(lanes);
                nan |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(values, values);
                best = _mm512_max_ps(best, values);
            }
            peaks.push(_mm512_reduce_max_ps(best));
        }
        if !tail.is_empty() {
            peaks.push(peak(tail)?);
        }
        (nan == 0).then(|| peaks.iter().copied().fold(f32::NEG_INFINITY, f32::max))
    }

    #[target_feature(enable = "avx512f")]
    pub fn gather_at_least(logits: &[f32], peaks: &[f32], cutoff: f32, out: &mut Vec<(u32, f32)>) {
        let limit = _mm512_set1_ps(cutoff);
        out.clear();
        for (at, (block, _)) in logits.chunks(PEAK_BLOCK).zip(peaks).enumerate().filter(|(_, (_, peak))| **peak >= cutoff) {
            let (groups, tail) = block.as_chunks::<LANES>();
            for (group, lanes) in groups.iter().enumerate() {
                let mut hits = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(load(lanes), limit);
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    out.push(((at * PEAK_BLOCK + group * LANES + lane) as u32, lanes[lane]));
                    hits &= hits - 1;
                }
            }
            gather_block(at * PEAK_BLOCK + groups.len() * LANES, tail, cutoff, out);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub fn chunk_weights(logits: &[f32], max: f32, temperature: f32, totals: &mut Vec<f64>) {
        let (top, scale) = (_mm512_set1_ps(max), _mm512_set1_ps(temperature));
        let least = _mm512_set1_ps(MIN_LOG_WEIGHT);
        totals.clear();
        for chunk in logits.chunks(CHUNK) {
            let (blocks, tail) = chunk.as_chunks::<LANES>();
            let mut sum = _mm512_setzero_ps();
            for block in blocks {
                let x = _mm512_div_ps(_mm512_sub_ps(load(block), top), scale);
                let kept = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, least);
                if kept == 0 {
                    continue;
                }
                let n = _mm512_roundscale_ps::<0>(_mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)));
                let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(LN2_HIGH), x);
                let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(LN2_LOW), r);
                let mut p = _mm512_set1_ps(POLYNOMIAL[0]);
                for &c in &POLYNOMIAL[1..] {
                    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
                }
                sum = _mm512_mask_add_ps(sum, kept, sum, _mm512_scalef_ps(p, n));
            }
            let rest: f64 = tail.iter().map(|&v| f64::from(weight(v, max, temperature))).sum();
            totals.push(f64::from(_mm512_reduce_add_ps(sum)) + rest);
        }
    }
}

fn block_peaks_portable(logits: &[f32], peaks: &mut Vec<f32>) -> Option<f32> {
    peaks.clear();
    for block in logits.chunks(PEAK_BLOCK) {
        peaks.push(peak(block)?);
    }
    Some(peaks.iter().copied().fold(f32::NEG_INFINITY, f32::max))
}

fn peak(logits: &[f32]) -> Option<f32> {
    let mut best = [f32::NEG_INFINITY; LANES];
    let mut nan = [false; LANES];
    let (blocks, tail) = logits.as_chunks::<LANES>();
    let mut take = |block: &[f32]| {
        for (lane, &value) in block.iter().enumerate() {
            nan[lane] |= value.is_nan();
            best[lane] = if value > best[lane] { value } else { best[lane] };
        }
    };
    for block in blocks {
        take(block);
    }
    take(tail);
    let max = best.into_iter().fold(f32::NEG_INFINITY, f32::max);
    (!nan.contains(&true)).then_some(max)
}

pub fn weight(logit: f32, max: f32, temperature: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0;
    let x = (logit - max) / temperature;
    let kept = if x >= MIN_LOG_WEIGHT { x } else { MIN_LOG_WEIGHT };
    let shifted = kept * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = (kept - n * LN2_HIGH) - n * LN2_LOW;
    let p = POLYNOMIAL.into_iter().fold(0.0, |p, c| p * r + c);
    let exponent = shifted.to_bits().wrapping_sub(ROUND.to_bits()).wrapping_add(127) << 23;
    let value = p * f32::from_bits(exponent);
    if x >= MIN_LOG_WEIGHT { value } else { 0.0 }
}

fn chunk_weights_portable(logits: &[f32], max: f32, temperature: f32, totals: &mut Vec<f64>) {
    totals.clear();
    for chunk in logits.chunks(CHUNK) {
        let mut sums = [0.0f32; LANES];
        let (blocks, tail) = chunk.as_chunks::<LANES>();
        for block in blocks {
            for lane in 0..LANES {
                sums[lane] += weight(block[lane], max, temperature);
            }
        }
        let rest: f64 = tail.iter().map(|&v| f64::from(weight(v, max, temperature))).sum();
        totals.push(sums.iter().map(|&s| f64::from(s)).sum::<f64>() + rest);
    }
}

fn gather_portable(logits: &[f32], peaks: &[f32], cutoff: f32, out: &mut Vec<(u32, f32)>) {
    out.clear();
    for (at, (block, &peak)) in logits.chunks(PEAK_BLOCK).zip(peaks).enumerate() {
        if peak >= cutoff {
            gather_block(at * PEAK_BLOCK, block, cutoff, out);
        }
    }
}

fn gather_block(start: usize, block: &[f32], cutoff: f32, out: &mut Vec<(u32, f32)>) {
    let hits = block.iter().enumerate().filter(|(_, value)| **value >= cutoff);
    out.extend(hits.map(|(at, &value)| ((start + at) as u32, value)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn largest(logits: &[f32]) -> Option<f32> {
        block_peaks(logits, &mut Vec::new())
    }

    fn values(len: usize) -> Vec<f32> {
        (0..len as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 8) as f32 / 400_000.0 - 25.0).collect()
    }

    #[test]
    fn largest_matches_a_plain_scan_at_every_length() {
        for len in 1..200 {
            let v = values(len);
            assert_eq!(largest(&v), Some(v.iter().copied().fold(f32::NEG_INFINITY, f32::max)));
            let mut peaks = Vec::new();
            block_peaks(&v, &mut peaks);
            let expected: Vec<f32> = v.chunks(PEAK_BLOCK).map(|b| b.iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect();
            assert_eq!(peaks, expected);
        }
    }

    #[test]
    fn a_nan_anywhere_is_reported() {
        for at in 0..150 {
            let mut v = values(150);
            v[at] = f32::NAN;
            assert_eq!(largest(&v), None, "NaN at {at}");
        }
    }

    #[test]
    fn weights_match_the_exact_exponential() {
        for i in 0..3000 {
            let x = -0.01 * i as f32;
            let exact = f64::from(x / 0.7).exp();
            let got = f64::from(weight(x, 0.0, 0.7));
            if x / 0.7 >= MIN_LOG_WEIGHT {
                assert!((got / exact - 1.0).abs() < 3e-6, "{x}: {got} against {exact}");
            } else {
                assert_eq!(got, 0.0);
            }
        }
        assert_eq!(weight(5.0, 5.0, 1.3), 1.0);
        assert_eq!(weight(f32::NEG_INFINITY, 5.0, 1.0), 0.0);
    }

    #[test]
    fn chunk_totals_add_up_to_the_exact_total() {
        let v = values(2 * CHUNK + 37);
        let max = largest(&v).unwrap();
        let mut totals = Vec::new();
        chunk_weights(&v, max, 0.8, &mut totals);
        let exact: f64 = v.iter().map(|&x| (f64::from(x - max) / 0.8).exp()).sum();
        assert_eq!(totals.len(), 3);
        assert!((totals.iter().sum::<f64>() / exact - 1.0).abs() < 1e-5);
    }

    #[test]
    fn wide_and_portable_scans_agree() {
        let mut v = values(CHUNK + 91);
        v[17] = f32::NEG_INFINITY;
        let max = largest(&v).unwrap();
        let (mut peaks, mut portable_peaks) = (Vec::new(), Vec::new());
        assert_eq!(block_peaks(&v, &mut peaks), Some(max));
        assert_eq!(block_peaks_portable(&v, &mut portable_peaks), Some(max));
        assert_eq!(peaks, portable_peaks);
        for cutoff in [f32::NEG_INFINITY, -4.0, 12.0, max] {
            let (mut wide, mut portable) = (Vec::new(), Vec::new());
            gather_at_least(&v, &peaks, cutoff, &mut wide);
            gather_portable(&v, &peaks, cutoff, &mut portable);
            assert_eq!(wide, portable);
        }
        let (mut wide, mut portable) = (Vec::new(), Vec::new());
        chunk_weights(&v, max, 0.9, &mut wide);
        chunk_weights_portable(&v, max, 0.9, &mut portable);
        for (a, b) in wide.iter().zip(&portable) {
            assert!((a / b - 1.0).abs() < 1e-5, "{a} against {b}");
        }
    }

    #[test]
    fn gathering_keeps_token_order_and_every_match() {
        let v = values(333);
        let (mut peaks, mut got) = (Vec::new(), Vec::new());
        block_peaks(&v, &mut peaks);
        gather_at_least(&v, &peaks, 3.0, &mut got);
        let expected: Vec<(u32, f32)> =
            v.iter().enumerate().filter(|(_, x)| **x >= 3.0).map(|(i, &x)| (i as u32, x)).collect();
        assert!(!expected.is_empty());
        assert_eq!(got, expected);
    }
}
