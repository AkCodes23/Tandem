const LANES: usize = 8;
const STRIPE_BYTES: usize = LANES * 8;
const MULTIPLIER: u64 = 0x9E37_79B1_85EB_CA87;
const FINISH: u64 = 0xC2B2_AE3D_27D4_EB4F;

#[derive(Debug, Clone)]
pub struct Checksum {
    lanes: [u64; LANES],
    len: u64,
}

impl Default for Checksum {
    fn default() -> Self {
        Self { lanes: std::array::from_fn(|lane| FINISH.wrapping_mul(lane as u64 + 1)), len: 0 }
    }
}

impl Checksum {
    pub fn of(bytes: &[u8]) -> u64 {
        let mut sum = Self::default();
        sum.update(bytes);
        sum.finish()
    }

    pub fn update(&mut self, bytes: &[u8]) {
        let (stripes, tail) = bytes.as_chunks::<STRIPE_BYTES>();
        let mut lanes = self.lanes;
        for stripe in stripes {
            absorb(&mut lanes, stripe);
        }
        if !tail.is_empty() {
            let mut last = [0u8; STRIPE_BYTES];
            last[..tail.len()].copy_from_slice(tail);
            absorb(&mut lanes, &last);
        }
        self.lanes = lanes;
        self.len = mix(self.len, bytes.len() as u64);
    }

    pub fn finish(&self) -> u64 {
        let folded = self.lanes.iter().fold(self.len, |hash, &lane| mix(hash, lane));
        (folded ^ (folded >> 32)).wrapping_mul(FINISH)
    }
}

fn mix(hash: u64, word: u64) -> u64 {
    let mixed = (hash ^ word).wrapping_mul(MULTIPLIER);
    mixed ^ (mixed >> 29)
}

#[inline(always)]
fn absorb(lanes: &mut [u64; LANES], stripe: &[u8; STRIPE_BYTES]) {
    let (words, _) = stripe.as_chunks::<8>();
    for (lane, word) in lanes.iter_mut().zip(words) {
        *lane = (*lane ^ u64::from_le_bytes(*word)).rotate_left(29).wrapping_mul(MULTIPLIER);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(len: usize) -> Vec<u8> {
        (0..len as u64).map(|i| (i.wrapping_mul(MULTIPLIER) >> 51) as u8).collect()
    }

    #[test]
    fn every_single_bit_flip_changes_the_checksum() {
        let bytes = sample(200);
        let clean = Checksum::of(&bytes);
        for bit in 0..bytes.len() * 8 {
            let mut damaged = bytes.clone();
            damaged[bit / 8] ^= 1 << (bit % 8);
            assert_ne!(Checksum::of(&damaged), clean, "bit {bit}");
        }
    }

    #[test]
    fn swapped_stripes_lost_tails_and_added_zeros_are_noticed() {
        let bytes = sample(4 * STRIPE_BYTES + 5);
        let clean = Checksum::of(&bytes);
        let mut swapped = bytes.clone();
        swapped[..2 * STRIPE_BYTES].rotate_left(STRIPE_BYTES);
        let mut padded = bytes.clone();
        padded.push(0);

        assert_ne!(Checksum::of(&swapped), clean);
        assert_ne!(Checksum::of(&bytes[..bytes.len() - 1]), clean);
        assert_ne!(Checksum::of(&padded), clean);
        assert_ne!(Checksum::of(&[]), Checksum::of(&[0]));
        assert_eq!(Checksum::of(&bytes), clean);
    }
}
