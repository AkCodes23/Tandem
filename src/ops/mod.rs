pub mod dflash;
pub mod packed;
pub mod gpu;

use crate::error::{Result, TandemError};

pub use packed::{PackedOps, PackedWeight, packed_acts_bytes, packed_weight_bytes};
pub use gpu::{ATTENTION_PTX, AttentionOps, AttentionTile, FUSED_OPS_PTX, FusedOps, GpuOps, HeadKvOut, HeadProjection, HeadShape, KvTables, Reach, Rope, RowBuffer, OPS_PTX, QUANT_GEMV_PTX};

pub const QK5_0: u32 = 32;
pub const QK8_0: u32 = 32;
pub const QK8_1: u32 = 32;
pub const QK_K: u32 = 256;

pub const Q5_0_BLOCK_BYTES: usize = 22;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q8_1_BLOCK_BYTES: usize = 36;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q6_K_BLOCK_BYTES: usize = 210;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    NeoX,
    Interleaved,
}

impl RopeLayout {
    pub const fn as_flag(self) -> u32 {
        match self {
            Self::NeoX => 0,
            Self::Interleaved => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantWeightKind {
    F16,
    Q5_0,
    Q8_0,
    Q4K,
    Q6K,
}

impl QuantWeightKind {
    pub const fn block_elements(self) -> u32 {
        match self {
            Self::F16 => 1,
            Self::Q5_0 | Self::Q8_0 => QK8_0,
            Self::Q4K | Self::Q6K => QK_K,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::Q5_0 => Q5_0_BLOCK_BYTES,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
            Self::Q4K => Q4_K_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
        }
    }

    pub fn row_bytes(self, in_dim: u32) -> Result<usize> {
        let blk_elems = self.block_elements();
        if in_dim == 0 || in_dim % blk_elems != 0 {
            return Err(TandemError::invalid_input(
                "QuantWeightKind::row_bytes",
                format!(
                    "in_dim={in_dim} must be a positive multiple of {blk_elems} for {self:?}"
                ),
            ));
        }
        let blocks = (in_dim / blk_elems) as usize;
        blocks.checked_mul(self.block_bytes()).ok_or_else(|| {
            TandemError::invalid_input("QuantWeightKind::row_bytes", "row byte size overflow")
        })
    }
}

pub fn q8_1_buffer_bytes(k: u32) -> Result<usize> {
    if k == 0 {
        return Err(TandemError::invalid_input(
            "q8_1_buffer_bytes",
            "k must be greater than 0",
        ));
    }
    let blocks = k.div_ceil(QK8_1) as usize;
    blocks.checked_mul(Q8_1_BLOCK_BYTES).ok_or_else(|| {
        TandemError::invalid_input("q8_1_buffer_bytes", "Q8_1 buffer byte size overflow")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_quant_block_row_bytes() {
        assert_eq!(QuantWeightKind::Q5_0.row_bytes(256).unwrap(), 8 * 22);
        assert_eq!(QuantWeightKind::Q8_0.row_bytes(256).unwrap(), 8 * 34);
        assert_eq!(QuantWeightKind::Q4K.row_bytes(512).unwrap(), 2 * 144);
        assert_eq!(QuantWeightKind::Q6K.row_bytes(512).unwrap(), 2 * 210);
        assert_eq!(q8_1_buffer_bytes(256).unwrap(), 8 * 36);
        assert_eq!(q8_1_buffer_bytes(33).unwrap(), 2 * 36);

        assert!(QuantWeightKind::Q4K.row_bytes(128).is_err());
        assert!(QuantWeightKind::Q8_0.row_bytes(30).is_err());
        assert!(q8_1_buffer_bytes(0).is_err());
    }
}
