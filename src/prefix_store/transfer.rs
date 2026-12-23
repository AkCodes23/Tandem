use std::ops::Range;

use crate::error::{Result, TandemError};
use crate::kv_cache::BlockId;

const CONTEXT: &str = "KvPlaneCopies";

pub trait KvBlockIo {
    fn block_bytes(&self) -> usize;
    fn copy_out(&mut self, window: SegmentWindow, blocks: &[BlockId], payload: &mut [u8]) -> Result<()>;
    fn copy_in(&mut self, window: SegmentWindow, blocks: &[BlockId], payload: &[u8]) -> Result<()>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentWindow {
    pub segment_blocks: usize,
    pub first: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneCopy {
    pub plane: usize,
    pub plane_bytes: Range<usize>,
    pub payload: Range<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct PlaneShape {
    pub planes: usize,
    pub block_bytes: usize,
    pub pool_blocks: usize,
}

impl PlaneShape {
    pub fn copies(
        &self,
        window: SegmentWindow,
        blocks: &[BlockId],
        payload_base: usize,
        payload_bytes: usize,
    ) -> Result<Vec<PlaneCopy>> {
        let past_end = window.first.checked_add(blocks.len()).is_none_or(|end| end > window.segment_blocks);
        let stray = blocks.iter().find(|block| block.0 as usize >= self.pool_blocks);
        let segment_plane = window.segment_blocks * self.block_bytes;
        if past_end || stray.is_some() || payload_base + self.planes * segment_plane > payload_bytes {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!(
                    "{} blocks at {window:?} with stray block {stray:?} do not fit {payload_bytes} payload bytes",
                    blocks.len()
                ),
            ));
        }
        let mut copies = Vec::new();
        for plane in 0..self.planes {
            let mut at = payload_base + plane * segment_plane + window.first * self.block_bytes;
            for run in blocks.chunk_by(|a, b| a.0 + 1 == b.0) {
                let start = run[0].0 as usize * self.block_bytes;
                let len = run.len() * self.block_bytes;
                copies.push(PlaneCopy { plane, plane_bytes: start..start + len, payload: at..at + len });
                at += len;
            }
        }
        Ok(copies)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: PlaneShape = PlaneShape { planes: 2, block_bytes: 10, pool_blocks: 100 };

    fn ids(list: &[u32]) -> Vec<BlockId> {
        list.iter().copied().map(BlockId).collect()
    }

    #[test]
    fn neighbouring_blocks_become_one_copy_per_plane() {
        let window = SegmentWindow { segment_blocks: 5, first: 1 };

        let copies = SHAPE.copies(window, &ids(&[7, 8, 3]), 1000, 1100).unwrap();

        let expected = [(0, 70..90, 1010..1030), (0, 30..40, 1030..1040), (1, 70..90, 1060..1080), (1, 30..40, 1080..1090)];
        let expected = expected.map(|(plane, plane_bytes, payload)| PlaneCopy { plane, plane_bytes, payload });
        assert_eq!(copies, expected);
    }

    #[test]
    fn copies_outside_the_segment_the_pool_or_the_payload_are_refused() {
        let window = |segment_blocks, first| SegmentWindow { segment_blocks, first };

        assert!(SHAPE.copies(window(2, 1), &ids(&[1, 2]), 0, 1000).is_err());
        assert!(SHAPE.copies(window(2, usize::MAX), &ids(&[1]), 0, 1000).is_err());
        assert!(SHAPE.copies(window(2, 0), &ids(&[100]), 0, 1000).is_err());
        assert!(SHAPE.copies(window(2, 0), &ids(&[1]), 0, 39).is_err());
        assert!(SHAPE.copies(window(2, 0), &ids(&[1]), 0, 40).is_ok());
    }
}
