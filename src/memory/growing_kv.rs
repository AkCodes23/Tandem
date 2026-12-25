use std::fmt;

use crate::cuda::address_range::{AddressRange, PIECE_BYTES};
use crate::cuda::{CudaContext, DevicePtr};
use crate::error::{Result, TandemError};
use crate::kv_cache::{BlockMemory, KV_BLOCK_SIZE};
use crate::memory::own_thread::OwnThread;

const CONTEXT: &str = "GrowingKv";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPlanes {
    pub count: usize,
    pub stride_bytes: usize,
    pub block_bytes: usize,
}

impl KvPlanes {
    fn pieces(self, blocks: usize) -> impl Iterator<Item = usize> {
        let mut unseen = 0;
        (0..self.count).filter(move |_| blocks > 0).flat_map(move |plane| {
            let start = plane * self.stride_bytes;
            let end = (start + blocks * self.block_bytes).div_ceil(PIECE_BYTES);
            let first = unseen.max(start / PIECE_BYTES);
            unseen = unseen.max(end);
            first..end
        })
    }

    pub fn mapped_bytes(self, blocks: usize) -> usize {
        self.pieces(blocks).count() * PIECE_BYTES
    }

    fn blocks_in_the_same_pieces(self, blocks: usize, most_blocks: usize) -> usize {
        let mapped = self.mapped_bytes(blocks);
        let (mut same, mut more) = (blocks, most_blocks + 1);
        while more - same > 1 {
            let middle = same + (more - same) / 2;
            if self.mapped_bytes(middle) == mapped { same = middle } else { more = middle }
        }
        same
    }
}

pub struct GrowingKv {
    range: OwnThread<AddressRange>,
    planes: KvPlanes,
    most_blocks: usize,
    ready_blocks: usize,
}

trait PieceMapper {
    fn is_mapped(&self, index: usize) -> bool;
    fn map_piece(&mut self, index: usize) -> Result<()>;
    fn unmap_piece(&mut self, index: usize) -> Result<()>;
}

impl PieceMapper for AddressRange {
    fn is_mapped(&self, index: usize) -> bool {
        self.is_mapped(index)
    }

    fn map_piece(&mut self, index: usize) -> Result<()> {
        self.map_piece(index)
    }

    fn unmap_piece(&mut self, index: usize) -> Result<()> {
        self.unmap_piece(index)
    }
}

fn map_pieces_atomic(
    mapper: &mut impl PieceMapper,
    pieces: impl IntoIterator<Item = usize>,
) -> Result<()> {
    let mut newly_mapped: Vec<usize> = Vec::new();
    for piece in pieces {
        let was_mapped = mapper.is_mapped(piece);
        if let Err(err) = mapper.map_piece(piece) {
            for mapped in newly_mapped.into_iter().rev() {
                if let Err(rollback_err) = mapper.unmap_piece(mapped) {
                    eprintln!("warning: failed to roll back KV piece {mapped}: {rollback_err}");
                }
            }
            return Err(err);
        }
        if !was_mapped {
            newly_mapped.push(piece);
        }
    }
    Ok(())
}

impl GrowingKv {
    pub fn reserve(ctx: &CudaContext, planes: KvPlanes, first_blocks: usize, most_blocks: usize) -> Result<Self> {
        if most_blocks == 0 || most_blocks * planes.block_bytes > planes.stride_bytes {
            return Err(TandemError::invalid_input(CONTEXT, format!("{most_blocks} blocks do not fit {planes:?}")));
        }
        let range = AddressRange::reserve(ctx, planes.count * planes.stride_bytes)?;
        let mut kv = Self { range: OwnThread::new(range), planes, most_blocks, ready_blocks: 0 };
        kv.map(first_blocks.clamp(1, most_blocks))?;
        Ok(kv)
    }

    pub fn plane(&self, index: usize) -> DevicePtr {
        self.range.get().ptr().byte_add(index * self.planes.stride_bytes)
    }

    fn map(&mut self, blocks: usize) -> Result<()> {
        if blocks > self.most_blocks {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("{blocks} K/V blocks were asked for, but only {} fit the GPU", self.most_blocks),
            ));
        }
        let ready_after = self.planes.blocks_in_the_same_pieces(blocks, self.most_blocks);
        map_pieces_atomic(self.range.get_mut(), self.planes.pieces(ready_after))?;
        self.ready_blocks = ready_after;
        Ok(())
    }

    fn explain(&self, error: TandemError) -> String {
        let TandemError::OutOfVram { .. } = error else { return error.to_string() };
        format!(
            "the cache holds {} tokens and cannot grow, because other programs took the GPU memory it was planned to \
             use. Close them and ask again, or start with a smaller --ctx",
            self.ready_blocks * KV_BLOCK_SIZE
        )
    }
}

impl fmt::Debug for GrowingKv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { planes, most_blocks, ready_blocks, .. } = self;
        write!(f, "GrowingKv {{ {ready_blocks} of {most_blocks} blocks in {planes:?} }}")
    }
}

impl BlockMemory for GrowingKv {
    fn mapped_bytes(&self) -> usize {
        self.range.get().mapped_bytes()
    }

    fn ready_blocks(&self) -> usize {
        self.ready_blocks
    }

    fn hold(&mut self, blocks: usize) -> std::result::Result<(), String> {
        if blocks <= self.ready_blocks {
            return Ok(());
        }
        self.map(blocks).map_err(|error| self.explain(error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::{DeviceOrdinal, lock_gpu_for_tests};

    const QWEN3_8B: KvPlanes = KvPlanes { count: 72, stride_bytes: 2048 * 17_408, block_bytes: 17_408 };
    const SMALL: KvPlanes = KvPlanes { count: 5, stride_bytes: 3 * PIECE_BYTES / 2, block_bytes: PIECE_BYTES / 4 };

    #[test]
    fn planes_that_start_on_a_piece_grow_by_one_piece_each() {
        assert_eq!(QWEN3_8B.mapped_bytes(0), 0);
        assert_eq!(QWEN3_8B.mapped_bytes(1), 72 * PIECE_BYTES);
        assert_eq!(QWEN3_8B.mapped_bytes(120), 72 * PIECE_BYTES);
        assert_eq!(QWEN3_8B.mapped_bytes(121), 2 * 72 * PIECE_BYTES);
        assert_eq!(QWEN3_8B.mapped_bytes(2048), 72 * QWEN3_8B.stride_bytes);
        assert_eq!(QWEN3_8B.blocks_in_the_same_pieces(1, 2048), 120);
        assert_eq!(QWEN3_8B.blocks_in_the_same_pieces(121, 2048), 240);
        assert_eq!(QWEN3_8B.blocks_in_the_same_pieces(121, 200), 200);
        assert_eq!(QWEN3_8B.blocks_in_the_same_pieces(2048, 2048), 2048);
    }

    #[test]
    fn a_piece_that_two_planes_share_is_counted_once() {
        let pieces = |blocks| SMALL.pieces(blocks).collect::<Vec<_>>();
        assert_eq!(pieces(1), [0, 1, 3, 4, 6]);
        assert_eq!(pieces(4), [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(pieces(6), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(SMALL.mapped_bytes(6), (5 * SMALL.stride_bytes).next_multiple_of(PIECE_BYTES));
    }

    #[test]
    fn memory_is_mapped_when_a_block_is_first_held_and_addresses_stay() {
        let _gpu = lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
        let planes = KvPlanes { count: 4, stride_bytes: 3 * PIECE_BYTES, block_bytes: PIECE_BYTES / 8 };
        let mut kv = GrowingKv::reserve(&ctx, planes, 1, 20).expect("reserve");
        let addresses: Vec<DevicePtr> = (0..4).map(|plane| kv.plane(plane)).collect();
        let steps = [(1, 8, 4), (8, 8, 4), (9, 16, 8), (3, 16, 8), (17, 20, 12), (20, 20, 12)];
        for (blocks, ready, pieces) in steps {
            kv.hold(blocks).expect("grow");
            assert_eq!((kv.ready_blocks(), kv.mapped_bytes()), (ready, pieces * PIECE_BYTES), "{blocks} blocks");
        }
        assert!(kv.hold(21).expect_err("past the plan").contains("only 20 fit"));
        assert_eq!(kv.mapped_bytes(), planes.mapped_bytes(20));
        assert_eq!((0..4).map(|plane| kv.plane(plane)).collect::<Vec<_>>(), addresses);
        assert!(GrowingKv::reserve(&ctx, planes, 1, 25).is_err());
        assert!(GrowingKv::reserve(&ctx, planes, 1, 0).is_err());
    }

    #[test]
    fn the_first_blocks_are_ready_at_once() {
        let _gpu = lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
        let planes = KvPlanes { count: 4, stride_bytes: 3 * PIECE_BYTES, block_bytes: PIECE_BYTES / 8 };
        for (first, ready) in [(0, 8), (1, 8), (9, 16), (20, 20), (99, 20)] {
            assert_eq!(GrowingKv::reserve(&ctx, planes, first, 20).expect("reserve").ready_blocks(), ready);
        }
    }

    #[test]
    fn a_growth_step_that_fails_half_way_keeps_the_old_size_and_can_be_repeated() {
        let _gpu = lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
        let planes = KvPlanes { count: 4, stride_bytes: 3 * PIECE_BYTES, block_bytes: PIECE_BYTES / 8 };
        let mut kv = GrowingKv::reserve(&ctx, planes, 1, 20).expect("reserve");
        kv.range.get_mut().fail_after(2);
        let reason = kv.hold(9).expect_err("must fail");
        assert!(reason.contains("holds 128 tokens and cannot grow") && reason.contains("--ctx"), "{reason}");
        assert_eq!((kv.ready_blocks(), kv.mapped_bytes()), (8, 4 * PIECE_BYTES));
        assert!(kv.hold(8).is_ok(), "blocks that are ready stay usable");
        kv.hold(9).expect("the second try maps the rest");
        assert_eq!((kv.ready_blocks(), kv.mapped_bytes()), (16, 8 * PIECE_BYTES));
    }

    struct FakeMapper {
        mapped: std::collections::BTreeSet<usize>,
        fail_on: Option<usize>,
    }

    impl PieceMapper for FakeMapper {
        fn is_mapped(&self, index: usize) -> bool {
            self.mapped.contains(&index)
        }

        fn map_piece(&mut self, index: usize) -> Result<()> {
            if self.fail_on == Some(index) {
                return Err(TandemError::OutOfVram {
                    requested_bytes: PIECE_BYTES,
                    available_bytes: 0,
                });
            }
            self.mapped.insert(index);
            Ok(())
        }

        fn unmap_piece(&mut self, index: usize) -> Result<()> {
            self.mapped.remove(&index);
            Ok(())
        }
    }

    #[test]
    fn mid_loop_oom_rolls_back_all_newly_mapped_pieces_without_touching_existing_ones() {
        let mut mapper = FakeMapper {
            mapped: [0, 3].into_iter().collect(),
            fail_on: Some(4),
        };
        let err = map_pieces_atomic(&mut mapper, [0, 1, 3, 4, 5]).expect_err("mid-loop OOM");
        assert!(matches!(err, TandemError::OutOfVram { .. }));
        assert_eq!(mapper.mapped, [0, 3].into_iter().collect());
    }
}
