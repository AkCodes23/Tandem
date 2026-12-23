use std::mem::ManuallyDrop;
use std::ops::Range;
use std::ptr::NonNull;

use crate::cuda::{CudaContext, PinnedHostBuffer};
use crate::error::{Result, TandemError};
use crate::memory::budget::{DEFAULT_PINNED_POOL_BYTES, MAX_EXPERIMENTAL_PINNED_POOL_BYTES};

/// Default chunk size for bounded pinned staging: 32 MiB.
pub const DEFAULT_STAGING_CHUNK_BYTES: usize = 32 * 1024 * 1024;

/// Smallest usable pinned staging ring: two chunks, so one uploads while the next fills.
pub const MIN_STAGING_RING_BYTES: usize = 2 * DEFAULT_STAGING_CHUNK_BYTES;

/// Largest pinned staging ring that leaves `free_floor_bytes` of host RAM free.
///
/// Pinned pages are locked physical RAM, so they come straight out of the free pool and must be
/// counted against the floor even when every layer runs on the GPU. The result is a whole number
/// of chunks, at most `cap_bytes`. It is never below `MIN_STAGING_RING_BYTES`.
/// The runtime reserve is not subtracted here: `HostRamBudget::compute` already applies it.
pub fn plan_staging_ring_bytes(
    available_physical_bytes: usize,
    free_floor_bytes: usize,
    chunk_size_bytes: usize,
    cap_bytes: usize,
) -> Result<usize> {
    const CONTEXT: &str = "plan_staging_ring_bytes";
    if chunk_size_bytes == 0 {
        return Err(TandemError::invalid_input(
            CONTEXT,
            "chunk_size_bytes must be greater than 0",
        ));
    }
    let headroom = available_physical_bytes.saturating_sub(free_floor_bytes);
    let chunks = (headroom / chunk_size_bytes).min(cap_bytes / chunk_size_bytes);
    let ring_bytes = chunks * chunk_size_bytes;

    Ok(ring_bytes.max(MIN_STAGING_RING_BYTES))
}

/// Validates a requested pinned pool size against the active cap (128 MiB default,
/// or 512 MiB only when `allow_experimental_cap` is explicitly enabled).
pub fn validate_pinned_cap(requested_bytes: usize, allow_experimental_cap: bool) -> Result<usize> {
    if requested_bytes == 0 {
        return Err(TandemError::invalid_input(
            "validate_pinned_cap",
            "pinned pool size must be greater than 0 bytes",
        ));
    }
    let active_cap = if allow_experimental_cap {
        MAX_EXPERIMENTAL_PINNED_POOL_BYTES
    } else {
        DEFAULT_PINNED_POOL_BYTES
    };
    if requested_bytes > active_cap {
        return Err(TandemError::invalid_input(
            "validate_pinned_cap",
            format!(
                "requested pinned pool ({requested_bytes} bytes) exceeds {} cap ({active_cap} bytes)",
                if allow_experimental_cap {
                    "experimental 512 MiB"
                } else {
                    "default 128 MiB"
                }
            ),
        ));
    }
    Ok(active_cap)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PinnedPoolStats {
    pub capacity_bytes: usize,
    pub cap_bytes: usize,
    pub chunk_size_bytes: usize,
    pub slot_count: usize,
    pub bytes_staged_total: u64,
    pub chunks_staged_total: u64,
    pub experimental_cap_enabled: bool,
}

#[derive(Clone, Debug)]
pub struct ChunkRangeIter {
    total_bytes: usize,
    chunk_size: usize,
    offset: usize,
}

impl Iterator for ChunkRangeIter {
    type Item = Range<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.total_bytes {
            return None;
        }
        let start = self.offset;
        let end = start.saturating_add(self.chunk_size).min(self.total_bytes);
        self.offset = end;
        Some(start..end)
    }
}

/// Bounded pinned-host staging ring wrapping ONE `PinnedHostBuffer`.
///
/// Enforces the 128 MiB default cap unless `experimental_max` is explicitly
/// enabled up to 512 MiB. Provides rotating chunk slots (32 MiB default chunks) and byte accounting.
pub struct PinnedRingPool {
    buffer: PinnedHostBuffer,
    cap_bytes: usize,
    chunk_size_bytes: usize,
    slot_count: usize,
    next_slot: usize,
    bytes_staged_total: u64,
    chunks_staged_total: u64,
    experimental_cap_enabled: bool,
}

impl PinnedRingPool {
    /// Creates a pinned ring pool under the default 128 MiB cap with 32 MiB default chunk sizing.
    pub fn new(ctx: &CudaContext, capacity_bytes: usize) -> Result<Self> {
        let chunk_size = DEFAULT_STAGING_CHUNK_BYTES.min(capacity_bytes.max(1));
        Self::with_config(ctx, capacity_bytes, chunk_size, false)
    }

    /// Creates a pinned ring pool with explicit chunk sizing and opt-in experimental 512 MiB ceiling.
    pub fn with_config(
        ctx: &CudaContext,
        capacity_bytes: usize,
        chunk_size_bytes: usize,
        allow_experimental_cap: bool,
    ) -> Result<Self> {
        let cap_bytes = validate_pinned_cap(capacity_bytes, allow_experimental_cap)?;
        if chunk_size_bytes == 0 {
            return Err(TandemError::invalid_input(
                "PinnedRingPool::with_config",
                "chunk_size_bytes must be greater than 0",
            ));
        }
        if chunk_size_bytes > capacity_bytes {
            return Err(TandemError::invalid_input(
                "PinnedRingPool::with_config",
                format!(
                    "chunk_size_bytes ({chunk_size_bytes}) cannot exceed pool capacity ({capacity_bytes})"
                ),
            ));
        }

        let buffer = ctx.alloc_pinned(capacity_bytes)?;
        let slot_count = capacity_bytes / chunk_size_bytes;

        Ok(Self {
            buffer,
            cap_bytes,
            chunk_size_bytes,
            slot_count,
            next_slot: 0,
            bytes_staged_total: 0,
            chunks_staged_total: 0,
            experimental_cap_enabled: allow_experimental_cap,
        })
    }

    pub fn capacity_bytes(&self) -> usize {
        self.buffer.len_bytes()
    }

    pub fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }

    pub fn chunk_size_bytes(&self) -> usize {
        self.chunk_size_bytes
    }

    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    pub fn stats(&self) -> PinnedPoolStats {
        PinnedPoolStats {
            capacity_bytes: self.buffer.len_bytes(),
            cap_bytes: self.cap_bytes,
            chunk_size_bytes: self.chunk_size_bytes,
            slot_count: self.slot_count,
            bytes_staged_total: self.bytes_staged_total,
            chunks_staged_total: self.chunks_staged_total,
            experimental_cap_enabled: self.experimental_cap_enabled,
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        self.buffer.as_slice()
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buffer.as_mut_slice()
    }

    /// Returns the next writable ring slot of length `chunk_size_bytes` and advances the ring cursor.
    pub fn acquire_slot_mut(&mut self) -> &mut [u8] {
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % self.slot_count;
        let start = slot * self.chunk_size_bytes;
        let end = start + self.chunk_size_bytes;
        &mut self.buffer.as_mut_slice()[start..end]
    }

    /// Copies `src` into the next ring slot and returns the staged pinned slice ready for DMA.
    pub fn stage_slice(&mut self, src: &[u8]) -> Result<&[u8]> {
        if src.len() > self.chunk_size_bytes {
            return Err(TandemError::invalid_input(
                "PinnedRingPool::stage_slice",
                format!(
                    "slice length ({} bytes) exceeds chunk slot size ({} bytes)",
                    src.len(),
                    self.chunk_size_bytes
                ),
            ));
        }
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % self.slot_count;
        let start = slot * self.chunk_size_bytes;
        let end = start + src.len();
        self.buffer.as_mut_slice()[start..end].copy_from_slice(src);
        self.bytes_staged_total = self.bytes_staged_total.saturating_add(src.len() as u64);
        self.chunks_staged_total = self.chunks_staged_total.saturating_add(1);
        Ok(&self.buffer.as_slice()[start..end])
    }

    /// Produces a standard `Iterator` of chunk byte ranges covering `0..total_bytes`.
    pub fn chunk_ranges(&self, total_bytes: usize) -> ChunkRangeIter {
        ChunkRangeIter {
            total_bytes,
            chunk_size: self.chunk_size_bytes,
            offset: 0,
        }
    }

    /// Creates a lending cursor that stages `src` chunk-by-chunk into rotating pinned ring slots.
    pub fn stage_chunks<'a>(&'a mut self, src: &'a [u8]) -> PinnedStagingCursor<'a> {
        PinnedStagingCursor {
            pool: self,
            src,
            offset: 0,
        }
    }

    /// Stages `src` in bounded chunks, invoking `on_chunk(src_byte_offset, pinned_slice)` for each chunk.
    pub fn stage_chunks_with<F>(&mut self, src: &[u8], mut on_chunk: F) -> Result<usize>
    where
        F: FnMut(usize, &[u8]) -> Result<()>,
    {
        let mut cursor = self.stage_chunks(src);
        let mut count = 0usize;
        while let Some((offset, chunk)) = cursor.next_chunk() {
            on_chunk(offset, chunk)?;
            count += 1;
        }
        Ok(count)
    }
}

pub struct PinnedStagingCursor<'a> {
    pool: &'a mut PinnedRingPool,
    src: &'a [u8],
    offset: usize,
}

impl<'a> PinnedStagingCursor<'a> {
    /// Stages the next chunk into the ring pool and returns `(source_byte_offset, pinned_bytes)`.
    pub fn next_chunk(&mut self) -> Option<(usize, &[u8])> {
        if self.offset >= self.src.len() {
            return None;
        }
        let start = self.offset;
        let end = start
            .saturating_add(self.pool.chunk_size_bytes)
            .min(self.src.len());
        self.offset = end;

        let slice = &self.src[start..end];
        let slot = self.pool.next_slot;
        self.pool.next_slot = (self.pool.next_slot + 1) % self.pool.slot_count;
        let dst_start = slot * self.pool.chunk_size_bytes;
        let dst_end = dst_start + slice.len();
        self.pool.buffer.as_mut_slice()[dst_start..dst_end].copy_from_slice(slice);
        self.pool.bytes_staged_total = self
            .pool
            .bytes_staged_total
            .saturating_add(slice.len() as u64);
        self.pool.chunks_staged_total = self.pool.chunks_staged_total.saturating_add(1);
        Some((start, &self.pool.buffer.as_slice()[dst_start..dst_end]))
    }
}

pub struct PinnedSlot {
    ptr: NonNull<u8>,
    len: usize,
    index: usize,
}

// SAFETY: a slot is the only handle to its bytes, and `PinnedSlots` never frees memory that is lent out.
unsafe impl Send for PinnedSlot {}

impl PinnedSlot {
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: the slot owns `len` initialized bytes that stay allocated while it exists.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the slot owns `len` initialized bytes, and `&mut self` makes the borrow unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

pub struct PinnedSlots {
    buffer: ManuallyDrop<PinnedHostBuffer>,
    free: Vec<PinnedSlot>,
    slot_bytes: usize,
    slot_count: usize,
}

impl PinnedSlots {
    pub fn new(ctx: &CudaContext, slot_count: usize, slot_bytes: usize) -> Result<Self> {
        let capacity = slot_count.checked_mul(slot_bytes).ok_or_else(|| {
            TandemError::invalid_input("PinnedSlots::new", "pinned slot size overflow")
        })?;
        validate_pinned_cap(capacity, false)?;
        let mut buffer = ctx.alloc_pinned(capacity)?;
        let base = buffer.as_mut_ptr();
        let free = (0..slot_count)
            .rev()
            .filter_map(|index| {
                let ptr = NonNull::new(base.wrapping_add(index * slot_bytes))?;
                Some(PinnedSlot { ptr, len: slot_bytes, index })
            })
            .collect();
        Ok(Self { buffer: ManuallyDrop::new(buffer), free, slot_bytes, slot_count })
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    pub fn lent(&self) -> usize {
        self.slot_count - self.free.len()
    }

    pub fn take(&mut self) -> Option<PinnedSlot> {
        self.free.pop()
    }

    pub fn give_back(&mut self, slot: PinnedSlot) {
        let home = self.buffer.as_ptr().wrapping_add(slot.index * self.slot_bytes);
        assert!(std::ptr::eq(home, slot.ptr.as_ptr()), "slot {} belongs to another pool", slot.index);
        self.free.push(slot);
    }
}

impl Drop for PinnedSlots {
    fn drop(&mut self) {
        if self.lent() == 0 {
            // SAFETY: every slot is back, so nothing else points into the buffer, and it drops once.
            unsafe { ManuallyDrop::drop(&mut self.buffer) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::DeviceOrdinal;

    #[test]
    fn enforces_128_mib_default_cap_and_512_mib_experimental_cap() {
        assert_eq!(
            validate_pinned_cap(DEFAULT_PINNED_POOL_BYTES, false).unwrap(),
            DEFAULT_PINNED_POOL_BYTES
        );
        assert!(matches!(
            validate_pinned_cap(DEFAULT_PINNED_POOL_BYTES + 1, false),
            Err(TandemError::InvalidInput { .. })
        ));
        assert_eq!(
            validate_pinned_cap(MAX_EXPERIMENTAL_PINNED_POOL_BYTES, true).unwrap(),
            MAX_EXPERIMENTAL_PINNED_POOL_BYTES
        );
        assert!(matches!(
            validate_pinned_cap(MAX_EXPERIMENTAL_PINNED_POOL_BYTES + 1, true),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            validate_pinned_cap(0, false),
            Err(TandemError::InvalidInput { .. })
        ));
    }

    #[test]
    fn pool_rejects_over_cap_before_cuda_alloc_and_stages_chunks() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context must initialize");

        // Exceeding 128 MiB default cap fails immediately without allocating pinned RAM.
        assert!(matches!(
            PinnedRingPool::new(&ctx, DEFAULT_PINNED_POOL_BYTES + 4096),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            PinnedRingPool::with_config(&ctx, MAX_EXPERIMENTAL_PINNED_POOL_BYTES + 1, 4096, true),
            Err(TandemError::InvalidInput { .. })
        ));

        // Live 256 KiB pinned pool split into 4 x 64 KiB ring slots.
        let mut pool = PinnedRingPool::with_config(&ctx, 256 * 1024, 64 * 1024, false)
            .expect("256 KiB pinned pool must succeed");
        assert_eq!(pool.slot_count(), 4);
        assert_eq!(pool.cap_bytes(), DEFAULT_PINNED_POOL_BYTES);

        // Slice larger than chunk_size_bytes is rejected cleanly.
        let oversize = vec![0xABu8; 64 * 1024 + 1];
        assert!(matches!(
            pool.stage_slice(&oversize),
            Err(TandemError::InvalidInput { .. })
        ));

        // Chunked staging across 300 KiB wraps around the 4 ring slots cleanly.
        let payload: Vec<u8> = (0..(300 * 1024))
            .map(|i| ((i * 13 + 5) % 251) as u8)
            .collect();
        let ranges: Vec<Range<usize>> = pool.chunk_ranges(payload.len()).collect();
        assert_eq!(ranges.len(), 5);
        assert_eq!(ranges[4], (256 * 1024)..(300 * 1024));

        let mut reassembled = Vec::with_capacity(payload.len());
        let chunk_count = pool
            .stage_chunks_with(&payload, |offset, pinned_chunk| {
                assert_eq!(offset, reassembled.len());
                reassembled.extend_from_slice(pinned_chunk);
                Ok(())
            })
            .expect("chunked staging must succeed");
        assert_eq!(chunk_count, 5);
        assert_eq!(reassembled, payload);

        let stats = pool.stats();
        assert_eq!(stats.bytes_staged_total, payload.len() as u64);
        assert_eq!(stats.chunks_staged_total, 5);
        assert!(!stats.experimental_cap_enabled);
    }

    #[test]
    fn pinned_slots_are_lent_once_and_can_be_filled_on_another_thread() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context must initialize");
        assert!(PinnedSlots::new(&ctx, 3, DEFAULT_PINNED_POOL_BYTES / 2).is_err());
        let mut slots = PinnedSlots::new(&ctx, 2, 8192).expect("16 KiB of pinned slots");

        let mut first = slots.take().expect("first slot");
        let second = slots.take().expect("second slot");
        assert!(slots.take().is_none());
        assert_eq!((first.index(), second.index(), slots.lent()), (0, 1, 2));
        let first = std::thread::spawn(move || {
            first.as_mut_slice().fill(7);
            first
        })
        .join()
        .expect("filler thread");

        assert!(first.as_slice().iter().all(|&b| b == 7));
        assert!(second.as_slice().iter().all(|&b| b == 0));
        slots.give_back(first);
        slots.give_back(second);
        assert_eq!(slots.lent(), 0);
    }

    #[test]
    fn staging_ring_shrinks_to_the_host_ram_floor_but_never_below_the_minimum() {
        const GIB: usize = 1024 * 1024 * 1024;
        let plan = |available: usize| {
            plan_staging_ring_bytes(
                available,
                GIB,
                DEFAULT_STAGING_CHUNK_BYTES,
                DEFAULT_PINNED_POOL_BYTES,
            )
        };

        // Plenty of RAM: capped at the 128 MiB pool cap.
        assert_eq!(plan(8 * GIB).unwrap(), DEFAULT_PINNED_POOL_BYTES);

        assert_eq!(
            plan(GIB + 100 * 1024 * 1024).unwrap(),
            3 * DEFAULT_STAGING_CHUNK_BYTES
        );

        assert_eq!(plan(GIB + 48 * 1024 * 1024).unwrap(), MIN_STAGING_RING_BYTES);
        assert_eq!(plan(GIB / 2).unwrap(), MIN_STAGING_RING_BYTES);

        let available = GIB + 100 * 1024 * 1024;
        assert!(available - plan(available).unwrap() >= GIB);
    }
}
