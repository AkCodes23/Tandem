use crate::cuda::{CudaContext, CudaEvent, CudaStream};
use crate::error::{Result, TandemError};
use crate::memory::{PinnedRingPool, VramArena};

pub(super) struct UploadRing {
    stream: CudaStream,
    pinned: PinnedRingPool,
    copied: Vec<CudaEvent>,
    pending: Vec<bool>,
    next: usize,
}

impl UploadRing {
    pub fn new(ctx: &CudaContext, pinned: PinnedRingPool) -> Result<Self> {
        let copied = (0..pinned.slot_count()).map(|_| ctx.create_event()).collect::<Result<Vec<_>>>()?;
        Ok(Self { stream: ctx.create_stream()?, pending: vec![false; copied.len()], copied, pinned, next: 0 })
    }

    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    pub fn chunk_bytes(&self) -> usize {
        self.pinned.chunk_size_bytes()
    }

    pub fn next_slot(&self) -> usize {
        self.next
    }

    pub fn copied(&self, slot: usize) -> &CudaEvent {
        &self.copied[slot]
    }

    pub fn send(
        &mut self,
        ctx: &CudaContext,
        arena: &mut VramArena,
        arena_offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        if len > self.chunk_bytes() {
            return Err(TandemError::invalid_input(
                "UploadRing::send",
                format!("{len} bytes do not fit a {}-byte chunk", self.chunk_bytes()),
            ));
        }
        let slot = self.next;
        self.next = (slot + 1) % self.copied.len();
        if self.pending[slot] {
            self.copied[slot].synchronize()?;
            self.pending[slot] = false;
        }
        let start = slot * self.chunk_bytes();
        fill(&mut self.pinned.as_mut_slice()[start..start + len])?;
        let staged = &self.pinned.as_slice()[start..start + len];
        // SAFETY: `staged` lives in pinned slot `slot`, which is reused only after its event fires
        // and freed only after `drop` synchronizes the stream.
        unsafe { arena.copy_from_host_async_at(ctx, arena_offset, staged, &self.stream)? };
        self.copied[slot].record(&self.stream)?;
        self.pending[slot] = true;
        Ok(())
    }
}

impl Drop for UploadRing {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}
