use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;

use crate::cuda::{CudaContext, CudaEvent, CudaStream};
use crate::error::Result;
use crate::io::{Extent, FileSpan, Filled, ReadLanes, plan_extents, with_readers};
use crate::memory::{PinnedSlot, PinnedSlots, VramArena};
use crate::ops::{PackedOps, PackedWeight};

pub(super) const LOAD_SLOT_BYTES: usize = 4 * 1024 * 1024;
const LOAD_SLOTS: usize = 16;
const MIN_LOAD_SLOTS: usize = 4;
const READER_THREADS: usize = 8;

#[derive(Debug, Clone, Copy)]
pub(super) enum Destination {
    Arena(usize),
    Packed { weight: PackedWeight, first_row: usize, rows: usize },
}

#[derive(Debug, Clone, Copy)]
pub(super) struct WeightCopy {
    pub span: FileSpan,
    pub destination: Destination,
}

pub(super) fn copy_weights(
    ctx: &CudaContext,
    packer: &PackedOps,
    arena: &mut VramArena,
    path: &Path,
    mut copies: Vec<WeightCopy>,
    pinned_bytes: usize,
) -> Result<u64> {
    copies.sort_by_key(|copy| copy.span.offset);
    let spans: Vec<FileSpan> = copies.iter().map(|copy| copy.span).collect();
    let extents = plan_extents(&spans, LOAD_SLOT_BYTES)?;
    let slot_count = (pinned_bytes / LOAD_SLOT_BYTES).clamp(MIN_LOAD_SLOTS, LOAD_SLOTS);
    let mut sender = WeightSender {
        ctx,
        arena,
        packer,
        stream: ctx.create_stream()?,
        copied: (0..slot_count).map(|_| ctx.create_event()).collect::<Result<_>>()?,
        in_flight: VecDeque::with_capacity(slot_count),
        slots: PinnedSlots::new(ctx, slot_count, LOAD_SLOT_BYTES)?,
    };
    with_readers(path, &extents, READER_THREADS, |lanes| sender.run(&lanes, &extents, &copies))?;
    Ok(spans.iter().map(|span| span.len as u64).sum())
}

struct WeightSender<'a> {
    ctx: &'a CudaContext,
    arena: &'a mut VramArena,
    packer: &'a PackedOps,
    stream: CudaStream,
    copied: Vec<CudaEvent>,
    in_flight: VecDeque<PinnedSlot>,
    slots: PinnedSlots,
}

impl WeightSender<'_> {
    fn run(&mut self, lanes: &ReadLanes<PinnedSlot>, extents: &[Extent], copies: &[WeightCopy]) -> Result<()> {
        let sent = self.send_all(lanes, extents, copies);
        let drained = self.stream.synchronize();
        while let Some(slot) = self.in_flight.pop_front() {
            self.slots.give_back(slot);
        }
        sent.and(drained)
    }

    fn send_all(
        &mut self,
        lanes: &ReadLanes<PinnedSlot>,
        extents: &[Extent],
        copies: &[WeightCopy],
    ) -> Result<()> {
        let most_in_flight = self.slots.slot_count() / 2;
        let mut requested = 0;
        for _ in 0..extents.len() {
            requested = self.request_reads(lanes, requested..extents.len())?;
            self.send(lanes.next()?, extents, copies)?;
            while self.in_flight.len() > most_in_flight {
                self.reclaim_oldest()?;
            }
        }
        Ok(())
    }

    fn request_reads(&mut self, lanes: &ReadLanes<PinnedSlot>, waiting: Range<usize>) -> Result<usize> {
        for extent in waiting.clone() {
            let Some(slot) = self.slots.take() else {
                return Ok(extent);
            };
            lanes.request(extent, slot)?;
        }
        Ok(waiting.end)
    }

    fn reclaim_oldest(&mut self) -> Result<()> {
        let Some(slot) = self.in_flight.front() else {
            return Ok(());
        };
        self.copied[slot.index()].synchronize()?;
        if let Some(slot) = self.in_flight.pop_front() {
            self.slots.give_back(slot);
        }
        Ok(())
    }

    fn send(&mut self, filled: Filled<PinnedSlot>, extents: &[Extent], copies: &[WeightCopy]) -> Result<()> {
        let Filled { extent, buffer: slot, outcome } = filled;
        if let Err(err) = outcome {
            self.slots.give_back(slot);
            return Err(err);
        }
        let extent = &extents[extent];
        let index = slot.index();
        self.in_flight.push_back(slot);
        for copy in &copies[extent.spans.clone()] {
            let start = (copy.span.offset - extent.offset) as usize;
            self.copy(copy, start..start + copy.span.len)?;
        }
        self.copied[index].record(&self.stream)
    }

    fn copy(&mut self, copy: &WeightCopy, bytes: Range<usize>) -> Result<()> {
        let Some(slot) = self.in_flight.back() else {
            return Ok(());
        };
        let staging = self.arena.scratch_region();
        let arena_offset = match copy.destination {
            Destination::Arena(offset) => offset,
            Destination::Packed { .. } => staging.byte_offset,
        };
        let staged = &slot.as_slice()[bytes];
        // SAFETY: the slot stays in `in_flight`, untouched, until its event fires or `run` synchronizes.
        unsafe { self.arena.copy_from_host_async_at(self.ctx, arena_offset, staged, &self.stream)? };
        if let Destination::Packed { weight, first_row, rows } = copy.destination {
            self.packer.pack_rows(&self.stream, staging.ptr, &weight, first_row, rows)?;
        }
        Ok(())
    }
}
