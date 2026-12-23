use crate::io::ReadBuffer;
use crate::memory::{PinnedSlot, PinnedSlots};

pub trait BufferPool {
    type Buffer: ReadBuffer + 'static;

    fn take(&mut self) -> Option<Self::Buffer>;
    fn give_back(&mut self, buffer: Self::Buffer);
    fn lent(&self) -> usize;
    fn slot_count(&self) -> usize;
}

impl BufferPool for PinnedSlots {
    type Buffer = PinnedSlot;

    fn take(&mut self) -> Option<PinnedSlot> {
        PinnedSlots::take(self)
    }

    fn give_back(&mut self, buffer: PinnedSlot) {
        PinnedSlots::give_back(self, buffer);
    }

    fn lent(&self) -> usize {
        PinnedSlots::lent(self)
    }

    fn slot_count(&self) -> usize {
        PinnedSlots::slot_count(self)
    }
}
