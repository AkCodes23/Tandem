//! Captured CUDA graphs of multi-row passes. A pass launches hundreds of kernels, and on Windows
//! each launch costs CPU time, so replaying a graph saves over a millisecond per pass.

use crate::cuda::{CapturedGraph, CudaStream};
use crate::error::Result;
use crate::ops::Reach;

/// Each graph takes 1 to 3 MiB of device memory.
const MAX_GRAPHS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stage {
    WholePass,
    GpuLayers,
    Logits,
}

/// Everything the launches of a pass depend on. Token, position and table values are read
/// from fixed device addresses, so passes of one shape can replay one graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BatchShape {
    pub stage: Stage,
    pub rows: u32,
    pub logit_rows: u32,
    pub tile_count: u32,
    pub tiled_rows: u32,
    pub user_step: u32,
    pub reach: Reach,
}

/// The most recently used graphs, newest last.
#[derive(Default)]
pub(super) struct BatchGraphs {
    graphs: Vec<(BatchShape, CapturedGraph)>,
}

impl BatchGraphs {
    /// Launches the graph of `shape`, capturing it from `record` if there is none.
    /// Returns `true` if a new graph was captured for this launch, or `false` on a replay.
    ///
    /// # Safety
    /// `record` must launch the same kernels with the same arguments every time it gets `shape`.
    /// Every buffer and module it uses must outlive this cache, and the caller must sync `stream`
    /// before the next call, because that call may destroy the graph launched here.
    pub unsafe fn launch(
        &mut self,
        stream: &CudaStream,
        shape: BatchShape,
        record: impl FnOnce(&CudaStream) -> Result<()>,
    ) -> Result<bool> {
        let (entry, captured) = match self.graphs.iter().position(|(s, _)| *s == shape) {
            Some(index) => (self.graphs.remove(index), false),
            None => ((shape, stream.capture(record)?), true),
        };
        if self.graphs.len() == MAX_GRAPHS {
            self.graphs.remove(0);
        }
        // SAFETY: the caller keeps the buffers and modules alive.
        let launched = unsafe { entry.1.launch(stream) };
        self.graphs.push(entry);
        launched.map(|()| captured)
    }
}
