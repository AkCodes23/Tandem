pub mod budget;
pub mod growing_kv;
mod own_thread;
pub mod pinned_pool;
pub mod tiered;
pub mod vram_arena;

pub use budget::{
    DEFAULT_ENGINE_VRAM_CEILING_BYTES, DEFAULT_PINNED_POOL_BYTES, DEFAULT_WDDM_RESERVE_BYTES,
    HostRamBudget, HostRamSnapshot, MAX_EXPERIMENTAL_PINNED_POOL_BYTES,
    MIN_FREE_HOST_RAM_FLOOR_BYTES, MIN_WDDM_RESERVE_BYTES, VramBudget, VramRequest,
};
pub use growing_kv::{GrowingKv, KvPlanes};
pub use pinned_pool::{
    ChunkRangeIter, DEFAULT_STAGING_CHUNK_BYTES, MIN_STAGING_RING_BYTES, PinnedPoolStats,
    PinnedRingPool, PinnedSlot, PinnedSlots, PinnedStagingCursor, plan_staging_ring_bytes, validate_pinned_cap,
};
pub use tiered::{DenseSplitPlan, LayerPlacement, plan_dense_split};
pub use crate::tensor::GPU_ALIGNMENT_BYTES;
pub use vram_arena::{
    ArenaSlice, ArenaStats, VramArena, align_up,
    configure_l2_persisting_window, reset_l2_persisting_window,
};
