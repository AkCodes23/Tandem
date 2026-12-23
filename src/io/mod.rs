pub mod extents;
pub mod parallel_read;

pub use extents::{Extent, FileSpan, plan_extents};
pub use parallel_read::{Filled, ReadBuffer, ReadLanes, with_readers};
