pub mod bench_hw;
pub mod cpu;
pub mod cuda;
pub mod error;
pub mod gguf;
pub mod grammar;
pub mod io;
pub mod json;
pub mod kv_cache;
pub mod memory;
pub mod model;
pub mod ops;
pub mod prefix_store;
pub mod profiler;
pub mod sampler;
pub mod scheduler;
pub mod server;
pub mod speculative;
pub mod tensor;
pub mod tokenizer;

pub use bench_hw::{
    BenchHwConfig, DEFAULT_BENCH_RUNS, GpuTelemetry, HwBenchReport, MetricStats,
    format_bench_hw_json, format_bench_hw_text, run_hw_benchmarks,
};
pub use cuda::graph::{CudaGraphRunner, DeviceStepState, STEP_STATE_STAGING_BYTES};
pub use cuda::{
    BENCH_BW_PTX, CapturedGraph, CudaContext, CudaEvent, CudaFunction, CudaModule, CudaStream,
    DeviceBuffer, DeviceInfo, DeviceOrdinal, DevicePtr, LaunchConfig, PinnedHostBuffer, SMOKE_PTX,
    SmokeReport, VramInfo, query_device_info, run_smoke_test,
};
pub use error::{Result, TandemError};
pub use gguf::{ChunkedWeightReader, GgufFile, GgufModelSummary, GgufTensorInfo, GgufValue, inspect_gguf};
pub use kv_cache::{BlockId, BlockState, KV_BLOCK_SIZE, KvBlockMeta, KvConfig, PagedKvManager};
pub use memory::{
    ArenaSlice, ArenaStats, DEFAULT_ENGINE_VRAM_CEILING_BYTES, DEFAULT_PINNED_POOL_BYTES,
    DEFAULT_STAGING_CHUNK_BYTES, DEFAULT_WDDM_RESERVE_BYTES, DenseSplitPlan, GPU_ALIGNMENT_BYTES,
    HostRamBudget, HostRamSnapshot, LayerPlacement, MAX_EXPERIMENTAL_PINNED_POOL_BYTES,
    MIN_FREE_HOST_RAM_FLOOR_BYTES, MIN_WDDM_RESERVE_BYTES, PinnedPoolStats, PinnedRingPool, VramArena,
    VramBudget, VramRequest, plan_dense_split,
};
pub use model::forward::{BatchRow, InferenceEngine, RowOutput};
pub use model::{
    DEFAULT_CONTEXT_CAP, DraftStats, GenerateOptions, GenerateResult, LayerWeights, LoadedModel,
    MatrixWeight, ModelArch, ModelConfig, ModelWeights, StopReason, TokenTable,
};
pub use ops::{
    ATTENTION_PTX, AttentionOps, GpuOps, OPS_PTX, QUANT_GEMV_PTX, QuantWeightKind, RopeLayout,
    q8_1_buffer_bytes,
};
pub use profiler::InferenceMetrics;
pub use sampler::{Sampler, SamplerConfig};
pub use speculative::DraftConfig;
pub use tensor::{DType, Device, TensorView};
pub use tokenizer::Tokenizer;
