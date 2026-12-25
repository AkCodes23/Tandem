use std::ffi::c_void;
#[cfg(windows)]
use std::fs;
use std::mem::size_of;
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
#[cfg(windows)]
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
#[cfg(windows)]
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crate::cuda::{
    BENCH_BW_PTX, CudaContext, CudaEvent, CudaFunction, CudaStream, DeviceBuffer, DeviceOrdinal,
    LaunchConfig, query_device_info,
};
use crate::error::{Result, TandemError};

pub const DEFAULT_BENCH_RUNS: usize = 7;
pub const DEFAULT_WARMUP_RUNS: usize = 2;

const MIB: usize = 1024 * 1024;
const DEFAULT_VRAM_BYTES: usize = 512 * MIB;
const DEFAULT_L2_BYTES: usize = 4 * MIB;
const DEFAULT_L2_ITERS: u32 = 128;
const DEFAULT_PCIE_BYTES: usize = 128 * MIB;
const DEFAULT_GRAPH_LAUNCHES: usize = 200;
const DEFAULT_CPU_BYTES: usize = 256 * MIB;
const DEFAULT_NVME_BYTES: usize = 256 * MIB;

const BLOCK_SIZE: u32 = 256;
const MAX_VRAM_GRID_BLOCKS: usize = 2048;
const MAX_L2_GRID_BLOCKS: usize = 160;
#[cfg(windows)]
const PAGE_ALIGNMENT_BYTES: usize = 4096;
const NVME_SEQ_CHUNK_BYTES: usize = 4 * MIB;
#[cfg(windows)]
const NVME_RAND_CHUNK_BYTES: usize = MIB;

const TINY_INITIAL_F32: f32 = 1.5;
const TINY_DELTA_F32: f32 = 0.25;
const CHECKSUM_F64_TOLERANCE: f64 = 1e-3;

#[cfg(windows)]
const GENERIC_READ: u32 = 0x8000_0000;
#[cfg(windows)]
const GENERIC_WRITE: u32 = 0x4000_0000;
#[cfg(windows)]
const FILE_SHARE_READ: u32 = 0x0000_0001;
#[cfg(windows)]
const CREATE_ALWAYS: u32 = 2;
#[cfg(windows)]
const OPEN_EXISTING: u32 = 3;
#[cfg(windows)]
const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
#[cfg(windows)]
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
#[cfg(windows)]
const FILE_FLAG_WRITE_THROUGH: u32 = 0x8000_0000;
#[cfg(windows)]
const ERROR_IO_PENDING: u32 = 997;
#[cfg(windows)]
const MEM_COMMIT: u32 = 0x0000_1000;
#[cfg(windows)]
const MEM_RESERVE: u32 = 0x0000_2000;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x0000_8000;
#[cfg(windows)]
const PAGE_READWRITE: u32 = 0x04;
#[cfg(windows)]
const WAIT_OBJECT_0: u32 = 0x0000_0000;
#[cfg(windows)]
const INFINITE: u32 = 0xFFFF_FFFF;

#[cfg(windows)]
#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    h_event: *mut c_void,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetLastError() -> u32;
    fn GetCurrentThread() -> *mut c_void;
    fn SetThreadAffinityMask(h_thread: *mut c_void, dw_thread_affinity_mask: usize) -> usize;
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;
    fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *mut c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: *mut c_void,
    ) -> *mut c_void;
    fn WriteFile(
        h_file: *mut c_void,
        lp_buffer: *const c_void,
        n_number_of_bytes_to_write: u32,
        lp_number_of_bytes_written: *mut u32,
        lp_overlapped: *mut Overlapped,
    ) -> i32;
    fn ReadFile(
        h_file: *mut c_void,
        lp_buffer: *mut c_void,
        n_number_of_bytes_to_read: u32,
        lp_number_of_bytes_read: *mut u32,
        lp_overlapped: *mut Overlapped,
    ) -> i32;
    fn FlushFileBuffers(h_file: *mut c_void) -> i32;
    fn CreateEventW(
        lp_event_attributes: *mut c_void,
        b_manual_reset: i32,
        b_initial_state: i32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn ResetEvent(h_event: *mut c_void) -> i32;
    fn WaitForMultipleObjects(
        n_count: u32,
        lp_handles: *const *mut c_void,
        b_wait_all: i32,
        dw_milliseconds: u32,
    ) -> u32;
    fn GetOverlappedResult(
        h_file: *mut c_void,
        lp_overlapped: *mut Overlapped,
        lp_number_of_bytes_transferred: *mut u32,
        b_wait: i32,
    ) -> i32;
    fn CancelIoEx(h_file: *mut c_void, lp_overlapped: *mut Overlapped) -> i32;
    fn CloseHandle(h_object: *mut c_void) -> i32;
}

#[cfg(windows)]
fn invalid_handle_value() -> *mut c_void {
    (-1isize) as *mut c_void
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchHwConfig {
    pub ordinal: DeviceOrdinal,
    pub runs: usize,
    pub warmup_runs: usize,
    pub skip_nvme: bool,
    pub vram_bytes: usize,
    pub l2_bytes: usize,
    pub l2_iters: u32,
    pub pcie_bytes: usize,
    pub graph_launches: usize,
    pub cpu_bytes: usize,
    pub nvme_bytes: usize,
    pub nvme_temp_path: Option<PathBuf>,
}

impl Default for BenchHwConfig {
    fn default() -> Self {
        Self {
            ordinal: DeviceOrdinal(0),
            runs: DEFAULT_BENCH_RUNS,
            warmup_runs: DEFAULT_WARMUP_RUNS,
            skip_nvme: false,
            vram_bytes: DEFAULT_VRAM_BYTES,
            l2_bytes: DEFAULT_L2_BYTES,
            l2_iters: DEFAULT_L2_ITERS,
            pcie_bytes: DEFAULT_PCIE_BYTES,
            graph_launches: DEFAULT_GRAPH_LAUNCHES,
            cpu_bytes: DEFAULT_CPU_BYTES,
            nvme_bytes: DEFAULT_NVME_BYTES,
            nvme_temp_path: None,
        }
    }
}

impl BenchHwConfig {
    pub fn validate(&self) -> Result<()> {
        if self.runs == 0 {
            return Err(TandemError::invalid_input(
                "BenchHwConfig::validate",
                "runs must be greater than 0",
            ));
        }
        if self.vram_bytes == 0 || self.vram_bytes % 16 != 0 {
            return Err(TandemError::invalid_input(
                "BenchHwConfig::validate",
                format!(
                    "vram_bytes must be a non-zero multiple of 16, got {}",
                    self.vram_bytes
                ),
            ));
        }
        if self.l2_bytes == 0 || self.l2_bytes % 16 != 0 || self.l2_iters == 0 {
            return Err(TandemError::invalid_input(
                "BenchHwConfig::validate",
                format!(
                    "l2_bytes ({}) must be a non-zero multiple of 16 and l2_iters ({}) must be > 0",
                    self.l2_bytes, self.l2_iters
                ),
            ));
        }
        if self.pcie_bytes == 0 || self.pcie_bytes % 32 != 0 {
            return Err(TandemError::invalid_input(
                "BenchHwConfig::validate",
                format!(
                    "pcie_bytes must be a non-zero multiple of 32, got {}",
                    self.pcie_bytes
                ),
            ));
        }
        if self.graph_launches == 0 {
            return Err(TandemError::invalid_input(
                "BenchHwConfig::validate",
                "graph_launches must be greater than 0",
            ));
        }
        if self.cpu_bytes == 0 || self.cpu_bytes % size_of::<u64>() != 0 {
            return Err(TandemError::invalid_input(
                "BenchHwConfig::validate",
                format!(
                    "cpu_bytes must be a non-zero multiple of 8, got {}",
                    self.cpu_bytes
                ),
            ));
        }
        if !self.skip_nvme
            && (self.nvme_bytes < NVME_SEQ_CHUNK_BYTES
                || self.nvme_bytes % NVME_SEQ_CHUNK_BYTES != 0)
        {
            return Err(TandemError::invalid_input(
                "BenchHwConfig::validate",
                format!(
                    "nvme_bytes must be a non-zero multiple of 4 MiB ({NVME_SEQ_CHUNK_BYTES}), got {}",
                    self.nvme_bytes
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MetricStats {
    pub name: String,
    pub unit: String,
    pub runs: usize,
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub spread_pct: f64,
    pub checksum_ok: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuTelemetry {
    pub temperature_c: Option<f64>,
    pub power_draw_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub graphics_clock_mhz: Option<u32>,
    pub sm_clock_mhz: Option<u32>,
    pub memory_clock_mhz: Option<u32>,
    pub pstate: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HwBenchReport {
    pub ordinal: DeviceOrdinal,
    pub device_name: String,
    pub compute_capability: String,
    pub multiprocessor_count: i32,
    pub l2_cache_bytes: i32,
    pub vram_free_before_bytes: usize,
    pub vram_free_after_bytes: usize,
    pub vram_total_bytes: usize,
    pub logical_cpus: usize,
    pub runs: usize,
    pub warmup_runs: usize,
    pub skip_nvme: bool,
    pub metrics: Vec<MetricStats>,
    pub wddm_graph_speedup_x: f64,
    pub gpu_telemetry: Option<GpuTelemetry>,
}

pub fn compute_stats(
    name: impl Into<String>,
    unit: impl Into<String>,
    samples: &[f64],
    checksum_ok: bool,
) -> Result<MetricStats> {
    if samples.is_empty() {
        return Err(TandemError::invalid_input(
            "compute_stats",
            "samples slice must not be empty",
        ));
    }
    if let Some((idx, &val)) = samples.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(TandemError::invalid_input(
            "compute_stats",
            format!("non-finite sample at index {idx}: {val}"),
        ));
    }

    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let min = sorted[0];
    let max = sorted[n - 1];
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let spread_pct = if median.abs() > 0.0 {
        ((max - min) / median.abs()) * 100.0
    } else {
        0.0
    };

    Ok(MetricStats {
        name: name.into(),
        unit: unit.into(),
        runs: n,
        median,
        min,
        max,
        spread_pct,
        checksum_ok,
    })
}

pub fn verify_checksum_f64(
    context: &'static str,
    expected: f64,
    actual: f64,
    tolerance: f64,
) -> Result<()> {
    if !actual.is_finite() || !expected.is_finite() || (actual - expected).abs() > tolerance {
        return Err(TandemError::verification_failed(
            context,
            format!(
                "checksum mismatch: expected {expected:.6}, got {actual:.6} (abs diff {:.6}, tol {tolerance:.6})",
                (actual - expected).abs()
            ),
        ));
    }
    Ok(())
}

pub fn verify_checksum_u64(context: &'static str, expected: u64, actual: u64) -> Result<()> {
    if actual != expected {
        return Err(TandemError::verification_failed(
            context,
            format!("checksum mismatch: expected 0x{expected:016x}, got 0x{actual:016x}"),
        ));
    }
    Ok(())
}

pub fn run_hw_benchmarks(config: BenchHwConfig) -> Result<HwBenchReport> {
    config.validate()?;

    let info = query_device_info(config.ordinal)?;
    let logical_cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let ctx = CudaContext::new(config.ordinal)?;
    let vram_before = ctx.mem_info()?;

    let mut metrics = Vec::with_capacity(16);
    let (wddm_graph_speedup_x, gpu_telemetry) = {
        let stream = ctx.create_stream()?;
        let start_ev = ctx.create_event()?;
        let end_ev = ctx.create_event()?;
        let module = ctx.load_ptx(BENCH_BW_PTX)?;

        let fill_fn = module.function("fill_pattern_f4")?;
        let zero_fn = module.function("zero_f4")?;
        let vram_read_fn = module.function("vram_read_f4")?;
        let vram_copy_fn = module.function("vram_copy_f4")?;
        let l2_read_fn = module.function("l2_read_f4")?;
        let tiny_add_fn = module.function("tiny_add_scalar")?;

        // a & b. VRAM read + VRAM copy (512 MiB default)
        let (vram_read, vram_copy) = bench_vram_read_and_copy(
            &ctx,
            &stream,
            &start_ev,
            &end_ev,
            &fill_fn,
            &zero_fn,
            &vram_read_fn,
            &vram_copy_fn,
            &config,
        )?;
        metrics.push(vram_read);
        metrics.push(vram_copy);

        // c. L2 cache hit read bandwidth (4 MiB x iters inside 32 MiB L2)
        let l2_read = bench_l2_read(
            &ctx,
            &stream,
            &start_ev,
            &end_ev,
            &fill_fn,
            &l2_read_fn,
            &config,
        )?;
        metrics.push(l2_read);

        // Capture warm active-load GPU telemetry (P0 clocks, power draw, temperature).
        let telemetry = sample_warm_gpu_telemetry(&ctx, &stream, &fill_fn, &vram_copy_fn, &config)?;

        // d, e, f. PCIe pinned H2D / D2H and pageable H2D (128 MiB default, within the pinned memory cap)
        let (pcie_h2d_pinned, pcie_d2h_pinned, pcie_h2d_pageable) =
            bench_pcie_transfers(&ctx, &stream, &vram_read_fn, &config)?;
        metrics.push(pcie_h2d_pinned);
        metrics.push(pcie_d2h_pinned);
        metrics.push(pcie_h2d_pageable);

        // g. 200-kernel WDDM eager vs CUDA Graph dispatch (interleaved)
        let (eager, graph, speedup_x) =
            bench_wddm_eager_vs_graph(&ctx, &stream, &tiny_add_fn, &config)?;
        metrics.push(eager);
        metrics.push(graph);

        (speedup_x, telemetry)
    };

    ctx.synchronize()?;
    let vram_after = ctx.mem_info()?;
    drop(ctx);

    // h. CPU DDR5 streaming read bandwidth across core/CCD topologies
    let cpu_metrics = bench_cpu_ddr5_read(&config, logical_cpus)?;
    metrics.extend(cpu_metrics);

    // i. NVMe Win32 Direct I/O (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
    if !config.skip_nvme {
        let nvme_metrics = bench_nvme_direct_io(&config)?;
        metrics.extend(nvme_metrics);
    }

    Ok(HwBenchReport {
        ordinal: config.ordinal,
        device_name: info.name,
        compute_capability: format!(
            "{}.{}",
            info.compute_capability_major, info.compute_capability_minor
        ),
        multiprocessor_count: info.multiprocessor_count,
        l2_cache_bytes: info.l2_cache_bytes,
        vram_free_before_bytes: vram_before.free_bytes,
        vram_free_after_bytes: vram_after.free_bytes,
        vram_total_bytes: vram_before.total_bytes,
        logical_cpus,
        runs: config.runs,
        warmup_runs: config.warmup_runs,
        skip_nvme: config.skip_nvme,
        metrics,
        wddm_graph_speedup_x,
        gpu_telemetry,
    })
}

fn expected_pattern_f4_sum(num_vec4: usize) -> f64 {
    let even_count = num_vec4.div_ceil(2);
    let odd_count = num_vec4 / 2;
    (even_count as f64) * 2.5 + (odd_count as f64) * 6.5
}

fn fill_host_pattern_f4(buf: &mut [u8]) -> Result<(f64, u64)> {
    if buf.is_empty() || buf.len() % 32 != 0 {
        return Err(TandemError::invalid_input(
            "fill_host_pattern_f4",
            format!(
                "buffer length must be a non-zero multiple of 32 bytes, got {}",
                buf.len()
            ),
        ));
    }
    let unit_f32: [f32; 8] = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00];
    let mut unit_bytes = [0u8; 32];
    for (idx, val) in unit_f32.iter().enumerate() {
        unit_bytes[idx * 4..(idx + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }

    let mut unit_u64_sum = 0u64;
    for chunk in unit_bytes.chunks_exact(8) {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        unit_u64_sum = unit_u64_sum.wrapping_add(word);
    }

    buf[..32].copy_from_slice(&unit_bytes);
    let mut filled = 32usize;
    while filled < buf.len() {
        let copy_len = filled.min(buf.len() - filled);
        buf.copy_within(0..copy_len, filled);
        filled += copy_len;
    }

    let num_vec4 = buf.len() / 16;
    let num_units = (buf.len() / 32) as u64;
    Ok((
        expected_pattern_f4_sum(num_vec4),
        unit_u64_sum.wrapping_mul(num_units),
    ))
}

fn sum_bytes_as_u64(buf: &[u8]) -> u64 {
    let mut a0 = 0u64;
    let mut a1 = 0u64;
    let mut a2 = 0u64;
    let mut a3 = 0u64;
    let chunks = buf.chunks_exact(32);
    let rem = chunks.remainder();
    for c in chunks {
        let w0 = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let w1 = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
        let w2 = u64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
        let w3 = u64::from_le_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
        a0 = a0.wrapping_add(w0);
        a1 = a1.wrapping_add(w1);
        a2 = a2.wrapping_add(w2);
        a3 = a3.wrapping_add(w3);
    }
    for w in rem.chunks_exact(8) {
        let word = u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
        a0 = a0.wrapping_add(word);
    }
    a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(a3)
}

fn launch_fill_pattern(
    fill_fn: &CudaFunction,
    stream: &CudaStream,
    d_buf: &DeviceBuffer,
    num_vec4: usize,
) -> Result<()> {
    let grid_x = num_vec4
        .div_ceil(BLOCK_SIZE as usize)
        .min(MAX_VRAM_GRID_BLOCKS)
        .max(1) as u32;
    let cfg = LaunchConfig {
        grid: [grid_x, 1, 1],
        block: [BLOCK_SIZE, 1, 1],
        shared_mem_bytes: 0,
    };
    let mut dst_ptr = d_buf.ptr().as_raw();
    let mut count = num_vec4 as u64;
    let mut params: [*mut c_void; 2] = [
        (&mut dst_ptr as *mut u64).cast::<c_void>(),
        (&mut count as *mut u64).cast::<c_void>(),
    ];
    // SAFETY: Matches fill_pattern_f4(float4*, unsigned long long) and d_buf stays live past sync.
    unsafe {
        fill_fn.launch(stream, cfg, &mut params)?;
    }
    stream.synchronize()
}

fn gpu_checksum_f4(
    vram_read_fn: &CudaFunction,
    stream: &CudaStream,
    d_src: &DeviceBuffer,
    d_block_sums: &DeviceBuffer,
    host_block_sums: &mut [f32],
    num_vec4: usize,
) -> Result<f64> {
    let grid_x = host_block_sums.len() as u32;
    let cfg = LaunchConfig {
        grid: [grid_x, 1, 1],
        block: [BLOCK_SIZE, 1, 1],
        shared_mem_bytes: 0,
    };
    let mut src_ptr = d_src.ptr().as_raw();
    let mut sums_ptr = d_block_sums.ptr().as_raw();
    let mut count = num_vec4 as u64;
    let mut params: [*mut c_void; 3] = [
        (&mut src_ptr as *mut u64).cast::<c_void>(),
        (&mut sums_ptr as *mut u64).cast::<c_void>(),
        (&mut count as *mut u64).cast::<c_void>(),
    ];
    // SAFETY: Matches vram_read_f4(const float4*, float*, unsigned long long); buffers outlive sync.
    unsafe {
        vram_read_fn.launch(stream, cfg, &mut params)?;
    }
    stream.synchronize()?;
    d_block_sums.copy_f32_to_host(host_block_sums)?;
    Ok(host_block_sums.iter().map(|&v| v as f64).sum())
}

#[allow(clippy::too_many_arguments)]
fn bench_vram_read_and_copy(
    ctx: &CudaContext,
    stream: &CudaStream,
    start_ev: &CudaEvent,
    end_ev: &CudaEvent,
    fill_fn: &CudaFunction,
    zero_fn: &CudaFunction,
    vram_read_fn: &CudaFunction,
    vram_copy_fn: &CudaFunction,
    config: &BenchHwConfig,
) -> Result<(MetricStats, MetricStats)> {
    let num_vec4 = config.vram_bytes / 16;
    let expected_sum = expected_pattern_f4_sum(num_vec4);
    let grid_blocks = num_vec4
        .div_ceil(BLOCK_SIZE as usize)
        .min(MAX_VRAM_GRID_BLOCKS)
        .max(1);
    let cfg = LaunchConfig {
        grid: [grid_blocks as u32, 1, 1],
        block: [BLOCK_SIZE, 1, 1],
        shared_mem_bytes: 0,
    };

    let d_src = ctx.alloc(config.vram_bytes)?;
    let d_dst = ctx.alloc(config.vram_bytes)?;
    let d_block_sums = ctx.alloc(grid_blocks * size_of::<f32>())?;
    let mut host_block_sums = vec![0.0f32; grid_blocks];

    launch_fill_pattern(fill_fn, stream, &d_src, num_vec4)?;

    // Stabilize laptop GPU from idle P8 into steady P0 memory clocks before timed VRAM runs.
    if config.warmup_runs > 0 && config.vram_bytes >= 64 * MIB {
        for _ in 0..16 {
            let mut src_ptr = d_src.ptr().as_raw();
            let mut sums_ptr = d_block_sums.ptr().as_raw();
            let mut count = num_vec4 as u64;
            let mut params: [*mut c_void; 3] = [
                (&mut src_ptr as *mut u64).cast::<c_void>(),
                (&mut sums_ptr as *mut u64).cast::<c_void>(),
                (&mut count as *mut u64).cast::<c_void>(),
            ];
            // SAFETY: Matches vram_read_f4(const float4*, float*, unsigned long long).
            unsafe {
                vram_read_fn.launch(stream, cfg, &mut params)?;
            }
        }
        stream.synchronize()?;
    }

    // Warmup + timed runs for vram_read_f4
    let mut read_samples = Vec::with_capacity(config.runs);
    for iter in 0..(config.warmup_runs + config.runs) {
        let mut src_ptr = d_src.ptr().as_raw();
        let mut sums_ptr = d_block_sums.ptr().as_raw();
        let mut count = num_vec4 as u64;
        let mut params: [*mut c_void; 3] = [
            (&mut src_ptr as *mut u64).cast::<c_void>(),
            (&mut sums_ptr as *mut u64).cast::<c_void>(),
            (&mut count as *mut u64).cast::<c_void>(),
        ];
        start_ev.record(stream)?;
        // SAFETY: Matches vram_read_f4(const float4*, float*, unsigned long long).
        unsafe {
            vram_read_fn.launch(stream, cfg, &mut params)?;
        }
        end_ev.record(stream)?;
        end_ev.synchronize()?;

        if iter >= config.warmup_runs {
            let elapsed_ms = end_ev.elapsed_ms_since(start_ev)? as f64;
            d_block_sums.copy_f32_to_host(&mut host_block_sums)?;
            let actual_sum: f64 = host_block_sums.iter().map(|&v| v as f64).sum();
            verify_checksum_f64(
                "vram_read_gbs",
                expected_sum,
                actual_sum,
                CHECKSUM_F64_TOLERANCE,
            )?;
            let gbs = bytes_per_ms_to_gbs(config.vram_bytes as f64, elapsed_ms)?;
            read_samples.push(gbs);
        }
    }

    // Warmup + timed runs for vram_copy_f4 (R+W = 2 * vram_bytes).
    // Zero on the same non-blocking stream before every iteration (including warmup) so stream
    // scheduling and boost clocks remain consistent and stale bytes cannot pass verification.
    let mut copy_samples = Vec::with_capacity(config.runs);
    for iter in 0..(config.warmup_runs + config.runs) {
        let mut zero_dst_ptr = d_dst.ptr().as_raw();
        let mut zero_count = num_vec4 as u64;
        let mut zero_params: [*mut c_void; 2] = [
            (&mut zero_dst_ptr as *mut u64).cast::<c_void>(),
            (&mut zero_count as *mut u64).cast::<c_void>(),
        ];
        // SAFETY: Matches zero_f4(float4*, unsigned long long) on the same non-blocking stream.
        unsafe {
            zero_fn.launch(stream, cfg, &mut zero_params)?;
        }
        // Flush dirty L2 lines left by zero_f4 via a clean full-VRAM read of d_src so every
        // timed vram_copy_f4 starts from an identical clean L2 cache state.
        let mut flush_src_ptr = d_src.ptr().as_raw();
        let mut flush_sums_ptr = d_block_sums.ptr().as_raw();
        let mut flush_count = num_vec4 as u64;
        let mut flush_params: [*mut c_void; 3] = [
            (&mut flush_src_ptr as *mut u64).cast::<c_void>(),
            (&mut flush_sums_ptr as *mut u64).cast::<c_void>(),
            (&mut flush_count as *mut u64).cast::<c_void>(),
        ];
        // SAFETY: Matches vram_read_f4(const float4*, float*, unsigned long long).
        unsafe {
            vram_read_fn.launch(stream, cfg, &mut flush_params)?;
        }
        stream.synchronize()?;

        let mut src_ptr = d_src.ptr().as_raw();
        let mut dst_ptr = d_dst.ptr().as_raw();
        let mut count = num_vec4 as u64;
        let mut params: [*mut c_void; 3] = [
            (&mut src_ptr as *mut u64).cast::<c_void>(),
            (&mut dst_ptr as *mut u64).cast::<c_void>(),
            (&mut count as *mut u64).cast::<c_void>(),
        ];
        start_ev.record(stream)?;
        // SAFETY: Matches vram_copy_f4(const float4*, float4*, unsigned long long).
        unsafe {
            vram_copy_fn.launch(stream, cfg, &mut params)?;
        }
        end_ev.record(stream)?;
        end_ev.synchronize()?;

        let elapsed_ms = end_ev.elapsed_ms_since(start_ev)? as f64;
        let actual_sum = gpu_checksum_f4(
            vram_read_fn,
            stream,
            &d_dst,
            &d_block_sums,
            &mut host_block_sums,
            num_vec4,
        )?;
        verify_checksum_f64(
            "vram_copy_gbs",
            expected_sum,
            actual_sum,
            CHECKSUM_F64_TOLERANCE,
        )?;
        if iter >= config.warmup_runs {
            let gbs = bytes_per_ms_to_gbs((config.vram_bytes as f64) * 2.0, elapsed_ms)?;
            copy_samples.push(gbs);
        }
    }

    let read_stats = compute_stats("vram_read_gbs", "GB/s", &read_samples, true)?;
    let copy_stats = compute_stats("vram_copy_gbs", "GB/s", &copy_samples, true)?;
    Ok((read_stats, copy_stats))
}

fn bench_l2_read(
    ctx: &CudaContext,
    stream: &CudaStream,
    start_ev: &CudaEvent,
    end_ev: &CudaEvent,
    fill_fn: &CudaFunction,
    l2_read_fn: &CudaFunction,
    config: &BenchHwConfig,
) -> Result<MetricStats> {
    let num_vec4 = config.l2_bytes / 16;
    let expected_sum = expected_pattern_f4_sum(num_vec4) * (config.l2_iters as f64);
    let grid_blocks = num_vec4
        .div_ceil(BLOCK_SIZE as usize)
        .min(MAX_L2_GRID_BLOCKS)
        .max(1);
    let cfg = LaunchConfig {
        grid: [grid_blocks as u32, 1, 1],
        block: [BLOCK_SIZE, 1, 1],
        shared_mem_bytes: 0,
    };

    let d_l2 = ctx.alloc(config.l2_bytes)?;
    let d_block_sums = ctx.alloc(grid_blocks * size_of::<f32>())?;
    let mut host_block_sums = vec![0.0f32; grid_blocks];

    launch_fill_pattern(fill_fn, stream, &d_l2, num_vec4)?;

    let traffic_bytes = (config.l2_bytes as f64) * (config.l2_iters as f64);
    let mut samples = Vec::with_capacity(config.runs);

    for iter in 0..(config.warmup_runs + config.runs) {
        let mut src_ptr = d_l2.ptr().as_raw();
        let mut sums_ptr = d_block_sums.ptr().as_raw();
        let mut count = num_vec4 as u64;
        let mut iters = config.l2_iters;
        let mut params: [*mut c_void; 4] = [
            (&mut src_ptr as *mut u64).cast::<c_void>(),
            (&mut sums_ptr as *mut u64).cast::<c_void>(),
            (&mut count as *mut u64).cast::<c_void>(),
            (&mut iters as *mut u32).cast::<c_void>(),
        ];
        start_ev.record(stream)?;
        // SAFETY: Matches l2_read_f4(const float4*, float*, unsigned long long, unsigned int).
        unsafe {
            l2_read_fn.launch(stream, cfg, &mut params)?;
        }
        end_ev.record(stream)?;
        end_ev.synchronize()?;

        if iter >= config.warmup_runs {
            let elapsed_ms = end_ev.elapsed_ms_since(start_ev)? as f64;
            d_block_sums.copy_f32_to_host(&mut host_block_sums)?;
            let actual_sum: f64 = host_block_sums.iter().map(|&v| v as f64).sum();
            verify_checksum_f64(
                "l2_read_gbs",
                expected_sum,
                actual_sum,
                CHECKSUM_F64_TOLERANCE,
            )?;
            let gbs = bytes_per_ms_to_gbs(traffic_bytes, elapsed_ms)?;
            samples.push(gbs);
        }
    }

    compute_stats("l2_read_gbs", "GB/s", &samples, true)
}

fn bench_pcie_transfers(
    ctx: &CudaContext,
    stream: &CudaStream,
    vram_read_fn: &CudaFunction,
    config: &BenchHwConfig,
) -> Result<(MetricStats, MetricStats, MetricStats)> {
    let num_vec4 = config.pcie_bytes / 16;
    let grid_blocks = num_vec4
        .div_ceil(BLOCK_SIZE as usize)
        .min(MAX_VRAM_GRID_BLOCKS)
        .max(1);
    let mut d_buf = ctx.alloc(config.pcie_bytes)?;
    let d_block_sums = ctx.alloc(grid_blocks * size_of::<f32>())?;
    let mut host_block_sums = vec![0.0f32; grid_blocks];

    // Pinned H2D and D2H (release pinned buffer before pageable allocation to keep host RAM bounded).
    let (h2d_pinned_stats, d2h_pinned_stats, expected_f64_sum) = {
        let mut pinned = ctx.alloc_pinned(config.pcie_bytes)?;
        let (expected_f64, expected_u64) = fill_host_pattern_f4(pinned.as_mut_slice())?;

        let mut h2d_samples = Vec::with_capacity(config.runs);
        for iter in 0..(config.warmup_runs + config.runs) {
            if iter >= config.warmup_runs {
                d_buf.memset_u8(0)?;
            }
            let t0 = Instant::now();
            // SAFETY: pinned remains valid and unmodified until stream.synchronize() returns.
            unsafe {
                d_buf.copy_from_host_async(pinned.as_slice(), stream)?;
            }
            stream.synchronize()?;
            let elapsed_s = t0.elapsed().as_secs_f64();

            if iter >= config.warmup_runs {
                let actual_sum = gpu_checksum_f4(
                    vram_read_fn,
                    stream,
                    &d_buf,
                    &d_block_sums,
                    &mut host_block_sums,
                    num_vec4,
                )?;
                verify_checksum_f64(
                    "pcie_h2d_pinned_gbs",
                    expected_f64,
                    actual_sum,
                    CHECKSUM_F64_TOLERANCE,
                )?;
                h2d_samples.push(bytes_per_sec_to_gbs(config.pcie_bytes as f64, elapsed_s)?);
            }
        }

        // Ensure d_buf holds verified pattern before D2H (guaranteed by the last H2D run).
        let mut d2h_samples = Vec::with_capacity(config.runs);
        for iter in 0..(config.warmup_runs + config.runs) {
            if iter >= config.warmup_runs {
                pinned.as_mut_slice().fill(0);
            }
            let t0 = Instant::now();
            // SAFETY: pinned remains exclusively available to DMA until stream.synchronize() returns.
            unsafe {
                d_buf.copy_to_host_async(pinned.as_mut_slice(), stream)?;
            }
            stream.synchronize()?;
            let elapsed_s = t0.elapsed().as_secs_f64();

            if iter >= config.warmup_runs {
                let actual_u64 = sum_bytes_as_u64(pinned.as_slice());
                verify_checksum_u64("pcie_d2h_pinned_gbs", expected_u64, actual_u64)?;
                d2h_samples.push(bytes_per_sec_to_gbs(config.pcie_bytes as f64, elapsed_s)?);
            }
        }

        (
            compute_stats("pcie_h2d_pinned_gbs", "GB/s", &h2d_samples, true)?,
            compute_stats("pcie_d2h_pinned_gbs", "GB/s", &d2h_samples, true)?,
            expected_f64,
        )
    };

    // Pageable H2D
    let mut pageable = vec![0u8; config.pcie_bytes];
    let (expected_pageable_f64, _) = fill_host_pattern_f4(&mut pageable)?;
    verify_checksum_f64(
        "pcie_pageable_pattern_setup",
        expected_f64_sum,
        expected_pageable_f64,
        CHECKSUM_F64_TOLERANCE,
    )?;

    let mut pageable_samples = Vec::with_capacity(config.runs);
    for iter in 0..(config.warmup_runs + config.runs) {
        if iter >= config.warmup_runs {
            d_buf.memset_u8(0)?;
        }
        let t0 = Instant::now();
        // SAFETY: pageable stays alive and untouched until stream.synchronize() finishes.
        unsafe {
            d_buf.copy_from_host_async(&pageable, stream)?;
        }
        stream.synchronize()?;
        let elapsed_s = t0.elapsed().as_secs_f64();

        if iter >= config.warmup_runs {
            let actual_sum = gpu_checksum_f4(
                vram_read_fn,
                stream,
                &d_buf,
                &d_block_sums,
                &mut host_block_sums,
                num_vec4,
            )?;
            verify_checksum_f64(
                "pcie_h2d_pageable_gbs",
                expected_pageable_f64,
                actual_sum,
                CHECKSUM_F64_TOLERANCE,
            )?;
            pageable_samples.push(bytes_per_sec_to_gbs(config.pcie_bytes as f64, elapsed_s)?);
        }
    }

    let h2d_pageable_stats =
        compute_stats("pcie_h2d_pageable_gbs", "GB/s", &pageable_samples, true)?;
    Ok((h2d_pinned_stats, d2h_pinned_stats, h2d_pageable_stats))
}

fn bench_wddm_eager_vs_graph(
    ctx: &CudaContext,
    stream: &CudaStream,
    tiny_add_fn: &CudaFunction,
    config: &BenchHwConfig,
) -> Result<(MetricStats, MetricStats, f64)> {
    let mut d_x = ctx.alloc(size_of::<f32>())?;
    let expected = TINY_INITIAL_F32 as f64 + (config.graph_launches as f64) * (TINY_DELTA_F32 as f64);
    let cfg = LaunchConfig {
        grid: [1, 1, 1],
        block: [BLOCK_SIZE, 1, 1],
        shared_mem_bytes: 0,
    };

    let graph = stream.capture(|s| {
        for _ in 0..config.graph_launches {
            let mut x_ptr = d_x.ptr().as_raw();
            let mut delta = TINY_DELTA_F32;
            let mut params: [*mut c_void; 2] = [
                (&mut x_ptr as *mut u64).cast::<c_void>(),
                (&mut delta as *mut f32).cast::<c_void>(),
            ];
            // SAFETY: Matches tiny_add_scalar(float*, float); d_x outlives captured graph.
            unsafe {
                tiny_add_fn.launch(s, cfg, &mut params)?;
            }
        }
        Ok(())
    })?;

    let run_eager = |d_x: &mut DeviceBuffer| -> Result<f64> {
        d_x.copy_f32_from_host(&[TINY_INITIAL_F32])?;
        let t0 = Instant::now();
        for _ in 0..config.graph_launches {
            let mut x_ptr = d_x.ptr().as_raw();
            let mut delta = TINY_DELTA_F32;
            let mut params: [*mut c_void; 2] = [
                (&mut x_ptr as *mut u64).cast::<c_void>(),
                (&mut delta as *mut f32).cast::<c_void>(),
            ];
            // SAFETY: Matches tiny_add_scalar(float*, float); d_x outlives stream.synchronize().
            unsafe {
                tiny_add_fn.launch(stream, cfg, &mut params)?;
            }
        }
        stream.synchronize()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut out = [0.0f32; 1];
        d_x.copy_f32_to_host(&mut out)?;
        verify_checksum_f64(
            "wddm_200_eager_ms",
            expected,
            out[0] as f64,
            CHECKSUM_F64_TOLERANCE,
        )?;
        Ok(elapsed_ms)
    };

    let run_graph = |d_x: &mut DeviceBuffer| -> Result<f64> {
        d_x.copy_f32_from_host(&[TINY_INITIAL_F32])?;
        let t0 = Instant::now();
        // SAFETY: d_x and tiny_add_fn remain live past stream.synchronize().
        unsafe {
            graph.launch(stream)?;
        }
        stream.synchronize()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut out = [0.0f32; 1];
        d_x.copy_f32_to_host(&mut out)?;
        verify_checksum_f64(
            "wddm_200_graph_ms",
            expected,
            out[0] as f64,
            CHECKSUM_F64_TOLERANCE,
        )?;
        Ok(elapsed_ms)
    };

    // Alternating warmup (A/B)
    for _ in 0..config.warmup_runs {
        let _ = run_eager(&mut d_x)?;
        let _ = run_graph(&mut d_x)?;
    }

    // Alternating timed runs (A/B, B/A)
    let mut eager_samples = Vec::with_capacity(config.runs);
    let mut graph_samples = Vec::with_capacity(config.runs);
    for run in 0..config.runs {
        if run % 2 == 0 {
            eager_samples.push(run_eager(&mut d_x)?);
            graph_samples.push(run_graph(&mut d_x)?);
        } else {
            graph_samples.push(run_graph(&mut d_x)?);
            eager_samples.push(run_eager(&mut d_x)?);
        }
    }

    drop(graph);

    let eager_stats = compute_stats("wddm_200_eager_ms", "ms", &eager_samples, true)?;
    let graph_stats = compute_stats("wddm_200_graph_ms", "ms", &graph_samples, true)?;
    let speedup_x = if graph_stats.median > 0.0 {
        eager_stats.median / graph_stats.median
    } else {
        0.0
    };
    Ok((eager_stats, graph_stats, speedup_x))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_u64_stream_avx2(slice: &[u64]) -> u64 {
    use std::arch::x86_64::*;

    let slice = std::hint::black_box(slice);
    let mut ptr = slice.as_ptr();
    let mut remaining = slice.len();

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();

    // 16 u64s = 128 bytes = 2 cache lines per iteration using 4 independent 256-bit accumulators.
    while remaining >= 16 {
        // SAFETY: remaining >= 16 guarantees 128 readable bytes from ptr.
        unsafe {
            let v0 = _mm256_loadu_si256(ptr.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(ptr.add(4).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(ptr.add(8).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(ptr.add(12).cast::<__m256i>());
            acc0 = _mm256_add_epi64(acc0, v0);
            acc1 = _mm256_add_epi64(acc1, v1);
            acc2 = _mm256_add_epi64(acc2, v2);
            acc3 = _mm256_add_epi64(acc3, v3);
            ptr = ptr.add(16);
        }
        remaining -= 16;
    }

    let combined = _mm256_add_epi64(_mm256_add_epi64(acc0, acc1), _mm256_add_epi64(acc2, acc3));
    let mut lanes = [0u64; 4];
    // SAFETY: lanes has 32 writable bytes.
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), combined);
    }
    let mut total = lanes[0]
        .wrapping_add(lanes[1])
        .wrapping_add(lanes[2])
        .wrapping_add(lanes[3]);

    while remaining > 0 {
        // SAFETY: remaining > 0 guarantees ptr points to a valid u64 within slice.
        total = total.wrapping_add(unsafe { *ptr });
        ptr = unsafe { ptr.add(1) };
        remaining -= 1;
    }
    std::hint::black_box(total)
}

#[inline(never)]
fn sum_u64_stream(slice: &[u64]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified at runtime via is_x86_feature_detected!.
            return unsafe { sum_u64_stream_avx2(slice) };
        }
    }

    let slice = std::hint::black_box(slice);
    let mut a0 = 0u64;
    let mut a1 = 0u64;
    let mut a2 = 0u64;
    let mut a3 = 0u64;
    let mut a4 = 0u64;
    let mut a5 = 0u64;
    let mut a6 = 0u64;
    let mut a7 = 0u64;

    let chunks = slice.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        a0 = a0.wrapping_add(c[0]);
        a1 = a1.wrapping_add(c[1]);
        a2 = a2.wrapping_add(c[2]);
        a3 = a3.wrapping_add(c[3]);
        a4 = a4.wrapping_add(c[4]);
        a5 = a5.wrapping_add(c[5]);
        a6 = a6.wrapping_add(c[6]);
        a7 = a7.wrapping_add(c[7]);
    }
    for &v in rem {
        a0 = a0.wrapping_add(v);
    }
    std::hint::black_box(
        a0.wrapping_add(a1)
            .wrapping_add(a2)
            .wrapping_add(a3)
            .wrapping_add(a4)
            .wrapping_add(a5)
            .wrapping_add(a6)
            .wrapping_add(a7),
    )
}

#[cfg(not(windows))]
fn only_on_windows(context: &'static str) -> TandemError {
    TandemError::invalid_input(context, "this hardware benchmark runs only on Windows")
}

#[cfg(not(windows))]
fn pin_current_thread_to_cpu(_cpu_idx: usize) -> Result<()> {
    Err(only_on_windows("pin_current_thread_to_cpu"))
}

#[cfg(windows)]
fn pin_current_thread_to_cpu(cpu_idx: usize) -> Result<()> {
    if cpu_idx >= usize::BITS as usize {
        return Err(TandemError::invalid_input(
            "pin_current_thread_to_cpu",
            format!("logical CPU index {cpu_idx} exceeds 64-bit affinity mask width"),
        ));
    }
    let mask = 1usize << cpu_idx;
    // SAFETY: GetCurrentThread returns a pseudo-handle valid on this thread; mask has one bit set.
    let prev = unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) };
    if prev == 0 {
        let os_error = unsafe { GetLastError() };
        return Err(TandemError::win32_io(
            "SetThreadAffinityMask",
            format!("cpu#{cpu_idx}"),
            cpu_idx as u64,
            os_error,
            "failed to pin worker thread to logical processor",
        ));
    }
    Ok(())
}

fn bench_cpu_ddr5_read(config: &BenchHwConfig, logical_cpus: usize) -> Result<Vec<MetricStats>> {
    let count = config.cpu_bytes / size_of::<u64>();
    let mut data = vec![0u64; count];
    let mut expected_sum = 0u64;
    for (i, slot) in data.iter_mut().enumerate() {
        let v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_3C3C_C3C3;
        *slot = v;
        expected_sum = expected_sum.wrapping_add(v);
    }

    // Ryzen 9 8940HX logical processor mapping:
    // physical cores are even indices 0,2..30 (CCD0: 0,2..14; CCD1: 16,18..30); SMT siblings are odd.
    let avail = logical_cpus.min(usize::BITS as usize).max(1);
    let plan: [(&str, Vec<usize>); 4] = [
        ("cpu_ddr5_read_1t_gbs", vec![0]),
        (
            "cpu_ddr5_read_8t_ccd0_gbs",
            [0usize, 2, 4, 6, 8, 10, 12, 14]
                .into_iter()
                .filter(|&c| c < avail)
                .collect(),
        ),
        (
            "cpu_ddr5_read_16t_phys_gbs",
            (0..32).step_by(2).filter(|&c| c < avail).collect(),
        ),
        ("cpu_ddr5_read_32t_smt_gbs", (0..avail.min(32)).collect()),
    ];

    let mut results = Vec::with_capacity(plan.len());
    for (metric_name, cpus) in plan {
        let cpus = if cpus.is_empty() { vec![0] } else { cpus };
        let stats = run_cpu_pinned_stream(
            metric_name,
            &data,
            expected_sum,
            &cpus,
            config.warmup_runs,
            config.runs,
        )?;
        results.push(stats);
    }

    Ok(results)
}

#[derive(Clone, Copy, Default)]
struct WorkerSample {
    sum: u64,
    start_ns: u64,
    end_ns: u64,
}

struct SpinBarrier {
    total: usize,
    arrived: AtomicUsize,
    generation: AtomicUsize,
}

impl SpinBarrier {
    fn new(total: usize) -> Self {
        Self {
            total,
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
        }
    }

    fn wait(&self) {
        let epoch_gen = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.total {
            self.arrived.store(0, Ordering::Release);
            self.generation.fetch_add(1, Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.generation.load(Ordering::Acquire) == epoch_gen {
                if spins < 4096 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }
        }
    }
}

fn run_cpu_pinned_stream(
    metric_name: &'static str,
    data: &[u64],
    expected_sum: u64,
    cpus: &[usize],
    warmup_runs: usize,
    runs: usize,
) -> Result<MetricStats> {
    let num_threads = cpus.len();
    let total_iters = warmup_runs + runs;
    let total_bytes = (data.len() * size_of::<u64>()) as f64;
    let epoch = Instant::now();

    let start_barrier = SpinBarrier::new(num_threads);
    let end_barrier = SpinBarrier::new(num_threads);
    let mut worker_results = vec![Vec::<WorkerSample>::with_capacity(runs); num_threads];
    let first_error: Mutex<Option<TandemError>> = Mutex::new(None);

    let base_chunk = data.len() / num_threads;
    let extra = data.len() % num_threads;

    thread::scope(|scope| {
        let mut offset = 0usize;
        for (tid, (&cpu_idx, out_slot)) in cpus.iter().zip(worker_results.iter_mut()).enumerate() {
            let len = base_chunk + usize::from(tid < extra);
            let slice = &data[offset..offset + len];
            offset += len;

            let start_b = &start_barrier;
            let end_b = &end_barrier;
            let err_ref = &first_error;

            scope.spawn(move || {
                if let Err(err) = pin_current_thread_to_cpu(cpu_idx) {
                    let mut guard = err_ref.lock().unwrap_or_else(|p| p.into_inner());
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                }

                for iter in 0..total_iters {
                    start_b.wait();
                    let start_ns = epoch.elapsed().as_nanos() as u64;
                    let local_sum = sum_u64_stream(slice);
                    let end_ns = epoch.elapsed().as_nanos() as u64;
                    if iter >= warmup_runs {
                        out_slot.push(WorkerSample {
                            sum: local_sum,
                            start_ns,
                            end_ns,
                        });
                    }
                    end_b.wait();
                }
            });
        }
    });

    if let Some(err) = first_error.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }

    let mut collected = Vec::with_capacity(runs);
    for run_idx in 0..runs {
        let mut combined = 0u64;
        let mut min_start = u64::MAX;
        let mut max_end = 0u64;
        for w in &worker_results {
            let sample = w[run_idx];
            combined = combined.wrapping_add(sample.sum);
            min_start = min_start.min(sample.start_ns);
            max_end = max_end.max(sample.end_ns);
        }
        verify_checksum_u64(metric_name, expected_sum, combined)?;
        let elapsed_s = (max_end.saturating_sub(min_start) as f64) * 1e-9;
        collected.push(bytes_per_sec_to_gbs(total_bytes, elapsed_s)?);
    }

    compute_stats(metric_name, "GB/s", &collected, true)
}

#[cfg(windows)]
struct TempBenchFile {
    path: PathBuf,
}

#[cfg(windows)]
impl TempBenchFile {
    fn new(path: PathBuf) -> Self {
        Self { path }
    }
}

#[cfg(windows)]
impl Drop for TempBenchFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[cfg(windows)]
struct Win32Handle(*mut c_void);

#[cfg(windows)]
impl Win32Handle {
    fn raw(&self) -> *mut c_void {
        self.0
    }
}

#[cfg(windows)]
impl Drop for Win32Handle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != invalid_handle_value() {
            // SAFETY: Handle was created by CreateFileW or CreateEventW and is closed once here.
            unsafe {
                let _ = CloseHandle(self.0);
            }
            self.0 = ptr::null_mut();
        }
    }
}

#[cfg(windows)]
struct AlignedIoBuffer {
    ptr: *mut u8,
    len_bytes: usize,
}

#[cfg(windows)]
impl AlignedIoBuffer {
    fn alloc(len_bytes: usize) -> Result<Self> {
        if len_bytes == 0 || len_bytes % PAGE_ALIGNMENT_BYTES != 0 {
            return Err(TandemError::invalid_input(
                "AlignedIoBuffer::alloc",
                format!(
                    "Direct I/O buffer size must be a non-zero multiple of {PAGE_ALIGNMENT_BYTES}, got {len_bytes}"
                ),
            ));
        }
        // SAFETY: VirtualAlloc returns page-aligned (4 KiB / 64 KiB) zero-initialized memory.
        let raw = unsafe {
            VirtualAlloc(
                ptr::null_mut(),
                len_bytes,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if raw.is_null() {
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::win32_io(
                "VirtualAlloc",
                "<memory>",
                len_bytes as u64,
                os_error,
                "failed to allocate 4 KiB-aligned Direct I/O buffer",
            ));
        }
        Ok(Self {
            ptr: raw.cast::<u8>(),
            len_bytes,
        })
    }

    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: VirtualAlloc returns zero-initialized readable memory of self.len_bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len_bytes) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Uniquely owned VirtualAlloc region of self.len_bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len_bytes) }
    }
}

#[cfg(windows)]
impl Drop for AlignedIoBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: self.ptr was allocated via VirtualAlloc and freed with MEM_RELEASE (size 0).
            unsafe {
                let _ = VirtualFree(self.ptr.cast::<c_void>(), 0, MEM_RELEASE);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

#[cfg(windows)]
fn path_to_wide(path: &Path) -> Result<Vec<u16>> {
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(TandemError::invalid_input(
            "path_to_wide",
            format!("path contains interior NUL: {}", path.display()),
        ));
    }
    wide.push(0);
    Ok(wide)
}

#[cfg(windows)]
fn nvme_block_word(block_idx: usize, word_idx: usize) -> u64 {
    (((block_idx as u64) + 1) << 32) ^ (word_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[cfg(windows)]
fn fill_nvme_1m_block(dst: &mut [u8], block_idx: usize) -> u64 {
    let mut sum = 0u64;
    for (word_idx, chunk) in dst.chunks_exact_mut(8).enumerate() {
        let word = nvme_block_word(block_idx, word_idx);
        chunk.copy_from_slice(&word.to_le_bytes());
        sum = sum.wrapping_add(word);
    }
    sum
}

#[cfg(windows)]
fn read_u64_le_at(buf: &[u8], word_idx: usize) -> u64 {
    let off = word_idx * 8;
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[cfg(windows)]
fn verify_nvme_block_sentinels(context: &'static str, buf: &[u8], first_block_idx: usize) -> Result<()> {
    let blocks_in_buf = buf.len() / NVME_RAND_CHUNK_BYTES;
    let words_per_1m = NVME_RAND_CHUNK_BYTES / 8;
    let sample_positions = [0usize, words_per_1m / 3, (2 * words_per_1m) / 3, words_per_1m - 1];
    for b in 0..blocks_in_buf {
        let block_slice = &buf[b * NVME_RAND_CHUNK_BYTES..(b + 1) * NVME_RAND_CHUNK_BYTES];
        let block_idx = first_block_idx + b;
        for &word_idx in &sample_positions {
            let expected = nvme_block_word(block_idx, word_idx);
            let actual = read_u64_le_at(block_slice, word_idx);
            verify_checksum_u64(context, expected, actual)?;
        }
    }
    Ok(())
}

#[cfg(windows)]
fn write_nvme_bench_file(path: &Path, total_bytes: usize) -> Result<Vec<u64>> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            TandemError::win32_io(
                "create_dir_all",
                parent.display().to_string(),
                0,
                e.raw_os_error().unwrap_or(0) as u32,
                e.to_string(),
            )
        })?;
    }

    let wide = path_to_wide(path)?;
    // SAFETY: wide is NUL-terminated UTF-16; NO_BUFFERING | WRITE_THROUGH bypasses OS page cache.
    let raw_handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            GENERIC_WRITE,
            0,
            ptr::null_mut(),
            CREATE_ALWAYS,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH,
            ptr::null_mut(),
        )
    };
    if raw_handle == invalid_handle_value() || raw_handle.is_null() {
        let os_error = unsafe { GetLastError() };
        return Err(TandemError::win32_io(
            "CreateFileW(write)",
            path.display().to_string(),
            0,
            os_error,
            "failed to create unbuffered NVMe benchmark temp file",
        ));
    }
    let file = Win32Handle(raw_handle);

    let mut chunk_buf = AlignedIoBuffer::alloc(NVME_SEQ_CHUNK_BYTES)?;
    let num_1m_blocks = total_bytes / NVME_RAND_CHUNK_BYTES;
    let mut block_checksums = Vec::with_capacity(num_1m_blocks);
    let num_4m_chunks = total_bytes / NVME_SEQ_CHUNK_BYTES;

    for chunk_idx in 0..num_4m_chunks {
        let base_block = chunk_idx * 4;
        for sub in 0..4 {
            let start = sub * NVME_RAND_CHUNK_BYTES;
            let end = start + NVME_RAND_CHUNK_BYTES;
            let csum = fill_nvme_1m_block(&mut chunk_buf.as_mut_slice()[start..end], base_block + sub);
            block_checksums.push(csum);
        }

        let mut written: u32 = 0;
        // SAFETY: Buffer is 4 KiB-aligned, size is 4 MiB (multiple of sector size), file is open for write.
        let ok = unsafe {
            WriteFile(
                file.raw(),
                chunk_buf.as_ptr().cast::<c_void>(),
                NVME_SEQ_CHUNK_BYTES as u32,
                &mut written,
                ptr::null_mut(),
            )
        };
        if ok == 0 || written as usize != NVME_SEQ_CHUNK_BYTES {
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::win32_io(
                "WriteFile",
                path.display().to_string(),
                (chunk_idx * NVME_SEQ_CHUNK_BYTES) as u64,
                os_error,
                format!(
                    "expected to write {NVME_SEQ_CHUNK_BYTES} bytes, wrote {written}"
                ),
            ));
        }
    }

    // SAFETY: FlushFileBuffers commits metadata and data before closing handle.
    let flushed = unsafe { FlushFileBuffers(file.raw()) };
    if flushed == 0 {
        let os_error = unsafe { GetLastError() };
        return Err(TandemError::win32_io(
            "FlushFileBuffers",
            path.display().to_string(),
            total_bytes as u64,
            os_error,
            "failed to flush NVMe benchmark temp file",
        ));
    }

    Ok(block_checksums)
}

#[cfg(windows)]
fn open_nvme_direct_read(path: &Path) -> Result<Win32Handle> {
    let wide = path_to_wide(path)?;
    // SAFETY: wide is NUL-terminated UTF-16; NO_BUFFERING | OVERLAPPED enables true async Direct I/O.
    let raw_handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ,
            ptr::null_mut(),
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
            ptr::null_mut(),
        )
    };
    if raw_handle == invalid_handle_value() || raw_handle.is_null() {
        let os_error = unsafe { GetLastError() };
        return Err(TandemError::win32_io(
            "CreateFileW(read)",
            path.display().to_string(),
            0,
            os_error,
            "failed to open NVMe benchmark file with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED",
        ));
    }
    Ok(Win32Handle(raw_handle))
}

#[cfg(windows)]
struct IoSlot {
    buf: AlignedIoBuffer,
    event: Win32Handle,
    overlapped: Box<Overlapped>,
    pending: bool,
    first_block_idx: usize,
    offset_bytes: u64,
}

#[cfg(windows)]
impl IoSlot {
    fn new(chunk_bytes: usize, path_str: &str) -> Result<Self> {
        let buf = AlignedIoBuffer::alloc(chunk_bytes)?;
        // SAFETY: Creates an unnamed manual-reset Win32 event initially nonsignaled.
        let ev_raw = unsafe { CreateEventW(ptr::null_mut(), 1, 0, ptr::null()) };
        if ev_raw.is_null() {
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::win32_io(
                "CreateEventW",
                path_str.to_string(),
                0,
                os_error,
                "failed to create overlapped I/O event",
            ));
        }
        let event = Win32Handle(ev_raw);
        let overlapped = Box::new(Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            h_event: event.raw(),
        });
        Ok(Self {
            buf,
            event,
            overlapped,
            pending: false,
            first_block_idx: 0,
            offset_bytes: 0,
        })
    }
}

#[cfg(windows)]
struct IoSlotDrainGuard<'a> {
    file: *mut c_void,
    slots: &'a mut [IoSlot],
}

#[cfg(windows)]
impl Drop for IoSlotDrainGuard<'_> {
    fn drop(&mut self) {
        let any_pending = self.slots.iter().any(|s| s.pending);
        if !any_pending {
            return;
        }
        // SAFETY: Cancel and drain all pending overlapped reads before buffers/Overlapped structs drop.
        unsafe {
            let _ = CancelIoEx(self.file, ptr::null_mut());
            for slot in self.slots.iter_mut() {
                if slot.pending {
                    let mut transferred: u32 = 0;
                    let _ = GetOverlappedResult(
                        self.file,
                        slot.overlapped.as_mut(),
                        &mut transferred,
                        1,
                    );
                    slot.pending = false;
                }
            }
        }
    }
}

#[cfg(windows)]
enum SubmitState {
    Pending,
    Completed(u32),
}

#[cfg(windows)]
fn submit_overlapped_read(
    file: *mut c_void,
    path_str: &str,
    slot: &mut IoSlot,
    first_block_idx: usize,
    chunk_bytes: usize,
) -> Result<SubmitState> {
    let offset_bytes = (first_block_idx as u64) * (NVME_RAND_CHUNK_BYTES as u64);
    // SAFETY: Reset manual-reset event before starting new overlapped operation.
    if unsafe { ResetEvent(slot.event.raw()) } == 0 {
        let os_error = unsafe { GetLastError() };
        return Err(TandemError::win32_io(
            "ResetEvent",
            path_str.to_string(),
            offset_bytes,
            os_error,
            "failed to reset overlapped event",
        ));
    }

    slot.overlapped.internal = 0;
    slot.overlapped.internal_high = 0;
    slot.overlapped.offset = (offset_bytes & 0xFFFF_FFFF) as u32;
    slot.overlapped.offset_high = (offset_bytes >> 32) as u32;
    slot.overlapped.h_event = slot.event.raw();
    slot.first_block_idx = first_block_idx;
    slot.offset_bytes = offset_bytes;

    // SAFETY: slot.buf is 4 KiB aligned, offset and chunk_bytes are multiples of 1 MiB,
    // and slot.overlapped is heap-pinned inside Box<Overlapped> until drained.
    let ok = unsafe {
        ReadFile(
            file,
            slot.buf.as_mut_ptr().cast::<c_void>(),
            chunk_bytes as u32,
            ptr::null_mut(),
            slot.overlapped.as_mut(),
        )
    };
    if ok != 0 {
        let mut transferred: u32 = 0;
        let res = unsafe {
            GetOverlappedResult(file, slot.overlapped.as_mut(), &mut transferred, 1)
        };
        if res == 0 {
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::win32_io(
                "GetOverlappedResult(sync)",
                path_str.to_string(),
                offset_bytes,
                os_error,
                "failed to retrieve synchronous overlapped read count",
            ));
        }
        return Ok(SubmitState::Completed(transferred));
    }

    let os_error = unsafe { GetLastError() };
    if os_error == ERROR_IO_PENDING {
        slot.pending = true;
        Ok(SubmitState::Pending)
    } else {
        Err(TandemError::win32_io(
            "ReadFile",
            path_str.to_string(),
            offset_bytes,
            os_error,
            "unbuffered overlapped ReadFile failed",
        ))
    }
}

#[cfg(windows)]
fn run_nvme_pass(
    metric_name: &'static str,
    file: *mut c_void,
    path_str: &str,
    schedule: &[usize],
    chunk_bytes: usize,
    queue_depth: usize,
    full_checksum_blocks: Option<&[u64]>,
) -> Result<f64> {
    let qd = queue_depth.max(1).min(schedule.len().max(1)).min(64);
    let mut slots = Vec::with_capacity(qd);
    for _ in 0..qd {
        slots.push(IoSlot::new(chunk_bytes, path_str)?);
    }

    let drain_guard = IoSlotDrainGuard {
        file,
        slots: &mut slots,
    };

    let mut next_op = 0usize;
    let mut completed = 0usize;
    let total_ops = schedule.len();
    let total_bytes = (total_ops as f64) * (chunk_bytes as f64);

    let t0 = Instant::now();

    // Prime queue up to QD
    for slot_idx in 0..drain_guard.slots.len() {
        while next_op < total_ops {
            let block_idx = schedule[next_op];
            next_op += 1;
            let slot = &mut drain_guard.slots[slot_idx];
            match submit_overlapped_read(file, path_str, slot, block_idx, chunk_bytes)? {
                SubmitState::Pending => break,
                SubmitState::Completed(transferred) => {
                    if transferred as usize != chunk_bytes {
                        return Err(TandemError::win32_io(
                            "ReadFile",
                            path_str.to_string(),
                            slot.offset_bytes,
                            0,
                            format!("short read: expected {chunk_bytes} bytes, got {transferred}"),
                        ));
                    }
                    verify_nvme_block_sentinels(metric_name, slot.buf.as_slice(), block_idx)?;
                    if let Some(expected_blocks) = full_checksum_blocks {
                        verify_full_nvme_chunk(
                            metric_name,
                            slot.buf.as_slice(),
                            block_idx,
                            expected_blocks,
                        )?;
                    }
                    completed += 1;
                }
            }
        }
    }

    let mut wait_handles = Vec::with_capacity(qd);
    let mut wait_slot_indices = Vec::with_capacity(qd);

    while completed < total_ops {
        wait_handles.clear();
        wait_slot_indices.clear();
        for (idx, slot) in drain_guard.slots.iter().enumerate() {
            if slot.pending {
                wait_handles.push(slot.event.raw());
                wait_slot_indices.push(idx);
            }
        }
        if wait_handles.is_empty() {
            break;
        }

        // SAFETY: wait_handles contains 1..=64 valid Win32 event handles for currently pending slots.
        let wait_res = unsafe {
            WaitForMultipleObjects(
                wait_handles.len() as u32,
                wait_handles.as_ptr(),
                0,
                INFINITE,
            )
        };
        if wait_res < WAIT_OBJECT_0 || wait_res >= WAIT_OBJECT_0 + wait_handles.len() as u32 {
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::win32_io(
                "WaitForMultipleObjects",
                path_str.to_string(),
                0,
                os_error,
                format!("unexpected wait return code 0x{wait_res:08x}"),
            ));
        }

        let ready_pos = (wait_res - WAIT_OBJECT_0) as usize;
        let slot_idx = wait_slot_indices[ready_pos];
        let slot = &mut drain_guard.slots[slot_idx];
        let mut transferred: u32 = 0;
        // SAFETY: slot.event was just signaled for this slot's overlapped read.
        let ok = unsafe {
            GetOverlappedResult(file, slot.overlapped.as_mut(), &mut transferred, 1)
        };
        slot.pending = false;
        if ok == 0 {
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::win32_io(
                "GetOverlappedResult",
                path_str.to_string(),
                slot.offset_bytes,
                os_error,
                "overlapped Direct I/O read completion failed",
            ));
        }
        if transferred as usize != chunk_bytes {
            return Err(TandemError::win32_io(
                "GetOverlappedResult",
                path_str.to_string(),
                slot.offset_bytes,
                0,
                format!("short read: expected {chunk_bytes} bytes, got {transferred}"),
            ));
        }
        let finished_block = slot.first_block_idx;
        verify_nvme_block_sentinels(metric_name, slot.buf.as_slice(), finished_block)?;
        if let Some(expected_blocks) = full_checksum_blocks {
            verify_full_nvme_chunk(
                metric_name,
                slot.buf.as_slice(),
                finished_block,
                expected_blocks,
            )?;
        }
        completed += 1;

        while next_op < total_ops {
            let block_idx = schedule[next_op];
            next_op += 1;
            match submit_overlapped_read(file, path_str, slot, block_idx, chunk_bytes)? {
                SubmitState::Pending => break,
                SubmitState::Completed(sync_transferred) => {
                    if sync_transferred as usize != chunk_bytes {
                        return Err(TandemError::win32_io(
                            "ReadFile",
                            path_str.to_string(),
                            slot.offset_bytes,
                            0,
                            format!(
                                "short read: expected {chunk_bytes} bytes, got {sync_transferred}"
                            ),
                        ));
                    }
                    verify_nvme_block_sentinels(metric_name, slot.buf.as_slice(), block_idx)?;
                    if let Some(expected_blocks) = full_checksum_blocks {
                        verify_full_nvme_chunk(
                            metric_name,
                            slot.buf.as_slice(),
                            block_idx,
                            expected_blocks,
                        )?;
                    }
                    completed += 1;
                }
            }
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    drop(drain_guard);
    bytes_per_sec_to_gbs(total_bytes, elapsed_s)
}

#[cfg(windows)]
fn verify_full_nvme_chunk(
    context: &'static str,
    buf: &[u8],
    first_block_idx: usize,
    expected_blocks: &[u64],
) -> Result<()> {
    let blocks = buf.len() / NVME_RAND_CHUNK_BYTES;
    for b in 0..blocks {
        let slice = &buf[b * NVME_RAND_CHUNK_BYTES..(b + 1) * NVME_RAND_CHUNK_BYTES];
        let actual = sum_bytes_as_u64(slice);
        let expected = expected_blocks[first_block_idx + b];
        verify_checksum_u64(context, expected, actual)?;
    }
    Ok(())
}

#[cfg(windows)]
fn deterministic_permutation(len: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    let mut state = seed | 1;
    for i in (1..len).rev() {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let rnd = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let j = (rnd as usize) % (i + 1);
        order.swap(i, j);
    }
    order
}

#[cfg(not(windows))]
fn bench_nvme_direct_io(_config: &BenchHwConfig) -> Result<Vec<MetricStats>> {
    Err(only_on_windows("bench_nvme_direct_io"))
}

#[cfg(windows)]
fn bench_nvme_direct_io(config: &BenchHwConfig) -> Result<Vec<MetricStats>> {
    let path = config
        .nvme_temp_path
        .clone()
        .unwrap_or_else(|| PathBuf::from(".cache").join("bench_io.tmp"));
    let path_str = path.display().to_string();

    // Declared first so TempBenchFile::drop always runs AFTER all Win32 file handles close.
    let _temp_file = TempBenchFile::new(path.clone());

    let block_checksums = write_nvme_bench_file(&path, config.nvme_bytes)?;
    let num_1m_blocks = block_checksums.len();
    let seq_schedule: Vec<usize> = (0..num_1m_blocks).step_by(4).collect();

    let file = open_nvme_direct_read(&path)?;

    // Full untimed byte-for-byte checksum verification pass proving file integrity on NVMe.
    let _ = run_nvme_pass(
        "nvme_full_verify",
        file.raw(),
        &path_str,
        &seq_schedule,
        NVME_SEQ_CHUNK_BYTES,
        2,
        Some(&block_checksums),
    )?;

    // 1. Sequential 4 MiB Direct I/O (QD=2 keeps NVMe command queue fed with 8 MiB aligned RAM)
    let mut seq_samples = Vec::with_capacity(config.runs);
    for iter in 0..(config.warmup_runs + config.runs) {
        let gbs = run_nvme_pass(
            "nvme_direct_seq_4m_gbs",
            file.raw(),
            &path_str,
            &seq_schedule,
            NVME_SEQ_CHUNK_BYTES,
            2,
            None,
        )?;
        if iter >= config.warmup_runs {
            seq_samples.push(gbs);
        }
    }
    let seq_stats = compute_stats("nvme_direct_seq_4m_gbs", "GB/s", &seq_samples, true)?;

    // 2. Random 1 MiB Direct I/O at QD=1, QD=4, QD=8
    let mut metrics = vec![seq_stats];
    for &(name, qd) in &[
        ("nvme_direct_rand_1m_qd1_gbs", 1usize),
        ("nvme_direct_rand_1m_qd4_gbs", 4usize),
        ("nvme_direct_rand_1m_qd8_gbs", 8usize),
    ] {
        let mut samples = Vec::with_capacity(config.runs);
        for iter in 0..(config.warmup_runs + config.runs) {
            let seed = 0x5441_4E44_454D_0001u64 ^ ((qd as u64) << 16) ^ (iter as u64);
            let schedule = deterministic_permutation(num_1m_blocks, seed);
            let gbs = run_nvme_pass(
                name,
                file.raw(),
                &path_str,
                &schedule,
                NVME_RAND_CHUNK_BYTES,
                qd,
                None,
            )?;
            if iter >= config.warmup_runs {
                samples.push(gbs);
            }
        }
        metrics.push(compute_stats(name, "GB/s", &samples, true)?);
    }

    drop(file);
    Ok(metrics)
}

fn bytes_per_ms_to_gbs(bytes: f64, elapsed_ms: f64) -> Result<f64> {
    if !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
        return Err(TandemError::verification_failed(
            "bytes_per_ms_to_gbs",
            format!("non-positive GPU elapsed_ms: {elapsed_ms}"),
        ));
    }
    // bytes / (elapsed_ms * 1e-3 s) / 1e9 = bytes / (elapsed_ms * 1e6)
    Ok(bytes / (elapsed_ms * 1_000_000.0))
}

fn bytes_per_sec_to_gbs(bytes: f64, elapsed_s: f64) -> Result<f64> {
    if !elapsed_s.is_finite() || elapsed_s <= 0.0 {
        return Err(TandemError::verification_failed(
            "bytes_per_sec_to_gbs",
            format!("non-positive elapsed_s: {elapsed_s}"),
        ));
    }
    Ok(bytes / (elapsed_s * 1_000_000_000.0))
}

fn sample_warm_gpu_telemetry(
    ctx: &CudaContext,
    stream: &CudaStream,
    fill_fn: &CudaFunction,
    vram_copy_fn: &CudaFunction,
    config: &BenchHwConfig,
) -> Result<Option<GpuTelemetry>> {
    // Queue a brief asynchronous VRAM copy burst during nvidia-smi polling on full runs so
    // telemetry captures active P0 clocks/power instead of post-idle P8 downclocking.
    if config.runs >= 3 && config.vram_bytes >= 64 * MIB {
        let burst_bytes = config.vram_bytes.min(256 * MIB);
        let num_vec4 = burst_bytes / 16;
        let grid_blocks = num_vec4
            .div_ceil(BLOCK_SIZE as usize)
            .min(MAX_VRAM_GRID_BLOCKS)
            .max(1) as u32;
        let cfg = LaunchConfig {
            grid: [grid_blocks, 1, 1],
            block: [BLOCK_SIZE, 1, 1],
            shared_mem_bytes: 0,
        };
        let d_a = ctx.alloc(burst_bytes)?;
        let d_b = ctx.alloc(burst_bytes)?;
        launch_fill_pattern(fill_fn, stream, &d_a, num_vec4)?;
        for _ in 0..240 {
            let mut src_ptr = d_a.ptr().as_raw();
            let mut dst_ptr = d_b.ptr().as_raw();
            let mut count = num_vec4 as u64;
            let mut params: [*mut c_void; 3] = [
                (&mut src_ptr as *mut u64).cast::<c_void>(),
                (&mut dst_ptr as *mut u64).cast::<c_void>(),
                (&mut count as *mut u64).cast::<c_void>(),
            ];
            // SAFETY: d_a and d_b stay alive past stream.synchronize() below.
            unsafe {
                vram_copy_fn.launch(stream, cfg, &mut params)?;
            }
        }
        let telemetry = query_gpu_telemetry(config.ordinal);
        stream.synchronize()?;
        return Ok(telemetry);
    }

    Ok(query_gpu_telemetry(config.ordinal))
}

fn query_gpu_telemetry(ordinal: DeviceOrdinal) -> Option<GpuTelemetry> {
    let output = Command::new("nvidia-smi")
        .args([
            "-i",
            &ordinal.index().to_string(),
            "--query-gpu=temperature.gpu,power.draw,enforced.power.limit,power.limit,clocks.current.graphics,clocks.current.sm,clocks.current.memory,pstate",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 8 {
        return None;
    }
    Some(GpuTelemetry {
        temperature_c: parse_opt_f64(parts[0]),
        power_draw_w: parse_opt_f64(parts[1]),
        power_limit_w: parse_opt_f64(parts[2]).or_else(|| parse_opt_f64(parts[3])),
        graphics_clock_mhz: parse_opt_u32(parts[4]),
        sm_clock_mhz: parse_opt_u32(parts[5]),
        memory_clock_mhz: parse_opt_u32(parts[6]),
        pstate: if parts[7].is_empty() || parts[7].contains("N/A") {
            None
        } else {
            Some(parts[7].to_string())
        },
    })
}

fn parse_opt_f64(text: &str) -> Option<f64> {
    if text.is_empty() || text.contains("N/A") {
        None
    } else {
        text.parse::<f64>().ok()
    }
}

fn parse_opt_u32(text: &str) -> Option<u32> {
    if text.is_empty() || text.contains("N/A") {
        None
    } else {
        text.parse::<u32>().ok()
    }
}

pub fn format_bench_hw_text(report: &HwBenchReport) -> String {
    let mut out = String::new();
    let l2_mib = report.l2_cache_bytes as f64 / (MIB as f64);
    out.push_str(&format!(
        "TANDEM Hardware Roofline Benchmark (runs={}, warmup={}, device={} \"{}\", sm_{}, {} SMs, {:.2} MiB L2, {} logical CPUs)\n",
        report.runs,
        report.warmup_runs,
        report.ordinal.index(),
        report.device_name,
        report.compute_capability.replace('.', ""),
        report.multiprocessor_count,
        l2_mib,
        report.logical_cpus,
    ));
    out.push_str(&format!(
        "VRAM free: {:.2} MiB before -> {:.2} MiB after / {:.2} MiB total\n",
        report.vram_free_before_bytes as f64 / (MIB as f64),
        report.vram_free_after_bytes as f64 / (MIB as f64),
        report.vram_total_bytes as f64 / (MIB as f64),
    ));
    if let Some(t) = &report.gpu_telemetry {
        out.push_str(&format!(
            "Warm GPU telemetry: temp={} C | power={}/{} W | clocks gfx/sm/mem={}/{}/{} MHz | pstate={}\n",
            fmt_opt_f64(t.temperature_c, 1),
            fmt_opt_f64(t.power_draw_w, 2),
            fmt_opt_f64(t.power_limit_w, 2),
            fmt_opt_u32(t.graphics_clock_mhz),
            fmt_opt_u32(t.sm_clock_mhz),
            fmt_opt_u32(t.memory_clock_mhz),
            t.pstate.as_deref().unwrap_or("N/A"),
        ));
    }
    out.push_str("\n");
    out.push_str(&format!(
        "{:<30} {:>10} {:>10} {:>10} {:>8} {:>6} {:>8} {:>5}\n",
        "Metric", "Median", "Min", "Max", "Spread%", "Unit", "Checksum", "Runs"
    ));
    out.push_str(&"-".repeat(95));
    out.push('\n');
    for m in &report.metrics {
        let precision = if m.unit == "ms" { 3 } else { 2 };
        out.push_str(&format!(
            "{:<30} {:>10.*} {:>10.*} {:>10.*} {:>7.2}% {:>6} {:>8} {:>5}\n",
            m.name,
            precision,
            m.median,
            precision,
            m.min,
            precision,
            m.max,
            m.spread_pct,
            m.unit,
            if m.checksum_ok { "PASS" } else { "FAIL" },
            m.runs,
        ));
    }
    out.push_str(&format!(
        "\nWDDM 200-kernel CUDA Graph speedup: {:.2}x (eager median / graph median)\n",
        report.wddm_graph_speedup_x
    ));
    out
}

pub fn format_bench_hw_json(report: &HwBenchReport) -> String {
    let mut metrics_json = String::from("[");
    for (idx, m) in report.metrics.iter().enumerate() {
        if idx > 0 {
            metrics_json.push(',');
        }
        metrics_json.push_str(&format!(
            "{{\"name\":\"{}\",\"unit\":\"{}\",\"runs\":{},\"median\":{:.6},\"min\":{:.6},\"max\":{:.6},\"spread_pct\":{:.4},\"checksum_ok\":{}}}",
            json_escape(&m.name),
            json_escape(&m.unit),
            m.runs,
            m.median,
            m.min,
            m.max,
            m.spread_pct,
            m.checksum_ok,
        ));
    }
    metrics_json.push(']');

    let telemetry_json = match &report.gpu_telemetry {
        Some(t) => format!(
            "{{\"temperature_c\":{},\"power_draw_w\":{},\"power_limit_w\":{},\"graphics_clock_mhz\":{},\"sm_clock_mhz\":{},\"memory_clock_mhz\":{},\"pstate\":{}}}",
            json_opt_f64(t.temperature_c),
            json_opt_f64(t.power_draw_w),
            json_opt_f64(t.power_limit_w),
            json_opt_u32(t.graphics_clock_mhz),
            json_opt_u32(t.sm_clock_mhz),
            json_opt_u32(t.memory_clock_mhz),
            match &t.pstate {
                Some(p) => format!("\"{}\"", json_escape(p)),
                None => "null".to_string(),
            },
        ),
        None => "null".to_string(),
    };

    format!(
        "{{\
\"ordinal\":{},\
\"device_name\":\"{}\",\
\"compute_capability\":\"{}\",\
\"multiprocessor_count\":{},\
\"l2_cache_bytes\":{},\
\"vram_free_before_bytes\":{},\
\"vram_free_after_bytes\":{},\
\"vram_total_bytes\":{},\
\"logical_cpus\":{},\
\"runs\":{},\
\"warmup_runs\":{},\
\"skip_nvme\":{},\
\"wddm_graph_speedup_x\":{:.4},\
\"gpu_telemetry\":{},\
\"metrics\":{}\
}}",
        report.ordinal.index(),
        json_escape(&report.device_name),
        json_escape(&report.compute_capability),
        report.multiprocessor_count,
        report.l2_cache_bytes,
        report.vram_free_before_bytes,
        report.vram_free_after_bytes,
        report.vram_total_bytes,
        report.logical_cpus,
        report.runs,
        report.warmup_runs,
        report.skip_nvme,
        report.wddm_graph_speedup_x,
        telemetry_json,
        metrics_json,
    )
}

fn fmt_opt_f64(val: Option<f64>, prec: usize) -> String {
    match val {
        Some(v) => format!("{v:.prec$}"),
        None => "N/A".to_string(),
    }
}

fn fmt_opt_u32(val: Option<u32>) -> String {
    match val {
        Some(v) => v.to_string(),
        None => "N/A".to_string(),
    }
}

fn json_opt_f64(val: Option<f64>) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:.3}"),
        _ => "null".to_string(),
    }
}

fn json_opt_u32(val: Option<u32>) -> String {
    match val {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_stats_handles_odd_even_and_spread() {
        let odd = compute_stats("vram_read_gbs", "GB/s", &[320.0, 300.0, 310.0, 315.0, 305.0], true)
            .expect("odd sample stats must succeed");
        assert_eq!(odd.runs, 5);
        assert_eq!(odd.min, 300.0);
        assert_eq!(odd.max, 320.0);
        assert_eq!(odd.median, 310.0);
        assert!((odd.spread_pct - ((20.0 / 310.0) * 100.0)).abs() < 1e-9);
        assert!(odd.checksum_ok);

        let even = compute_stats("pcie_h2d_pinned_gbs", "GB/s", &[14.4, 14.0, 14.2, 14.6], true)
            .expect("even sample stats must succeed");
        assert_eq!(even.runs, 4);
        assert_eq!(even.min, 14.0);
        assert_eq!(even.max, 14.6);
        assert!((even.median - 14.3).abs() < 1e-9);
        assert!((even.spread_pct - ((0.6 / 14.3) * 100.0)).abs() < 1e-9);

        let failed_flag = compute_stats("broken", "GB/s", &[10.0], false).expect("single sample");
        assert!(!failed_flag.checksum_ok);
        assert_eq!(failed_flag.spread_pct, 0.0);

        assert!(matches!(
            compute_stats("empty", "GB/s", &[], true),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            compute_stats("nan", "GB/s", &[1.0, f64::NAN], true),
            Err(TandemError::InvalidInput { .. })
        ));
    }

    #[test]
    fn checksum_verification_detects_mismatch_and_non_finite() {
        verify_checksum_f64("test_ok", 100.0, 100.0, 1e-3).expect("exact match must pass");
        verify_checksum_u64("test_u64_ok", 0xDEAD_BEEF, 0xDEAD_BEEF)
            .expect("exact u64 match must pass");

        let err_f64 = verify_checksum_f64("test_f64_bad", 100.0, 99.5, 1e-3)
            .expect_err("f64 mismatch must fail");
        assert!(matches!(err_f64, TandemError::VerificationFailed { .. }));

        let err_nan = verify_checksum_f64("test_nan", 100.0, f64::NAN, 1e-3)
            .expect_err("NaN checksum must fail");
        assert!(matches!(err_nan, TandemError::VerificationFailed { .. }));

        let err_u64 = verify_checksum_u64("test_u64_bad", 0x1111, 0x2222)
            .expect_err("u64 mismatch must fail");
        assert!(matches!(err_u64, TandemError::VerificationFailed { .. }));
    }

    #[test]
    fn json_formatting_produces_valid_structure() {
        let report = HwBenchReport {
            ordinal: DeviceOrdinal(0),
            device_name: "RTX \"5050\"\\Test".to_string(),
            compute_capability: "12.0".to_string(),
            multiprocessor_count: 20,
            l2_cache_bytes: 33_554_432,
            vram_free_before_bytes: 6_000_000_000,
            vram_free_after_bytes: 6_000_000_000,
            vram_total_bytes: 8_546_942_976,
            logical_cpus: 32,
            runs: 7,
            warmup_runs: 2,
            skip_nvme: false,
            metrics: vec![
                compute_stats("vram_read_gbs", "GB/s", &[320.0, 322.0, 324.0], true).unwrap(),
                compute_stats("wddm_200_graph_ms", "ms", &[0.17, 0.18, 0.19], true).unwrap(),
            ],
            wddm_graph_speedup_x: 9.5,
            gpu_telemetry: Some(GpuTelemetry {
                temperature_c: Some(54.0),
                power_draw_w: Some(42.5),
                power_limit_w: Some(90.78),
                graphics_clock_mhz: Some(2550),
                sm_clock_mhz: Some(2550),
                memory_clock_mhz: Some(12000),
                pstate: Some("P0".to_string()),
            }),
        };

        let json = format_bench_hw_json(&report);
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"device_name\":\"RTX \\\"5050\\\"\\\\Test\""));
        assert!(json.contains("\"metrics\":["));
        assert!(json.contains("\"name\":\"vram_read_gbs\""));
        assert!(json.contains("\"checksum_ok\":true"));
        assert!(json.contains("\"wddm_graph_speedup_x\":9.5000"));
        assert!(json.contains("\"pstate\":\"P0\""));
        // Verify balanced braces and brackets
        let mut depth_brace = 0i32;
        let mut depth_bracket = 0i32;
        let mut in_str = false;
        let mut escaped = false;
        for ch in json.chars() {
            if in_str {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_str = false;
                }
            } else {
                match ch {
                    '"' => in_str = true,
                    '{' => depth_brace += 1,
                    '}' => depth_brace -= 1,
                    '[' => depth_bracket += 1,
                    ']' => depth_bracket -= 1,
                    _ => {}
                }
            }
            assert!(depth_brace >= 0 && depth_bracket >= 0);
        }
        assert!(!in_str);
        assert_eq!(depth_brace, 0);
        assert_eq!(depth_bracket, 0);
    }

    #[test]
    fn fast_gpu_cpu_and_direct_io_smoke_passes_and_cleans_temp_file() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let temp_path = PathBuf::from(".cache").join("bench_io_unit_test.tmp");
        let cfg = BenchHwConfig {
            ordinal: DeviceOrdinal(0),
            runs: 1,
            warmup_runs: 1,
            skip_nvme: false,
            vram_bytes: MIB,
            l2_bytes: 256 * 1024,
            l2_iters: 4,
            pcie_bytes: MIB,
            graph_launches: 16,
            cpu_bytes: 4 * MIB,
            nvme_bytes: 4 * MIB,
            nvme_temp_path: Some(temp_path.clone()),
        };

        let report = run_hw_benchmarks(cfg).expect("fast hardware benchmark smoke must pass");
        assert!(
            !temp_path.exists(),
            "NVMe temp file {} must be deleted after benchmark completes",
            temp_path.display()
        );
        assert_eq!(report.metrics.len(), 16);
        assert!(report.metrics.iter().all(|m| m.checksum_ok && m.median > 0.0));
        assert!(report.wddm_graph_speedup_x > 0.0);

        let text = format_bench_hw_text(&report);
        assert!(text.contains("vram_read_gbs"));
        assert!(text.contains("nvme_direct_rand_1m_qd8_gbs"));
        let json = format_bench_hw_json(&report);
        assert!(json.contains("\"nvme_direct_seq_4m_gbs\""));
    }
}
