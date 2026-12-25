pub mod address_range;
pub mod driver;
pub mod failure;
pub mod graph;
pub mod nvrtc;

use std::ffi::{CString, c_char, c_void};
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

use crate::cuda::driver::{
    CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
    CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, CU_DEVICE_ATTRIBUTE_WARP_SIZE, CU_EVENT_DEFAULT,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_NON_BLOCKING, CUDA_SUCCESS, CudaDriverApi,
};
use crate::cuda::failure::Failure;
use crate::cuda::nvrtc::{NvrtcCompiler, NvrtcVersion};
use crate::error::{Result, TandemError};

pub const SMOKE_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smoke.ptx"));
pub const BENCH_BW_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bench_bw.ptx"));

const DEFAULT_BLOCK_SIZE: u32 = 256;
const MAX_SMOKE_GRID_BLOCKS: u32 = 65_535;
const SMOKE_TOLERANCE_F32: f32 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DevicePtr(pub u64);

impl DevicePtr {
    pub const fn null() -> Self {
        Self(0)
    }

    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    pub const fn as_raw(self) -> u64 {
        self.0
    }

    pub const fn byte_add(self, bytes: usize) -> Self {
        Self(self.0 + bytes as u64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceOrdinal(pub u32);

impl DeviceOrdinal {
    pub const fn index(self) -> u32 {
        self.0
    }

    pub fn as_i32(self) -> Result<i32> {
        i32::try_from(self.0).map_err(|_| {
            TandemError::invalid_input(
                "DeviceOrdinal::as_i32",
                format!("device ordinal {} exceeds i32::MAX", self.0),
            )
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
}

impl LaunchConfig {
    pub fn linear_1d(element_count: usize, block_size: u32) -> Result<Self> {
        if element_count == 0 {
            return Err(TandemError::invalid_input(
                "LaunchConfig::linear_1d",
                "element_count must be greater than 0",
            ));
        }
        if block_size == 0 {
            return Err(TandemError::invalid_input(
                "LaunchConfig::linear_1d",
                "block_size must be greater than 0",
            ));
        }
        let blocks_needed = element_count.div_ceil(block_size as usize);
        let grid_x = u32::try_from(blocks_needed)
            .unwrap_or(MAX_SMOKE_GRID_BLOCKS)
            .min(MAX_SMOKE_GRID_BLOCKS)
            .max(1);
        Ok(Self {
            grid: [grid_x, 1, 1],
            block: [block_size, 1, 1],
            shared_mem_bytes: 0,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if self.grid.contains(&0) {
            return Err(TandemError::invalid_input(
                "LaunchConfig::validate",
                format!("grid dimensions must be non-zero, got {:?}", self.grid),
            ));
        }
        if self.block.contains(&0) {
            return Err(TandemError::invalid_input(
                "LaunchConfig::validate",
                format!("block dimensions must be non-zero, got {:?}", self.block),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramInfo {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub ordinal: DeviceOrdinal,
    pub name: String,
    pub compute_capability_major: i32,
    pub compute_capability_minor: i32,
    pub multiprocessor_count: i32,
    pub l2_cache_bytes: i32,
    pub max_persisting_l2_cache_bytes: i32,
    pub max_threads_per_block: i32,
    pub warp_size: i32,
    pub clock_rate_khz: i32,
    pub memory_clock_rate_khz: i32,
    pub memory_bus_width_bits: i32,
    pub async_engine_count: i32,
    pub pci_bus_id: i32,
    pub pci_device_id: i32,
    pub free_vram_bytes: usize,
    pub total_vram_bytes: usize,
    pub driver_version: i32,
    pub nvrtc_version: NvrtcVersion,
}

impl DeviceInfo {
    pub const fn driver_version_major(&self) -> i32 {
        self.driver_version / 1000
    }

    pub const fn driver_version_minor(&self) -> i32 {
        (self.driver_version % 1000) / 10
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SmokeReport {
    pub ordinal: DeviceOrdinal,
    pub device_name: String,
    pub element_count: usize,
    pub max_abs_diff: f32,
    pub kernel_elapsed_ms: f32,
    pub vram_free_before_bytes: usize,
    pub vram_free_after_bytes: usize,
}

struct ContextInner {
    driver: Arc<CudaDriverApi>,
    failure: Failure,
    raw: *mut c_void,
    device: i32,
    ordinal: DeviceOrdinal,
}

impl ContextInner {
    fn check(&self, call: &'static str, code: i32) -> Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        Err(self.error_for_code(call, code))
    }

    fn error_for_code(&self, call: &'static str, code: i32) -> TandemError {
        let error = self.driver.error_for_code(call, code);
        self.failure.note(&error);
        error
    }

    fn map_alloc_error(&self, code: i32, requested_bytes: usize) -> TandemError {
        let error = self.driver.map_alloc_error(code, requested_bytes);
        self.failure.note(&error);
        error
    }

    fn make_current(&self) -> Result<()> {
        // SAFETY: self.raw is a live CUcontext owned by this ContextInner.
        let status = unsafe { (self.driver.cu_ctx_set_current)(self.raw) };
        self.check("cuCtxSetCurrent", status)
    }

    fn make_current_best_effort(&self) {
        // SAFETY: Used in Drop paths before destroying child handles; context is guaranteed alive by Rc.
        unsafe {
            let _ = (self.driver.cu_ctx_set_current)(self.raw);
        }
    }

    /// Waits for every kernel and copy on the context to finish.
    ///
    /// Drop paths that free memory a running kernel or copy could still touch call this first.
    /// No module or pinned buffer is created or dropped inside a graph capture in this engine,
    /// so this never runs while a stream is capturing.
    fn synchronize_best_effort(&self) {
        self.make_current_best_effort();
        // SAFETY: self.raw is a live CUcontext owned by this ContextInner.
        let status = unsafe { (self.driver.cu_ctx_synchronize)() };
        if status != CUDA_SUCCESS {
            eprintln!(
                "warning: {}",
                self.error_for_code("cuCtxSynchronize", status)
            );
        }
    }
}

impl Drop for ContextInner {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: All child DeviceBuffer/Stream/Event/Module handles hold Rc<ContextInner>
            // and therefore dropped before this runs.
            let status = unsafe { (self.driver.cu_ctx_destroy_v2)(self.raw) };
            if status != CUDA_SUCCESS {
                eprintln!(
                    "warning: {}",
                    self.error_for_code("cuCtxDestroy_v2", status)
                );
            }
        }
    }
}

pub struct CudaContext {
    inner: Rc<ContextInner>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl Clone for CudaContext {
    /// Another handle on the same `CUcontext`. The context lives until the last handle drops.
    fn clone(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
            _not_send_sync: PhantomData,
        }
    }
}

impl CudaContext {
    pub fn new(ordinal: DeviceOrdinal) -> Result<Self> {
        let driver = CudaDriverApi::load()?;
        let device = resolve_device(&driver, ordinal)?;

        let mut raw_ctx: *mut c_void = ptr::null_mut();
        // SAFETY: cuCtxCreate_v4 accepts null CUctxCreateParams* and binds the new context to this thread.
        let status = unsafe { (driver.cu_ctx_create_v4)(&mut raw_ctx, ptr::null_mut(), 0, device) };
        driver.check("cuCtxCreate_v4", status)?;

        Ok(Self {
            inner: Rc::new(ContextInner {
                driver,
                failure: Failure::default(),
                raw: raw_ctx,
                device,
                ordinal,
            }),
            _not_send_sync: PhantomData,
        })
    }

    pub fn ordinal(&self) -> DeviceOrdinal {
        self.inner.ordinal
    }

    /// The raw `CUcontext`. Two wrappers on the same device can hold different contexts, and
    /// memory from one is not valid in the other, so identity checks compare this.
    pub fn context_handle(&self) -> *mut c_void {
        self.inner.raw
    }

    pub fn make_current(&self) -> Result<()> {
        self.inner.make_current()
    }

    pub fn failure(&self) -> Option<&str> {
        self.inner.failure.cause()
    }

    pub fn synchronize(&self) -> Result<()> {
        self.inner.make_current()?;
        // SAFETY: Context is current on this thread.
        let status = unsafe { (self.inner.driver.cu_ctx_synchronize)() };
        self.inner.check("cuCtxSynchronize", status)
    }

    pub fn mem_info(&self) -> Result<VramInfo> {
        self.inner.make_current()?;
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        // SAFETY: Context is current and out-pointers are valid.
        let status = unsafe { (self.inner.driver.cu_mem_get_info_v2)(&mut free_bytes, &mut total_bytes) };
        self.inner.check("cuMemGetInfo_v2", status)?;
        Ok(VramInfo {
            free_bytes,
            total_bytes,
        })
    }

    pub fn device_name(&self) -> Result<String> {
        query_device_name(&self.inner.driver, self.inner.device)
    }

    pub fn alloc(&self, len_bytes: usize) -> Result<DeviceBuffer> {
        DeviceBuffer::alloc(self, len_bytes)
    }

    pub fn alloc_pinned(&self, len_bytes: usize) -> Result<PinnedHostBuffer> {
        PinnedHostBuffer::alloc(self, len_bytes)
    }

    pub fn create_stream(&self) -> Result<CudaStream> {
        CudaStream::new(self)
    }

    pub fn create_event(&self) -> Result<CudaEvent> {
        CudaEvent::new(self)
    }

    pub fn load_ptx(&self, ptx: &[u8]) -> Result<CudaModule> {
        CudaModule::load_ptx(self, ptx)
    }
}

/// Kernels load weights in aligned 16-byte units, so the unit that holds the last byte must be
/// readable in full.
const DEVICE_READ_GRANULE_BYTES: usize = 16;

pub struct DeviceBuffer {
    ctx: Rc<ContextInner>,
    ptr: DevicePtr,
    len_bytes: usize,
    _not_send_sync: PhantomData<*mut ()>,
}

impl DeviceBuffer {
    pub fn alloc(ctx: &CudaContext, len_bytes: usize) -> Result<Self> {
        if len_bytes == 0 {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::alloc",
                "allocation size must be greater than 0 bytes",
            ));
        }
        let padded_bytes = len_bytes
            .checked_next_multiple_of(DEVICE_READ_GRANULE_BYTES)
            .ok_or_else(|| {
                TandemError::invalid_input("DeviceBuffer::alloc", "allocation size overflow")
            })?;
        ctx.inner.make_current()?;
        let mut raw_ptr: u64 = 0;
        // SAFETY: Context is current and padded_bytes > 0.
        let status = unsafe { (ctx.inner.driver.cu_mem_alloc_v2)(&mut raw_ptr, padded_bytes) };
        if status != CUDA_SUCCESS {
            return Err(ctx.inner.map_alloc_error(status, padded_bytes));
        }
        Ok(Self {
            ctx: Rc::clone(&ctx.inner),
            ptr: DevicePtr(raw_ptr),
            len_bytes,
            _not_send_sync: PhantomData,
        })
    }

    pub fn ptr(&self) -> DevicePtr {
        self.ptr
    }

    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<()> {
        if src.len() != self.len_bytes {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::copy_from_host",
                format!(
                    "byte length mismatch: host slice has {} bytes, device buffer has {} bytes",
                    src.len(),
                    self.len_bytes
                ),
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: Context is current, dst holds self.len_bytes, and src has exact matching byte length.
        let status = unsafe {
            (self.ctx.driver.cu_memcpy_htod_v2)(
                self.ptr.as_raw(),
                src.as_ptr().cast::<c_void>(),
                self.len_bytes,
            )
        };
        self.ctx.check("cuMemcpyHtoD_v2", status)?;
        // SAFETY: Small pageable H2D copies may return after host staging while DMA is still queued
        // on stream 0; synchronizing stream 0 guarantees VRAM visibility to non-blocking streams.
        let sync_status = unsafe { (self.ctx.driver.cu_stream_synchronize)(ptr::null_mut()) };
        self.ctx.check("cuStreamSynchronize", sync_status)
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.len_bytes {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::copy_to_host",
                format!(
                    "byte length mismatch: host slice has {} bytes, device buffer has {} bytes",
                    dst.len(),
                    self.len_bytes
                ),
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: Context is current, src holds self.len_bytes, and dst has exact matching byte length.
        let status = unsafe {
            (self.ctx.driver.cu_memcpy_dtoh_v2)(
                dst.as_mut_ptr().cast::<c_void>(),
                self.ptr.as_raw(),
                self.len_bytes,
            )
        };
        self.ctx.check("cuMemcpyDtoH_v2", status)
    }

    /// # Safety
    /// The host slice `src` must remain valid and unmodified until the submitted copy completes on `stream`.
    pub unsafe fn copy_from_host_async(&mut self, src: &[u8], stream: &CudaStream) -> Result<()> {
        ensure_same_context("DeviceBuffer::copy_from_host_async", &self.ctx, &stream.ctx)?;
        if src.len() != self.len_bytes {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::copy_from_host_async",
                format!(
                    "byte length mismatch: host slice has {} bytes, device buffer has {} bytes",
                    src.len(),
                    self.len_bytes
                ),
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: Context is current, stream belongs to same context, sizes match.
        let status = unsafe {
            (self.ctx.driver.cu_memcpy_htod_async_v2)(
                self.ptr.as_raw(),
                src.as_ptr().cast::<c_void>(),
                self.len_bytes,
                stream.raw,
            )
        };
        self.ctx.check("cuMemcpyHtoDAsync_v2", status)
    }

    /// # Safety
    /// The host slice `dst` must remain valid and exclusively accessible to the GPU until the submitted
    /// copy completes on `stream`.
    pub unsafe fn copy_to_host_async(&self, dst: &mut [u8], stream: &CudaStream) -> Result<()> {
        ensure_same_context("DeviceBuffer::copy_to_host_async", &self.ctx, &stream.ctx)?;
        if dst.len() != self.len_bytes {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::copy_to_host_async",
                format!(
                    "byte length mismatch: host slice has {} bytes, device buffer has {} bytes",
                    dst.len(),
                    self.len_bytes
                ),
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: Context is current, stream belongs to same context, sizes match.
        let status = unsafe {
            (self.ctx.driver.cu_memcpy_dtoh_async_v2)(
                dst.as_mut_ptr().cast::<c_void>(),
                self.ptr.as_raw(),
                self.len_bytes,
                stream.raw,
            )
        };
        self.ctx.check("cuMemcpyDtoHAsync_v2", status)
    }

    pub fn copy_f32_from_host(&mut self, src: &[f32]) -> Result<()> {
        let byte_len = src.len().checked_mul(size_of::<f32>()).ok_or_else(|| {
            TandemError::invalid_input("DeviceBuffer::copy_f32_from_host", "byte size overflow")
        })?;
        if byte_len != self.len_bytes {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::copy_f32_from_host",
                format!(
                    "byte length mismatch: host slice has {byte_len} bytes, device buffer has {} bytes",
                    self.len_bytes
                ),
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: f32 slice has initialized contiguous bytes of exact length self.len_bytes.
        let status = unsafe {
            (self.ctx.driver.cu_memcpy_htod_v2)(
                self.ptr.as_raw(),
                src.as_ptr().cast::<c_void>(),
                self.len_bytes,
            )
        };
        self.ctx.check("cuMemcpyHtoD_v2", status)?;
        // SAFETY: Ensure stream-0 DMA completes so subsequent non-blocking stream kernels see updated VRAM.
        let sync_status = unsafe { (self.ctx.driver.cu_stream_synchronize)(ptr::null_mut()) };
        self.ctx.check("cuStreamSynchronize", sync_status)
    }

    /// # Safety
    /// The host slice `src` must remain valid and unmodified until the submitted copy completes on `stream`.
    pub unsafe fn copy_f32_from_host_async(&mut self, src: &[f32], stream: &CudaStream) -> Result<()> {
        ensure_same_context("DeviceBuffer::copy_f32_from_host_async", &self.ctx, &stream.ctx)?;
        let byte_len = src.len().checked_mul(size_of::<f32>()).ok_or_else(|| {
            TandemError::invalid_input(
                "DeviceBuffer::copy_f32_from_host_async",
                "byte size overflow",
            )
        })?;
        if byte_len != self.len_bytes {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::copy_f32_from_host_async",
                format!(
                    "byte length mismatch: host slice has {byte_len} bytes, device buffer has {} bytes",
                    self.len_bytes
                ),
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: Stream belongs to same context and byte_len matches buffer capacity.
        let status = unsafe {
            (self.ctx.driver.cu_memcpy_htod_async_v2)(
                self.ptr.as_raw(),
                src.as_ptr().cast::<c_void>(),
                self.len_bytes,
                stream.raw,
            )
        };
        self.ctx.check("cuMemcpyHtoDAsync_v2", status)
    }

    pub fn copy_f32_to_host(&self, dst: &mut [f32]) -> Result<()> {
        let byte_len = dst.len().checked_mul(size_of::<f32>()).ok_or_else(|| {
            TandemError::invalid_input("DeviceBuffer::copy_f32_to_host", "byte size overflow")
        })?;
        if byte_len != self.len_bytes {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::copy_f32_to_host",
                format!(
                    "byte length mismatch: host slice has {byte_len} bytes, device buffer has {} bytes",
                    self.len_bytes
                ),
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: f32 mutable slice has contiguous storage of exact length self.len_bytes; any bit pattern is valid f32.
        let status = unsafe {
            (self.ctx.driver.cu_memcpy_dtoh_v2)(
                dst.as_mut_ptr().cast::<c_void>(),
                self.ptr.as_raw(),
                self.len_bytes,
            )
        };
        self.ctx.check("cuMemcpyDtoH_v2", status)
    }

    pub fn memset_u8(&mut self, value: u8) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: Context is current and self.ptr owns self.len_bytes of device memory.
        let status = unsafe { (self.ctx.driver.cu_memset_d8_v2)(self.ptr.as_raw(), value, self.len_bytes) };
        self.ctx.check("cuMemsetD8_v2", status)?;
        // SAFETY: Synchronize stream 0 so non-blocking streams observe zeroed/filled bytes.
        let sync_status = unsafe { (self.ctx.driver.cu_stream_synchronize)(ptr::null_mut()) };
        self.ctx.check("cuStreamSynchronize", sync_status)
    }

    pub fn memset_u32(&mut self, value: u32) -> Result<()> {
        if self.len_bytes % size_of::<u32>() != 0 {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::memset_u32",
                format!(
                    "device buffer length {} is not a multiple of 4 bytes",
                    self.len_bytes
                ),
            ));
        }
        let count = self.len_bytes / size_of::<u32>();
        self.ctx.make_current()?;
        // SAFETY: Context is current, cuMemAlloc_v2 is 256-byte aligned, and count * 4 == self.len_bytes.
        let status = unsafe { (self.ctx.driver.cu_memset_d32_v2)(self.ptr.as_raw(), value, count) };
        self.ctx.check("cuMemsetD32_v2", status)?;
        // SAFETY: Synchronize stream 0 so non-blocking streams observe updated bytes.
        let sync_status = unsafe { (self.ctx.driver.cu_stream_synchronize)(ptr::null_mut()) };
        self.ctx.check("cuStreamSynchronize", sync_status)
    }

    /// # Safety
    /// Both `self` and `src` must remain live and unmodified until the submitted copy finishes on `stream`.
    pub unsafe fn copy_from_device_async(
        &mut self,
        src: &DeviceBuffer,
        stream: &CudaStream,
    ) -> Result<()> {
        ensure_same_context("DeviceBuffer::copy_from_device_async", &self.ctx, &src.ctx)?;
        ensure_same_context("DeviceBuffer::copy_from_device_async", &self.ctx, &stream.ctx)?;
        if src.len_bytes != self.len_bytes {
            return Err(TandemError::invalid_input(
                "DeviceBuffer::copy_from_device_async",
                format!(
                    "byte length mismatch: src has {} bytes, dst has {} bytes",
                    src.len_bytes, self.len_bytes
                ),
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: Context is current, handles belong to the same context, and lengths match.
        let status = unsafe {
            (self.ctx.driver.cu_memcpy_dtod_async_v2)(
                self.ptr.as_raw(),
                src.ptr.as_raw(),
                self.len_bytes,
                stream.raw,
            )
        };
        self.ctx.check("cuMemcpyDtoDAsync_v2", status)
    }
}

pub struct PinnedHostBuffer {
    ctx: Rc<ContextInner>,
    ptr: *mut u8,
    device_ptr: DevicePtr,
    len_bytes: usize,
    _not_send_sync: PhantomData<*mut ()>,
}

impl PinnedHostBuffer {
    pub fn alloc(ctx: &CudaContext, len_bytes: usize) -> Result<Self> {
        if len_bytes == 0 {
            return Err(TandemError::invalid_input(
                "PinnedHostBuffer::alloc",
                "allocation size must be greater than 0 bytes",
            ));
        }
        ctx.inner.make_current()?;
        let uva = query_device_attribute(
            &ctx.inner.driver,
            ctx.inner.device,
            CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
        )?;
        if uva == 0 {
            return Err(TandemError::invalid_input(
                "PinnedHostBuffer::alloc",
                "CUDA device does not support unified virtual addressing (UVA)",
            ));
        }
        let mut raw_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: Context is current and len_bytes > 0.
        let status = unsafe { (ctx.inner.driver.cu_mem_alloc_host_v2)(&mut raw_ptr, len_bytes) };
        ctx.inner.check("cuMemAllocHost_v2", status)?;
        if raw_ptr.is_null() {
            return Err(TandemError::CudaDriver {
                call: "cuMemAllocHost_v2",
                code: -1,
                name: "CUDA_ERROR_NULL_POINTER".to_string(),
                description: "cuMemAllocHost_v2 succeeded but returned a null pointer".to_string(),
            });
        }
        let mut dev_ptr_raw: u64 = 0;
        // SAFETY: raw_ptr was just allocated by cuMemAllocHost_v2 on the active context.
        let dev_status = unsafe {
            (ctx.inner.driver.cu_mem_host_get_device_pointer_v2)(&mut dev_ptr_raw, raw_ptr, 0)
        };
        if dev_status != CUDA_SUCCESS {
            unsafe {
                let _ = (ctx.inner.driver.cu_mem_free_host)(raw_ptr);
            }
            return Err(ctx.inner.error_for_code("cuMemHostGetDevicePointer_v2", dev_status));
        }
        let byte_ptr = raw_ptr.cast::<u8>();
        // SAFETY: raw_ptr owns len_bytes writable bytes; zero-initializing ensures slices never read uninit memory.
        unsafe {
            ptr::write_bytes(byte_ptr, 0, len_bytes);
        }
        Ok(Self {
            ctx: Rc::clone(&ctx.inner),
            ptr: byte_ptr,
            device_ptr: DevicePtr(dev_ptr_raw),
            len_bytes,
            _not_send_sync: PhantomData,
        })
    }

    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn device_ptr(&self) -> DevicePtr {
        self.device_ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: self.ptr is non-null, initialized, and valid for self.len_bytes for the lifetime of &self.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len_bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: self.ptr is non-null, initialized, and uniquely borrowed for self.len_bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len_bytes) }
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // A copy still in flight would DMA into freed pinned pages.
            self.ctx.synchronize_best_effort();
            // SAFETY: self.ptr was allocated via cuMemAllocHost_v2 on self.ctx, kept alive by Rc.
            let status = unsafe { (self.ctx.driver.cu_mem_free_host)(self.ptr.cast::<c_void>()) };
            if status != CUDA_SUCCESS {
                eprintln!(
                    "warning: {}",
                    self.ctx.error_for_code("cuMemFreeHost", status)
                );
            }
            self.ptr = ptr::null_mut();
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            self.ctx.make_current_best_effort();
            // SAFETY: self.ptr was allocated via cuMemAlloc_v2 on self.ctx, which is kept alive by Rc.
            let status = unsafe { (self.ctx.driver.cu_mem_free_v2)(self.ptr.as_raw()) };
            if status != CUDA_SUCCESS {
                eprintln!(
                    "warning: {}",
                    self.ctx.error_for_code("cuMemFree_v2", status)
                );
            }
            self.ptr = DevicePtr::null();
        }
    }
}

pub struct CudaStream {
    ctx: Rc<ContextInner>,
    raw: *mut c_void,
    _not_send_sync: PhantomData<*mut ()>,
}

impl CudaStream {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        ctx.inner.make_current()?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: Context is current and raw is a valid out-pointer.
        let status = unsafe { (ctx.inner.driver.cu_stream_create)(&mut raw, CU_STREAM_NON_BLOCKING) };
        ctx.inner.check("cuStreamCreate", status)?;
        Ok(Self {
            ctx: Rc::clone(&ctx.inner),
            raw,
            _not_send_sync: PhantomData,
        })
    }

    pub fn context_handle(&self) -> *mut c_void {
        self.ctx.raw
    }

    pub fn synchronize(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: self.raw is a live CUstream on self.ctx.
        let status = unsafe { (self.ctx.driver.cu_stream_synchronize)(self.raw) };
        self.ctx.check("cuStreamSynchronize", status)
    }

    pub fn wait(&self, event: &CudaEvent) -> Result<()> {
        ensure_same_context("CudaStream::wait", &self.ctx, &event.ctx)?;
        self.ctx.make_current()?;
        // SAFETY: Stream and event belong to the same active context. An event that was never
        // recorded counts as finished.
        let status = unsafe { (self.ctx.driver.cu_stream_wait_event)(self.raw, event.raw, 0) };
        self.ctx.check("cuStreamWaitEvent", status)
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn capture<F>(&self, record_fn: F) -> Result<CapturedGraph>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        self.ctx.make_current()?;
        // SAFETY: self.raw is a live non-blocking CUstream on the current context.
        let begin_status = unsafe {
            (self.ctx.driver.cu_stream_begin_capture_v2)(
                self.raw,
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        self.ctx.check("cuStreamBeginCapture_v2", begin_status)?;

        let record_result = record_fn(self);

        let mut raw_graph: *mut c_void = ptr::null_mut();
        self.ctx.make_current_best_effort();
        // SAFETY: Always end stream capture even if record_fn returned an error so the stream does not stay capturing.
        let end_status =
            unsafe { (self.ctx.driver.cu_stream_end_capture)(self.raw, &mut raw_graph) };

        if let Err(err) = record_result {
            if !raw_graph.is_null() {
                // SAFETY: raw_graph was produced by cuStreamEndCapture and is discarded on error.
                unsafe {
                    let _ = (self.ctx.driver.cu_graph_destroy)(raw_graph);
                }
            }
            return Err(err);
        }

        if end_status != CUDA_SUCCESS {
            if !raw_graph.is_null() {
                unsafe {
                    let _ = (self.ctx.driver.cu_graph_destroy)(raw_graph);
                }
            }
            return Err(self.ctx.error_for_code("cuStreamEndCapture", end_status));
        }

        if raw_graph.is_null() {
            return Err(TandemError::CudaDriver {
                call: "cuStreamEndCapture",
                code: -1,
                name: "CUDA_ERROR_NULL_GRAPH".to_string(),
                description: "cuStreamEndCapture returned a null CUgraph handle".to_string(),
            });
        }

        let mut raw_exec: *mut c_void = ptr::null_mut();
        // SAFETY: raw_graph is a valid captured CUgraph; flags = 0 uses standard instantiation.
        let inst_status = unsafe {
            (self.ctx.driver.cu_graph_instantiate_with_flags)(&mut raw_exec, raw_graph, 0)
        };
        if inst_status != CUDA_SUCCESS {
            unsafe {
                let _ = (self.ctx.driver.cu_graph_destroy)(raw_graph);
            }
            return Err(self
                .ctx
                .error_for_code("cuGraphInstantiateWithFlags", inst_status));
        }

        Ok(CapturedGraph {
            ctx: Rc::clone(&self.ctx),
            graph: raw_graph,
            exec: raw_exec,
            _not_send_sync: PhantomData,
        })
    }
}

pub struct CapturedGraph {
    ctx: Rc<ContextInner>,
    graph: *mut c_void,
    exec: *mut c_void,
    _not_send_sync: PhantomData<*mut ()>,
}

impl CapturedGraph {
    /// # Safety
    /// All device pointers and modules referenced by nodes captured in this graph must remain valid
    /// and live until the launched graph finishes executing on `stream`.
    pub unsafe fn launch(&self, stream: &CudaStream) -> Result<()> {
        ensure_same_context("CapturedGraph::launch", &self.ctx, &stream.ctx)?;
        self.ctx.make_current()?;
        // SAFETY: Context is active, exec and stream belong to the same context, and caller ensures buffer lifetimes.
        let status = unsafe { (self.ctx.driver.cu_graph_launch)(self.exec, stream.raw) };
        self.ctx.check("cuGraphLaunch", status)
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        self.ctx.make_current_best_effort();
        if !self.exec.is_null() {
            // SAFETY: self.exec was instantiated on self.ctx, kept alive by Rc.
            let status = unsafe { (self.ctx.driver.cu_graph_exec_destroy)(self.exec) };
            if status != CUDA_SUCCESS {
                eprintln!(
                    "warning: {}",
                    self.ctx.error_for_code("cuGraphExecDestroy", status)
                );
            }
            self.exec = ptr::null_mut();
        }
        if !self.graph.is_null() {
            // SAFETY: self.graph was captured on self.ctx, kept alive by Rc.
            let status = unsafe { (self.ctx.driver.cu_graph_destroy)(self.graph) };
            if status != CUDA_SUCCESS {
                eprintln!(
                    "warning: {}",
                    self.ctx.error_for_code("cuGraphDestroy", status)
                );
            }
            self.graph = ptr::null_mut();
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            self.ctx.make_current_best_effort();
            // SAFETY: self.raw was created on self.ctx, kept alive by Rc.
            let status = unsafe { (self.ctx.driver.cu_stream_destroy_v2)(self.raw) };
            if status != CUDA_SUCCESS {
                eprintln!(
                    "warning: {}",
                    self.ctx.error_for_code("cuStreamDestroy_v2", status)
                );
            }
            self.raw = ptr::null_mut();
        }
    }
}

pub struct CudaEvent {
    ctx: Rc<ContextInner>,
    raw: *mut c_void,
    _not_send_sync: PhantomData<*mut ()>,
}

impl CudaEvent {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        ctx.inner.make_current()?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: CU_EVENT_DEFAULT enables GPU timing for cuEventElapsedTime_v2.
        let status = unsafe { (ctx.inner.driver.cu_event_create)(&mut raw, CU_EVENT_DEFAULT) };
        ctx.inner.check("cuEventCreate", status)?;
        Ok(Self {
            ctx: Rc::clone(&ctx.inner),
            raw,
            _not_send_sync: PhantomData,
        })
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        ensure_same_context("CudaEvent::record", &self.ctx, &stream.ctx)?;
        self.ctx.make_current()?;
        // SAFETY: Event and stream belong to the same active context.
        let status = unsafe { (self.ctx.driver.cu_event_record)(self.raw, stream.raw) };
        if status != CUDA_SUCCESS {
            // Callers treat a failed record as "nothing to wait for" and reuse the staging
            // buffer, so drain the stream before reporting the failure.
            let _ = stream.synchronize();
        }
        self.ctx.check("cuEventRecord", status)
    }

    pub fn synchronize(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: self.raw is a live CUevent on self.ctx.
        let status = unsafe { (self.ctx.driver.cu_event_synchronize)(self.raw) };
        self.ctx.check("cuEventSynchronize", status)
    }

    pub fn elapsed_ms_since(&self, start: &CudaEvent) -> Result<f32> {
        ensure_same_context("CudaEvent::elapsed_ms_since", &self.ctx, &start.ctx)?;
        self.ctx.make_current()?;
        let mut elapsed_ms: f32 = 0.0;
        // SAFETY: Both events belong to the same live context.
        let status =
            unsafe { (self.ctx.driver.cu_event_elapsed_time_v2)(&mut elapsed_ms, start.raw, self.raw) };
        self.ctx.check("cuEventElapsedTime_v2", status)?;
        Ok(elapsed_ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            self.ctx.make_current_best_effort();
            // SAFETY: self.raw was created on self.ctx, kept alive by Rc.
            let status = unsafe { (self.ctx.driver.cu_event_destroy_v2)(self.raw) };
            if status != CUDA_SUCCESS {
                eprintln!(
                    "warning: {}",
                    self.ctx.error_for_code("cuEventDestroy_v2", status)
                );
            }
            self.raw = ptr::null_mut();
        }
    }
}

struct ModuleInner {
    ctx: Rc<ContextInner>,
    raw: *mut c_void,
}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // Unloading a module whose kernel is still running would free its code.
            self.ctx.synchronize_best_effort();
            // SAFETY: All CudaFunctions hold Rc<ModuleInner>, and self.ctx is alive via Rc<ContextInner>.
            let status = unsafe { (self.ctx.driver.cu_module_unload)(self.raw) };
            if status != CUDA_SUCCESS {
                eprintln!(
                    "warning: {}",
                    self.ctx.error_for_code("cuModuleUnload", status)
                );
            }
            self.raw = ptr::null_mut();
        }
    }
}

pub struct CudaModule {
    inner: Rc<ModuleInner>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl CudaModule {
    pub fn load_ptx(ctx: &CudaContext, ptx: &[u8]) -> Result<Self> {
        let trimmed = match ptx.iter().rposition(|&b| b != 0) {
            Some(last_non_nul) => &ptx[..=last_non_nul],
            None => {
                return Err(TandemError::invalid_input(
                    "CudaModule::load_ptx",
                    "PTX payload cannot be empty",
                ));
            }
        };
        let ptx_c = CString::new(trimmed).map_err(|_| {
            TandemError::invalid_input("CudaModule::load_ptx", "PTX payload contains interior NUL")
        })?;

        ctx.inner.make_current()?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: ptx_c is NUL-terminated UTF-8 PTX text; cuModuleLoadData finishes reading before return.
        let status = unsafe {
            (ctx.inner.driver.cu_module_load_data)(&mut raw, ptx_c.as_ptr().cast::<c_void>())
        };
        ctx.inner.check("cuModuleLoadData", status)?;

        Ok(Self {
            inner: Rc::new(ModuleInner {
                ctx: Rc::clone(&ctx.inner),
                raw,
            }),
            _not_send_sync: PhantomData,
        })
    }

    pub fn function(&self, name: &str) -> Result<CudaFunction> {
        if name.is_empty() {
            return Err(TandemError::invalid_input(
                "CudaModule::function",
                "kernel function name cannot be empty",
            ));
        }
        let name_c = CString::new(name).map_err(|_| {
            TandemError::invalid_input(
                "CudaModule::function",
                "kernel function name contains interior NUL",
            )
        })?;

        self.inner.ctx.make_current()?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: self.inner.raw is a live CUmodule on the active context.
        let status = unsafe {
            (self.inner.ctx.driver.cu_module_get_function)(&mut raw, self.inner.raw, name_c.as_ptr())
        };
        self.inner.ctx.check("cuModuleGetFunction", status)?;

        Ok(CudaFunction {
            module: Rc::clone(&self.inner),
            raw,
            name: name.to_string(),
            _not_send_sync: PhantomData,
        })
    }
}

pub struct CudaFunction {
    module: Rc<ModuleInner>,
    raw: *mut c_void,
    name: String,
    _not_send_sync: PhantomData<*mut ()>,
}

impl CudaFunction {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// # Safety
    /// Every pointer in `params` must point to a valid argument matching the exact CUDA kernel ABI
    /// for the duration of `cuLaunchKernel`, and any device pointers referenced by the kernel must
    /// remain live until the submitted stream work completes.
    pub unsafe fn launch(
        &self,
        stream: &CudaStream,
        config: LaunchConfig,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        ensure_same_context("CudaFunction::launch", &self.module.ctx, &stream.ctx)?;
        config.validate()?;
        self.module.ctx.make_current()?;
        let params_ptr = if params.is_empty() {
            ptr::null_mut()
        } else {
            params.as_mut_ptr()
        };
        // SAFETY: Context is active, function and stream belong to the same context, and caller
        // upholds kernel parameter ABI and buffer lifetime invariants.
        let status = unsafe {
            (self.module.ctx.driver.cu_launch_kernel)(
                self.raw,
                config.grid[0],
                config.grid[1],
                config.grid[2],
                config.block[0],
                config.block[1],
                config.block[2],
                config.shared_mem_bytes,
                stream.raw,
                params_ptr,
                ptr::null_mut(),
            )
        };
        self.module.ctx.check("cuLaunchKernel", status)
    }
}

pub fn query_device_info(ordinal: DeviceOrdinal) -> Result<DeviceInfo> {
    let driver = CudaDriverApi::load()?;
    let nvrtc = NvrtcCompiler::load()?;
    let nvrtc_version = nvrtc.version()?;

    let mut driver_version: i32 = 0;
    // SAFETY: driver_version is a valid out-pointer.
    let status = unsafe { (driver.cu_driver_get_version)(&mut driver_version) };
    driver.check("cuDriverGetVersion", status)?;

    let device = resolve_device(&driver, ordinal)?;
    let name = query_device_name(&driver, device)?;

    let mut device_total_mem: usize = 0;
    // SAFETY: device is a valid CUdevice handle.
    let status = unsafe { (driver.cu_device_total_mem_v2)(&mut device_total_mem, device) };
    driver.check("cuDeviceTotalMem_v2", status)?;

    let compute_capability_major =
        query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let compute_capability_minor =
        query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    let multiprocessor_count =
        query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
    let l2_cache_bytes = query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?;
    let max_persisting_l2_cache_bytes = query_device_attribute(
        &driver,
        device,
        CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
    )?;
    let max_threads_per_block =
        query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
    let warp_size = query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_WARP_SIZE)?;
    let clock_rate_khz = query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_CLOCK_RATE)?;
    let memory_clock_rate_khz =
        query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?;
    let memory_bus_width_bits =
        query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?;
    let async_engine_count =
        query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT)?;
    let pci_bus_id = query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)?;
    let pci_device_id = query_device_attribute(&driver, device, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)?;

    let vram = {
        let ctx = CudaContext::new(ordinal)?;
        ctx.mem_info()?
    };

    Ok(DeviceInfo {
        ordinal,
        name,
        compute_capability_major,
        compute_capability_minor,
        multiprocessor_count,
        l2_cache_bytes,
        max_persisting_l2_cache_bytes,
        max_threads_per_block,
        warp_size,
        clock_rate_khz,
        memory_clock_rate_khz,
        memory_bus_width_bits,
        async_engine_count,
        pci_bus_id,
        pci_device_id,
        free_vram_bytes: vram.free_bytes,
        total_vram_bytes: if vram.total_bytes > 0 {
            vram.total_bytes
        } else {
            device_total_mem
        },
        driver_version,
        nvrtc_version,
    })
}

pub fn run_smoke_test(ordinal: DeviceOrdinal, n: usize) -> Result<SmokeReport> {
    if n == 0 {
        return Err(TandemError::invalid_input(
            "run_smoke_test",
            "element count n must be greater than 0",
        ));
    }
    let byte_len = n.checked_mul(size_of::<f32>()).ok_or_else(|| {
        TandemError::invalid_input("run_smoke_test", "element count byte size overflow")
    })?;
    let n_u64 = u64::try_from(n).map_err(|_| {
        TandemError::invalid_input("run_smoke_test", "element count exceeds u64::MAX")
    })?;

    let ctx = CudaContext::new(ordinal)?;
    let device_name = ctx.device_name()?;
    let vram_free_before_bytes = ctx.mem_info()?.free_bytes;

    let (max_abs_diff, kernel_elapsed_ms) = {
        let stream = ctx.create_stream()?;
        let start = ctx.create_event()?;
        let end = ctx.create_event()?;
        let module = ctx.load_ptx(SMOKE_PTX)?;
        let kernel = module.function("array_add_f32")?;

        let mut host_a = Vec::with_capacity(n);
        let mut host_b = Vec::with_capacity(n);
        for i in 0..n {
            let a = ((i % 1024) as f32) * 0.25 - 64.0 + ((i % 17) as f32) * 0.1;
            let b = ((i % 257) as f32) * 0.5 + 1.125 - ((i % 13) as f32) * 0.05;
            host_a.push(a);
            host_b.push(b);
        }

        let mut d_a = ctx.alloc(byte_len)?;
        let mut d_b = ctx.alloc(byte_len)?;
        let d_out = ctx.alloc(byte_len)?;

        d_a.copy_f32_from_host(&host_a)?;
        d_b.copy_f32_from_host(&host_b)?;

        let mut a_ptr = d_a.ptr().as_raw();
        let mut b_ptr = d_b.ptr().as_raw();
        let mut out_ptr = d_out.ptr().as_raw();
        let mut count = n_u64;
        let mut params: [*mut c_void; 4] = [
            (&mut a_ptr as *mut u64).cast::<c_void>(),
            (&mut b_ptr as *mut u64).cast::<c_void>(),
            (&mut out_ptr as *mut u64).cast::<c_void>(),
            (&mut count as *mut u64).cast::<c_void>(),
        ];

        let config = LaunchConfig::linear_1d(n, DEFAULT_BLOCK_SIZE)?;
        start.record(&stream)?;
        // SAFETY: Parameter types match `array_add_f32(const float*, const float*, float*, unsigned long long)`
        // and all device buffers remain live past end.synchronize().
        unsafe {
            kernel.launch(&stream, config, &mut params)?;
        }
        end.record(&stream)?;
        end.synchronize()?;
        let elapsed_ms = end.elapsed_ms_since(&start)?;

        let mut host_out = vec![0.0f32; n];
        d_out.copy_f32_to_host(&mut host_out)?;

        let mut max_diff = 0.0f32;
        for i in 0..n {
            let expected = host_a[i] + host_b[i];
            let actual = host_out[i];
            let diff = (actual - expected).abs();
            if actual.is_nan() || diff > SMOKE_TOLERANCE_F32 {
                return Err(TandemError::verification_failed(
                    "run_smoke_test",
                    format!(
                        "mismatch at index {i}: expected {expected}, got {actual} (abs diff {diff})"
                    ),
                ));
            }
            if diff > max_diff {
                max_diff = diff;
            }
        }

        (max_diff, elapsed_ms)
    };

    ctx.synchronize()?;
    let vram_free_after_bytes = ctx.mem_info()?.free_bytes;

    Ok(SmokeReport {
        ordinal,
        device_name,
        element_count: n,
        max_abs_diff,
        kernel_elapsed_ms,
        vram_free_before_bytes,
        vram_free_after_bytes,
    })
}

fn resolve_device(driver: &CudaDriverApi, ordinal: DeviceOrdinal) -> Result<i32> {
    let ordinal_i32 = ordinal.as_i32()?;
    let mut count_i32: i32 = 0;
    // SAFETY: count_i32 is a valid out-pointer.
    let status = unsafe { (driver.cu_device_get_count)(&mut count_i32) };
    driver.check("cuDeviceGetCount", status)?;
    let count = u32::try_from(count_i32).unwrap_or(0);
    if ordinal.index() >= count {
        return Err(TandemError::DeviceNotFound {
            ordinal: ordinal.index(),
            count,
        });
    }
    let mut device: i32 = 0;
    // SAFETY: ordinal_i32 is strictly in [0, count).
    let status = unsafe { (driver.cu_device_get)(&mut device, ordinal_i32) };
    driver.check("cuDeviceGet", status)?;
    Ok(device)
}

fn query_device_name(driver: &CudaDriverApi, device: i32) -> Result<String> {
    let mut buf = [0u8; 256];
    // SAFETY: buf provides 256 writable bytes; cuDeviceGetName NUL-terminates within len.
    let status = unsafe {
        (driver.cu_device_get_name)(
            buf.as_mut_ptr().cast::<c_char>(),
            buf.len() as i32,
            device,
        )
    };
    driver.check("cuDeviceGetName", status)?;
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let name = String::from_utf8_lossy(&buf[..nul_pos]).trim().to_string();
    Ok(name)
}

fn query_device_attribute(driver: &CudaDriverApi, device: i32, attrib: i32) -> Result<i32> {
    let mut value: i32 = 0;
    // SAFETY: value is a valid out-pointer and device is a valid CUdevice handle.
    let status = unsafe { (driver.cu_device_get_attribute)(&mut value, attrib, device) };
    driver.check("cuDeviceGetAttribute", status)?;
    Ok(value)
}

fn ensure_same_context(
    context: &'static str,
    left: &Rc<ContextInner>,
    right: &Rc<ContextInner>,
) -> Result<()> {
    if !Rc::ptr_eq(left, right) {
        return Err(TandemError::invalid_input(
            context,
            "CUDA resources belong to different CudaContext instances",
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn lock_gpu_for_tests() -> std::sync::MutexGuard<'static, ()> {
    tests::lock_gpu()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    pub(crate) fn lock_gpu() -> std::sync::MutexGuard<'static, ()> {
        GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn device_not_found_for_out_of_range_ordinal() {
        let _guard = lock_gpu();
        let err = CudaContext::new(DeviceOrdinal(99))
            .err()
            .expect("ordinal 99 must fail");
        match err {
            TandemError::DeviceNotFound { ordinal, count } => {
                assert_eq!(ordinal, 99);
                assert!(count >= 1);
            }
            other => panic!("expected DeviceNotFound, got {other:?}"),
        }
    }

    #[test]
    fn invalid_kernel_function_lookup_returns_cuda_driver_error() {
        let _guard = lock_gpu();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("context creation must succeed");
        let module = ctx.load_ptx(SMOKE_PTX).expect("SMOKE_PTX must load");
        let err = module
            .function("nonexistent_kernel_symbol")
            .err()
            .expect("invalid kernel lookup must fail");
        match err {
            TandemError::CudaDriver { call, code, .. } => {
                assert_eq!(call, "cuModuleGetFunction");
                assert_ne!(code, 0);
            }
            other => panic!("expected TandemError::CudaDriver, got {other:?}"),
        }
    }

    #[test]
    fn device_buffer_rejects_zero_alloc_and_length_mismatch() {
        let _guard = lock_gpu();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("context creation must succeed");

        let zero_err = ctx.alloc(0).err().expect("zero-byte alloc must fail");
        assert!(matches!(zero_err, TandemError::InvalidInput { .. }));

        let mut buf = ctx.alloc(16).expect("16-byte alloc must succeed");
        let short_in = [0u8; 8];
        let long_in = [0u8; 32];
        assert!(matches!(
            buf.copy_from_host(&short_in),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            buf.copy_from_host(&long_in),
            Err(TandemError::InvalidInput { .. })
        ));

        let mut short_out = [0u8; 8];
        let mut long_out = [0u8; 32];
        assert!(matches!(
            buf.copy_to_host(&mut short_out),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            buf.copy_to_host(&mut long_out),
            Err(TandemError::InvalidInput { .. })
        ));
    }

    #[test]
    fn excessive_vram_allocation_maps_to_out_of_vram() {
        let _guard = lock_gpu();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("context creation must succeed");
        let requested = 1usize << 40;
        let err = ctx.alloc(requested).err().expect("1 TiB allocation must fail");
        match err {
            TandemError::OutOfVram {
                requested_bytes,
                available_bytes,
            } => {
                assert_eq!(requested_bytes, requested);
                assert!(available_bytes > 0);
            }
            other => panic!("expected TandemError::OutOfVram, got {other:?}"),
        }
    }

    #[test]
    fn smoke_kernel_matches_cpu_on_aligned_and_non_aligned_counts() {
        let _guard = lock_gpu();
        for &count in &[13usize, 1_023, 65_536, 65_537] {
            let report =
                run_smoke_test(DeviceOrdinal(0), count).expect("smoke test must succeed");
            assert_eq!(report.element_count, count);
            assert_eq!(
                report.max_abs_diff, 0.0,
                "expected exact IEEE-754 f32 addition for n={count}"
            );
            assert!(report.kernel_elapsed_ms >= 0.0);
        }
    }

    #[test]
    fn async_roundtrip_on_non_blocking_stream_preserves_bytes() {
        let _guard = lock_gpu();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("context creation must succeed");
        let stream = ctx.create_stream().expect("stream creation must succeed");
        let src: Vec<u8> = (0..1024).map(|i| ((i * 31 + 7) % 251) as u8).collect();
        let mut dst = vec![0u8; src.len()];
        let mut dev = ctx.alloc(src.len()).expect("alloc must succeed");
        // SAFETY: src and dst remain live and untouched until stream.synchronize() returns.
        unsafe {
            dev.copy_from_host_async(&src, &stream)
                .expect("async H2D must succeed");
            dev.copy_to_host_async(&mut dst, &stream)
                .expect("async D2H must succeed");
        }
        stream.synchronize().expect("stream sync must succeed");
        assert_eq!(dst, src);
    }

    #[test]
    fn child_handles_outlive_parent_wrapper_drops_safely() {
        let _guard = lock_gpu();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("context creation must succeed");
        let module = ctx.load_ptx(SMOKE_PTX).expect("SMOKE_PTX must load");
        let func = module
            .function("array_add_f32")
            .expect("array_add_f32 must resolve");
        let stream = ctx.create_stream().expect("stream must create");
        let buf = ctx.alloc(256).expect("buffer must allocate");

        drop(module);
        drop(ctx);

        assert_eq!(func.name(), "array_add_f32");
        assert_eq!(buf.len_bytes(), 256);
        stream.synchronize().expect("stream remains valid until dropped");
        drop(func);
        drop(buf);
        drop(stream);
    }

    #[test]
    fn pinned_host_buffer_and_captured_graph_roundtrip_safely() {
        let _guard = lock_gpu();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("context creation must succeed");
        assert!(matches!(
            ctx.alloc_pinned(0),
            Err(TandemError::InvalidInput { .. })
        ));

        let mut pinned = ctx.alloc_pinned(1024).expect("pinned alloc must succeed");
        assert!(pinned.as_slice().iter().all(|&b| b == 0));
        for (i, byte) in pinned.as_mut_slice().iter_mut().enumerate() {
            *byte = ((i * 17 + 3) % 251) as u8;
        }

        let stream = ctx.create_stream().expect("stream must create");
        let mut d_buf = ctx.alloc(1024).expect("device alloc must succeed");
        let mut pinned_out = ctx.alloc_pinned(1024).expect("output pinned alloc must succeed");

        // SAFETY: Pinned buffers stay alive until stream.synchronize() finishes.
        unsafe {
            d_buf
                .copy_from_host_async(pinned.as_slice(), &stream)
                .expect("pinned H2D must succeed");
            d_buf
                .copy_to_host_async(pinned_out.as_mut_slice(), &stream)
                .expect("pinned D2H must succeed");
        }
        stream.synchronize().expect("stream sync must succeed");
        assert_eq!(pinned_out.as_slice(), pinned.as_slice());

        // Verify BENCH_BW_PTX loads and CapturedGraph replays tiny_add_scalar accurately.
        let module = ctx.load_ptx(BENCH_BW_PTX).expect("BENCH_BW_PTX must load");
        let tiny_add = module
            .function("tiny_add_scalar")
            .expect("tiny_add_scalar must resolve");
        let mut d_x = ctx.alloc(size_of::<f32>()).expect("scalar alloc must succeed");
        d_x.copy_f32_from_host(&[2.0f32])
            .expect("initial scalar copy must succeed");

        let graph = stream
            .capture(|s| {
                let cfg = LaunchConfig {
                    grid: [1, 1, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                };
                for _ in 0..10 {
                    let mut x_ptr = d_x.ptr().as_raw();
                    let mut delta: f32 = 0.5;
                    let mut params: [*mut c_void; 2] = [
                        (&mut x_ptr as *mut u64).cast::<c_void>(),
                        (&mut delta as *mut f32).cast::<c_void>(),
                    ];
                    // SAFETY: Parameter ABI matches tiny_add_scalar(float*, float) and d_x outlives graph.
                    unsafe {
                        tiny_add.launch(s, cfg, &mut params)?;
                    }
                }
                Ok(())
            })
            .expect("graph capture must succeed");

        // SAFETY: d_x and module stay alive across replay and stream.synchronize().
        unsafe {
            graph.launch(&stream).expect("graph launch must succeed");
        }
        stream.synchronize().expect("post-graph sync must succeed");

        let mut out = [0.0f32; 1];
        d_x.copy_f32_to_host(&mut out).expect("scalar readback must succeed");
        assert_eq!(out[0], 7.0f32);

        // Drop ctx before pinned/graph/d_x to prove Rc<ContextInner> keeps context alive.
        drop(ctx);
        drop(graph);
        drop(d_x);
        drop(pinned);
        drop(pinned_out);
        drop(d_buf);
        drop(stream);
        drop(tiny_add);
        drop(module);
    }

    #[test]
    fn lifecycle_100_cycles_and_10_context_cycles_recover_exact_vram() {
        let _guard = lock_gpu();

        {
            let ctx = CudaContext::new(DeviceOrdinal(0)).expect("context creation must succeed");
            let alloc_bytes = 4 * 1024 * 1024;

            // Warmup one full lifecycle so one-time CUDA driver lazy caches settle before baseline.
            {
                let mut buf = ctx.alloc(alloc_bytes).expect("warmup alloc");
                let stream = ctx.create_stream().expect("warmup stream");
                let start = ctx.create_event().expect("warmup start event");
                let end = ctx.create_event().expect("warmup end event");
                let module = ctx.load_ptx(SMOKE_PTX).expect("warmup module");
                let _func = module.function("array_add_f32").expect("warmup function");
                buf.copy_from_host(&vec![1u8; alloc_bytes])
                    .expect("warmup copy");
                start.record(&stream).expect("warmup start record");
                end.record(&stream).expect("warmup end record");
                end.synchronize().expect("warmup sync");
            }
            ctx.synchronize().expect("post-warmup sync");

            let baseline_free = ctx.mem_info().expect("baseline mem_info").free_bytes;

            for cycle in 0..100 {
                let buf = ctx
                    .alloc(alloc_bytes)
                    .unwrap_or_else(|e| panic!("cycle {cycle} alloc failed: {e}"));
                let stream = ctx
                    .create_stream()
                    .unwrap_or_else(|e| panic!("cycle {cycle} stream failed: {e}"));
                let start = ctx
                    .create_event()
                    .unwrap_or_else(|e| panic!("cycle {cycle} start event failed: {e}"));
                let end = ctx
                    .create_event()
                    .unwrap_or_else(|e| panic!("cycle {cycle} end event failed: {e}"));
                let module = ctx
                    .load_ptx(SMOKE_PTX)
                    .unwrap_or_else(|e| panic!("cycle {cycle} module load failed: {e}"));
                let _func = module
                    .function("array_add_f32")
                    .unwrap_or_else(|e| panic!("cycle {cycle} function lookup failed: {e}"));
                start
                    .record(&stream)
                    .unwrap_or_else(|e| panic!("cycle {cycle} start record failed: {e}"));
                end.record(&stream)
                    .unwrap_or_else(|e| panic!("cycle {cycle} end record failed: {e}"));
                end.synchronize()
                    .unwrap_or_else(|e| panic!("cycle {cycle} event sync failed: {e}"));
                drop(buf);
            }

            ctx.synchronize().expect("post-100-cycle sync");
            let after_free = ctx.mem_info().expect("after mem_info").free_bytes;
            assert_eq!(
                after_free, baseline_free,
                "VRAM leaked across 100 alloc/stream/event/module cycles: before={baseline_free}, after={after_free}"
            );
        }

        for cycle in 0..10 {
            let ctx = CudaContext::new(DeviceOrdinal(0))
                .unwrap_or_else(|e| panic!("context cycle {cycle} create failed: {e}"));
            let buf = ctx
                .alloc(1024 * 1024)
                .unwrap_or_else(|e| panic!("context cycle {cycle} alloc failed: {e}"));
            let stream = ctx
                .create_stream()
                .unwrap_or_else(|e| panic!("context cycle {cycle} stream failed: {e}"));
            let module = ctx
                .load_ptx(SMOKE_PTX)
                .unwrap_or_else(|e| panic!("context cycle {cycle} module load failed: {e}"));
            let _func = module
                .function("array_add_f32")
                .unwrap_or_else(|e| panic!("context cycle {cycle} function lookup failed: {e}"));
            stream
                .synchronize()
                .unwrap_or_else(|e| panic!("context cycle {cycle} stream sync failed: {e}"));
            drop(buf);
            drop(stream);
            drop(module);
            drop(ctx);
        }
    }
}
