use std::ffi::c_void;
use std::ptr;

use crate::cuda::driver::{
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
    CU_LIMIT_PERSISTING_L2_CACHE_SIZE, CudaDriverApi,
};
use crate::cuda::{CudaContext, CudaStream, DeviceBuffer, DevicePtr};
use crate::error::{Result, TandemError};
use crate::memory::budget::VramBudget;
use crate::tensor::{DType, Device, GPU_ALIGNMENT_BYTES, TensorView};

const CU_ACCESS_PROPERTY_NORMAL: i32 = 0;
const CU_ACCESS_PROPERTY_PERSISTING: i32 = 2;

#[repr(C)]
#[derive(Copy, Clone)]
struct CuAccessPolicyWindow {
    base_ptr: *mut c_void,
    num_bytes: usize,
    hit_ratio: f32,
    hit_prop: i32,
    miss_prop: i32,
}

#[repr(C)]
union CuStreamAttrValue {
    access_policy_window: CuAccessPolicyWindow,
    pad: [u64; 8],
}

const _: () = assert!(std::mem::size_of::<CuStreamAttrValue>() == 64);

/// Rounds `value` up to the next multiple of `align` (which must be a power of two).
pub fn align_up(value: usize, align: usize) -> Result<usize> {
    if align == 0 || !align.is_power_of_two() {
        return Err(TandemError::invalid_input(
            "align_up",
            format!("alignment must be a non-zero power of two, got {align}"),
        ));
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| {
            TandemError::invalid_input(
                "align_up",
                format!("overflow rounding {value} up to {align}-byte alignment"),
            )
        })
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ArenaSlice {
    pub ptr: DevicePtr,
    pub byte_offset: usize,
    pub byte_len: usize,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ArenaStats {
    pub total_bytes: usize,
    pub weights_capacity: usize,
    pub weights_used: usize,
    pub kv_capacity: usize,
    pub scratch_capacity: usize,
    pub scratch_used: usize,
    pub scratch_peak: usize,
    pub alloc_count: usize,
}

/// Static VRAM arena backed by ONE single `cuMemAlloc_v2` allocation, partitioned into three
/// contiguous 256-byte-aligned regions:
/// - Region A (`weights_region`): immutable bump allocator during model load.
/// - Region B (`kv_region`): fixed contiguous pool for paged KV blocks.
/// - Region C (`scratch_region`): O(1) bump allocator reset via `reset_scratch()`.
pub struct VramArena {
    buffer: DeviceBuffer,
    device: Device,
    /// The `CUcontext` that allocated `buffer`. Pointers into it are valid in no other context.
    context_handle: *mut c_void,
    weights_offset: usize,
    weights_capacity: usize,
    weights_used: usize,
    weights_frozen: bool,
    kv_offset: usize,
    kv_capacity: usize,
    scratch_offset: usize,
    scratch_capacity: usize,
    scratch_used: usize,
    scratch_peak_bytes: usize,
    alloc_count: usize,
}

impl VramArena {
    pub fn new(
        ctx: &CudaContext,
        budget: &VramBudget,
        weights_bytes: usize,
        kv_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<Self> {
        let weights_capacity = if weights_bytes == 0 {
            0
        } else {
            align_up(weights_bytes, GPU_ALIGNMENT_BYTES)?
        };
        let kv_capacity = if kv_bytes == 0 {
            0
        } else {
            align_up(kv_bytes, GPU_ALIGNMENT_BYTES)?
        };
        let scratch_capacity = if scratch_bytes == 0 {
            0
        } else {
            align_up(scratch_bytes, GPU_ALIGNMENT_BYTES)?
        };

        let total_bytes = weights_capacity
            .checked_add(kv_capacity)
            .and_then(|v| v.checked_add(scratch_capacity))
            .ok_or_else(|| {
                TandemError::invalid_input("VramArena::new", "total arena byte size overflowed")
            })?;

        if total_bytes == 0 {
            return Err(TandemError::invalid_input(
                "VramArena::new",
                "arena must allocate at least one non-empty region",
            ));
        }

        budget.admit(total_bytes)?;

        // Exactly ONE cuMemAlloc_v2 call for the entire arena lifetime.
        let buffer = ctx.alloc(total_bytes)?;
        let base_raw = buffer.ptr().as_raw();
        if base_raw % (GPU_ALIGNMENT_BYTES as u64) != 0 {
            return Err(TandemError::verification_failed(
                "VramArena::new",
                format!(
                    "cuMemAlloc_v2 base pointer 0x{base_raw:x} is not {GPU_ALIGNMENT_BYTES}-byte aligned"
                ),
            ));
        }

        let weights_offset = 0usize;
        let kv_offset = weights_capacity;
        let scratch_offset = weights_capacity + kv_capacity;

        Ok(Self {
            buffer,
            device: Device::Cuda(ctx.ordinal().index()),
            context_handle: ctx.context_handle(),
            weights_offset,
            weights_capacity,
            weights_used: 0,
            weights_frozen: false,
            kv_offset,
            kv_capacity,
            scratch_offset,
            scratch_capacity,
            scratch_used: 0,
            scratch_peak_bytes: 0,
            alloc_count: 1,
        })
    }

    pub fn with_default_budget(
        ctx: &CudaContext,
        weights_bytes: usize,
        kv_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<Self> {
        let budget = VramBudget::query_default(ctx)?;
        Self::new(ctx, &budget, weights_bytes, kv_bytes, scratch_bytes)
    }

    pub fn base_ptr(&self) -> DevicePtr {
        self.buffer.ptr()
    }

    pub fn total_bytes(&self) -> usize {
        self.buffer.len_bytes()
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn weights_region(&self) -> ArenaSlice {
        ArenaSlice {
            ptr: self.ptr_at_unchecked(self.weights_offset),
            byte_offset: self.weights_offset,
            byte_len: self.weights_capacity,
        }
    }

    pub fn kv_region(&self) -> ArenaSlice {
        ArenaSlice {
            ptr: self.ptr_at_unchecked(self.kv_offset),
            byte_offset: self.kv_offset,
            byte_len: self.kv_capacity,
        }
    }

    pub fn scratch_region(&self) -> ArenaSlice {
        ArenaSlice {
            ptr: self.ptr_at_unchecked(self.scratch_offset),
            byte_offset: self.scratch_offset,
            byte_len: self.scratch_capacity,
        }
    }

    pub fn kv_region_view(&self, dtype: DType, dims: &[u64]) -> Result<TensorView> {
        if self.kv_capacity == 0 {
            return Err(TandemError::OutOfVram {
                requested_bytes: 1,
                available_bytes: 0,
            });
        }
        let kv_end = self.kv_offset + self.kv_capacity;
        TensorView::contiguous(
            self.ptr_at_unchecked(self.kv_offset).as_raw(),
            dtype,
            self.device,
            dims,
            self.kv_offset,
            kv_end,
        )
    }

    /// Bump-allocates a 256-byte-aligned slice inside Region A (weights).
    pub fn alloc_weights(&mut self, byte_len: usize) -> Result<ArenaSlice> {
        if byte_len == 0 {
            return Err(TandemError::invalid_input(
                "VramArena::alloc_weights",
                "allocation size must be greater than 0 bytes",
            ));
        }
        if self.weights_frozen {
            return Err(TandemError::invalid_input(
                "VramArena::alloc_weights",
                "weights region is frozen after model load",
            ));
        }

        let aligned_len = align_up(byte_len, GPU_ALIGNMENT_BYTES)?;
        let available = self.weights_capacity - self.weights_used;
        if aligned_len > available {
            return Err(TandemError::OutOfVram {
                requested_bytes: aligned_len,
                available_bytes: available,
            });
        }

        let byte_offset = self.weights_offset + self.weights_used;
        self.weights_used += aligned_len;
        Ok(ArenaSlice {
            ptr: self.ptr_at_unchecked(byte_offset),
            byte_offset,
            byte_len,
        })
    }

    pub fn alloc_weights_tensor(&mut self, dtype: DType, dims: &[u64]) -> Result<TensorView> {
        let byte_len = checked_tensor_bytes(dtype, dims)?;
        let slice = self.alloc_weights(byte_len)?;
        TensorView::contiguous(
            slice.ptr.as_raw(),
            dtype,
            self.device,
            dims,
            slice.byte_offset,
            self.buffer.len_bytes(),
        )
    }

    pub fn freeze_weights(&mut self) {
        self.weights_frozen = true;
    }

    pub fn is_weights_frozen(&self) -> bool {
        self.weights_frozen
    }

    /// O(1) bump allocation inside Region C (scratch). Never calls `cuMemAlloc_v2`.
    pub fn alloc_scratch(&mut self, byte_len: usize) -> Result<ArenaSlice> {
        if byte_len == 0 {
            return Err(TandemError::invalid_input(
                "VramArena::alloc_scratch",
                "allocation size must be greater than 0 bytes",
            ));
        }

        let aligned_len = align_up(byte_len, GPU_ALIGNMENT_BYTES)?;
        let available = self.scratch_capacity - self.scratch_used;
        if aligned_len > available {
            return Err(TandemError::OutOfVram {
                requested_bytes: aligned_len,
                available_bytes: available,
            });
        }

        let byte_offset = self.scratch_offset + self.scratch_used;
        self.scratch_used += aligned_len;
        if self.scratch_used > self.scratch_peak_bytes {
            self.scratch_peak_bytes = self.scratch_used;
        }

        Ok(ArenaSlice {
            ptr: self.ptr_at_unchecked(byte_offset),
            byte_offset,
            byte_len,
        })
    }

    pub fn alloc_scratch_tensor(&mut self, dtype: DType, dims: &[u64]) -> Result<TensorView> {
        let byte_len = checked_tensor_bytes(dtype, dims)?;
        let slice = self.alloc_scratch(byte_len)?;
        TensorView::contiguous(
            slice.ptr.as_raw(),
            dtype,
            self.device,
            dims,
            slice.byte_offset,
            self.buffer.len_bytes(),
        )
    }

    /// O(1) reset of Region C scratch cursor; preserves `scratch_peak_bytes`.
    pub fn reset_scratch(&mut self) {
        self.scratch_used = 0;
    }

    pub fn scratch_peak_bytes(&self) -> usize {
        self.scratch_peak_bytes
    }

    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            total_bytes: self.buffer.len_bytes(),
            weights_capacity: self.weights_capacity,
            weights_used: self.weights_used,
            kv_capacity: self.kv_capacity,
            scratch_capacity: self.scratch_capacity,
            scratch_used: self.scratch_used,
            scratch_peak: self.scratch_peak_bytes,
            alloc_count: self.alloc_count,
        }
    }

    /// Synchronous host-to-device copy into a validated byte range of the arena.
    pub fn copy_from_host_at(
        &mut self,
        ctx: &CudaContext,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<()> {
        let dst_addr = self.validated_device_addr(ctx, byte_offset, src.len(), "copy_from_host_at")?;
        if src.is_empty() {
            return Ok(());
        }
        ctx.make_current()?;
        let driver = CudaDriverApi::load()?;
        // SAFETY: Context is active, dst_addr..dst_addr+src.len() is within self.buffer.
        let status = unsafe {
            (driver.cu_memcpy_htod_v2)(dst_addr, src.as_ptr().cast::<c_void>(), src.len())
        };
        driver.check("cuMemcpyHtoD_v2", status)?;
        // SAFETY: Synchronize stream 0 so non-blocking streams observe uploaded bytes immediately.
        let sync_status = unsafe { (driver.cu_stream_synchronize)(ptr::null_mut()) };
        driver.check("cuStreamSynchronize", sync_status)
    }

    /// Asynchronous host-to-device copy into a validated byte range of the arena.
    ///
    /// # Safety
    /// `src` must remain valid and unmodified until the queued copy finishes on `stream`,
    /// and `stream` must belong to the same `CudaContext` as this arena.
    pub unsafe fn copy_from_host_async_at(
        &mut self,
        ctx: &CudaContext,
        byte_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<()> {
        let dst_addr =
            self.validated_device_addr(ctx, byte_offset, src.len(), "copy_from_host_async_at")?;
        if stream.context_handle() != self.context_handle {
            return Err(TandemError::invalid_input(
                "copy_from_host_async_at",
                format!(
                    "CUDA stream context {:p} does not match arena context {:p}",
                    stream.context_handle(),
                    self.context_handle
                ),
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        ctx.make_current()?;
        let driver = CudaDriverApi::load()?;
        // SAFETY: Context is active, dst_addr range is in-bounds, and caller upholds async src lifetime.
        let status = unsafe {
            (driver.cu_memcpy_htod_async_v2)(
                dst_addr,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                stream.raw(),
            )
        };
        driver.check("cuMemcpyHtoDAsync_v2", status)
    }

    /// Synchronous device-to-host readback from a validated byte range of the arena.
    pub fn copy_to_host_at(
        &self,
        ctx: &CudaContext,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        let src_addr = self.validated_device_addr(ctx, byte_offset, dst.len(), "copy_to_host_at")?;
        if dst.is_empty() {
            return Ok(());
        }
        ctx.make_current()?;
        let driver = CudaDriverApi::load()?;
        // SAFETY: Context is active, src_addr..src_addr+dst.len() is within self.buffer.
        let status = unsafe {
            (driver.cu_memcpy_dtoh_v2)(dst.as_mut_ptr().cast::<c_void>(), src_addr, dst.len())
        };
        driver.check("cuMemcpyDtoH_v2", status)
    }

    fn ptr_at_unchecked(&self, byte_offset: usize) -> DevicePtr {
        DevicePtr(self.buffer.ptr().as_raw() + (byte_offset as u64))
    }

    fn validated_device_addr(
        &self,
        ctx: &CudaContext,
        byte_offset: usize,
        len: usize,
        op: &'static str,
    ) -> Result<u64> {
        // Device equality is not enough: two contexts on one device have separate address
        // spaces, so an arena pointer is only valid in the context that allocated it.
        if self.context_handle != ctx.context_handle() {
            return Err(TandemError::invalid_input(
                op,
                format!(
                    "CUDA context {:p} on device cuda:{} did not allocate this arena (context \
                     {:p} on {})",
                    ctx.context_handle(),
                    ctx.ordinal().index(),
                    self.context_handle,
                    self.device
                ),
            ));
        }
        let end = byte_offset.checked_add(len).ok_or_else(|| {
            TandemError::invalid_input(op, "byte_offset + len overflowed")
        })?;
        if end > self.buffer.len_bytes() {
            return Err(TandemError::invalid_input(
                op,
                format!(
                    "range [{byte_offset}, {end}) exceeds arena size {}",
                    self.buffer.len_bytes()
                ),
            ));
        }
        let offset_u64 = u64::try_from(byte_offset).map_err(|_| {
            TandemError::invalid_input(op, "byte_offset exceeds u64::MAX")
        })?;
        self.buffer
            .ptr()
            .as_raw()
            .checked_add(offset_u64)
            .ok_or_else(|| TandemError::invalid_input(op, "device address overflow"))
    }
}

/// Opt-in CUDA L2 persisting access policy window helper (disabled by default).
///
/// Pass `num_bytes == 0` or `hit_ratio == 0.0` (or call [`reset_l2_persisting_window`])
/// to restore default L2 caching behavior and release the persisting cache set-aside.
pub fn configure_l2_persisting_window(
    ctx: &CudaContext,
    stream: &CudaStream,
    base_ptr: DevicePtr,
    num_bytes: usize,
    hit_ratio: f32,
) -> Result<()> {
    if hit_ratio.is_nan() || !(0.0..=1.0).contains(&hit_ratio) {
        return Err(TandemError::invalid_input(
            "configure_l2_persisting_window",
            format!("hit_ratio must be in [0.0, 1.0], got {hit_ratio}"),
        ));
    }

    ctx.make_current()?;
    let driver = CudaDriverApi::load()?;

    if num_bytes == 0 || hit_ratio == 0.0 {
        let mut attr = CuStreamAttrValue { pad: [0u64; 8] };
        attr.access_policy_window = CuAccessPolicyWindow {
            base_ptr: ptr::null_mut(),
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: CU_ACCESS_PROPERTY_NORMAL,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
        };
        // SAFETY: Context is active, stream is valid, and attr is a zero-padded 64-byte CUstreamAttrValue.
        let attr_status = unsafe {
            (driver.cu_stream_set_attribute)(
                stream.raw(),
                CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                (&attr as *const CuStreamAttrValue).cast::<c_void>(),
            )
        };
        driver.check("cuStreamSetAttribute", attr_status)?;

        // SAFETY: Context is active; setting limit to 0 restores default L2 cache partitioning.
        let limit_status =
            unsafe { (driver.cu_ctx_set_limit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0) };
        return driver.check("cuCtxSetLimit", limit_status);
    }

    if base_ptr.is_null() {
        return Err(TandemError::invalid_input(
            "configure_l2_persisting_window",
            "base_ptr cannot be null when num_bytes > 0 and hit_ratio > 0.0",
        ));
    }

    let ordinal_i32 = ctx.ordinal().as_i32()?;
    let mut cu_device: i32 = 0;
    // SAFETY: ordinal_i32 came from a live CudaContext.
    let dev_status = unsafe { (driver.cu_device_get)(&mut cu_device, ordinal_i32) };
    driver.check("cuDeviceGet", dev_status)?;

    let mut max_persisting_i32: i32 = 0;
    // SAFETY: cu_device is valid and out-pointer is writable.
    let cap_status = unsafe {
        (driver.cu_device_get_attribute)(
            &mut max_persisting_i32,
            CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
            cu_device,
        )
    };
    driver.check("cuDeviceGetAttribute", cap_status)?;
    if max_persisting_i32 <= 0 {
        return Err(TandemError::invalid_input(
            "configure_l2_persisting_window",
            "device reports no persisting L2 cache capacity",
        ));
    }
    let max_persisting = max_persisting_i32 as usize;

    let desired_set_aside = ((num_bytes as f64) * (hit_ratio as f64)).ceil() as usize;
    let clamped_set_aside = desired_set_aside.clamp(1, max_persisting);

    // SAFETY: Context is active and clamped_set_aside <= max_persisting L2 cache size.
    let limit_status =
        unsafe { (driver.cu_ctx_set_limit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped_set_aside) };
    driver.check("cuCtxSetLimit", limit_status)?;

    let mut attr = CuStreamAttrValue { pad: [0u64; 8] };
    attr.access_policy_window = CuAccessPolicyWindow {
        base_ptr: base_ptr.as_raw() as *mut c_void,
        num_bytes,
        hit_ratio,
        hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
        miss_prop: CU_ACCESS_PROPERTY_NORMAL,
    };

    // SAFETY: Context is active, stream is valid, and attr holds a valid 64-byte CUstreamAttrValue.
    let attr_status = unsafe {
        (driver.cu_stream_set_attribute)(
            stream.raw(),
            CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
            (&attr as *const CuStreamAttrValue).cast::<c_void>(),
        )
    };
    driver.check("cuStreamSetAttribute", attr_status)
}

pub fn reset_l2_persisting_window(ctx: &CudaContext, stream: &CudaStream) -> Result<()> {
    configure_l2_persisting_window(ctx, stream, DevicePtr::null(), 0, 0.0)
}

fn checked_tensor_bytes(dtype: DType, dims: &[u64]) -> Result<usize> {
    if dims.is_empty() || dims.len() > 4 {
        return Err(TandemError::invalid_input(
            "VramArena::alloc_tensor",
            format!("tensor rank must be in 1..=4, got {}", dims.len()),
        ));
    }
    let mut total: u64 = 1;
    for (idx, &d) in dims.iter().enumerate() {
        if d == 0 {
            return Err(TandemError::invalid_input(
                "VramArena::alloc_tensor",
                format!("dimension {idx} must be greater than 0"),
            ));
        }
        total = total.checked_mul(d).ok_or_else(|| {
            TandemError::invalid_input("VramArena::alloc_tensor", "element count overflow")
        })?;
    }
    let num_elems = usize::try_from(total).map_err(|_| {
        TandemError::invalid_input("VramArena::alloc_tensor", "element count exceeds usize::MAX")
    })?;
    dtype.byte_size_for_elements(num_elems)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::DeviceOrdinal;

    #[test]
    fn align_up_handles_boundaries_and_rejects_invalid() {
        assert_eq!(align_up(0, 256).unwrap(), 0);
        assert_eq!(align_up(1, 256).unwrap(), 256);
        assert_eq!(align_up(256, 256).unwrap(), 256);
        assert_eq!(align_up(257, 256).unwrap(), 512);

        assert!(matches!(
            align_up(16, 0),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            align_up(16, 200),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            align_up(usize::MAX, 256),
            Err(TandemError::InvalidInput { .. })
        ));
    }

    #[test]
    fn arena_enforces_single_alloc_256b_alignment_bump_reset_and_oom() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context must initialize");
        let budget = VramBudget::query_default(&ctx).expect("live VRAM budget must succeed");

        // Request non-256-aligned region sizes; arena rounds each region up to 256 bytes.
        let mut arena =
            VramArena::new(&ctx, &budget, 600, 1000, 1024).expect("small arena must succeed");
        let stats = arena.stats();
        assert_eq!(stats.alloc_count, 1);
        assert_eq!(stats.weights_capacity, 768);
        assert_eq!(stats.kv_capacity, 1024);
        assert_eq!(stats.scratch_capacity, 1024);
        assert_eq!(stats.total_bytes, 768 + 1024 + 1024);
        assert_eq!(arena.base_ptr().as_raw() % 256, 0);
        assert_eq!(arena.kv_region().ptr.as_raw() % 256, 0);
        assert_eq!(arena.scratch_region().ptr.as_raw() % 256, 0);

        // Region A weights bump allocations align to 256 bytes and fail cleanly on OOM.
        let w0 = arena.alloc_weights(100).unwrap();
        let w1 = arena.alloc_weights(300).unwrap();
        assert_eq!(w0.byte_offset, 0);
        assert_eq!(w1.byte_offset, 256);
        assert_eq!(w0.ptr.as_raw() % 256, 0);
        assert_eq!(w1.ptr.as_raw() % 256, 0);
        assert_eq!(arena.stats().weights_used, 768);
        assert!(matches!(
            arena.alloc_weights(1),
            Err(TandemError::OutOfVram {
                requested_bytes: 256,
                available_bytes: 0,
            })
        ));

        // Freezing weights prevents any further Region A mutation.
        arena.freeze_weights();
        assert!(arena.is_weights_frozen());
        assert!(matches!(
            arena.alloc_weights(16),
            Err(TandemError::InvalidInput { .. })
        ));

        // Region C scratch O(1) bump + 1000-iteration reset stress with zero extra allocations.
        let first_s0 = arena.alloc_scratch_tensor(DType::F32, &[32]).unwrap();
        let first_s1 = arena.alloc_scratch_tensor(DType::F16, &[256]).unwrap();
        assert_eq!(first_s0.alignment, 256);
        assert_eq!(first_s1.alignment, 256);
        assert_eq!(arena.stats().scratch_used, 768);
        assert_eq!(arena.stats().scratch_peak, 768);

        // Scratch OOM rejects cleanly without corrupting cursor.
        assert!(matches!(
            arena.alloc_scratch(512),
            Err(TandemError::OutOfVram {
                requested_bytes: 512,
                available_bytes: 256,
            })
        ));
        assert_eq!(arena.stats().scratch_used, 768);

        for _ in 0..1000 {
            arena.reset_scratch();
            assert_eq!(arena.stats().scratch_used, 0);
            let s0 = arena.alloc_scratch_tensor(DType::F32, &[32]).unwrap();
            let s1 = arena.alloc_scratch_tensor(DType::F16, &[256]).unwrap();
            assert_eq!(s0.ptr, first_s0.ptr);
            assert_eq!(s1.ptr, first_s1.ptr);
        }

        let final_stats = arena.stats();
        assert_eq!(final_stats.alloc_count, 1);
        assert_eq!(final_stats.scratch_peak, 768);
    }

    #[test]
    fn arena_rejects_requests_exceeding_vram_budget() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context must initialize");
        let tiny_budget = VramBudget::compute(1024 * 1024, 2 * 1024 * 1024, 4096, 0).unwrap();
        let err = VramArena::new(&ctx, &tiny_budget, 2048, 2048, 2048)
            .err()
            .expect("exceeding budget must fail before cuMemAlloc_v2");
        assert_eq!(
            err,
            TandemError::OutOfVram {
                requested_bytes: 6144,
                available_bytes: 4096,
            }
        );
    }

    #[test]
    fn arena_host_copy_roundtrip_and_opt_in_l2_window_work() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context must initialize");
        let budget = VramBudget::query_default(&ctx).expect("live VRAM budget");
        let mut arena = VramArena::new(&ctx, &budget, 4096, 4096, 4096).unwrap();

        let payload: Vec<u8> = (0..512).map(|i| ((i * 29 + 11) % 251) as u8).collect();
        let w = arena.alloc_weights(payload.len()).unwrap();
        arena.copy_from_host_at(&ctx, w.byte_offset, &payload).unwrap();
        let mut readback = vec![0u8; payload.len()];
        arena.copy_to_host_at(&ctx, w.byte_offset, &mut readback).unwrap();
        assert_eq!(readback, payload);

        // Opt-in L2 persisting window configures cleanly and resets back to default.
        let stream = ctx.create_stream().unwrap();
        assert!(matches!(
            configure_l2_persisting_window(&ctx, &stream, w.ptr, 4096, 1.5),
            Err(TandemError::InvalidInput { .. })
        ));
        configure_l2_persisting_window(&ctx, &stream, arena.kv_region().ptr, 4096, 0.5)
            .expect("opt-in L2 persisting window must succeed on sm_120");
        reset_l2_persisting_window(&ctx, &stream).expect("L2 window reset must succeed");
    }
}
