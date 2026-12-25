#[cfg(windows)]
use std::ffi::c_int;
use std::ffi::{CStr, c_char, c_void};
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
#[cfg(windows)]
use std::path::Path;
use std::ptr;
use std::sync::{Arc, OnceLock};

use crate::error::{Result, TandemError};

pub const CUDA_DRIVER_DLL: &str = "nvcuda.dll";

pub const CUDA_SUCCESS: i32 = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
pub const CUDA_ERROR_NOT_READY: i32 = 600;
pub const CU_MEM_ALLOCATION_TYPE_PINNED: i32 = 1;
pub const CU_MEM_LOCATION_TYPE_DEVICE: i32 = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: i32 = 3;
pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: i32 = 0;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuMemLocation {
    pub kind: i32,
    pub id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuMemAllocationProp {
    pub kind: i32,
    pub requested_handle_types: i32,
    pub location: CuMemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: [u8; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuMemAccessDesc {
    pub location: CuMemLocation,
    pub flags: i32,
}

const _: () = assert!(size_of::<CuMemAllocationProp>() == 32 && size_of::<CuMemAccessDesc>() == 12);

pub const CU_STREAM_DEFAULT: u32 = 0;
pub const CU_STREAM_NON_BLOCKING: u32 = 1;

pub const CU_EVENT_DEFAULT: u32 = 0;
pub const CU_EVENT_DISABLE_TIMING: u32 = 2;

pub const CU_STREAM_CAPTURE_MODE_GLOBAL: i32 = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: i32 = 2;

pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: i32 = 6;

pub const CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW: i32 = 1;
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: i32 = 1;

pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 1;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: i32 = 10;
pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: i32 = 13;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: i32 = 33;
pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: i32 = 34;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: i32 = 36;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: i32 = 37;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: i32 = 38;
pub const CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: i32 = 40;
pub const CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: i32 = 41;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: i32 = 108;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
    fn LoadLibraryExW(
        lp_lib_file_name: *const u16,
        h_file: *mut c_void,
        dw_flags: u32,
    ) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
    fn GetLastError() -> u32;
}

/// UTF-16 copy of `text`, NUL-terminated, as the wide Win32 entry points want.
///
/// The ANSI entry points read bytes in the system codepage, so a path with non-ASCII characters
/// does not survive them.
#[cfg(windows)]
fn to_wide(text: &std::ffi::OsStr) -> Vec<u16> {
    text.encode_wide().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
pub(crate) struct DynamicLibrary {
    handle: *mut c_void,
    name: String,
}

// SAFETY: Win32 HMODULE handles are process-global identifiers; exported function pointers are immutable.
#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

#[cfg(windows)]
unsafe impl Send for DynamicLibrary {}
#[cfg(windows)]
unsafe impl Sync for DynamicLibrary {}

#[cfg(windows)]
impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle was acquired from LoadLibraryW and is released once on Drop.
            unsafe {
                let _ = FreeLibrary(self.handle);
            }
        }
    }
}

#[cfg(windows)]
impl DynamicLibrary {
    pub(crate) fn load(dll_name: &str) -> Result<Self> {
        let wide = to_wide(dll_name.as_ref());
        // SAFETY: wide is a valid NUL-terminated UTF-16 string.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        Self::from_handle(handle, dll_name)
    }

    pub(crate) fn load_system(dll_name: &str) -> Result<Self> {
        let wide = to_wide(dll_name.as_ref());
        let handle = unsafe {
            LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
        };
        Self::from_handle(handle, dll_name)
    }

    fn from_handle(handle: *mut c_void, dll_name: &str) -> Result<Self> {
        if handle.is_null() {
            // SAFETY: GetLastError has no preconditions.
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::DllLoad {
                dll: dll_name.to_string(),
                searched: vec![dll_name.to_string()],
                os_error,
                detail: "the Windows loader returned NULL".to_string(),
            });
        }
        Ok(Self {
            handle,
            name: dll_name.to_string(),
        })
    }

    pub(crate) fn load_path(path: &Path, display_name: &str, searched: Vec<String>) -> Result<Self> {
        let wide = to_wide(path.as_os_str());
        // SAFETY: wide is a valid NUL-terminated UTF-16 path.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            // SAFETY: GetLastError has no preconditions.
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::DllLoad {
                dll: display_name.to_string(),
                searched,
                os_error,
                detail: format!("Win32 LoadLibraryW failed for '{}'", path.display()),
            });
        }
        Ok(Self {
            handle,
            name: display_name.to_string(),
        })
    }

    /// # Safety
    /// Caller must ensure `T` matches the exact C ABI signature of `symbol`.
    pub(crate) unsafe fn symbol<T: Copy>(&self, symbol: &CStr) -> Result<T> {
        // SAFETY: self.handle is a live HMODULE and symbol is NUL-terminated.
        let raw = unsafe { GetProcAddress(self.handle, symbol.as_ptr()) };
        if raw.is_null() {
            // SAFETY: GetLastError has no preconditions.
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::MissingSymbol {
                dll: self.name.clone(),
                symbol: symbol.to_string_lossy().into_owned(),
                os_error,
            });
        }
        // SAFETY: Caller guarantees T is a function pointer matching the exported symbol.
        Ok(unsafe { std::mem::transmute_copy(&raw) })
    }
}

#[cfg(not(windows))]
const ERROR_MOD_NOT_FOUND: u32 = 126;

#[cfg(not(windows))]
pub(crate) enum DynamicLibrary {}

#[cfg(not(windows))]
impl DynamicLibrary {
    pub(crate) fn load(dll_name: &str) -> Result<Self> {
        Err(TandemError::DllLoad {
            dll: dll_name.to_string(),
            searched: vec![dll_name.to_string()],
            os_error: ERROR_MOD_NOT_FOUND,
            detail: "NVIDIA libraries are loaded only on Windows".to_string(),
        })
    }

    pub(crate) fn load_system(dll_name: &str) -> Result<Self> {
        Self::load(dll_name)
    }

    pub(crate) unsafe fn symbol<T: Copy>(&self, _symbol: &CStr) -> Result<T> {
        match *self {}
    }
}

pub type CuInitFn = unsafe extern "system" fn(flags: u32) -> i32;
pub type CuDriverGetVersionFn = unsafe extern "system" fn(driver_version: *mut i32) -> i32;
pub type CuGetErrorNameFn =
    unsafe extern "system" fn(error: i32, p_str: *mut *const c_char) -> i32;
pub type CuGetErrorStringFn =
    unsafe extern "system" fn(error: i32, p_str: *mut *const c_char) -> i32;
pub type CuDeviceGetCountFn = unsafe extern "system" fn(count: *mut i32) -> i32;
pub type CuDeviceGetFn = unsafe extern "system" fn(device: *mut i32, ordinal: i32) -> i32;
pub type CuDeviceGetNameFn =
    unsafe extern "system" fn(name: *mut c_char, len: i32, dev: i32) -> i32;
pub type CuDeviceTotalMemV2Fn = unsafe extern "system" fn(bytes: *mut usize, dev: i32) -> i32;
pub type CuDeviceGetAttributeFn =
    unsafe extern "system" fn(pi: *mut i32, attrib: i32, dev: i32) -> i32;
pub type CuCtxCreateV4Fn = unsafe extern "system" fn(
    pctx: *mut *mut c_void,
    ctx_create_params: *mut c_void,
    flags: u32,
    dev: i32,
) -> i32;
pub type CuCtxDestroyV2Fn = unsafe extern "system" fn(ctx: *mut c_void) -> i32;
pub type CuCtxSetCurrentFn = unsafe extern "system" fn(ctx: *mut c_void) -> i32;
pub type CuCtxSynchronizeFn = unsafe extern "system" fn() -> i32;
pub type CuMemGetInfoV2Fn =
    unsafe extern "system" fn(free: *mut usize, total: *mut usize) -> i32;
pub type CuMemAllocV2Fn = unsafe extern "system" fn(dptr: *mut u64, bytesize: usize) -> i32;
pub type CuMemFreeV2Fn = unsafe extern "system" fn(dptr: u64) -> i32;
pub type CuMemAddressReserveFn =
    unsafe extern "system" fn(ptr: *mut u64, size: usize, alignment: usize, addr: u64, flags: u64) -> i32;
pub type CuMemAddressFreeFn = unsafe extern "system" fn(ptr: u64, size: usize) -> i32;
pub type CuMemCreateFn =
    unsafe extern "system" fn(handle: *mut u64, size: usize, prop: *const CuMemAllocationProp, flags: u64) -> i32;
pub type CuMemReleaseFn = unsafe extern "system" fn(handle: u64) -> i32;
pub type CuMemMapFn =
    unsafe extern "system" fn(ptr: u64, size: usize, offset: usize, handle: u64, flags: u64) -> i32;
pub type CuMemUnmapFn = unsafe extern "system" fn(ptr: u64, size: usize) -> i32;
pub type CuMemSetAccessFn =
    unsafe extern "system" fn(ptr: u64, size: usize, desc: *const CuMemAccessDesc, count: usize) -> i32;
pub type CuMemGetAllocationGranularityFn =
    unsafe extern "system" fn(granularity: *mut usize, prop: *const CuMemAllocationProp, option: i32) -> i32;
pub type CuMemAllocHostV2Fn =
    unsafe extern "system" fn(pp: *mut *mut c_void, bytesize: usize) -> i32;
pub type CuMemFreeHostFn = unsafe extern "system" fn(p: *mut c_void) -> i32;
pub type CuMemHostGetDevicePointerV2Fn =
    unsafe extern "system" fn(pdptr: *mut u64, p: *mut c_void, flags: u32) -> i32;
pub type CuMemcpyHtoDV2Fn = unsafe extern "system" fn(
    dst_device: u64,
    src_host: *const c_void,
    byte_count: usize,
) -> i32;
pub type CuMemcpyDtoHV2Fn = unsafe extern "system" fn(
    dst_host: *mut c_void,
    src_device: u64,
    byte_count: usize,
) -> i32;
pub type CuMemcpyHtoDAsyncV2Fn = unsafe extern "system" fn(
    dst_device: u64,
    src_host: *const c_void,
    byte_count: usize,
    h_stream: *mut c_void,
) -> i32;
pub type CuMemcpyDtoHAsyncV2Fn = unsafe extern "system" fn(
    dst_host: *mut c_void,
    src_device: u64,
    byte_count: usize,
    h_stream: *mut c_void,
) -> i32;
pub type CuMemcpyDtoDAsyncV2Fn = unsafe extern "system" fn(
    dst_device: u64,
    src_device: u64,
    byte_count: usize,
    h_stream: *mut c_void,
) -> i32;
pub type CuMemsetD8V2Fn =
    unsafe extern "system" fn(dst_device: u64, uc: u8, n: usize) -> i32;
pub type CuMemsetD32V2Fn =
    unsafe extern "system" fn(dst_device: u64, ui: u32, n: usize) -> i32;
pub type CuModuleLoadDataFn =
    unsafe extern "system" fn(module: *mut *mut c_void, image: *const c_void) -> i32;
pub type CuModuleUnloadFn = unsafe extern "system" fn(hmod: *mut c_void) -> i32;
pub type CuModuleGetFunctionFn = unsafe extern "system" fn(
    hfunc: *mut *mut c_void,
    hmod: *mut c_void,
    name: *const c_char,
) -> i32;
pub type CuLaunchKernelFn = unsafe extern "system" fn(
    f: *mut c_void,
    grid_dim_x: u32,
    grid_dim_y: u32,
    grid_dim_z: u32,
    block_dim_x: u32,
    block_dim_y: u32,
    block_dim_z: u32,
    shared_mem_bytes: u32,
    h_stream: *mut c_void,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> i32;
pub type CuStreamCreateFn = unsafe extern "system" fn(ph_stream: *mut *mut c_void, flags: u32) -> i32;
pub type CuStreamSynchronizeFn = unsafe extern "system" fn(h_stream: *mut c_void) -> i32;
pub type CuStreamDestroyV2Fn = unsafe extern "system" fn(h_stream: *mut c_void) -> i32;
pub type CuEventCreateFn = unsafe extern "system" fn(ph_event: *mut *mut c_void, flags: u32) -> i32;
pub type CuStreamWaitEventFn =
    unsafe extern "system" fn(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
pub type CuEventRecordFn =
    unsafe extern "system" fn(h_event: *mut c_void, h_stream: *mut c_void) -> i32;
pub type CuEventSynchronizeFn = unsafe extern "system" fn(h_event: *mut c_void) -> i32;
pub type CuEventElapsedTimeV2Fn = unsafe extern "system" fn(
    p_milliseconds: *mut f32,
    h_start: *mut c_void,
    h_end: *mut c_void,
) -> i32;
pub type CuEventDestroyV2Fn = unsafe extern "system" fn(h_event: *mut c_void) -> i32;
pub type CuStreamBeginCaptureV2Fn =
    unsafe extern "system" fn(h_stream: *mut c_void, mode: i32) -> i32;
pub type CuStreamEndCaptureFn =
    unsafe extern "system" fn(h_stream: *mut c_void, ph_graph: *mut *mut c_void) -> i32;
pub type CuGraphInstantiateWithFlagsFn = unsafe extern "system" fn(
    ph_graph_exec: *mut *mut c_void,
    h_graph: *mut c_void,
    flags: u64,
) -> i32;
pub type CuGraphLaunchFn =
    unsafe extern "system" fn(h_graph_exec: *mut c_void, h_stream: *mut c_void) -> i32;
pub type CuGraphDestroyFn = unsafe extern "system" fn(h_graph: *mut c_void) -> i32;
pub type CuGraphExecDestroyFn = unsafe extern "system" fn(h_graph_exec: *mut c_void) -> i32;
pub type CuCtxSetLimitFn = unsafe extern "system" fn(limit: i32, value: usize) -> i32;
pub type CuStreamSetAttributeFn =
    unsafe extern "system" fn(h_stream: *mut c_void, attr: i32, param: *const c_void) -> i32;

pub struct CudaDriverApi {
    _lib: DynamicLibrary,
    pub cu_init: CuInitFn,
    pub cu_driver_get_version: CuDriverGetVersionFn,
    pub cu_get_error_name: CuGetErrorNameFn,
    pub cu_get_error_string: CuGetErrorStringFn,
    pub cu_device_get_count: CuDeviceGetCountFn,
    pub cu_device_get: CuDeviceGetFn,
    pub cu_device_get_name: CuDeviceGetNameFn,
    pub cu_device_total_mem_v2: CuDeviceTotalMemV2Fn,
    pub cu_device_get_attribute: CuDeviceGetAttributeFn,
    pub cu_ctx_create_v4: CuCtxCreateV4Fn,
    pub cu_ctx_destroy_v2: CuCtxDestroyV2Fn,
    pub cu_ctx_set_current: CuCtxSetCurrentFn,
    pub cu_ctx_synchronize: CuCtxSynchronizeFn,
    pub cu_mem_get_info_v2: CuMemGetInfoV2Fn,
    pub cu_mem_alloc_v2: CuMemAllocV2Fn,
    pub cu_mem_free_v2: CuMemFreeV2Fn,
    pub cu_mem_address_reserve: CuMemAddressReserveFn,
    pub cu_mem_address_free: CuMemAddressFreeFn,
    pub cu_mem_create: CuMemCreateFn,
    pub cu_mem_release: CuMemReleaseFn,
    pub cu_mem_map: CuMemMapFn,
    pub cu_mem_unmap: CuMemUnmapFn,
    pub cu_mem_set_access: CuMemSetAccessFn,
    pub cu_mem_get_allocation_granularity: CuMemGetAllocationGranularityFn,
    pub cu_mem_alloc_host_v2: CuMemAllocHostV2Fn,
    pub cu_mem_free_host: CuMemFreeHostFn,
    pub cu_mem_host_get_device_pointer_v2: CuMemHostGetDevicePointerV2Fn,
    pub cu_memcpy_htod_v2: CuMemcpyHtoDV2Fn,
    pub cu_memcpy_dtoh_v2: CuMemcpyDtoHV2Fn,
    pub cu_memcpy_htod_async_v2: CuMemcpyHtoDAsyncV2Fn,
    pub cu_memcpy_dtoh_async_v2: CuMemcpyDtoHAsyncV2Fn,
    pub cu_memcpy_dtod_async_v2: CuMemcpyDtoDAsyncV2Fn,
    pub cu_memset_d8_v2: CuMemsetD8V2Fn,
    pub cu_memset_d32_v2: CuMemsetD32V2Fn,
    pub cu_module_load_data: CuModuleLoadDataFn,
    pub cu_module_unload: CuModuleUnloadFn,
    pub cu_module_get_function: CuModuleGetFunctionFn,
    pub cu_launch_kernel: CuLaunchKernelFn,
    pub cu_stream_create: CuStreamCreateFn,
    pub cu_stream_synchronize: CuStreamSynchronizeFn,
    pub cu_stream_destroy_v2: CuStreamDestroyV2Fn,
    pub cu_stream_begin_capture_v2: CuStreamBeginCaptureV2Fn,
    pub cu_stream_end_capture: CuStreamEndCaptureFn,
    pub cu_stream_set_attribute: CuStreamSetAttributeFn,
    pub cu_graph_instantiate_with_flags: CuGraphInstantiateWithFlagsFn,
    pub cu_graph_launch: CuGraphLaunchFn,
    pub cu_graph_destroy: CuGraphDestroyFn,
    pub cu_graph_exec_destroy: CuGraphExecDestroyFn,
    pub cu_ctx_set_limit: CuCtxSetLimitFn,
    pub cu_event_create: CuEventCreateFn,
    pub cu_stream_wait_event: CuStreamWaitEventFn,
    pub cu_event_record: CuEventRecordFn,
    pub cu_event_synchronize: CuEventSynchronizeFn,
    pub cu_event_elapsed_time_v2: CuEventElapsedTimeV2Fn,
    pub cu_event_destroy_v2: CuEventDestroyV2Fn,
}

static DRIVER_INSTANCE: OnceLock<Arc<CudaDriverApi>> = OnceLock::new();

impl CudaDriverApi {
    pub fn load() -> Result<Arc<Self>> {
        if let Some(existing) = DRIVER_INSTANCE.get() {
            return Ok(Arc::clone(existing));
        }
        let api = Arc::new(Self::load_uncached(CUDA_DRIVER_DLL)?);
        let _ = DRIVER_INSTANCE.set(Arc::clone(&api));
        Ok(DRIVER_INSTANCE.get().map(Arc::clone).unwrap_or(api))
    }

    pub(crate) fn load_uncached(dll_name: &str) -> Result<Self> {
        let lib = DynamicLibrary::load_system(dll_name)?;
        // SAFETY: All symbols match verified CUDA 13.0 cuda.h Driver API signatures.
        let api = unsafe {
            Self {
                cu_init: lib.symbol(c"cuInit")?,
                cu_driver_get_version: lib.symbol(c"cuDriverGetVersion")?,
                cu_get_error_name: lib.symbol(c"cuGetErrorName")?,
                cu_get_error_string: lib.symbol(c"cuGetErrorString")?,
                cu_device_get_count: lib.symbol(c"cuDeviceGetCount")?,
                cu_device_get: lib.symbol(c"cuDeviceGet")?,
                cu_device_get_name: lib.symbol(c"cuDeviceGetName")?,
                cu_device_total_mem_v2: lib.symbol(c"cuDeviceTotalMem_v2")?,
                cu_device_get_attribute: lib.symbol(c"cuDeviceGetAttribute")?,
                cu_ctx_create_v4: lib.symbol(c"cuCtxCreate_v4")?,
                cu_ctx_destroy_v2: lib.symbol(c"cuCtxDestroy_v2")?,
                cu_ctx_set_current: lib.symbol(c"cuCtxSetCurrent")?,
                cu_ctx_synchronize: lib.symbol(c"cuCtxSynchronize")?,
                cu_mem_get_info_v2: lib.symbol(c"cuMemGetInfo_v2")?,
                cu_mem_alloc_v2: lib.symbol(c"cuMemAlloc_v2")?,
                cu_mem_free_v2: lib.symbol(c"cuMemFree_v2")?,
                cu_mem_address_reserve: lib.symbol(c"cuMemAddressReserve")?,
                cu_mem_address_free: lib.symbol(c"cuMemAddressFree")?,
                cu_mem_create: lib.symbol(c"cuMemCreate")?,
                cu_mem_release: lib.symbol(c"cuMemRelease")?,
                cu_mem_map: lib.symbol(c"cuMemMap")?,
                cu_mem_unmap: lib.symbol(c"cuMemUnmap")?,
                cu_mem_set_access: lib.symbol(c"cuMemSetAccess")?,
                cu_mem_get_allocation_granularity: lib.symbol(c"cuMemGetAllocationGranularity")?,
                cu_mem_alloc_host_v2: lib.symbol(c"cuMemAllocHost_v2")?,
                cu_mem_free_host: lib.symbol(c"cuMemFreeHost")?,
                cu_mem_host_get_device_pointer_v2: lib.symbol(c"cuMemHostGetDevicePointer_v2")?,
                cu_memcpy_htod_v2: lib.symbol(c"cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh_v2: lib.symbol(c"cuMemcpyDtoH_v2")?,
                cu_memcpy_htod_async_v2: lib.symbol(c"cuMemcpyHtoDAsync_v2")?,
                cu_memcpy_dtoh_async_v2: lib.symbol(c"cuMemcpyDtoHAsync_v2")?,
                cu_memcpy_dtod_async_v2: lib.symbol(c"cuMemcpyDtoDAsync_v2")?,
                cu_memset_d8_v2: lib.symbol(c"cuMemsetD8_v2")?,
                cu_memset_d32_v2: lib.symbol(c"cuMemsetD32_v2")?,
                cu_module_load_data: lib.symbol(c"cuModuleLoadData")?,
                cu_module_unload: lib.symbol(c"cuModuleUnload")?,
                cu_module_get_function: lib.symbol(c"cuModuleGetFunction")?,
                cu_launch_kernel: lib.symbol(c"cuLaunchKernel")?,
                cu_stream_create: lib.symbol(c"cuStreamCreate")?,
                cu_stream_synchronize: lib.symbol(c"cuStreamSynchronize")?,
                cu_stream_destroy_v2: lib.symbol(c"cuStreamDestroy_v2")?,
                cu_stream_begin_capture_v2: lib.symbol(c"cuStreamBeginCapture_v2")?,
                cu_stream_end_capture: lib.symbol(c"cuStreamEndCapture")?,
                cu_stream_set_attribute: lib.symbol(c"cuStreamSetAttribute")?,
                cu_graph_instantiate_with_flags: lib.symbol(c"cuGraphInstantiateWithFlags")?,
                cu_graph_launch: lib.symbol(c"cuGraphLaunch")?,
                cu_graph_destroy: lib.symbol(c"cuGraphDestroy")?,
                cu_graph_exec_destroy: lib.symbol(c"cuGraphExecDestroy")?,
                cu_ctx_set_limit: lib.symbol(c"cuCtxSetLimit")?,
                cu_event_create: lib.symbol(c"cuEventCreate")?,
                cu_stream_wait_event: lib.symbol(c"cuStreamWaitEvent")?,
                cu_event_record: lib.symbol(c"cuEventRecord")?,
                cu_event_synchronize: lib.symbol(c"cuEventSynchronize")?,
                cu_event_elapsed_time_v2: lib.symbol(c"cuEventElapsedTime_v2")?,
                cu_event_destroy_v2: lib.symbol(c"cuEventDestroy_v2")?,
                _lib: lib,
            }
        };

        // SAFETY: cuInit(0) is idempotent and required before any other CUDA Driver API call.
        let status = unsafe { (api.cu_init)(0) };
        api.check("cuInit", status)?;
        Ok(api)
    }

    pub fn check(&self, call: &'static str, code: i32) -> Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        Err(self.error_for_code(call, code))
    }

    pub fn error_for_code(&self, call: &'static str, code: i32) -> TandemError {
        let mut name_ptr: *const c_char = ptr::null();
        let mut desc_ptr: *const c_char = ptr::null();
        // SAFETY: cuGetErrorName / cuGetErrorString write static string pointers when returning CUDA_SUCCESS.
        let name = unsafe {
            if (self.cu_get_error_name)(code, &mut name_ptr) == CUDA_SUCCESS && !name_ptr.is_null()
            {
                CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
            } else {
                "CUDA_ERROR_UNKNOWN".to_string()
            }
        };
        let description = unsafe {
            if (self.cu_get_error_string)(code, &mut desc_ptr) == CUDA_SUCCESS
                && !desc_ptr.is_null()
            {
                CStr::from_ptr(desc_ptr).to_string_lossy().into_owned()
            } else {
                "unknown CUDA driver error".to_string()
            }
        };
        TandemError::CudaDriver { call, code, name, description }
    }

    pub fn map_alloc_error(&self, code: i32, requested_bytes: usize) -> TandemError {
        if code == CUDA_ERROR_OUT_OF_MEMORY {
            let mut free_bytes: usize = 0;
            let mut total_bytes: usize = 0;
            // SAFETY: Queries live free VRAM on the current context; falls back to 0 on failure.
            let available_bytes = unsafe {
                if (self.cu_mem_get_info_v2)(&mut free_bytes, &mut total_bytes) == CUDA_SUCCESS {
                    free_bytes
                } else {
                    0
                }
            };
            map_oom_code(code, requested_bytes, available_bytes)
                .unwrap_or_else(|| self.error_for_code("cuMemAlloc_v2", code))
        } else {
            self.error_for_code("cuMemAlloc_v2", code)
        }
    }
}

pub(crate) fn map_oom_code(
    code: i32,
    requested_bytes: usize,
    available_bytes: usize,
) -> Option<TandemError> {
    if code == CUDA_ERROR_OUT_OF_MEMORY {
        Some(TandemError::OutOfVram {
            requested_bytes,
            available_bytes,
        })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_dll_returns_dll_load_error() {
        let err = CudaDriverApi::load_uncached("tandem_definitely_missing_cuda_driver_999.dll")
            .err()
            .expect("missing DLL must fail");
        match err {
            TandemError::DllLoad {
                dll,
                searched,
                os_error,
                ..
            } => {
                assert_eq!(dll, "tandem_definitely_missing_cuda_driver_999.dll");
                assert!(!searched.is_empty());
                assert_ne!(os_error, 0);
            }
            other => panic!("expected TandemError::DllLoad, got {other:?}"),
        }
    }

    #[cfg(windows)]
    #[test]
    fn missing_symbol_returns_missing_symbol_error() {
        let lib = DynamicLibrary::load("kernel32.dll").expect("kernel32.dll must load on Windows");
        // SAFETY: We only inspect the missing symbol error path; the pointer is never invoked.
        let err = unsafe { lib.symbol::<unsafe extern "system" fn()>(c"tandem_nonexistent_symbol_xyz") }
            .err()
            .expect("missing symbol must fail");
        match err {
            TandemError::MissingSymbol {
                dll,
                symbol,
                os_error,
            } => {
                assert_eq!(dll, "kernel32.dll");
                assert_eq!(symbol, "tandem_nonexistent_symbol_xyz");
                assert_ne!(os_error, 0);
            }
            other => panic!("expected TandemError::MissingSymbol, got {other:?}"),
        }
    }

    #[test]
    fn maps_cuda_oom_code_to_out_of_vram() {
        let mapped = map_oom_code(CUDA_ERROR_OUT_OF_MEMORY, 1024, 512);
        assert_eq!(
            mapped,
            Some(TandemError::OutOfVram {
                requested_bytes: 1024,
                available_bytes: 512,
            })
        );
        assert_eq!(map_oom_code(1, 1024, 512), None);
    }
}
