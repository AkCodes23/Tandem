use std::env;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;

const DEFAULT_CUDA_ARCH: &str = "compute_120";
const NVRTC_SUCCESS: c_int = 0;

#[cfg(windows)]
mod loader {
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;

    pub const NVRTC_DLL_NAME: &str = "nvrtc64_130_0.dll";
    pub const CUDA_BIN_SUBDIR: &str = r"bin\x64";
    pub const DEFAULT_CUDA_BIN_DIR: &str =
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64";

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
        fn SetDllDirectoryW(lp_path_name: *const u16) -> c_int;
        fn GetLastError() -> u32;
    }

    fn to_wide(text: &std::ffi::OsStr) -> Vec<u16> {
        text.encode_wide().chain(std::iter::once(0)).collect()
    }

    pub fn open(path: &Path) -> *mut c_void {
        let wide = to_wide(path.as_os_str());
        unsafe { LoadLibraryW(wide.as_ptr()) }
    }

    pub fn open_name(name: &str) -> *mut c_void {
        let wide = to_wide(name.as_ref());
        unsafe { LoadLibraryW(wide.as_ptr()) }
    }

    pub fn symbol(handle: *mut c_void, name: &CStr) -> *mut c_void {
        unsafe { GetProcAddress(handle, name.as_ptr()) }
    }

    pub fn close(handle: *mut c_void) {
        unsafe {
            let _ = FreeLibrary(handle);
        }
    }

    pub fn set_search_dir(dir: Option<&Path>) {
        let wide = dir.map(|d| to_wide(d.as_os_str()));
        let ptr = wide.as_ref().map_or(ptr::null(), Vec::as_ptr);
        unsafe {
            let _ = SetDllDirectoryW(ptr);
        }
    }

    pub fn last_error() -> String {
        format!("Win32 error {}", unsafe { GetLastError() })
    }
}

#[cfg(not(windows))]
mod loader {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::path::Path;

    pub const NVRTC_DLL_NAME: &str = "libnvrtc.so.13";
    pub const CUDA_BIN_SUBDIR: &str = "lib64";
    pub const DEFAULT_CUDA_BIN_DIR: &str = "/usr/local/cuda/lib64";

    const NVRTC_BUILTINS_NAME: &[u8] = b"libnvrtc-builtins.so.13.0";
    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *mut c_char;
    }

    fn path_to_cstring(path: &Path) -> Option<CString> {
        path.to_str().and_then(|s| CString::new(s).ok())
    }

    pub fn open(path: &Path) -> *mut c_void {
        let Some(c) = path_to_cstring(path) else {
            return std::ptr::null_mut();
        };
        unsafe { dlopen(c.as_ptr(), RTLD_NOW) }
    }

    pub fn open_name(name: &str) -> *mut c_void {
        let Ok(c) = CString::new(name) else {
            return std::ptr::null_mut();
        };
        unsafe { dlopen(c.as_ptr(), RTLD_NOW) }
    }

    pub fn symbol(handle: *mut c_void, name: &CStr) -> *mut c_void {
        unsafe { dlsym(handle, name.as_ptr()) }
    }

    pub fn close(handle: *mut c_void) {
        unsafe {
            let _ = dlclose(handle);
        }
    }

    pub fn set_search_dir(dir: Option<&Path>) {
        if let Some(dir) = dir.and_then(path_to_cstring) {
            let builtins = [dir.to_bytes(), b"/", NVRTC_BUILTINS_NAME, b"\0"].concat();
            unsafe {
                let _ = dlopen(builtins.as_ptr().cast::<c_char>(), RTLD_NOW);
            }
        }
    }

    pub fn last_error() -> String {
        let raw = unsafe { dlerror() };
        if raw.is_null() {
            return "no dlerror text".to_string();
        }
        unsafe { CStr::from_ptr(raw) }.to_string_lossy().into_owned()
    }
}

use loader::NVRTC_DLL_NAME;

type NvrtcGetErrorStringFn = unsafe extern "system" fn(result: c_int) -> *const c_char;
type NvrtcCreateProgramFn = unsafe extern "system" fn(
    prog: *mut *mut c_void,
    src: *const c_char,
    name: *const c_char,
    num_headers: c_int,
    headers: *const *const c_char,
    include_names: *const *const c_char,
) -> c_int;
type NvrtcDestroyProgramFn = unsafe extern "system" fn(prog: *mut *mut c_void) -> c_int;
type NvrtcCompileProgramFn = unsafe extern "system" fn(
    prog: *mut c_void,
    num_options: c_int,
    options: *const *const c_char,
) -> c_int;
type NvrtcGetPTXSizeFn =
    unsafe extern "system" fn(prog: *mut c_void, ptx_size_ret: *mut usize) -> c_int;
type NvrtcGetPTXFn = unsafe extern "system" fn(prog: *mut c_void, ptx: *mut c_char) -> c_int;
type NvrtcGetCUBINSizeFn =
    unsafe extern "system" fn(prog: *mut c_void, cubin_size_ret: *mut usize) -> c_int;
type NvrtcGetCUBINFn = unsafe extern "system" fn(prog: *mut c_void, cubin: *mut c_char) -> c_int;
type NvrtcGetProgramLogSizeFn =
    unsafe extern "system" fn(prog: *mut c_void, log_size_ret: *mut usize) -> c_int;
type NvrtcGetProgramLogFn = unsafe extern "system" fn(prog: *mut c_void, log: *mut c_char) -> c_int;

struct NvrtcLib {
    handle: *mut c_void,
    get_error_string: NvrtcGetErrorStringFn,
    create_program: NvrtcCreateProgramFn,
    destroy_program: NvrtcDestroyProgramFn,
    compile_program: NvrtcCompileProgramFn,
    get_ptx_size: NvrtcGetPTXSizeFn,
    get_ptx: NvrtcGetPTXFn,
    get_cubin_size: Option<NvrtcGetCUBINSizeFn>,
    get_cubin: Option<NvrtcGetCUBINFn>,
    get_program_log_size: NvrtcGetProgramLogSizeFn,
    get_program_log: NvrtcGetProgramLogFn,
}

impl Drop for NvrtcLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            loader::close(self.handle);
        }
    }
}

fn nvrtc_dirs() -> Vec<PathBuf> {
    let mut candidate_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let trimmed = cuda_path.trim();
        if !trimmed.is_empty() {
            candidate_dirs.push(PathBuf::from(trimmed).join(loader::CUDA_BIN_SUBDIR));
        }
    }
    let default_dir = PathBuf::from(loader::DEFAULT_CUDA_BIN_DIR);
    if !candidate_dirs.iter().any(|d| d == &default_dir) {
        candidate_dirs.push(default_dir);
    }
    if let Ok(exe_path) = env::current_exe()
        && let Some(exe_dir) = exe_path.parent()
    {
        let exe_dir_buf = exe_dir.to_path_buf();
        if !candidate_dirs.iter().any(|d| d == &exe_dir_buf) {
            candidate_dirs.push(exe_dir_buf);
        }
    }
    candidate_dirs
}

fn open_nvrtc() -> Result<*mut c_void, String> {
    let mut searched: Vec<String> = Vec::new();
    let mut last_error = String::new();
    let mut loaded_handle: *mut c_void = ptr::null_mut();

    for dir in &nvrtc_dirs() {
        let dll_path = dir.join(NVRTC_DLL_NAME);
        searched.push(dll_path.display().to_string());
        if !dll_path.is_file() {
            continue;
        }
        // Set the search directory so nvrtc-builtins resolves from the same CUDA bin directory.
        loader::set_search_dir(Some(dir));
        let handle = loader::open(&dll_path);
        if !handle.is_null() {
            loaded_handle = handle;
            break;
        }
        last_error = loader::last_error();
        loader::set_search_dir(None);
    }

    if loaded_handle.is_null() {
        searched.push(Path::new("<PATH>").join(NVRTC_DLL_NAME).display().to_string());
        loader::set_search_dir(None);
        let handle = loader::open_name(NVRTC_DLL_NAME);
        if !handle.is_null() {
            loaded_handle = handle;
        } else {
            last_error = loader::last_error();
        }
    }

    if loaded_handle.is_null() {
        return Err(format!(
            "Failed to load {NVRTC_DLL_NAME} ({last_error}). Searched:\n  - {}",
            searched.join("\n  - ")
        ));
    }

    Ok(loaded_handle)
}

impl NvrtcLib {
    fn from_handle(handle: *mut c_void) -> Result<Self, String> {
        // SAFETY: All symbols match CUDA 13.0 nvrtc.h C ABI signatures.
        let lib = unsafe {
            Self {
                handle,
                get_error_string: load_symbol(handle, c"nvrtcGetErrorString")?,
                create_program: load_symbol(handle, c"nvrtcCreateProgram")?,
                destroy_program: load_symbol(handle, c"nvrtcDestroyProgram")?,
                compile_program: load_symbol(handle, c"nvrtcCompileProgram")?,
                get_ptx_size: load_symbol(handle, c"nvrtcGetPTXSize")?,
                get_ptx: load_symbol(handle, c"nvrtcGetPTX")?,
                get_cubin_size: load_optional_symbol(handle, c"nvrtcGetCUBINSize"),
                get_cubin: load_optional_symbol(handle, c"nvrtcGetCUBIN"),
                get_program_log_size: load_symbol(handle, c"nvrtcGetProgramLogSize")?,
                get_program_log: load_symbol(handle, c"nvrtcGetProgramLog")?,
            }
        };
        Ok(lib)
    }

    fn error_string(&self, code: c_int) -> String {
        // SAFETY: nvrtcGetErrorString returns a static NUL-terminated string or null.
        unsafe {
            let ptr = (self.get_error_string)(code);
            if ptr.is_null() {
                format!("NVRTC error code {code}")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    fn read_program_log(&self, prog: *mut c_void) -> String {
        let mut log_size: usize = 0;
        // SAFETY: prog is a live nvrtcProgram handle.
        let status = unsafe { (self.get_program_log_size)(prog, &mut log_size) };
        if status != NVRTC_SUCCESS || log_size <= 1 {
            return String::new();
        }
        let mut buf = vec![0u8; log_size];
        // SAFETY: buf has exact capacity log_size requested by NVRTC.
        let status = unsafe { (self.get_program_log)(prog, buf.as_mut_ptr().cast::<c_char>()) };
        if status != NVRTC_SUCCESS {
            return String::new();
        }
        while buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn with_compiled_program<T>(
        &self,
        source: &str,
        unit_name: &str,
        header_name: &str,
        header_source: &str,
        arch: &str,
        extract: impl FnOnce(*mut c_void) -> Result<T, String>,
    ) -> Result<T, String> {
        let src_c = CString::new(source).map_err(|e| format!("source contains interior NUL: {e}"))?;
        let name_c =
            CString::new(unit_name).map_err(|e| format!("unit name contains interior NUL: {e}"))?;
        let hdr_src_c = CString::new(header_source)
            .map_err(|e| format!("header source contains interior NUL: {e}"))?;
        let hdr_name_c = CString::new(header_name)
            .map_err(|e| format!("header name contains interior NUL: {e}"))?;
        let arch_opt_c = CString::new(format!("--gpu-architecture={arch}"))
            .map_err(|e| format!("arch option contains interior NUL: {e}"))?;

        let header_ptrs = [hdr_src_c.as_ptr()];
        let include_name_ptrs = [hdr_name_c.as_ptr()];
        let option_ptrs = [arch_opt_c.as_ptr()];

        let mut prog: *mut c_void = ptr::null_mut();
        // SAFETY: All CStrings and pointer arrays stay alive for the call duration.
        let create_status = unsafe {
            (self.create_program)(
                &mut prog,
                src_c.as_ptr(),
                name_c.as_ptr(),
                1,
                header_ptrs.as_ptr(),
                include_name_ptrs.as_ptr(),
            )
        };
        if create_status != NVRTC_SUCCESS {
            return Err(format!(
                "nvrtcCreateProgram failed ({create_status}): {}",
                self.error_string(create_status)
            ));
        }

        let result = (|| {
            let compile_status = unsafe {
                (self.compile_program)(prog, option_ptrs.len() as c_int, option_ptrs.as_ptr())
            };
            let log = self.read_program_log(prog);
            if compile_status != NVRTC_SUCCESS {
                return Err(format!(
                    "nvrtcCompileProgram failed for {unit_name} ({compile_status}: {}).\nNVRTC compiler log:\n{log}",
                    self.error_string(compile_status)
                ));
            }
            if !log.trim().is_empty() {
                eprintln!("NVRTC compiler warnings for {unit_name}:\n{log}");
            }
            extract(prog)
        })();

        // SAFETY: Always destroy program handle regardless of compile outcome.
        unsafe {
            let _ = (self.destroy_program)(&mut prog);
        }
        result
    }

    fn compile_to_ptx(
        &self,
        source: &str,
        unit_name: &str,
        header_name: &str,
        header_source: &str,
        arch: &str,
    ) -> Result<Vec<u8>, String> {
        self.with_compiled_program(source, unit_name, header_name, header_source, arch, |prog| {
            let mut ptx_size: usize = 0;
            let size_status = unsafe { (self.get_ptx_size)(prog, &mut ptx_size) };
            if size_status != NVRTC_SUCCESS {
                return Err(format!(
                    "nvrtcGetPTXSize failed ({size_status}): {}",
                    self.error_string(size_status)
                ));
            }
            if ptx_size == 0 {
                return Err(format!("nvrtcGetPTXSize returned 0 bytes for {unit_name}"));
            }
            let mut ptx = vec![0u8; ptx_size];
            let get_status = unsafe { (self.get_ptx)(prog, ptx.as_mut_ptr().cast::<c_char>()) };
            if get_status != NVRTC_SUCCESS {
                return Err(format!(
                    "nvrtcGetPTX failed ({get_status}): {}",
                    self.error_string(get_status)
                ));
            }
            while ptx.last() == Some(&0) {
                ptx.pop();
            }
            if ptx.is_empty() {
                return Err(format!("nvrtcGetPTX produced empty PTX for {unit_name}"));
            }
            Ok(ptx)
        })
    }

    /// Best-effort additive `sm_120` (or matching `sm_XX`) CUBIN emission via NVRTC.
    /// Returns `Ok(None)` when the loaded NVRTC lacks CUBIN symbols or the arch does not emit CUBIN.
    fn try_compile_to_cubin(
        &self,
        source: &str,
        unit_name: &str,
        header_name: &str,
        header_source: &str,
        arch: &str,
    ) -> Option<Vec<u8>> {
        let (get_cubin_size, get_cubin) = (self.get_cubin_size?, self.get_cubin?);
        let sm_arch = arch
            .strip_prefix("compute_")
            .map(|ver| format!("sm_{ver}"))
            .filter(|_| arch.starts_with("compute_"))
            .or_else(|| arch.starts_with("sm_").then(|| arch.to_string()))?;
        let compiled = self.with_compiled_program(
            source,
            unit_name,
            header_name,
            header_source,
            &sm_arch,
            |prog| {
                let mut cubin_size: usize = 0;
                let size_status = unsafe { get_cubin_size(prog, &mut cubin_size) };
                if size_status != NVRTC_SUCCESS || cubin_size == 0 {
                    return Err(format!(
                        "nvrtcGetCUBINSize unavailable for {unit_name} ({sm_arch}): {size_status}"
                    ));
                }
                let mut cubin = vec![0u8; cubin_size];
                let get_status =
                    unsafe { get_cubin(prog, cubin.as_mut_ptr().cast::<c_char>()) };
                if get_status != NVRTC_SUCCESS {
                    return Err(format!(
                        "nvrtcGetCUBIN failed for {unit_name} ({sm_arch}): {get_status}"
                    ));
                }
                Ok(cubin)
            },
        );
        match compiled {
            Ok(cubin) => Some(cubin),
            Err(reason) => {
                println!("cargo:warning=skipping CUBIN for {unit_name} ({sm_arch}), falling back to PTX: {reason}");
                None
            }
        }
    }
}

unsafe fn load_symbol<T: Copy>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
    let ptr = loader::symbol(handle, name);
    if ptr.is_null() {
        return Err(format!(
            "Missing required symbol '{}' in {NVRTC_DLL_NAME} ({})",
            name.to_string_lossy(),
            loader::last_error()
        ));
    }
    // SAFETY: Caller guarantees T is the exact function pointer type for this exported symbol.
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

unsafe fn load_optional_symbol<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
    let ptr = loader::symbol(handle, name);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees T is the exact function pointer type for this exported symbol.
    Some(unsafe { std::mem::transmute_copy(&ptr) })
}

const KERNELS: &[(&str, &str, &str)] = &[
    ("kernels/smoke.cu", "smoke.cu", "smoke.ptx"),
    ("kernels/bench_bw.cu", "bench_bw.cu", "bench_bw.ptx"),
    ("kernels/ops.cu", "ops.cu", "ops.ptx"),
    ("kernels/quant_gemv.cu", "quant_gemv.cu", "quant_gemv.ptx"),
    ("kernels/packed.cu", "packed.cu", "packed.ptx"),
    ("kernels/attention.cu", "attention.cu", "attention.ptx"),
    ("kernels/fused_ops.cu", "fused_ops.cu", "fused_ops.ptx"),
    ("kernels/dflash.cu", "dflash.cu", "dflash.ptx"),
];

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}

fn write_artifact(name: &str, bytes: &[u8]) {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR is not set"));
    let path = out_dir.join(name);
    fs::write(&path, bytes)
        .unwrap_or_else(|e| panic!("Failed to write {}: {e}", path.display()));
}

fn compile_kernels(nvrtc: &NvrtcLib) {
    let arch = match env::var("TANDEM_CUDA_ARCH") {
        Ok(val) if !val.trim().is_empty() => val.trim().to_string(),
        _ => DEFAULT_CUDA_ARCH.to_string(),
    };
    let common_header = fs::read_to_string("kernels/common.cuh")
        .unwrap_or_else(|e| panic!("Failed to read kernels/common.cuh: {e}"));
    for &(src_path, unit_name, ptx_name) in KERNELS {
        let source = fs::read_to_string(src_path)
            .unwrap_or_else(|e| panic!("Failed to read {src_path}: {e}"));
        let ptx = nvrtc
            .compile_to_ptx(&source, unit_name, "common.cuh", &common_header, &arch)
            .unwrap_or_else(|e| fail(&e));
        write_artifact(ptx_name, &ptx);

        let cubin_name = ptx_name.strip_suffix(".ptx").map(|stem| format!("{stem}.cubin"));
        if let Some(cubin_name) = cubin_name
            && let Some(cubin) =
                nvrtc.try_compile_to_cubin(&source, unit_name, "common.cuh", &common_header, &arch)
        {
            write_artifact(&cubin_name, &cubin);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/common.cuh");
    for (src_path, _, _) in KERNELS {
        println!("cargo:rerun-if-changed={src_path}");
    }
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=TANDEM_CUDA_ARCH");

    let targets_windows = env::var_os("CARGO_CFG_WINDOWS").is_some();
    match open_nvrtc() {
        Ok(handle) => {
            compile_kernels(&NvrtcLib::from_handle(handle).unwrap_or_else(|e| fail(&e)));
        }
        Err(e) if targets_windows => fail(&e),
        Err(_) => {
            for (_, _, ptx_name) in KERNELS {
                write_artifact(ptx_name, &[]);
            }
            println!(
                "cargo:warning={NVRTC_DLL_NAME} could not be loaded, so the GPU kernels are empty and \
                 loading them will fail; set CUDA_PATH to a CUDA 13 toolkit to build them"
            );
        }
    }
}
