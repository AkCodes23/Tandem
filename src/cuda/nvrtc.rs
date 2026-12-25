#[cfg(windows)]
use std::env;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
#[cfg(windows)]
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use crate::cuda::driver::DynamicLibrary;
use crate::error::{Result, TandemError};

pub const NVRTC_DLL_NAME: &str = "nvrtc64_130_0.dll";
#[cfg(windows)]
const DEFAULT_CUDA_BIN_DIR: &str = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64";
const NVRTC_SUCCESS: c_int = 0;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetDllDirectoryW(lp_path_name: *const u16) -> c_int;
    fn GetDllDirectoryW(n_buffer_length: u32, lp_buffer: *mut u16) -> u32;
    fn GetLastError() -> u32;
}

/// The process-wide extra DLL search directory, as UTF-16 without the trailing NUL.
///
/// `None` means no directory is set, which is the default.
#[cfg(windows)]
fn dll_directory() -> Option<Vec<u16>> {
    let mut buf = [0u16; 1024];
    // SAFETY: buf is a writable UTF-16 buffer of buf.len() elements.
    let len = unsafe { GetDllDirectoryW(buf.len() as u32, buf.as_mut_ptr()) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    Some(buf[..len].to_vec())
}

/// Sets, or with `None` clears, the process-wide extra DLL search directory.
#[cfg(windows)]
fn set_dll_directory(dir: Option<&[u16]>) {
    let owned: Option<Vec<u16>> =
        dir.map(|d| d.iter().copied().chain(std::iter::once(0)).collect());
    let ptr = owned.as_ref().map_or(ptr::null(), |v| v.as_ptr());
    // SAFETY: ptr is either null or a valid NUL-terminated UTF-16 string that outlives the call.
    unsafe {
        let _ = SetDllDirectoryW(ptr);
    }
}

/// UTF-16 copy of a path, without a trailing NUL.
#[cfg(windows)]
fn path_to_wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().collect()
}

type NvrtcVersionFn = unsafe extern "system" fn(major: *mut c_int, minor: *mut c_int) -> c_int;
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
type NvrtcGetProgramLogSizeFn =
    unsafe extern "system" fn(prog: *mut c_void, log_size_ret: *mut usize) -> c_int;
type NvrtcGetProgramLogFn = unsafe extern "system" fn(prog: *mut c_void, log: *mut c_char) -> c_int;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvrtcVersion {
    pub major: i32,
    pub minor: i32,
}

impl fmt::Display for NvrtcVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NvrtcHeader<'a> {
    pub name: &'a str,
    pub source: &'a str,
}

struct NvrtcApi {
    _lib: DynamicLibrary,
    loaded_path: String,
    version: NvrtcVersionFn,
    get_error_string: NvrtcGetErrorStringFn,
    create_program: NvrtcCreateProgramFn,
    destroy_program: NvrtcDestroyProgramFn,
    compile_program: NvrtcCompileProgramFn,
    get_ptx_size: NvrtcGetPTXSizeFn,
    get_ptx: NvrtcGetPTXFn,
    get_program_log_size: NvrtcGetProgramLogSizeFn,
    get_program_log: NvrtcGetProgramLogFn,
}

static NVRTC_INSTANCE: OnceLock<Arc<NvrtcApi>> = OnceLock::new();
static NVRTC_LOAD_LOCK: Mutex<()> = Mutex::new(());

impl NvrtcApi {
    fn load() -> Result<Arc<Self>> {
        if let Some(existing) = NVRTC_INSTANCE.get() {
            return Ok(Arc::clone(existing));
        }
        let _guard = NVRTC_LOAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = NVRTC_INSTANCE.get() {
            return Ok(Arc::clone(existing));
        }
        let api = Arc::new(Self::load_uncached()?);
        let _ = NVRTC_INSTANCE.set(Arc::clone(&api));
        Ok(NVRTC_INSTANCE.get().map(Arc::clone).unwrap_or(api))
    }

    #[cfg(windows)]
    fn load_uncached() -> Result<Self> {
        // Restored on every failure path, so a failed probe does not clear a directory the host
        // process set for its own DLLs.
        let previous_dll_dir = dll_directory();
        let mut candidate_dirs: Vec<PathBuf> = Vec::new();
        if let Ok(cuda_path) = env::var("CUDA_PATH") {
            let trimmed = cuda_path.trim();
            if !trimmed.is_empty() {
                candidate_dirs.push(PathBuf::from(trimmed).join("bin").join("x64"));
            }
        }
        let default_dir = PathBuf::from(DEFAULT_CUDA_BIN_DIR);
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

        let mut searched: Vec<String> = Vec::new();
        let mut last_error: u32 = 0;

        for dir in &candidate_dirs {
            let dll_path = dir.join(NVRTC_DLL_NAME);
            searched.push(dll_path.display().to_string());
            if !dll_path.is_file() {
                continue;
            }
            // NVRTC loads nvrtc-builtins at compile time, long after this, so the matched CUDA
            // bin directory has to stay on the search path once the load succeeds.
            set_dll_directory(Some(&path_to_wide(dir)));
            match DynamicLibrary::load_path(&dll_path, NVRTC_DLL_NAME, searched.clone()) {
                Ok(lib) => {
                    return Self::from_library(lib, dll_path.display().to_string());
                }
                Err(TandemError::DllLoad { os_error, .. }) => {
                    last_error = os_error;
                    set_dll_directory(previous_dll_dir.as_deref());
                }
                Err(err) => {
                    set_dll_directory(previous_dll_dir.as_deref());
                    return Err(err);
                }
            }
        }

        searched.push(format!("<PATH>\\{NVRTC_DLL_NAME}"));
        // Put back whatever the host had before falling back to the system PATH search.
        set_dll_directory(previous_dll_dir.as_deref());
        match DynamicLibrary::load(NVRTC_DLL_NAME) {
            Ok(lib) => Self::from_library(lib, format!("<PATH>\\{NVRTC_DLL_NAME}")),
            Err(TandemError::DllLoad { os_error, .. }) => {
                let code = if os_error != 0 {
                    os_error
                } else if last_error != 0 {
                    last_error
                } else {
                    // SAFETY: GetLastError has no preconditions.
                    unsafe { GetLastError() }
                };
                Err(TandemError::DllLoad {
                    dll: NVRTC_DLL_NAME.to_string(),
                    searched,
                    os_error: code,
                    detail: "Install CUDA Toolkit 13.0 or set CUDA_PATH so nvrtc64_130_0.dll is discoverable"
                        .to_string(),
                })
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(not(windows))]
    fn load_uncached() -> Result<Self> {
        Self::from_library(DynamicLibrary::load(NVRTC_DLL_NAME)?, NVRTC_DLL_NAME.to_string())
    }

    fn from_library(lib: DynamicLibrary, loaded_path: String) -> Result<Self> {
        // SAFETY: All symbols match verified CUDA 13.0 nvrtc.h C ABI signatures.
        let api = unsafe {
            Self {
                version: lib.symbol(c"nvrtcVersion")?,
                get_error_string: lib.symbol(c"nvrtcGetErrorString")?,
                create_program: lib.symbol(c"nvrtcCreateProgram")?,
                destroy_program: lib.symbol(c"nvrtcDestroyProgram")?,
                compile_program: lib.symbol(c"nvrtcCompileProgram")?,
                get_ptx_size: lib.symbol(c"nvrtcGetPTXSize")?,
                get_ptx: lib.symbol(c"nvrtcGetPTX")?,
                get_program_log_size: lib.symbol(c"nvrtcGetProgramLogSize")?,
                get_program_log: lib.symbol(c"nvrtcGetProgramLog")?,
                _lib: lib,
                loaded_path,
            }
        };
        Ok(api)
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

    fn read_log(&self, prog: *mut c_void) -> Option<String> {
        let mut log_size: usize = 0;
        // SAFETY: prog is a live nvrtcProgram handle.
        let status = unsafe { (self.get_program_log_size)(prog, &mut log_size) };
        if status != NVRTC_SUCCESS || log_size <= 1 {
            return None;
        }
        let mut buf = vec![0u8; log_size];
        // SAFETY: buf has exact capacity log_size requested by NVRTC.
        let status = unsafe { (self.get_program_log)(prog, buf.as_mut_ptr().cast::<c_char>()) };
        if status != NVRTC_SUCCESS {
            return None;
        }
        while buf.last() == Some(&0) {
            buf.pop();
        }
        let text = String::from_utf8_lossy(&buf).into_owned();
        if text.trim().is_empty() {
            None
        } else {
            Some(text)
        }
    }
}

struct ProgramGuard<'a> {
    api: &'a NvrtcApi,
    raw: *mut c_void,
}

impl Drop for ProgramGuard<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: self.raw was created by nvrtcCreateProgram and is destroyed once here.
            unsafe {
                let _ = (self.api.destroy_program)(&mut self.raw);
            }
        }
    }
}

#[derive(Clone)]
pub struct NvrtcCompiler {
    api: Arc<NvrtcApi>,
}

impl NvrtcCompiler {
    pub fn load() -> Result<Self> {
        Ok(Self {
            api: NvrtcApi::load()?,
        })
    }

    pub fn loaded_path(&self) -> &str {
        &self.api.loaded_path
    }

    pub fn version(&self) -> Result<NvrtcVersion> {
        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        // SAFETY: major and minor are valid out-pointers.
        let status = unsafe { (self.api.version)(&mut major, &mut minor) };
        if status != NVRTC_SUCCESS {
            return Err(TandemError::Nvrtc {
                call: "nvrtcVersion",
                code: status,
                description: self.api.error_string(status),
                compiler_log: None,
            });
        }
        Ok(NvrtcVersion { major, minor })
    }

    pub fn compile_to_ptx(
        &self,
        source: &str,
        unit_name: &str,
        headers: &[NvrtcHeader<'_>],
        options: &[&str],
    ) -> Result<Vec<u8>> {
        if source.is_empty() {
            return Err(TandemError::invalid_input(
                "NvrtcCompiler::compile_to_ptx",
                "CUDA source cannot be empty",
            ));
        }
        if unit_name.is_empty() {
            return Err(TandemError::invalid_input(
                "NvrtcCompiler::compile_to_ptx",
                "unit name cannot be empty",
            ));
        }
        let num_headers = c_int::try_from(headers.len()).map_err(|_| {
            TandemError::invalid_input("NvrtcCompiler::compile_to_ptx", "too many headers")
        })?;
        let num_options = c_int::try_from(options.len()).map_err(|_| {
            TandemError::invalid_input("NvrtcCompiler::compile_to_ptx", "too many options")
        })?;

        let src_c = CString::new(source).map_err(|_| {
            TandemError::invalid_input(
                "NvrtcCompiler::compile_to_ptx",
                "CUDA source contains interior NUL",
            )
        })?;
        let name_c = CString::new(unit_name).map_err(|_| {
            TandemError::invalid_input(
                "NvrtcCompiler::compile_to_ptx",
                "unit name contains interior NUL",
            )
        })?;

        let mut header_sources_c = Vec::with_capacity(headers.len());
        let mut header_names_c = Vec::with_capacity(headers.len());
        for header in headers {
            header_sources_c.push(CString::new(header.source).map_err(|_| {
                TandemError::invalid_input(
                    "NvrtcCompiler::compile_to_ptx",
                    format!("header '{}' source contains interior NUL", header.name),
                )
            })?);
            header_names_c.push(CString::new(header.name).map_err(|_| {
                TandemError::invalid_input(
                    "NvrtcCompiler::compile_to_ptx",
                    "header name contains interior NUL",
                )
            })?);
        }
        let header_src_ptrs: Vec<*const c_char> =
            header_sources_c.iter().map(|s| s.as_ptr()).collect();
        let header_name_ptrs: Vec<*const c_char> =
            header_names_c.iter().map(|s| s.as_ptr()).collect();

        let mut options_c = Vec::with_capacity(options.len());
        for opt in options {
            options_c.push(CString::new(*opt).map_err(|_| {
                TandemError::invalid_input(
                    "NvrtcCompiler::compile_to_ptx",
                    "compiler option contains interior NUL",
                )
            })?);
        }
        let option_ptrs: Vec<*const c_char> = options_c.iter().map(|s| s.as_ptr()).collect();

        let mut prog_raw: *mut c_void = ptr::null_mut();
        // SAFETY: All CStrings and pointer slices stay alive for the call duration.
        let create_status = unsafe {
            (self.api.create_program)(
                &mut prog_raw,
                src_c.as_ptr(),
                name_c.as_ptr(),
                num_headers,
                if header_src_ptrs.is_empty() {
                    ptr::null()
                } else {
                    header_src_ptrs.as_ptr()
                },
                if header_name_ptrs.is_empty() {
                    ptr::null()
                } else {
                    header_name_ptrs.as_ptr()
                },
            )
        };
        if create_status != NVRTC_SUCCESS {
            return Err(TandemError::Nvrtc {
                call: "nvrtcCreateProgram",
                code: create_status,
                description: self.api.error_string(create_status),
                compiler_log: None,
            });
        }

        let prog = ProgramGuard {
            api: &self.api,
            raw: prog_raw,
        };

        // SAFETY: prog.raw is live; option_ptrs matches num_options.
        let compile_status = unsafe {
            (self.api.compile_program)(
                prog.raw,
                num_options,
                if option_ptrs.is_empty() {
                    ptr::null()
                } else {
                    option_ptrs.as_ptr()
                },
            )
        };
        if compile_status != NVRTC_SUCCESS {
            let compiler_log = self.api.read_log(prog.raw);
            return Err(TandemError::Nvrtc {
                call: "nvrtcCompileProgram",
                code: compile_status,
                description: self.api.error_string(compile_status),
                compiler_log,
            });
        }

        let mut ptx_size: usize = 0;
        // SAFETY: prog.raw compiled successfully.
        let size_status = unsafe { (self.api.get_ptx_size)(prog.raw, &mut ptx_size) };
        if size_status != NVRTC_SUCCESS {
            return Err(TandemError::Nvrtc {
                call: "nvrtcGetPTXSize",
                code: size_status,
                description: self.api.error_string(size_status),
                compiler_log: self.api.read_log(prog.raw),
            });
        }
        if ptx_size == 0 {
            return Err(TandemError::Nvrtc {
                call: "nvrtcGetPTXSize",
                code: -1,
                description: "NVRTC returned zero-byte PTX".to_string(),
                compiler_log: self.api.read_log(prog.raw),
            });
        }

        let mut ptx = vec![0u8; ptx_size];
        // SAFETY: ptx has exact size ptx_size required by nvrtcGetPTX.
        let get_status = unsafe { (self.api.get_ptx)(prog.raw, ptx.as_mut_ptr().cast::<c_char>()) };
        if get_status != NVRTC_SUCCESS {
            return Err(TandemError::Nvrtc {
                call: "nvrtcGetPTX",
                code: get_status,
                description: self.api.error_string(get_status),
                compiler_log: self.api.read_log(prog.raw),
            });
        }
        while ptx.last() == Some(&0) {
            ptx.pop();
        }
        Ok(ptx)
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_cuda_source_returns_nvrtc_error_with_log() {
        let compiler = NvrtcCompiler::load().expect("NVRTC 13.0 must load");
        let err = compiler
            .compile_to_ptx(
                r#"extern "C" __global__ void broken_kernel( { THIS_IS_SYNTAX_ERROR }"#,
                "broken.cu",
                &[],
                &["--gpu-architecture=compute_120"],
            )
            .expect_err("invalid CUDA source must fail compilation");

        match err {
            TandemError::Nvrtc {
                call,
                code,
                compiler_log: Some(log),
                ..
            } => {
                assert_eq!(call, "nvrtcCompileProgram");
                assert_ne!(code, 0);
                assert!(!log.trim().is_empty(), "expected non-empty NVRTC log");
            }
            other => panic!("expected TandemError::Nvrtc with compiler_log, got {other:?}"),
        }
    }

    #[test]
    fn valid_cuda_source_compiles_to_ptx() {
        let compiler = NvrtcCompiler::load().expect("NVRTC 13.0 must load");
        let ver = compiler.version().expect("nvrtcVersion must succeed");
        assert!(ver.major >= 13, "expected NVRTC 13+, got {ver}");

        let ptx = compiler
            .compile_to_ptx(
                r#"extern "C" __global__ void noop(float* x) { if (threadIdx.x == 0) x[0] = 1.0f; }"#,
                "noop.cu",
                &[],
                &["--gpu-architecture=compute_120"],
            )
            .expect("valid CUDA kernel must compile");
        let text = String::from_utf8(ptx).expect("PTX must be valid UTF-8");
        assert!(text.contains(".entry noop"));
    }
}
