use std::env;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;

const NVRTC_DLL_NAME: &str = "nvrtc64_130_0.dll";
const DEFAULT_CUDA_BIN_DIR: &str = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64";
const DEFAULT_CUDA_ARCH: &str = "compute_120";
const NVRTC_SUCCESS: c_int = 0;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
    fn SetDllDirectoryA(lp_path_name: *const c_char) -> c_int;
    fn GetLastError() -> u32;
}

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

struct NvrtcLib {
    handle: *mut c_void,
    get_error_string: NvrtcGetErrorStringFn,
    create_program: NvrtcCreateProgramFn,
    destroy_program: NvrtcDestroyProgramFn,
    compile_program: NvrtcCompileProgramFn,
    get_ptx_size: NvrtcGetPTXSizeFn,
    get_ptx: NvrtcGetPTXFn,
    get_program_log_size: NvrtcGetProgramLogSizeFn,
    get_program_log: NvrtcGetProgramLogFn,
}

impl Drop for NvrtcLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle was returned by LoadLibraryA and is freed once on Drop.
            unsafe {
                let _ = FreeLibrary(self.handle);
            }
        }
    }
}

impl NvrtcLib {
    fn load() -> Result<Self, String> {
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
        let mut loaded_handle: *mut c_void = ptr::null_mut();

        for dir in &candidate_dirs {
            let dll_path = dir.join(NVRTC_DLL_NAME);
            searched.push(dll_path.display().to_string());
            if !dll_path.is_file() {
                continue;
            }
            let dir_c = path_to_cstring(dir)?;
            let dll_c = path_to_cstring(&dll_path)?;
            // SAFETY: dir_c and dll_c are valid NUL-terminated strings. SetDllDirectoryA ensures
            // nvrtc-builtins64_130.dll resolves from the same CUDA bin directory.
            unsafe {
                let _ = SetDllDirectoryA(dir_c.as_ptr());
                let handle = LoadLibraryA(dll_c.as_ptr());
                if !handle.is_null() {
                    loaded_handle = handle;
                    break;
                }
                last_error = GetLastError();
                let _ = SetDllDirectoryA(ptr::null());
            }
        }

        if loaded_handle.is_null() {
            searched.push(format!("<PATH>\\{NVRTC_DLL_NAME}"));
            let bare_c = CString::new(NVRTC_DLL_NAME).map_err(|e| e.to_string())?;
            // SAFETY: Reset DLL directory search override and attempt standard PATH lookup.
            unsafe {
                let _ = SetDllDirectoryA(ptr::null());
                let handle = LoadLibraryA(bare_c.as_ptr());
                if !handle.is_null() {
                    loaded_handle = handle;
                } else {
                    last_error = GetLastError();
                }
            }
        }

        if loaded_handle.is_null() {
            return Err(format!(
                "Failed to load {NVRTC_DLL_NAME} (Win32 error {last_error}). Searched:\n  - {}",
                searched.join("\n  - ")
            ));
        }

        // SAFETY: All symbols match CUDA 13.0 nvrtc.h C ABI signatures.
        let lib = unsafe {
            Self {
                handle: loaded_handle,
                get_error_string: load_symbol(loaded_handle, c"nvrtcGetErrorString")?,
                create_program: load_symbol(loaded_handle, c"nvrtcCreateProgram")?,
                destroy_program: load_symbol(loaded_handle, c"nvrtcDestroyProgram")?,
                compile_program: load_symbol(loaded_handle, c"nvrtcCompileProgram")?,
                get_ptx_size: load_symbol(loaded_handle, c"nvrtcGetPTXSize")?,
                get_ptx: load_symbol(loaded_handle, c"nvrtcGetPTX")?,
                get_program_log_size: load_symbol(loaded_handle, c"nvrtcGetProgramLogSize")?,
                get_program_log: load_symbol(loaded_handle, c"nvrtcGetProgramLog")?,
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

    fn compile_to_ptx(
        &self,
        source: &str,
        unit_name: &str,
        header_name: &str,
        header_source: &str,
        arch: &str,
    ) -> Result<Vec<u8>, String> {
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

        // SAFETY: prog is owned here and destroyed unconditionally before returning.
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
        })();

        // SAFETY: Always destroy program handle regardless of compile outcome.
        unsafe {
            let _ = (self.destroy_program)(&mut prog);
        }

        result
    }
}

unsafe fn load_symbol<T: Copy>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
    // SAFETY: handle is a valid HMODULE and name is a valid NUL-terminated ASCII symbol name.
    let ptr = unsafe { GetProcAddress(handle, name.as_ptr()) };
    if ptr.is_null() {
        let err = unsafe { GetLastError() };
        return Err(format!(
            "Missing required symbol '{}' in {NVRTC_DLL_NAME} (Win32 error {err})",
            name.to_string_lossy()
        ));
    }
    // SAFETY: Caller guarantees T is the exact function pointer type for this exported symbol.
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

fn path_to_cstring(path: &Path) -> Result<CString, String> {
    let text = path
        .to_str()
        .ok_or_else(|| format!("Non-UTF-8 path not supported for Win32 LoadLibraryA: {}", path.display()))?;
    CString::new(text).map_err(|e| format!("Path contains interior NUL ({}): {e}", path.display()))
}

fn main() {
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

    println!("cargo:rerun-if-changed=kernels/common.cuh");
    for (src_path, _, _) in KERNELS {
        println!("cargo:rerun-if-changed={src_path}");
    }
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=TANDEM_CUDA_ARCH");

    let arch = match env::var("TANDEM_CUDA_ARCH") {
        Ok(val) if !val.trim().is_empty() => val.trim().to_string(),
        _ => DEFAULT_CUDA_ARCH.to_string(),
    };

    let common_header = fs::read_to_string("kernels/common.cuh")
        .unwrap_or_else(|e| panic!("Failed to read kernels/common.cuh: {e}"));

    let nvrtc = NvrtcLib::load().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR is not set"));

    for &(src_path, unit_name, ptx_name) in KERNELS {
        let source = fs::read_to_string(src_path)
            .unwrap_or_else(|e| panic!("Failed to read {src_path}: {e}"));
        let ptx = nvrtc
            .compile_to_ptx(&source, unit_name, "common.cuh", &common_header, &arch)
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
        let ptx_path = out_dir.join(ptx_name);
        fs::write(&ptx_path, ptx)
            .unwrap_or_else(|e| panic!("Failed to write {}: {e}", ptx_path.display()));
    }
}
