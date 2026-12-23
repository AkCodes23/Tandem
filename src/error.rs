use std::fmt;

pub type Result<T> = std::result::Result<T, TandemError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TandemError {
    InvalidInput {
        context: &'static str,
        detail: String,
    },
    DllLoad {
        dll: String,
        searched: Vec<String>,
        os_error: u32,
        detail: String,
    },
    MissingSymbol {
        dll: String,
        symbol: String,
        os_error: u32,
    },
    CudaDriver {
        call: &'static str,
        code: i32,
        name: String,
        description: String,
    },
    Nvrtc {
        call: &'static str,
        code: i32,
        description: String,
        compiler_log: Option<String>,
    },
    GpuFailed {
        cause: String,
    },
    OutOfVram {
        requested_bytes: usize,
        available_bytes: usize,
    },
    DeviceNotFound {
        ordinal: u32,
        count: u32,
    },
    VerificationFailed {
        context: &'static str,
        detail: String,
    },
    Win32Io {
        call: &'static str,
        path: String,
        offset: u64,
        os_error: u32,
        detail: String,
    },
}

impl TandemError {
    pub fn invalid_input(context: &'static str, detail: impl Into<String>) -> Self {
        Self::InvalidInput {
            context,
            detail: detail.into(),
        }
    }

    pub fn verification_failed(context: &'static str, detail: impl Into<String>) -> Self {
        Self::VerificationFailed {
            context,
            detail: detail.into(),
        }
    }

    pub fn win32_io(
        call: &'static str,
        path: impl Into<String>,
        offset: u64,
        os_error: u32,
        detail: impl Into<String>,
    ) -> Self {
        Self::Win32Io {
            call,
            path: path.into(),
            offset,
            os_error,
            detail: detail.into(),
        }
    }

    pub fn category(&self) -> &'static str {
        match self {
            Self::InvalidInput { .. } | Self::DeviceNotFound { .. } => "client",
            Self::DllLoad { .. }
            | Self::MissingSymbol { .. }
            | Self::CudaDriver { .. }
            | Self::GpuFailed { .. }
            | Self::Nvrtc { .. }
            | Self::Win32Io { .. } => "dependency",
            Self::OutOfVram { .. } => "resource",
            Self::VerificationFailed { .. } => "verification",
        }
    }
}

impl fmt::Display for TandemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { context, detail } => {
                write!(f, "invalid input in {context}: {detail}")
            }
            Self::GpuFailed { cause } => write!(f, "the GPU failed and the server must be restarted: {cause}"),
            Self::DllLoad {
                dll,
                searched,
                os_error,
                detail,
            } => {
                write!(
                    f,
                    "failed to load DLL '{dll}' (Win32 error {os_error}): {detail}"
                )?;
                if !searched.is_empty() {
                    write!(f, "; searched: [{}]", searched.join(", "))?;
                }
                Ok(())
            }
            Self::MissingSymbol {
                dll,
                symbol,
                os_error,
            } => {
                write!(
                    f,
                    "missing required symbol '{symbol}' in DLL '{dll}' (Win32 error {os_error})"
                )
            }
            Self::CudaDriver {
                call,
                code,
                name,
                description,
            } => {
                write!(
                    f,
                    "CUDA driver error in {call} (code {code}, {name}): {description}"
                )
            }
            Self::Nvrtc {
                call,
                code,
                description,
                compiler_log,
            } => {
                write!(f, "NVRTC error in {call} (code {code}): {description}")?;
                if let Some(log) = compiler_log
                    && !log.trim().is_empty()
                {
                    write!(f, "\nNVRTC compiler log:\n{log}")?;
                }
                Ok(())
            }
            Self::OutOfVram {
                requested_bytes,
                available_bytes,
            } => {
                write!(
                    f,
                    "out of VRAM: requested {requested_bytes} bytes, available {available_bytes} bytes"
                )
            }
            Self::DeviceNotFound { ordinal, count } => {
                write!(
                    f,
                    "CUDA device ordinal {ordinal} not found (detected {count} device(s))"
                )
            }
            Self::VerificationFailed { context, detail } => {
                write!(f, "verification failed in {context}: {detail}")
            }
            Self::Win32Io {
                call,
                path,
                offset,
                os_error,
                detail,
            } => {
                write!(
                    f,
                    "Win32 I/O error in {call} on '{path}' at offset {offset} (OS error {os_error}): {detail}"
                )
            }
        }
    }
}

impl std::error::Error for TandemError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_dll_load_error_with_searched_paths() {
        let err = TandemError::DllLoad {
            dll: "nvrtc64_130_0.dll".to_string(),
            searched: vec![
                r"C:\CUDA\bin\x64\nvrtc64_130_0.dll".to_string(),
                r"<PATH>\nvrtc64_130_0.dll".to_string(),
            ],
            os_error: 126,
            detail: "module could not be found".to_string(),
        };
        let msg = err.to_string();
        assert_eq!(err.category(), "dependency");
        assert!(msg.contains("nvrtc64_130_0.dll"));
        assert!(msg.contains("126"));
        assert!(msg.contains(r"C:\CUDA\bin\x64\nvrtc64_130_0.dll"));
    }

    #[test]
    fn formats_missing_symbol_error() {
        let err = TandemError::MissingSymbol {
            dll: "nvcuda.dll".to_string(),
            symbol: "cuNonexistentSymbol".to_string(),
            os_error: 127,
        };
        let msg = err.to_string();
        assert_eq!(err.category(), "dependency");
        assert!(msg.contains("nvcuda.dll"));
        assert!(msg.contains("cuNonexistentSymbol"));
        assert!(msg.contains("127"));
    }

    #[test]
    fn formats_out_of_vram_error() {
        let err = TandemError::OutOfVram {
            requested_bytes: 8 * 1024 * 1024 * 1024,
            available_bytes: 5 * 1024 * 1024 * 1024,
        };
        let msg = err.to_string();
        assert_eq!(err.category(), "resource");
        assert!(msg.contains("out of VRAM"));
        assert!(msg.contains("8589934592"));
        assert!(msg.contains("5368709120"));
    }

    #[test]
    fn formats_nvrtc_error_with_compiler_log() {
        let err = TandemError::Nvrtc {
            call: "nvrtcCompileProgram",
            code: 6,
            description: "NVRTC_ERROR_COMPILATION".to_string(),
            compiler_log: Some("smoke.cu(1): error: expected ';'".to_string()),
        };
        let msg = err.to_string();
        assert!(msg.contains("nvrtcCompileProgram"));
        assert!(msg.contains("expected ';'"));
    }

    #[test]
    fn formats_win32_io_error_with_path_offset_and_code() {
        let err = TandemError::win32_io(
            "ReadFile",
            r".cache\bench_io.tmp",
            1_048_576,
            87,
            "invalid parameter",
        );
        let msg = err.to_string();
        assert_eq!(err.category(), "dependency");
        assert!(msg.contains("ReadFile"));
        assert!(msg.contains(r".cache\bench_io.tmp"));
        assert!(msg.contains("1048576"));
        assert!(msg.contains("87"));
    }
}
