use std::sync::OnceLock;

use crate::error::TandemError;

const FATAL_CODES: [i32; 19] =
    [4, 201, 214, 220, 226, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 721, 810, 911, 999];

#[derive(Debug, Default)]
pub struct Failure(OnceLock<String>);

impl Failure {
    pub fn note(&self, error: &TandemError) {
        if matches!(error, TandemError::CudaDriver { code, .. } if FATAL_CODES.contains(code)) {
            let _ = self.0.set(error.to_string());
        }
    }

    pub fn cause(&self) -> Option<&str> {
        self.0.get().map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use crate::cuda::driver::{CUDA_DRIVER_DLL, CudaDriverApi};

    #[test]
    fn only_errors_that_end_the_context_are_kept_and_the_first_one_stays() {
        let driver = CudaDriverApi::load_uncached(CUDA_DRIVER_DLL).expect("driver");
        for code in [1, 2, 101, 304, 400, 600, 701, 801] {
            driver.error_for_code("cuLaunchKernel", code);
            assert_eq!(driver.failure.cause(), None, "{code}");
        }
        driver.error_for_code("cuLaunchKernel", 700);
        driver.error_for_code("cuMemFree_v2", 201);
        assert!(driver.failure.cause().is_some_and(|cause| cause.contains("cuLaunchKernel (code 700")));
    }
}
