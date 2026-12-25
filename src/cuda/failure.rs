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
    use super::*;

    fn driver_error(call: &'static str, code: i32) -> TandemError {
        TandemError::CudaDriver {
            call,
            code,
            name: format!("CODE_{code}"),
            description: "synthetic".to_string(),
        }
    }

    #[test]
    fn only_errors_that_end_the_context_are_kept_and_the_first_one_stays() {
        let failure = Failure::default();
        for code in [1, 2, 101, 304, 400, 600, 701, 801] {
            failure.note(&driver_error("cuLaunchKernel", code));
            assert_eq!(failure.cause(), None, "{code}");
        }
        failure.note(&driver_error("cuLaunchKernel", 700));
        failure.note(&driver_error("cuMemFree_v2", 201));
        assert!(failure.cause().is_some_and(|cause| cause.contains("cuLaunchKernel (code 700")));
    }

    #[test]
    fn separate_failure_slots_stay_isolated_per_context() {
        let first = Failure::default();
        let second = Failure::default();
        first.note(&driver_error("cuLaunchKernel", 700));
        assert!(first.cause().is_some());
        assert_eq!(second.cause(), None);
    }
}
