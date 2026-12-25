#[cfg(windows)]
use std::mem::size_of;

use crate::cuda::CudaContext;
use crate::error::{Result, TandemError};

/// VRAM ceiling for sizing studies and benches: 5,500 MiB. Model loads use live free VRAM.
pub const DEFAULT_ENGINE_VRAM_CEILING_BYTES: usize = 5500 * 1024 * 1024;
/// Default WDDM / runtime safety reserve subtracted from live free VRAM: 512 MiB.
pub const DEFAULT_WDDM_RESERVE_BYTES: usize = 512 * 1024 * 1024;
pub const MIN_WDDM_RESERVE_BYTES: usize = 64 * 1024 * 1024;
/// Default pinned host staging pool cap: 128 MiB.
pub const DEFAULT_PINNED_POOL_BYTES: usize = 128 * 1024 * 1024;
/// Explicit experimental upper bound for pinned host staging: 512 MiB.
pub const MAX_EXPERIMENTAL_PINNED_POOL_BYTES: usize = 512 * 1024 * 1024;
/// Mandatory free physical Windows RAM floor during supported workloads: 1.0 GiB.
pub const MIN_FREE_HOST_RAM_FLOOR_BYTES: usize = 1024 * 1024 * 1024;

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[cfg(windows)]
const _: () = assert!(size_of::<MemoryStatusEx>() == 64);

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    fn GetLastError() -> u32;
}

#[cfg(not(windows))]
const MEMINFO_PATH: &str = "/proc/meminfo";

#[cfg(not(windows))]
fn parse_meminfo(text: &str) -> Result<HostRamSnapshot> {
    let bytes_of = |field: &str| {
        let value = text.lines().find_map(|line| line.strip_prefix(field)?.strip_prefix(':'));
        let kib = value.and_then(|value| value.trim().strip_suffix("kB")?.trim().parse::<usize>().ok());
        kib.and_then(|kib| kib.checked_mul(1024)).ok_or_else(|| {
            TandemError::invalid_input("HostRamSnapshot::query", format!("{MEMINFO_PATH} has no usable {field}"))
        })
    };
    let total = bytes_of("MemTotal")?;
    let available = bytes_of("MemAvailable")?;
    Ok(HostRamSnapshot {
        total_physical_bytes: total,
        available_physical_bytes: available,
        total_pagefile_bytes: total.saturating_add(bytes_of("SwapTotal")?),
        available_pagefile_bytes: available.saturating_add(bytes_of("SwapFree")?),
    })
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HostRamSnapshot {
    pub total_physical_bytes: usize,
    pub available_physical_bytes: usize,
    pub total_pagefile_bytes: usize,
    pub available_pagefile_bytes: usize,
}

impl HostRamSnapshot {
    #[cfg(not(windows))]
    pub fn query() -> Result<Self> {
        let text = std::fs::read_to_string(MEMINFO_PATH).map_err(|err| {
            let os_error = err.raw_os_error().unwrap_or(0) as u32;
            TandemError::win32_io("ReadFile", MEMINFO_PATH, 0, os_error, err.to_string())
        })?;
        parse_meminfo(&text)
    }

    #[cfg(windows)]
    pub fn query() -> Result<Self> {
        let mut status = MemoryStatusEx {
            dw_length: size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };

        // SAFETY: status.dw_length is initialized to exact sizeof(MEMORYSTATUSEX) and pointer is valid.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok == 0 {
            // SAFETY: GetLastError has no preconditions.
            let os_error = unsafe { GetLastError() };
            return Err(TandemError::win32_io(
                "GlobalMemoryStatusEx",
                "<system-memory>",
                0,
                os_error,
                "Win32 GlobalMemoryStatusEx returned FALSE",
            ));
        }

        let to_usize = |field: &'static str, v: u64| -> Result<usize> {
            usize::try_from(v).map_err(|_| {
                TandemError::invalid_input(
                    "HostRamSnapshot::query",
                    format!("{field} ({v}) exceeds usize::MAX"),
                )
            })
        };

        Ok(Self {
            total_physical_bytes: to_usize("ullTotalPhys", status.ull_total_phys)?,
            available_physical_bytes: to_usize("ullAvailPhys", status.ull_avail_phys)?,
            total_pagefile_bytes: to_usize("ullTotalPageFile", status.ull_total_page_file)?,
            available_pagefile_bytes: to_usize("ullAvailPageFile", status.ull_avail_page_file)?,
        })
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VramRequest {
    pub limit_bytes: Option<usize>,
    pub reserve_bytes: usize,
    pub full_context: bool,
}

impl From<Option<usize>> for VramRequest {
    fn from(limit_bytes: Option<usize>) -> Self {
        Self { limit_bytes, reserve_bytes: DEFAULT_WDDM_RESERVE_BYTES, full_context: false }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VramBudget {
    pub configured_ceiling_bytes: usize,
    pub live_free_bytes: usize,
    pub live_total_bytes: usize,
    pub wddm_reserve_bytes: usize,
    pub usable_bytes: usize,
}

impl VramBudget {
    /// Computes usable VRAM:
    /// `usable_vram = min(configured_ceiling_bytes, max(0, live_free_bytes - wddm_reserve_bytes))`.
    pub fn compute(
        live_free: usize,
        live_total: usize,
        ceiling: usize,
        reserve: usize,
    ) -> Result<Self> {
        if ceiling == 0 {
            return Err(TandemError::invalid_input(
                "VramBudget::compute",
                "configured VRAM ceiling must be greater than 0",
            ));
        }
        if live_total == 0 {
            return Err(TandemError::invalid_input(
                "VramBudget::compute",
                "live_total VRAM must be greater than 0",
            ));
        }
        if live_free > live_total {
            return Err(TandemError::invalid_input(
                "VramBudget::compute",
                format!("live_free ({live_free}) cannot exceed live_total ({live_total})"),
            ));
        }

        let live_after_reserve = live_free.saturating_sub(reserve);
        let usable_bytes = ceiling.min(live_after_reserve);

        Ok(Self {
            configured_ceiling_bytes: ceiling,
            live_free_bytes: live_free,
            live_total_bytes: live_total,
            wddm_reserve_bytes: reserve,
            usable_bytes,
        })
    }

    pub fn query(ctx: &CudaContext, ceiling: usize, reserve: usize) -> Result<Self> {
        let info = ctx.mem_info()?;
        Self::compute(info.free_bytes, info.total_bytes, ceiling, reserve)
    }

    pub fn query_default(ctx: &CudaContext) -> Result<Self> {
        Self::query(
            ctx,
            DEFAULT_ENGINE_VRAM_CEILING_BYTES,
            DEFAULT_WDDM_RESERVE_BYTES,
        )
    }

    pub fn admit(&self, required_bytes: usize) -> Result<()> {
        if required_bytes == 0 {
            return Err(TandemError::invalid_input(
                "VramBudget::admit",
                "required VRAM must be greater than 0 bytes",
            ));
        }
        if required_bytes > self.usable_bytes {
            return Err(TandemError::OutOfVram {
                requested_bytes: required_bytes,
                available_bytes: self.usable_bytes,
            });
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HostRamBudget {
    pub snapshot: HostRamSnapshot,
    pub free_floor_bytes: usize,
    pub pinned_bytes: usize,
    pub runtime_reserve_bytes: usize,
    pub admissible_weight_bytes: usize,
}

impl HostRamBudget {
    /// Computes admissible host weight memory:
    /// `max(0, min(available_physical_bytes, available_pagefile_bytes) - free_floor_bytes - pinned_bytes - runtime_reserve_bytes)`.
    ///
    /// Capping by `available_pagefile_bytes` (`ullAvailPageFile` on Windows) prevents committing
    /// past the OS commit limit when physical RAM is free but the page file is nearly exhausted.
    ///
    /// Enforces `free_floor_bytes >= MIN_FREE_HOST_RAM_FLOOR_BYTES` (1.0 GiB).
    pub fn compute(
        snapshot: HostRamSnapshot,
        free_floor_bytes: usize,
        pinned_bytes: usize,
        runtime_reserve_bytes: usize,
    ) -> Result<Self> {
        if free_floor_bytes < MIN_FREE_HOST_RAM_FLOOR_BYTES {
            return Err(TandemError::invalid_input(
                "HostRamBudget::compute",
                format!(
                    "free_floor_bytes ({free_floor_bytes}) cannot be below mandatory floor {MIN_FREE_HOST_RAM_FLOOR_BYTES} (1.0 GiB)"
                ),
            ));
        }
        if snapshot.available_physical_bytes > snapshot.total_physical_bytes {
            return Err(TandemError::invalid_input(
                "HostRamBudget::compute",
                format!(
                    "available_physical_bytes ({}) cannot exceed total_physical_bytes ({})",
                    snapshot.available_physical_bytes, snapshot.total_physical_bytes
                ),
            ));
        }

        let total_reserved = free_floor_bytes
            .saturating_add(pinned_bytes)
            .saturating_add(runtime_reserve_bytes);
        let available_commit = snapshot
            .available_physical_bytes
            .min(snapshot.available_pagefile_bytes);
        let admissible_weight_bytes = available_commit.saturating_sub(total_reserved);

        Ok(Self {
            snapshot,
            free_floor_bytes,
            pinned_bytes,
            runtime_reserve_bytes,
            admissible_weight_bytes,
        })
    }

    /// Computes host RAM budget separating runtime/tokenizer overhead, I/O staging, and OS safety reserve.
    pub fn compute_detailed(
        snapshot: HostRamSnapshot,
        free_floor_bytes: usize,
        pinned_bytes: usize,
        runtime_and_tokenizer_overhead: usize,
        io_staging_bytes: usize,
        os_safety_reserve: usize,
    ) -> Result<Self> {
        let runtime_reserve_bytes = runtime_and_tokenizer_overhead
            .saturating_add(io_staging_bytes)
            .saturating_add(os_safety_reserve);
        Self::compute(snapshot, free_floor_bytes, pinned_bytes, runtime_reserve_bytes)
    }

    pub fn query(
        free_floor_bytes: usize,
        pinned_bytes: usize,
        runtime_reserve_bytes: usize,
    ) -> Result<Self> {
        let snapshot = HostRamSnapshot::query()?;
        Self::compute(snapshot, free_floor_bytes, pinned_bytes, runtime_reserve_bytes)
    }

    pub fn admit_weights(&self, requested_bytes: usize) -> Result<()> {
        if requested_bytes > self.admissible_weight_bytes {
            return Err(TandemError::invalid_input(
                "HostRamBudget::admit_weights",
                format!(
                    "host weight request ({requested_bytes} bytes) exceeds admissible host RAM budget ({} bytes; available physical {} bytes, available pagefile {} bytes, floor {} bytes)",
                    self.admissible_weight_bytes,
                    self.snapshot.available_physical_bytes,
                    self.snapshot.available_pagefile_bytes,
                    self.free_floor_bytes
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::DeviceOrdinal;

    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * 1024 * 1024;

    #[test]
    fn default_limits_are_the_documented_ones() {
        assert_eq!(DEFAULT_ENGINE_VRAM_CEILING_BYTES, 5500 * MIB);
        assert_eq!(DEFAULT_WDDM_RESERVE_BYTES, 512 * MIB);
        assert_eq!(DEFAULT_PINNED_POOL_BYTES, 128 * MIB);
        assert_eq!(MAX_EXPERIMENTAL_PINNED_POOL_BYTES, 512 * MIB);
        assert_eq!(MIN_FREE_HOST_RAM_FLOOR_BYTES, GIB);
    }

    #[test]
    fn vram_budget_caps_by_ceiling_and_live_free_minus_reserve() {
        // High free VRAM: clamped to 5,500 MiB ceiling.
        let high = VramBudget::compute(
            6400 * MIB,
            8151 * MIB,
            DEFAULT_ENGINE_VRAM_CEILING_BYTES,
            DEFAULT_WDDM_RESERVE_BYTES,
        )
        .unwrap();
        assert_eq!(high.usable_bytes, 5500 * MIB);
        assert!(high.admit(5500 * MIB).is_ok());
        assert_eq!(
            high.admit(5500 * MIB + 1),
            Err(TandemError::OutOfVram {
                requested_bytes: 5500 * MIB + 1,
                available_bytes: 5500 * MIB,
            })
        );

        // Tight desktop VRAM: dynamically reduced below 5,500 MiB ceiling.
        let tight = VramBudget::compute(
            4800 * MIB,
            8151 * MIB,
            DEFAULT_ENGINE_VRAM_CEILING_BYTES,
            DEFAULT_WDDM_RESERVE_BYTES,
        )
        .unwrap();
        assert_eq!(tight.usable_bytes, 4288 * MIB);

        // Free VRAM below WDDM reserve: saturates cleanly at 0 (no underflow).
        let exhausted = VramBudget::compute(
            256 * MIB,
            8151 * MIB,
            DEFAULT_ENGINE_VRAM_CEILING_BYTES,
            DEFAULT_WDDM_RESERVE_BYTES,
        )
        .unwrap();
        assert_eq!(exhausted.usable_bytes, 0);
        assert!(matches!(
            exhausted.admit(1024),
            Err(TandemError::OutOfVram {
                requested_bytes: 1024,
                available_bytes: 0,
            })
        ));
    }

    #[test]
    fn vram_budget_rejects_invalid_inputs() {
        assert!(matches!(
            VramBudget::compute(100, 1000, 0, 10),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            VramBudget::compute(0, 0, 100, 10),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            VramBudget::compute(2000, 1000, 500, 10),
            Err(TandemError::InvalidInput { .. })
        ));
    }

    #[test]
    fn host_ram_budget_enforces_plan_formula_and_1gib_floor() {
        // Desktop baseline (~1.01 GiB available): admissible weight budget must be 0.
        let desktop = HostRamSnapshot {
            total_physical_bytes: 16 * GIB,
            available_physical_bytes: GIB + 10 * MIB,
            total_pagefile_bytes: 24 * GIB,
            available_pagefile_bytes: 4 * GIB,
        };
        let budget = HostRamBudget::compute_detailed(
            desktop,
            MIN_FREE_HOST_RAM_FLOOR_BYTES,
            DEFAULT_PINNED_POOL_BYTES,
            256 * MIB,
            64 * MIB,
            256 * MIB,
        )
        .unwrap();
        assert_eq!(budget.admissible_weight_bytes, 0);
        assert!(matches!(
            budget.admit_weights(1),
            Err(TandemError::InvalidInput { .. })
        ));

        // Clean desktop (~9 GiB available): admits remaining bytes after floor + pinned + reserves.
        let clean = HostRamSnapshot {
            total_physical_bytes: 16 * GIB,
            available_physical_bytes: 9 * GIB,
            total_pagefile_bytes: 24 * GIB,
            available_pagefile_bytes: 12 * GIB,
        };
        let clean_budget = HostRamBudget::compute(
            clean,
            MIN_FREE_HOST_RAM_FLOOR_BYTES,
            DEFAULT_PINNED_POOL_BYTES,
            512 * MIB,
        )
        .unwrap();
        assert_eq!(
            clean_budget.admissible_weight_bytes,
            9 * GIB - GIB - 128 * MIB - 512 * MIB
        );
        assert!(clean_budget.admit_weights(clean_budget.admissible_weight_bytes).is_ok());

        // Floor below 1.0 GiB is rejected.
        assert!(matches!(
            HostRamBudget::compute(clean, MIN_FREE_HOST_RAM_FLOOR_BYTES - 1, 0, 0),
            Err(TandemError::InvalidInput { .. })
        ));
    }

    #[test]
    fn host_ram_budget_caps_by_available_pagefile_commit_limit() {
        let low_commit = HostRamSnapshot {
            total_physical_bytes: 16 * GIB,
            available_physical_bytes: 12 * GIB,
            total_pagefile_bytes: 16 * GIB,
            available_pagefile_bytes: 3 * GIB,
        };
        let budget = HostRamBudget::compute(
            low_commit,
            MIN_FREE_HOST_RAM_FLOOR_BYTES,
            DEFAULT_PINNED_POOL_BYTES,
            512 * MIB,
        )
        .unwrap();
        assert_eq!(
            budget.admissible_weight_bytes,
            3 * GIB - GIB - DEFAULT_PINNED_POOL_BYTES - 512 * MIB
        );
        assert!(budget.admit_weights(budget.admissible_weight_bytes).is_ok());
        assert!(budget.admit_weights(budget.admissible_weight_bytes + 1).is_err());

        let exhausted_commit = HostRamSnapshot {
            available_pagefile_bytes: 512 * MIB,
            ..low_commit
        };
        let zero_budget =
            HostRamBudget::compute(exhausted_commit, MIN_FREE_HOST_RAM_FLOOR_BYTES, 0, 0).unwrap();
        assert_eq!(zero_budget.admissible_weight_bytes, 0);
    }

    #[cfg(not(windows))]
    #[test]
    fn meminfo_gives_available_memory_and_counts_swap_as_the_page_file() {
        let text = "MemTotal:       16000000 kB\nMemFree:          100000 kB\nMemAvailable:    9000000 kB\n\
                    SwapCached:            7 kB\nSwapTotal:       2000000 kB\nSwapFree:        1500000 kB\n";
        let expected = HostRamSnapshot {
            total_physical_bytes: 16_000_000 * 1024,
            available_physical_bytes: 9_000_000 * 1024,
            total_pagefile_bytes: 18_000_000 * 1024,
            available_pagefile_bytes: 10_500_000 * 1024,
        };
        assert_eq!(parse_meminfo(text), Ok(expected));

        let broken = [
            text.replace("MemAvailable", "MemOther"),
            text.replace("9000000 kB", "many kB"),
            text.replace("9000000 kB", "9000000"),
            text.replace("9000000 kB", &format!("{} kB", usize::MAX)),
            String::new(),
        ];
        for text in broken {
            assert!(matches!(parse_meminfo(&text), Err(TandemError::InvalidInput { .. })), "{text}");
        }
    }

    #[test]
    fn global_memory_status_ex_live_query_returns_sane_host_ram() {
        let snap = HostRamSnapshot::query().expect("GlobalMemoryStatusEx must succeed on Windows");
        assert!(
            snap.total_physical_bytes >= GIB,
            "expected at least 1 GiB physical RAM, got {}",
            snap.total_physical_bytes
        );
        assert!(snap.available_physical_bytes > 0);
        assert!(snap.available_physical_bytes <= snap.total_physical_bytes);
        assert!(snap.total_pagefile_bytes > 0);
        assert!(snap.available_pagefile_bytes <= snap.total_pagefile_bytes);

        let budget = HostRamBudget::query(
            MIN_FREE_HOST_RAM_FLOOR_BYTES,
            DEFAULT_PINNED_POOL_BYTES,
            256 * MIB,
        )
        .expect("live HostRamBudget::query must succeed");
        assert!(budget.admissible_weight_bytes <= budget.snapshot.available_physical_bytes);
    }

    #[test]
    fn vram_budget_live_query_matches_gpu_bounds() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context must initialize");
        let budget = VramBudget::query_default(&ctx).expect("live VramBudget::query_default");
        assert!(budget.live_total_bytes > 0);
        assert!(budget.live_free_bytes <= budget.live_total_bytes);
        assert!(budget.usable_bytes <= DEFAULT_ENGINE_VRAM_CEILING_BYTES);
        assert!(budget.usable_bytes <= budget.live_free_bytes);
    }
}
