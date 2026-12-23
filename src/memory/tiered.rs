use crate::error::{Result, TandemError};
use crate::memory::budget::{HostRamBudget, MIN_FREE_HOST_RAM_FLOOR_BYTES, VramBudget};

/// Physical memory tier assigned to a transformer layer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LayerPlacement {
    GpuVram,
    CpuRam,
}

/// Deterministic layer-split plan for dense transformer execution.
///
/// Layers `[0..gpu_layers)` reside in `VramArena` Region A and run on CUDA.
/// Layers `[gpu_layers..gpu_layers + cpu_layers)` reside in bounded host RAM
/// (loaded via `ChunkedWeightReader`, never `mmap`) and run on the CPU pool.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DenseSplitPlan {
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub gpu_weight_bytes: usize,
    /// VRAM the KV cache planes of the GPU layers take. Layers kept on the CPU cost nothing here.
    pub gpu_kv_bytes: usize,
    pub cpu_weight_bytes: usize,
    pub vram_budget_bytes: usize,
    pub host_ram_budget_bytes: usize,
}

impl DenseSplitPlan {
    pub const fn total_layers(&self) -> usize {
        self.gpu_layers + self.cpu_layers
    }

    pub const fn is_hybrid(&self) -> bool {
        self.cpu_layers > 0
    }

    pub const fn placement(&self, layer_idx: usize) -> LayerPlacement {
        if layer_idx < self.gpu_layers {
            LayerPlacement::GpuVram
        } else {
            LayerPlacement::CpuRam
        }
    }
}

/// Computes a safe dense GPU/CPU layer placement plan enforcing both:
/// - `VramBudget` (`usable_bytes`), and
/// - Fixed-16-GiB-RAM floor (`host_budget.free_floor_bytes >= 1.0 GiB` and
///   `cpu_weight_bytes <= host_budget.admissible_weight_bytes`).
///
/// A GPU layer costs its weights plus `kv_bytes_per_gpu_layer`; a CPU layer keeps its KV cache
/// in host RAM and costs no VRAM. `shared_gpu_bytes` covers what every layout needs, such as
/// embeddings and scratch.
///
/// Never silently overflows onto the Windows pagefile: excess CPU weights are
/// rejected with `TandemError::InvalidInput`.
pub fn plan_dense_split(
    layer_byte_sizes: &[usize],
    shared_gpu_bytes: usize,
    kv_bytes_per_gpu_layer: usize,
    vram_budget: &VramBudget,
    host_budget: &HostRamBudget,
    requested_gpu_layers: Option<usize>,
) -> Result<DenseSplitPlan> {
    if host_budget.free_floor_bytes < MIN_FREE_HOST_RAM_FLOOR_BYTES {
        return Err(TandemError::invalid_input(
            "plan_dense_split",
            format!(
                "host RAM free floor ({} bytes) is below mandatory minimum {} bytes (1.0 GiB)",
                host_budget.free_floor_bytes, MIN_FREE_HOST_RAM_FLOOR_BYTES
            ),
        ));
    }

    if shared_gpu_bytes > vram_budget.usable_bytes {
        return Err(TandemError::OutOfVram {
            requested_bytes: shared_gpu_bytes,
            available_bytes: vram_budget.usable_bytes,
        });
    }

    let total_layers = layer_byte_sizes.len();
    let gpu_layer_budget = vram_budget.usable_bytes - shared_gpu_bytes;

    let overflow =
        || TandemError::invalid_input("plan_dense_split", "GPU layer byte sum overflow");
    // VRAM a prefix of `n` layers takes: their weights plus one KV plane pair each.
    let gpu_cost = |weights: usize, n: usize| -> Result<usize> {
        kv_bytes_per_gpu_layer
            .checked_mul(n)
            .and_then(|kv| kv.checked_add(weights))
            .ok_or_else(overflow)
    };

    let (gpu_layers, gpu_weight_bytes) = match requested_gpu_layers {
        Some(n) => {
            if n > total_layers {
                return Err(TandemError::invalid_input(
                    "plan_dense_split",
                    format!(
                        "requested gpu_layers ({n}) exceeds model layer count ({total_layers})"
                    ),
                ));
            }
            let mut sum = 0usize;
            for &bytes in &layer_byte_sizes[..n] {
                sum = sum.checked_add(bytes).ok_or_else(overflow)?;
            }
            if gpu_cost(sum, n)? > gpu_layer_budget {
                let total_req = shared_gpu_bytes.saturating_add(gpu_cost(sum, n)?);
                return Err(TandemError::OutOfVram {
                    requested_bytes: total_req,
                    available_bytes: vram_budget.usable_bytes,
                });
            }
            (n, sum)
        }
        None => {
            let mut count = 0usize;
            let mut sum = 0usize;
            for &bytes in layer_byte_sizes {
                let next = sum.checked_add(bytes).ok_or_else(overflow)?;
                if gpu_cost(next, count + 1)? > gpu_layer_budget {
                    break;
                }
                sum = next;
                count += 1;
            }
            (count, sum)
        }
    };
    let gpu_kv_bytes = kv_bytes_per_gpu_layer.checked_mul(gpu_layers).ok_or_else(overflow)?;

    let mut cpu_weight_bytes = 0usize;
    for &bytes in &layer_byte_sizes[gpu_layers..] {
        cpu_weight_bytes = cpu_weight_bytes.checked_add(bytes).ok_or_else(|| {
            TandemError::invalid_input("plan_dense_split", "CPU layer weight byte sum overflow")
        })?;
    }

    if cpu_weight_bytes > host_budget.admissible_weight_bytes {
        return Err(TandemError::invalid_input(
            "plan_dense_split",
            format!(
                "CPU overflow weights ({cpu_weight_bytes} bytes across {} layer(s)) exceed admissible host RAM budget ({} bytes; available physical {} bytes, floor {} bytes). Refusing unsafe Windows pagefile overflow.",
                total_layers - gpu_layers,
                host_budget.admissible_weight_bytes,
                host_budget.snapshot.available_physical_bytes,
                host_budget.free_floor_bytes
            ),
        ));
    }

    Ok(DenseSplitPlan {
        gpu_layers,
        cpu_layers: total_layers - gpu_layers,
        gpu_weight_bytes,
        gpu_kv_bytes,
        cpu_weight_bytes,
        vram_budget_bytes: vram_budget.usable_bytes,
        host_ram_budget_bytes: host_budget.admissible_weight_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::budget::{
        DEFAULT_ENGINE_VRAM_CEILING_BYTES, DEFAULT_PINNED_POOL_BYTES, DEFAULT_WDDM_RESERVE_BYTES,
        HostRamSnapshot,
    };

    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * 1024 * 1024;

    fn sample_vram_budget(usable_mib: usize) -> VramBudget {
        VramBudget::compute(
            usable_mib * MIB + DEFAULT_WDDM_RESERVE_BYTES,
            8151 * MIB,
            DEFAULT_ENGINE_VRAM_CEILING_BYTES,
            DEFAULT_WDDM_RESERVE_BYTES,
        )
        .unwrap()
    }

    fn sample_host_budget(avail_bytes: usize) -> HostRamBudget {
        let snap = HostRamSnapshot {
            total_physical_bytes: 16 * GIB,
            available_physical_bytes: avail_bytes,
            total_pagefile_bytes: 24 * GIB,
            available_pagefile_bytes: 12 * GIB,
        };
        HostRamBudget::compute(snap, MIN_FREE_HOST_RAM_FLOOR_BYTES, DEFAULT_PINNED_POOL_BYTES, 256 * MIB)
            .unwrap()
    }

    #[test]
    fn auto_split_places_all_layers_on_gpu_when_they_fit() {
        let layers = vec![10 * MIB; 24];
        let vram = sample_vram_budget(4000);
        let host = sample_host_budget(GIB + 10 * MIB); // 0 admissible host bytes
        let plan = plan_dense_split(&layers, 200 * MIB, 0, &vram, &host, None).unwrap();
        assert_eq!(plan.gpu_layers, 24);
        assert_eq!(plan.cpu_layers, 0);
        assert!(!plan.is_hybrid());
        assert_eq!(plan.gpu_weight_bytes, 240 * MIB);
        assert_eq!(plan.cpu_weight_bytes, 0);
        assert_eq!(plan.placement(0), LayerPlacement::GpuVram);
        assert_eq!(plan.placement(23), LayerPlacement::GpuVram);
    }

    #[test]
    fn explicit_split_places_prefix_on_gpu_and_suffix_on_cpu() {
        let layers = vec![100 * MIB; 48];
        let vram = sample_vram_budget(5000);
        let host = sample_host_budget(6 * GIB);
        let plan = plan_dense_split(&layers, 500 * MIB, 0, &vram, &host, Some(26)).unwrap();
        assert_eq!(plan.gpu_layers, 26);
        assert_eq!(plan.cpu_layers, 22);
        assert!(plan.is_hybrid());
        assert_eq!(plan.gpu_weight_bytes, 2600 * MIB);
        assert_eq!(plan.cpu_weight_bytes, 2200 * MIB);
        assert_eq!(plan.placement(25), LayerPlacement::GpuVram);
        assert_eq!(plan.placement(26), LayerPlacement::CpuRam);
    }

    #[test]
    fn rejects_14b_overflow_when_host_ram_at_desktop_baseline() {
        // 48 layers x ~160 MiB (~7.5 GiB layer weights) + 1.0 GiB shared GPU
        let layers = vec![160 * MIB; 48];
        let vram = sample_vram_budget(5200);
        let host = sample_host_budget(GIB + 10 * MIB); // ~1.01 GiB available
        assert_eq!(host.admissible_weight_bytes, 0);

        let err = plan_dense_split(&layers, 1024 * MIB, 0, &vram, &host, None).unwrap_err();
        assert!(matches!(err, TandemError::InvalidInput { .. }));
        assert!(err.to_string().contains("pagefile"));
    }

    #[test]
    fn auto_split_charges_kv_only_for_layers_it_puts_on_the_gpu() {
        // 32 layers x 100 MiB weights + 100 MiB KV each. 3300 MiB usable VRAM, 100 MiB shared.
        // Charging KV for all 32 layers would leave room for 8 layers; charging it per GPU layer
        // leaves room for 16.
        let layers = vec![100 * MIB; 32];
        let vram = sample_vram_budget(3300);
        let host = sample_host_budget(8 * GIB);

        let plan = plan_dense_split(&layers, 100 * MIB, 100 * MIB, &vram, &host, None).unwrap();
        assert_eq!(plan.gpu_layers, 16);
        assert_eq!(plan.cpu_layers, 16);
        assert_eq!(plan.gpu_weight_bytes, 1600 * MIB);
        assert_eq!(plan.gpu_kv_bytes, 1600 * MIB);
    }

    #[test]
    fn explicit_split_fits_when_cpu_layer_kv_is_not_charged_to_vram() {
        // 24 layers x 100 MiB weights + 100 MiB KV each, 12 requested on the GPU.
        // 2500 MiB usable VRAM holds 12 x 200 MiB; all 24 KV planes would not fit.
        let layers = vec![100 * MIB; 24];
        let vram = sample_vram_budget(2500);
        let host = sample_host_budget(8 * GIB);

        let plan = plan_dense_split(&layers, 0, 100 * MIB, &vram, &host, Some(12)).unwrap();
        assert_eq!(plan.gpu_kv_bytes, 1200 * MIB);

        // One more layer does not fit, and the error reports weights plus KV.
        assert!(matches!(
            plan_dense_split(&layers, 0, 100 * MIB, &vram, &host, Some(13)),
            Err(TandemError::OutOfVram {
                requested_bytes,
                ..
            }) if requested_bytes == 2600 * MIB
        ));
    }

    #[test]
    fn rejects_requested_gpu_layers_exceeding_vram_or_layer_count() {
        let layers = vec![200 * MIB; 10];
        let vram = sample_vram_budget(1000);
        let host = sample_host_budget(8 * GIB);
        assert!(matches!(
            plan_dense_split(&layers, 200 * MIB, 0, &vram, &host, Some(5)),
            Err(TandemError::OutOfVram { .. })
        ));
        assert!(matches!(
            plan_dense_split(&layers, 200 * MIB, 0, &vram, &host, Some(11)),
            Err(TandemError::InvalidInput { .. })
        ));
    }
}
