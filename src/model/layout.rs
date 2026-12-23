use crate::error::{Result, TandemError};
use crate::kv_cache::KV_BLOCK_SIZE;
use crate::memory::vram_arena::align_up;
use crate::memory::{DenseSplitPlan, GPU_ALIGNMENT_BYTES, HostRamBudget, VramBudget, plan_dense_split};
use crate::model::{CpuKvCache, KvDType, ModelConfig, StreamSlots};

const CONTEXT: &str = "Layout::plan";
const Q8_HEAD_DIM_MULTIPLE: usize = 32;
const MIB: usize = 1024 * 1024;

fn overflow() -> TandemError {
    TandemError::invalid_input(CONTEXT, "memory layout size overflow")
}

#[derive(Debug)]
pub(super) struct Layout {
    pub kv_dtype: KvDType,
    pub kv_layer_plane_bytes: usize,
    pub slot_weight_bytes: usize,
    pub slot_plane_bytes: usize,
    pub stream_bytes: usize,
    pub split_plan: DenseSplitPlan,
    pub narrowed_by_drafter: bool,
    pub table_place: TablePlace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TablePlace {
    Gpu,
    MainMemory,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MovableTable {
    pub gpu_bytes: usize,
    pub host_bytes: usize,
}

#[derive(Clone, Copy)]
pub(super) struct LayoutRequest<'a> {
    pub config: &'a ModelConfig,
    pub layer_byte_sizes: &'a [usize],
    pub shared_gpu_bytes: usize,
    pub movable_table: Option<MovableTable>,
    pub drafter_bytes: usize,
    pub max_blocks: usize,
    pub budget: &'a VramBudget,
    pub host_budget: &'a HostRamBudget,
    pub gpu_layers: Option<usize>,
}

impl LayoutRequest<'_> {
    pub fn choose_beside_drafter(&self, kv_dtype: Option<KvDType>) -> Result<Layout> {
        self.require_whole_model_on_gpu(kv_dtype)?;
        let layout = self.choose(kv_dtype)?;
        let alone = Self { drafter_bytes: 0, ..*self };
        let narrowed_by_drafter = layout.kv_dtype == KvDType::Q8_0
            && alone.choose(kv_dtype).is_ok_and(|alone| alone.kv_dtype == KvDType::F16);
        Ok(Layout { narrowed_by_drafter, ..layout })
    }

    fn require_whole_model_on_gpu(&self, kv_dtype: Option<KvDType>) -> Result<()> {
        let layers = self.layer_byte_sizes.len();
        if let Some(asked) = self.gpu_layers.filter(|&asked| asked < layers) {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!(
                    "a draft model needs all {layers} layers of the main model on the GPU, but --gpu-layers asks for \
                     {asked}. Leave out --gpu-layers or --draft-model"
                ),
            ));
        }
        let can_narrow = self.config.head_dim.is_multiple_of(Q8_HEAD_DIM_MULTIPLE);
        let smallest = kv_dtype.unwrap_or(if can_narrow { KvDType::Q8_0 } else { KvDType::F16 });
        let table = self.movable_table.filter(|table| self.host_budget.admit_weights(table.host_bytes).is_ok());
        let shared_bytes = self.shared_gpu_bytes - table.map_or(0, |table| table.gpu_bytes);
        let model_bytes = self.kv_plane_bytes(smallest)?.checked_mul(2 * layers).and_then(|kv| {
            self.layer_byte_sizes.iter().try_fold(kv.checked_add(shared_bytes)?, |sum, &bytes| sum.checked_add(bytes))
        });
        let model_bytes = model_bytes.ok_or_else(overflow)?;
        if model_bytes.checked_add(self.drafter_bytes).ok_or_else(overflow)? <= self.budget.usable_bytes {
            return Ok(());
        }
        Err(TandemError::invalid_input(
            CONTEXT,
            format!(
                "the main model needs {} MiB of GPU memory with the {} cache and the draft model {} MiB, but only {} MiB \
                 may be used. Lower --ctx, close other GPU programs, or run without --draft-model",
                model_bytes.div_ceil(MIB),
                smallest.as_str(),
                self.drafter_bytes.div_ceil(MIB),
                self.budget.usable_bytes / MIB,
            ),
        ))
    }

    pub fn choose(&self, kv_dtype: Option<KvDType>) -> Result<Layout> {
        let kv_dtypes = kv_dtype.map_or(vec![KvDType::F16, KvDType::Q8_0], |asked| vec![asked]);
        let gpu_layers = |plan: &Result<Layout>| plan.as_ref().ok().map(|layout| layout.split_plan.gpu_layers);
        [TablePlace::Gpu, TablePlace::MainMemory]
            .into_iter()
            .flat_map(|place| kv_dtypes.iter().map(move |&kv_dtype| self.plan(kv_dtype, place)))
            .reduce(|best, next| if gpu_layers(&next) > gpu_layers(&best) { next } else { best })
            .ok_or_else(overflow)?
    }

    fn table_in_main_memory(&self, place: TablePlace) -> Result<MovableTable> {
        match (place, self.movable_table) {
            (TablePlace::Gpu, _) => Ok(MovableTable { gpu_bytes: 0, host_bytes: 0 }),
            (TablePlace::MainMemory, Some(table)) => Ok(table),
            (TablePlace::MainMemory, None) => {
                Err(TandemError::invalid_input(CONTEXT, "the token table of this model stays on the GPU"))
            }
        }
    }

    fn plan(&self, kv_dtype: KvDType, table_place: TablePlace) -> Result<Layout> {
        let moved = self.table_in_main_memory(table_place)?;
        let kv_layer_plane_bytes = self.kv_plane_bytes(kv_dtype)?;
        let kv_bytes_per_gpu_layer = kv_layer_plane_bytes.checked_mul(2).ok_or_else(overflow)?;
        let split = |shared_bytes: usize| {
            plan_dense_split(
                self.layer_byte_sizes,
                shared_bytes,
                kv_bytes_per_gpu_layer,
                self.budget,
                self.host_budget,
                self.gpu_layers,
            )
        };
        let shared_bytes = self.shared_gpu_bytes - moved.gpu_bytes;
        let shared_bytes = shared_bytes.checked_add(self.drafter_bytes).ok_or_else(overflow)?;
        let whole_plan = split(shared_bytes)?;
        let slot_weight_bytes = self.layer_byte_sizes.iter().copied().max().unwrap_or(0);
        let slot_plane_bytes =
            align_up(self.max_blocks * CpuKvCache::block_byte_len(self.config), GPU_ALIGNMENT_BYTES)?;
        let streaming = StreamSlots::required_bytes(slot_weight_bytes, slot_plane_bytes)
            .filter(|_| whole_plan.is_hybrid())
            .and_then(|bytes| Some((split(shared_bytes.checked_add(bytes)?).ok()?, bytes)));
        let (split_plan, stream_bytes) = streaming.unwrap_or((whole_plan, 0));
        self.admit_host_memory(&split_plan, moved.host_bytes)?;
        Ok(Layout {
            kv_dtype,
            kv_layer_plane_bytes,
            slot_weight_bytes,
            slot_plane_bytes,
            stream_bytes,
            split_plan,
            narrowed_by_drafter: false,
            table_place,
        })
    }

    fn kv_plane_bytes(&self, kv_dtype: KvDType) -> Result<usize> {
        let head_dim = self.config.head_dim;
        if kv_dtype == KvDType::Q8_0 && !head_dim.is_multiple_of(Q8_HEAD_DIM_MULTIPLE) {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("head_dim={head_dim} must be a multiple of {Q8_HEAD_DIM_MULTIPLE} for Q8_0 KV cache"),
            ));
        }
        let raw = self
            .max_blocks
            .checked_mul(self.config.num_kv_heads)
            .and_then(|v| v.checked_mul(KV_BLOCK_SIZE))
            .and_then(|v| v.checked_mul(kv_dtype.as_dtype().byte_size_for_elements(head_dim).ok()?))
            .ok_or_else(overflow)?;
        align_up(raw, GPU_ALIGNMENT_BYTES)
    }

    fn admit_host_memory(&self, plan: &DenseSplitPlan, table_bytes: usize) -> Result<()> {
        let layer_bytes = match plan.is_hybrid() {
            true => CpuKvCache::byte_len(self.config, plan.cpu_layers, self.max_blocks)
                .and_then(|kv| kv.checked_add(plan.cpu_weight_bytes)),
            false => Some(0),
        };
        let needed = layer_bytes.and_then(|bytes| bytes.checked_add(table_bytes)).ok_or_else(overflow)?;
        self.host_budget.admit_weights(needed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_builder::GgufBuilder;
    use crate::gguf::{GgufFile, GgufValue};
    use crate::memory::{HostRamSnapshot, MIN_FREE_HOST_RAM_FLOOR_BYTES};

    const LAYERS: usize = 4;
    const LAYER_MIB: usize = 100;
    const SHARED_MIB: usize = 200;
    const DRAFTER_MIB: usize = 300;
    const BLOCKS: usize = 12_800;
    const WIDE_KV_MIB: usize = 400;
    const TABLE_MIB: usize = 60;
    const FREE_RAM_MIB: usize = 12 * 1024;

    fn config() -> ModelConfig {
        let number = GgufValue::U32;
        let raw = GgufBuilder::new(3)
            .kv("general.architecture", GgufValue::String("llama".into()))
            .kv("llama.block_count", number(LAYERS as u32))
            .kv("llama.embedding_length", number(256))
            .kv("llama.feed_forward_length", number(512))
            .kv("llama.attention.head_count", number(4))
            .kv("llama.attention.head_count_kv", number(2))
            .kv("llama.vocab_size", number(32))
            .build();
        ModelConfig::from_gguf(&GgufFile::from_bytes(&raw).expect("test GGUF"), None).expect("config")
    }

    fn choose(usable_mib: usize, drafter_mib: usize, kv_dtype: Option<KvDType>, gpu_layers: Option<usize>) -> Result<Layout> {
        choose_with_table(usable_mib, drafter_mib, kv_dtype, gpu_layers, None, FREE_RAM_MIB)
    }

    fn choose_with_table(
        usable_mib: usize,
        drafter_mib: usize,
        kv_dtype: Option<KvDType>,
        gpu_layers: Option<usize>,
        table_mib: Option<usize>,
        free_ram_mib: usize,
    ) -> Result<Layout> {
        let gib = 1024 * MIB;
        let budget = VramBudget::compute(usable_mib * MIB, 8 * gib, 8 * gib, 0).expect("budget");
        let ram = HostRamSnapshot {
            total_physical_bytes: 16 * gib,
            available_physical_bytes: free_ram_mib * MIB,
            total_pagefile_bytes: 16 * gib,
            available_pagefile_bytes: 12 * gib,
        };
        let host_budget = HostRamBudget::compute(ram, MIN_FREE_HOST_RAM_FLOOR_BYTES, 0, 0).expect("RAM budget");
        let request = LayoutRequest {
            config: &config(),
            layer_byte_sizes: &[LAYER_MIB * MIB; LAYERS],
            shared_gpu_bytes: SHARED_MIB * MIB,
            movable_table: table_mib.map(|mib| MovableTable { gpu_bytes: mib * MIB, host_bytes: mib * MIB }),
            drafter_bytes: drafter_mib * MIB,
            max_blocks: BLOCKS,
            budget: &budget,
            host_budget: &host_budget,
            gpu_layers,
        };
        if drafter_mib > 0 { request.choose_beside_drafter(kv_dtype) } else { request.choose(kv_dtype) }
    }

    fn whole_model_mib() -> usize {
        SHARED_MIB + LAYERS * LAYER_MIB + WIDE_KV_MIB
    }

    #[test]
    fn a_drafter_may_narrow_the_cache_and_says_so() {
        let roomy = choose(whole_model_mib() + DRAFTER_MIB, DRAFTER_MIB, None, None).expect("both fit");
        assert_eq!((roomy.kv_dtype, roomy.narrowed_by_drafter), (KvDType::F16, false));

        let usable = whole_model_mib() + DRAFTER_MIB - 1;
        let alone = choose(usable, 0, None, None).expect("the model fits");
        assert_eq!((alone.kv_dtype, alone.narrowed_by_drafter), (KvDType::F16, false));
        let beside = choose(usable, DRAFTER_MIB, None, None).expect("both fit with a small cache");
        assert_eq!((beside.kv_dtype, beside.narrowed_by_drafter), (KvDType::Q8_0, true));
        assert_eq!(beside.split_plan.cpu_layers, 0);
        let asked = choose(usable, DRAFTER_MIB, Some(KvDType::Q8_0), None).expect("both fit with a small cache");
        assert!(!asked.narrowed_by_drafter, "the user asked for this cache");
    }

    #[test]
    fn a_cache_that_is_narrow_without_the_drafter_is_not_blamed_on_it() {
        let too_long = whole_model_mib() - 1;
        assert_eq!(choose(too_long, 0, None, None).expect("fits narrow").kv_dtype, KvDType::Q8_0);
        let beside = choose(too_long, 50, None, None).expect("both fit narrow");
        assert_eq!((beside.kv_dtype, beside.narrowed_by_drafter), (KvDType::Q8_0, false));
    }

    #[test]
    fn a_drafter_that_does_not_fit_is_reported_with_the_real_sizes() {
        let refuse = |usable: usize, kv_dtype: Option<KvDType>| {
            choose(usable, DRAFTER_MIB, kv_dtype, None).expect_err("must not fit").to_string()
        };
        for usable in [100, 450, 800, whole_model_mib() + DRAFTER_MIB - 1] {
            let message = refuse(usable, Some(KvDType::F16));
            for part in ["1000 MiB", "fp16 cache", "draft model 300 MiB", &format!("only {usable} MiB")] {
                assert!(message.contains(part), "{part} is missing: {message}");
            }
        }
        assert!(refuse(800, None).contains("q8_0 cache"));
    }

    fn whole_narrow_mib() -> usize {
        SHARED_MIB + LAYERS * LAYER_MIB + WIDE_KV_MIB * 17 / 32
    }

    fn with_table(usable_mib: usize, kv_dtype: Option<KvDType>, gpu_layers: Option<usize>) -> Result<Layout> {
        choose_with_table(usable_mib, 0, kv_dtype, gpu_layers, Some(TABLE_MIB), FREE_RAM_MIB)
    }

    #[test]
    fn the_token_table_leaves_the_gpu_only_to_put_more_layers_there() {
        let cases = [
            (whole_model_mib(), KvDType::F16, TablePlace::Gpu, LAYERS),
            (whole_model_mib() - 1, KvDType::Q8_0, TablePlace::Gpu, LAYERS),
            (whole_narrow_mib() + 1, KvDType::Q8_0, TablePlace::Gpu, LAYERS),
            (whole_narrow_mib() - 1, KvDType::Q8_0, TablePlace::MainMemory, LAYERS),
            (whole_narrow_mib() + 1 - TABLE_MIB, KvDType::Q8_0, TablePlace::MainMemory, LAYERS),
        ];
        for (usable, kv_dtype, place, layers) in cases {
            let layout = with_table(usable, None, None).expect("fits");
            let got = (layout.kv_dtype, layout.table_place, layout.split_plan.gpu_layers);
            assert_eq!(got, (kv_dtype, place, layers), "{usable} MiB");
        }
        let split = with_table(whole_narrow_mib() - TABLE_MIB - 1, None, None).expect("split");
        assert!(split.split_plan.gpu_layers < LAYERS);
    }

    #[test]
    fn a_split_model_keeps_the_token_table_on_the_gpu_when_moving_it_frees_no_layer() {
        let usable = SHARED_MIB + 2 * (LAYER_MIB + WIDE_KV_MIB / LAYERS);
        let layout = with_table(usable, Some(KvDType::F16), Some(2)).expect("two layers fit");
        assert_eq!((layout.table_place, layout.split_plan.gpu_layers), (TablePlace::Gpu, 2));
        let layout = with_table(usable - 1, Some(KvDType::F16), Some(2)).expect("two layers fit without the table");
        assert_eq!((layout.table_place, layout.split_plan.gpu_layers), (TablePlace::MainMemory, 2));
    }

    #[test]
    fn the_token_table_stays_on_the_gpu_when_main_memory_is_short_or_the_model_shares_it() {
        let floor_mib = MIN_FREE_HOST_RAM_FLOOR_BYTES / MIB;
        let usable = whole_model_mib() - 1;
        let choose = |table, free_ram| choose_with_table(usable, 0, Some(KvDType::F16), Some(LAYERS), table, free_ram);
        assert!(choose(Some(TABLE_MIB), floor_mib + TABLE_MIB).is_ok());
        assert!(choose(Some(TABLE_MIB), floor_mib + TABLE_MIB - 1).is_err());
        assert!(choose(None, FREE_RAM_MIB).is_err());
    }

    #[test]
    fn a_drafter_fits_when_the_token_table_makes_room_for_it() {
        let usable = whole_model_mib() + DRAFTER_MIB - TABLE_MIB;
        let choose = |usable| {
            choose_with_table(usable, DRAFTER_MIB, Some(KvDType::F16), None, Some(TABLE_MIB), FREE_RAM_MIB)
        };
        let layout = choose(usable).expect("both fit");
        assert_eq!((layout.table_place, layout.split_plan.cpu_layers), (TablePlace::MainMemory, 0));
        assert!(choose(usable - 1).expect_err("too small").to_string().contains("the main model needs 940 MiB"));
    }

    #[test]
    fn a_split_model_beside_a_drafter_names_the_option() {
        let message = choose(4000, DRAFTER_MIB, None, Some(2)).expect_err("split").to_string();
        assert!(message.contains("--gpu-layers asks for 2") && !message.contains("MiB"), "{message}");
        assert!(choose(4000, DRAFTER_MIB, None, Some(LAYERS)).is_ok());
    }
}
