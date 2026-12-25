use crate::error::{Result, TandemError};
use crate::kv_cache::KV_BLOCK_SIZE;
use crate::memory::vram_arena::align_up;
use crate::memory::{DenseSplitPlan, GPU_ALIGNMENT_BYTES, HostRamBudget, KvPlanes, VramBudget, plan_dense_split};
use crate::model::{CpuKvCache, KvDType, ModelConfig, StreamSlots};

const CONTEXT: &str = "Layout::plan";
const Q8_HEAD_DIM_MULTIPLE: usize = 32;
const MIB: usize = 1024 * 1024;
const SMALLEST_SHARE_OF_THE_CONTEXT: usize = 2;

fn overflow() -> TandemError {
    TandemError::invalid_input(CONTEXT, "memory layout size overflow")
}

#[derive(Debug)]
pub(super) struct Layout {
    pub kv_dtype: KvDType,
    pub kv_blocks: usize,
    pub kv_planes: KvPlanes,
    pub scratch_bytes: usize,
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

#[derive(Debug, Clone, Copy)]
pub(super) struct BlockCosts {
    pub scratch_bytes: usize,
    pub drafter_bytes: usize,
}

#[derive(Clone, Copy)]
pub(super) struct LayoutRequest<'a> {
    pub config: &'a ModelConfig,
    pub layer_byte_sizes: &'a [usize],
    pub shared_gpu_bytes: usize,
    pub movable_table: Option<MovableTable>,
    pub costs_of: &'a dyn Fn(usize, KvDType) -> Result<BlockCosts>,
    pub context_blocks: usize,
    pub budget: &'a VramBudget,
    pub host_budget: &'a HostRamBudget,
    pub gpu_layers: Option<usize>,
    pub full_context: bool,
}

fn kinds_of_plan(kv_dtype: Option<KvDType>) -> impl Iterator<Item = (TablePlace, KvDType)> {
    let kv_dtypes = kv_dtype.map_or(vec![KvDType::F16, KvDType::Q8_0], |asked| vec![asked]);
    [TablePlace::Gpu, TablePlace::MainMemory]
        .into_iter()
        .flat_map(move |place| kv_dtypes.clone().into_iter().map(move |kv_dtype| (place, kv_dtype)))
}

impl LayoutRequest<'_> {
    pub fn choose_beside_drafter(&self, kv_dtype: Option<KvDType>) -> Result<Layout> {
        self.refuse_a_split_beside_a_drafter()?;
        let layout = self.choose(kv_dtype).ok().filter(|layout| !layout.split_plan.is_hybrid());
        let Some(layout) = layout else { return Err(self.too_big_beside_a_drafter(kv_dtype)?) };
        let without_drafter = |blocks, kv_dtype| Ok(BlockCosts { drafter_bytes: 0, ..(self.costs_of)(blocks, kv_dtype)? });
        let alone = LayoutRequest { costs_of: &without_drafter, ..*self };
        let narrowed_by_drafter = layout.kv_dtype == KvDType::Q8_0
            && alone.choose_full(kv_dtype).is_ok_and(|alone| alone.kv_dtype == KvDType::F16);
        Ok(Layout { narrowed_by_drafter, ..layout })
    }

    fn refuse_a_split_beside_a_drafter(&self) -> Result<()> {
        let layers = self.layer_byte_sizes.len();
        let Some(asked) = self.gpu_layers.filter(|&asked| asked < layers) else { return Ok(()) };
        Err(TandemError::invalid_input(
            CONTEXT,
            format!(
                "a draft model needs all {layers} layers of the main model on the GPU, but --gpu-layers asks for \
                 {asked}. Leave out --gpu-layers or --draft-model"
            ),
        ))
    }

    fn too_big_beside_a_drafter(&self, kv_dtype: Option<KvDType>) -> Result<TandemError> {
        let can_narrow = self.config.head_dim.is_multiple_of(Q8_HEAD_DIM_MULTIPLE);
        let smallest = kv_dtype.unwrap_or(if can_narrow { KvDType::Q8_0 } else { KvDType::F16 });
        let table = self.movable_table.filter(|table| self.host_budget.admit_weights(table.host_bytes).is_ok());
        let BlockCosts { scratch_bytes, drafter_bytes } = (self.costs_of)(self.context_blocks, smallest)?;
        let shared_bytes = self.shared_gpu_bytes - table.map_or(0, |table| table.gpu_bytes);
        let kv_bytes = self.kv_planes(smallest)?.mapped_bytes(self.context_blocks);
        let model_bytes = kv_bytes
            .checked_add(shared_bytes)
            .and_then(|sum| sum.checked_add(scratch_bytes))
            .and_then(|sum| self.layer_byte_sizes.iter().try_fold(sum, |sum, &bytes| sum.checked_add(bytes)))
            .ok_or_else(overflow)?;
        Ok(TandemError::invalid_input(
            CONTEXT,
            format!(
                "the main model needs {} MiB of GPU memory with the {} cache and the draft model {} MiB, but only {} MiB \
                 may be used. Lower --ctx, close other GPU programs, or run without --draft-model",
                model_bytes.div_ceil(MIB),
                smallest.as_str(),
                drafter_bytes.div_ceil(MIB),
                self.budget.usable_bytes / MIB,
            ),
        ))
    }

    pub fn choose(&self, kv_dtype: Option<KvDType>) -> Result<Layout> {
        let full = self.choose_full(kv_dtype);
        let is_whole = full.as_ref().is_ok_and(|layout| !layout.split_plan.is_hybrid());
        if is_whole || self.full_context || self.gpu_layers.is_some() {
            return full;
        }
        self.choose_short_cache(kv_dtype).map_or(full, Ok)
    }

    fn choose_short_cache(&self, kv_dtype: Option<KvDType>) -> Option<Layout> {
        kinds_of_plan(kv_dtype)
            .filter_map(|(place, kv_dtype)| self.longest_cache_beside_every_layer(kv_dtype, place))
            .reduce(|best, next| if next.kv_blocks > best.kv_blocks { next } else { best })
    }

    fn longest_cache_beside_every_layer(&self, kv_dtype: KvDType, place: TablePlace) -> Option<Layout> {
        let whole = |blocks| self.plan(kv_dtype, place, blocks).ok().filter(|layout| !layout.split_plan.is_hybrid());
        let (mut fits, mut too_many) =
            (self.context_blocks.div_ceil(SMALLEST_SHARE_OF_THE_CONTEXT), self.context_blocks);
        let mut longest = whole(fits)?;
        while too_many - fits > 1 {
            let blocks = fits + (too_many - fits) / 2;
            match whole(blocks) {
                Some(layout) => (longest, fits) = (layout, blocks),
                None => too_many = blocks,
            }
        }
        Some(longest)
    }

    fn choose_full(&self, kv_dtype: Option<KvDType>) -> Result<Layout> {
        let gpu_layers = |plan: &Result<Layout>| plan.as_ref().ok().map(|layout| layout.split_plan.gpu_layers);
        kinds_of_plan(kv_dtype)
            .map(|(place, kv_dtype)| self.plan(kv_dtype, place, self.context_blocks))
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

    fn plan(&self, kv_dtype: KvDType, table_place: TablePlace, kv_blocks: usize) -> Result<Layout> {
        let moved = self.table_in_main_memory(table_place)?;
        let BlockCosts { scratch_bytes, drafter_bytes } = (self.costs_of)(kv_blocks, kv_dtype)?;
        let kv_planes = self.kv_planes(kv_dtype)?;
        let (kv_bytes_per_gpu_layer, rounding_bytes) = self.kv_bytes_per_layer(kv_planes, kv_blocks);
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
        let shared_bytes = (self.shared_gpu_bytes - moved.gpu_bytes)
            .checked_add(scratch_bytes)
            .and_then(|bytes| bytes.checked_add(drafter_bytes)?.checked_add(rounding_bytes))
            .ok_or_else(overflow)?;
        let whole_plan = split(shared_bytes)?;
        let slot_weight_bytes = self.layer_byte_sizes.iter().copied().max().unwrap_or(0);
        let slot_plane_bytes =
            align_up(kv_blocks * CpuKvCache::block_byte_len(self.config), GPU_ALIGNMENT_BYTES)?;
        let streaming = StreamSlots::required_bytes(slot_weight_bytes, slot_plane_bytes)
            .filter(|_| whole_plan.is_hybrid())
            .and_then(|bytes| {
                let with_slots = split(shared_bytes.checked_add(bytes)?).ok()?;
                (with_slots.gpu_layers == whole_plan.gpu_layers).then_some((with_slots, bytes))
            });
        let (split_plan, stream_bytes) = streaming.unwrap_or((whole_plan, 0));
        self.admit_host_memory(&split_plan, kv_blocks, moved.host_bytes)?;
        Ok(Layout {
            kv_dtype,
            kv_blocks,
            kv_planes: KvPlanes { count: 2 * split_plan.gpu_layers, ..kv_planes },
            scratch_bytes,
            slot_weight_bytes,
            slot_plane_bytes,
            stream_bytes,
            split_plan,
            narrowed_by_drafter: false,
            table_place,
        })
    }

    fn kv_planes(&self, kv_dtype: KvDType) -> Result<KvPlanes> {
        let head_dim = self.config.head_dim;
        if kv_dtype == KvDType::Q8_0 && !head_dim.is_multiple_of(Q8_HEAD_DIM_MULTIPLE) {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("head_dim={head_dim} must be a multiple of {Q8_HEAD_DIM_MULTIPLE} for Q8_0 KV cache"),
            ));
        }
        let count = 2 * self.layer_byte_sizes.len();
        let row_bytes = kv_dtype.as_dtype().byte_size_for_elements(head_dim)?;
        let block_bytes = row_bytes.checked_mul(self.config.num_kv_heads * KV_BLOCK_SIZE).ok_or_else(overflow)?;
        let raw = block_bytes.checked_mul(self.context_blocks).ok_or_else(overflow)?;
        let stride_bytes = align_up(raw, GPU_ALIGNMENT_BYTES)?;
        stride_bytes.checked_mul(count).ok_or_else(overflow)?;
        Ok(KvPlanes { count, stride_bytes, block_bytes })
    }

    fn kv_bytes_per_layer(&self, planes: KvPlanes, kv_blocks: usize) -> (usize, usize) {
        let layers = self.layer_byte_sizes.len();
        if kv_blocks < self.context_blocks {
            return (planes.mapped_bytes(kv_blocks).div_ceil(layers), 0);
        }
        let layer_bytes = 2 * planes.stride_bytes;
        let rounding = |gpu_layers| {
            let mapped = KvPlanes { count: 2 * gpu_layers, ..planes }.mapped_bytes(kv_blocks);
            mapped.saturating_sub(gpu_layers * layer_bytes)
        };
        (layer_bytes, (1..=layers).map(rounding).max().unwrap_or(0))
    }

    fn admit_host_memory(&self, plan: &DenseSplitPlan, kv_blocks: usize, table_bytes: usize) -> Result<()> {
        let layer_bytes = match plan.is_hybrid() {
            true => CpuKvCache::byte_len(self.config, plan.cpu_layers, kv_blocks)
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
    const SCRATCH_MIB: usize = 20;
    const PIECE_MIB: usize = 2;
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

    #[derive(Clone, Copy)]
    struct Given {
        usable_mib: usize,
        drafter_mib: usize,
        kv_dtype: Option<KvDType>,
        gpu_layers: Option<usize>,
        table_mib: Option<usize>,
        free_ram_mib: usize,
        full_context: bool,
    }

    const ROOMY: Given = Given {
        usable_mib: 8 * 1024,
        drafter_mib: 0,
        kv_dtype: None,
        gpu_layers: None,
        table_mib: None,
        free_ram_mib: FREE_RAM_MIB,
        full_context: true,
    };

    fn drafter_bytes(drafter_mib: usize, blocks: usize) -> usize {
        drafter_mib * MIB / 2 + drafter_mib * MIB / 2 / BLOCKS * blocks
    }

    impl Given {
        fn choose(self) -> Result<Layout> {
            let gib = 1024 * MIB;
            let budget = VramBudget::compute(self.usable_mib * MIB, 8 * gib, 8 * gib, 0).expect("budget");
            let ram = HostRamSnapshot {
                total_physical_bytes: 16 * gib,
                available_physical_bytes: self.free_ram_mib * MIB,
                total_pagefile_bytes: 16 * gib,
                available_pagefile_bytes: 12 * gib,
            };
            let host_budget = HostRamBudget::compute(ram, MIN_FREE_HOST_RAM_FLOOR_BYTES, 0, 0).expect("RAM budget");
            let costs_of = |blocks, _kv_dtype| {
                Ok(BlockCosts { scratch_bytes: SCRATCH_MIB * MIB, drafter_bytes: drafter_bytes(self.drafter_mib, blocks) })
            };
            let request = LayoutRequest {
                config: &config(),
                layer_byte_sizes: &[LAYER_MIB * MIB; LAYERS],
                shared_gpu_bytes: (SHARED_MIB - SCRATCH_MIB) * MIB,
                movable_table: self.table_mib.map(|mib| MovableTable { gpu_bytes: mib * MIB, host_bytes: mib * MIB }),
                costs_of: &costs_of,
                context_blocks: BLOCKS,
                budget: &budget,
                host_budget: &host_budget,
                gpu_layers: self.gpu_layers,
                full_context: self.full_context,
            };
            match self.drafter_mib {
                0 => request.choose(self.kv_dtype),
                _ => request.choose_beside_drafter(self.kv_dtype),
            }
        }
    }

    fn choose(usable_mib: usize, drafter_mib: usize, kv_dtype: Option<KvDType>, gpu_layers: Option<usize>) -> Result<Layout> {
        Given { usable_mib, drafter_mib, kv_dtype, gpu_layers, ..ROOMY }.choose()
    }

    fn choose_with_table(
        usable_mib: usize,
        drafter_mib: usize,
        kv_dtype: Option<KvDType>,
        gpu_layers: Option<usize>,
        table_mib: Option<usize>,
        free_ram_mib: usize,
    ) -> Result<Layout> {
        Given { usable_mib, drafter_mib, kv_dtype, gpu_layers, table_mib, free_ram_mib, ..ROOMY }.choose()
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
        SHARED_MIB + LAYERS * LAYER_MIB + (WIDE_KV_MIB * 17).div_ceil(32).next_multiple_of(PIECE_MIB)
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

    fn given_planes() -> KvPlanes {
        let block_bytes = WIDE_KV_MIB * MIB / (2 * LAYERS * BLOCKS) * 17 / 32;
        KvPlanes { count: 2 * LAYERS, stride_bytes: block_bytes * BLOCKS, block_bytes }
    }

    fn gpu_bytes(layout: &Layout, blocks: usize, table_mib: usize, drafter_mib: usize) -> usize {
        let fixed = (SHARED_MIB + LAYERS * LAYER_MIB - table_mib) * MIB;
        fixed + layout.kv_planes.mapped_bytes(blocks) + drafter_bytes(drafter_mib, blocks)
    }

    fn assert_fills(layout: &Layout, usable_mib: usize, table_mib: usize, drafter_mib: usize) {
        let blocks = layout.kv_blocks;
        assert!((BLOCKS / 2..BLOCKS).contains(&blocks), "{blocks} blocks");
        assert_eq!((layout.split_plan.gpu_layers, layout.kv_planes.count), (LAYERS, 2 * LAYERS));
        assert_eq!(layout.kv_planes.stride_bytes, layout.kv_planes.block_bytes * BLOCKS, "room for every address");
        assert!(gpu_bytes(layout, blocks, table_mib, drafter_mib) <= usable_mib * MIB);
        assert!(gpu_bytes(layout, blocks + 1, table_mib, drafter_mib) > usable_mib * MIB, "{blocks} blocks leave room");
    }

    #[test]
    fn a_cache_shorter_than_the_context_keeps_every_layer_on_the_gpu() {
        let usable_mib = whole_narrow_mib() - 50;
        let given = Given { usable_mib, full_context: false, ..ROOMY };
        let layout = given.choose().expect("fits");
        assert_eq!(layout.kv_dtype, KvDType::Q8_0);
        assert_fills(&layout, usable_mib, 0, 0);

        let wide = Given { usable_mib: whole_model_mib() - 50, kv_dtype: Some(KvDType::F16), ..given };
        let layout = wide.choose().expect("fits");
        assert_eq!(layout.kv_dtype, KvDType::F16, "the user asked for 16 bits");
        assert_fills(&layout, wide.usable_mib, 0, 0);
    }

    #[test]
    fn a_short_cache_holds_the_most_tokens_that_main_memory_allows() {
        let usable_mib = whole_narrow_mib() - TABLE_MIB - 20;
        let given = Given { usable_mib, table_mib: Some(TABLE_MIB), full_context: false, ..ROOMY };
        let layout = given.choose().expect("fits");
        assert_eq!((layout.kv_dtype, layout.table_place), (KvDType::Q8_0, TablePlace::MainMemory));
        assert_fills(&layout, usable_mib, TABLE_MIB, 0);

        let free_ram_mib = MIN_FREE_HOST_RAM_FLOOR_BYTES / MIB + TABLE_MIB - 1;
        let layout = Given { free_ram_mib, ..given }.choose().expect("fits with the table on the GPU");
        assert_eq!((layout.kv_dtype, layout.table_place), (KvDType::Q8_0, TablePlace::Gpu));
        assert_fills(&layout, usable_mib, 0, 0);
    }

    #[test]
    fn a_context_that_fits_is_never_cut_short() {
        for usable_mib in [whole_model_mib(), whole_model_mib() - 1, whole_narrow_mib() + 1 - TABLE_MIB] {
            let given = Given { usable_mib, table_mib: Some(TABLE_MIB), ..ROOMY };
            let all = given.choose().expect("fits");
            let layout = Given { full_context: false, ..given }.choose().expect("fits");
            assert_eq!(layout.kv_blocks, BLOCKS, "{usable_mib} MiB");
            assert_eq!((layout.kv_dtype, layout.table_place), (all.kv_dtype, all.table_place), "{usable_mib} MiB");
        }
    }

    #[test]
    fn the_whole_context_is_kept_when_asked_for_or_when_less_than_half_of_it_fits() {
        let usable_mib = whole_narrow_mib() - 50;
        let short = Given { usable_mib, full_context: false, ..ROOMY };
        let planes = given_planes();
        let half_mib = SHARED_MIB + LAYERS * LAYER_MIB + planes.mapped_bytes(BLOCKS / 2) / MIB;
        let cases = [
            Given { full_context: true, ..short },
            Given { gpu_layers: Some(2), ..short },
            Given { usable_mib: half_mib - 1, ..short },
        ];
        for given in cases {
            let layout = given.choose().expect("fits as a split");
            assert_eq!(layout.kv_blocks, BLOCKS);
            assert!(layout.split_plan.is_hybrid());
        }
        assert!(Given { gpu_layers: Some(LAYERS), ..short }.choose().is_err());
        let just_half = Given { usable_mib: half_mib, ..short };
        assert!(!just_half.choose().expect("half fits").split_plan.is_hybrid());
    }

    #[test]
    fn a_drafter_shares_the_shorter_cache_and_is_refused_below_half_of_the_context() {
        let usable_mib = whole_narrow_mib() + DRAFTER_MIB - 50;
        let given = Given { usable_mib, drafter_mib: DRAFTER_MIB, full_context: false, ..ROOMY };
        let layout = given.choose().expect("both fit with a shorter cache");
        assert_eq!((layout.kv_dtype, layout.narrowed_by_drafter), (KvDType::Q8_0, true));
        assert_fills(&layout, usable_mib, 0, DRAFTER_MIB);

        let refused = |given: Given| given.choose().expect_err("must not fit").to_string();
        assert!(refused(Given { full_context: true, ..given }).contains("draft model 300 MiB"));
        assert!(refused(Given { usable_mib: 850, ..given }).contains("only 850 MiB"));
    }

    #[test]
    fn stream_slots_never_demote_a_gpu_layer_to_cpu() {
        let slot_weight = LAYER_MIB * MIB;
        let slot_plane = align_up(BLOCKS * CpuKvCache::block_byte_len(&config()), GPU_ALIGNMENT_BYTES).unwrap();
        let slot_bytes = StreamSlots::required_bytes(slot_weight, slot_plane).expect("slot bytes");
        let per_layer_total = LAYER_MIB * MIB + WIDE_KV_MIB * MIB / LAYERS;
        // Budget barely fits 2 GPU layers without stream slots; adding slots would demote to 1.
        let tight_usable_mib = SHARED_MIB + 2 * (per_layer_total / MIB);
        let tight = Given { usable_mib: tight_usable_mib, kv_dtype: Some(KvDType::F16), ..ROOMY }
            .choose()
            .expect("tight split");
        assert_eq!(tight.split_plan.gpu_layers, 2);
        assert_eq!(tight.stream_bytes, 0, "must not demote a GPU layer to fit StreamSlots");

        // When budget has room for StreamSlots on top of 2 GPU layers (capped at 2), slots are enabled.
        let roomy_split_mib = (SHARED_MIB * MIB + 2 * per_layer_total + slot_bytes).div_ceil(MIB);
        let roomy = Given { usable_mib: roomy_split_mib, kv_dtype: Some(KvDType::F16), gpu_layers: Some(2), ..ROOMY }
            .choose()
            .expect("roomy split");
        assert_eq!(roomy.split_plan.gpu_layers, 2);
        assert_eq!(roomy.stream_bytes, slot_bytes);
    }
}
