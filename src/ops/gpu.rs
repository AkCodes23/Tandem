use std::ffi::c_void;
use std::mem::offset_of;

use crate::cuda::graph::DeviceStepState;
use crate::cuda::{CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer, DevicePtr, LaunchConfig};
use crate::error::{Result, TandemError};
use crate::kv_cache::KvDType;
use crate::ops::{QK5_0, RopeLayout};
use crate::ops::packed::act_blocks_launch;
use crate::tensor::{DType, TensorView};

pub const OPS_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ops.ptx"));
pub const QUANT_GEMV_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quant_gemv.ptx"));
pub const ATTENTION_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attention.ptx"));
pub const FUSED_OPS_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fused_ops.ptx"));

const DEFAULT_BLOCK_SIZE: u32 = 256;
const MAX_BLOCK_THREADS: u32 = 1024;
const GREEDY_SPLIT_MAX_ROWS: u32 = 64;
const GREEDY_SPLIT_MAX_PARTS: u32 = 32;
const GREEDY_SPLIT_PARTIALS_U64: usize = 1024; // max(32 * 32, 64 * 16) = 8 KiB (zero extra VRAM)
const GREEDY_SPLIT_MIN_COLS: u32 = 16_384;
const GEMV_BLOCK_SIZE: u32 = 128; // 4 warps = 4 output rows per CTA
const GEMV_WARPS_PER_BLOCK: u32 = GEMV_BLOCK_SIZE / 32;
const DENSE_TILE_ROWS: u32 = 8;
const F16_BYTES: usize = 2;

/// Block tables for a batch of query rows. Row `r` uses table `row_table[r]`, and each table holds
/// `stride` entries.
#[derive(Debug, Clone, Copy)]
pub struct KvTables {
    tables: DevicePtr,
    row_table: DevicePtr,
    stride: u32,
    rows: u32,
    users: u32,
    reach: Reach,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    Near,
    Far,
    Mixed,
}

impl Reach {
    pub const NEAR_LEN: usize = 256;

    pub fn of(seq_lens: impl IntoIterator<Item = usize>) -> Self {
        let (near, far): (Vec<usize>, Vec<usize>) =
            seq_lens.into_iter().partition(|&len| len <= Self::NEAR_LEN);
        match (near.is_empty(), far.is_empty()) {
            (false, true) => Self::Near,
            (true, false) => Self::Far,
            _ => Self::Mixed,
        }
    }
}

impl KvTables {
    pub const MANY_USERS: u32 = 32;

    /// One row that uses the table at `table`.
    pub const fn single(table: DevicePtr) -> Self {
        Self { tables: table, row_table: DevicePtr(0), stride: 0, rows: 1, users: 1, reach: Reach::Mixed }
    }

    pub const fn batched(tables: DevicePtr, row_table: DevicePtr, stride: u32, rows: u32) -> Self {
        Self { tables, row_table, stride, rows, users: Self::MANY_USERS, reach: Reach::Mixed }
    }

    pub const fn with_one_sequence(self, one_sequence: bool) -> Self {
        self.with_users(if one_sequence { 1 } else { Self::MANY_USERS })
    }

    pub const fn with_users(self, users: u32) -> Self {
        Self { users, ..self }
    }

    const fn has_one_user(&self) -> bool {
        self.users == 1
    }

    pub const fn with_reach(self, reach: Reach) -> Self {
        Self { reach, ..self }
    }

    /// The `rows` rows starting at `first`.
    pub const fn slice_rows(self, first: u32, rows: u32) -> Self {
        let row_table = self.row_table.byte_add(first as usize * size_of::<u32>());
        Self { row_table, rows, ..self }
    }

    fn validate(&self, context: &'static str) -> Result<()> {
        ensure_non_null(context, "block_tables", self.tables)?;
        ensure_positive_u32(context, "rows", self.rows)?;
        if self.rows > 1 {
            ensure_non_null(context, "row_table", self.row_table)?;
            ensure_positive_u32(context, "table_stride", self.stride)?;
        }
        Ok(())
    }
}

/// Head sizes the attention kernels are compiled for. A smaller head runs on the next size up.
const ATTENTION_HEAD_DIMS: [i32; 3] = [64, 128, 256];
/// Each warp scores one 16-slot KV block at a time. One sequence leaves the GPU mostly idle, so it
/// gets more warps. Many sequences fill the GPU, and smaller blocks then finish sooner. The warp
/// count changes rounding, so a lone sequence keeps one size however many of its rows run together.
const ATTENTION_ONE_SEQUENCE_BLOCK: u32 = 256;
const ATTENTION_BATCH_BLOCK: u32 = 128;

/// The single-row attention kernel for one KV format, compiled once per head size.
struct PagedGqaRow {
    by_head_dim: [CudaFunction; ATTENTION_HEAD_DIMS.len()],
    head_dim_multiple: i32,
}

impl PagedGqaRow {
    fn new(module: &CudaModule, format: &str, head_dim_multiple: i32) -> Result<Self> {
        let load = |dim: i32| module.function(&format!("paged_gqa_row_{format}_d{dim}"));
        let [d64, d128, d256] = ATTENTION_HEAD_DIMS;
        Ok(Self { by_head_dim: [load(d64)?, load(d128)?, load(d256)?], head_dim_multiple })
    }

    fn for_heads(&self, num_q_heads: i32, num_kv_heads: i32, head_dim: i32) -> Result<&CudaFunction> {
        let is_supported =
            num_q_heads > 0 && num_kv_heads > 0 && head_dim > 0 && head_dim % self.head_dim_multiple == 0;
        let size = ATTENTION_HEAD_DIMS.iter().position(|&max| head_dim <= max);
        match size {
            Some(size) if is_supported => Ok(&self.by_head_dim[size]),
            _ => Err(TandemError::invalid_input(
                "AttentionOps::paged_gqa_decode",
                format!(
                    "{num_q_heads} query heads, {num_kv_heads} KV heads, head_dim {head_dim}: \
                     head_dim must be a multiple of {} up to 256",
                    self.head_dim_multiple
                ),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        stream: &CudaStream,
        q: DevicePtr,
        k_cache: DevicePtr,
        v_cache: DevicePtr,
        tables: KvTables,
        seq_len_ptr: DevicePtr,
        out: DevicePtr,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        let function = self.for_heads(num_q_heads, num_kv_heads, head_dim)?;
        let mut q_r = q.as_raw();
        let mut kc_r = k_cache.as_raw();
        let mut vc_r = v_cache.as_raw();
        let mut bt_r = tables.tables.as_raw();
        let mut rt_r = tables.row_table.as_raw();
        let mut stride = tables.stride;
        let mut sl_r = seq_len_ptr.as_raw();
        let mut out_r = out.as_raw();
        let mut nq = num_q_heads;
        let mut nkv = num_kv_heads;
        let mut hd = head_dim;
        let mut sc = scale;
        let mut cap = softcap;
        let mut params: [*mut c_void; 13] = [
            ptr_arg(&mut q_r),
            ptr_arg(&mut kc_r),
            ptr_arg(&mut vc_r),
            ptr_arg(&mut bt_r),
            ptr_arg(&mut rt_r),
            ptr_arg(&mut stride),
            ptr_arg(&mut sl_r),
            ptr_arg(&mut out_r),
            ptr_arg(&mut nq),
            ptr_arg(&mut nkv),
            ptr_arg(&mut hd),
            ptr_arg(&mut sc),
            ptr_arg(&mut cap),
        ];
        let cfg = LaunchConfig {
            grid: [num_q_heads as u32, tables.rows, 1],
            block: [if tables.has_one_user() { ATTENTION_ONE_SEQUENCE_BLOCK } else { ATTENTION_BATCH_BLOCK }, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match TANDEM_PAGED_GQA_ROW in kernels/attention.cu.
        unsafe { function.launch(stream, cfg, &mut params) }
    }
}

const SPLIT_HEAD_DIMS: [i32; 2] = [64, 128];
const SPLIT_BLOCK_SIZE: u32 = 128;
const SPLIT_TILE_VECTORS: u32 = 16;
const SPLIT_TARGET_BLOCKS: u32 = 40;
const SPLIT_MAX_BLOCKS: u32 = 640;
const SPLIT_COUNTER_WORDS: usize = 1024;
const SPLIT_PARTIAL_BYTES: usize = 32 * (128 / 8 + 1) * 4 * size_of::<f32>();
const SPLIT_PARTIALS_BYTES: usize =
    SPLIT_COUNTER_WORDS * size_of::<u32>() + SPLIT_MAX_BLOCKS as usize * SPLIT_PARTIAL_BYTES;

struct PagedGqaSplit {
    functions: [CudaFunction; SPLIT_HEAD_DIMS.len()],
    max_parts: u32,
}

#[derive(Debug, Clone, Copy)]
struct SplitCall {
    q: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    tables: KvTables,
    seq_len_ptr: DevicePtr,
    out: DevicePtr,
    partials: DevicePtr,
    num_q_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl SplitCall {
    fn vectors_per_row(&self) -> u32 {
        (self.num_q_heads / self.num_kv_heads) as u32
    }

    fn tile_rows(&self) -> u32 {
        if self.tables.has_one_user() { SPLIT_TILE_VECTORS / self.vectors_per_row() } else { 1 }
    }

    fn slice_rows(self, first: u32, rows: u32) -> Self {
        let values = first as usize * (self.num_q_heads * self.head_dim) as usize;
        Self {
            q: self.q.byte_add(values * F16_BYTES),
            out: self.out.byte_add(values * F16_BYTES),
            seq_len_ptr: self.seq_len_ptr.byte_add(first as usize * size_of::<u32>()),
            tables: self.tables.slice_rows(first, rows),
            ..self
        }
    }
}

impl PagedGqaSplit {
    fn new(module: &CudaModule, kv_dtype: KvDType) -> Result<Self> {
        let (format, max_parts) = match kv_dtype {
            KvDType::F16 => ("f16", 10),
            KvDType::Q8_0 => ("q8_0", 20),
        };
        let load = |dim: i32| module.function(&format!("paged_gqa_split_{format}_d{dim}"));
        Ok(Self { functions: [load(SPLIT_HEAD_DIMS[0])?, load(SPLIT_HEAD_DIMS[1])?], max_parts })
    }

    fn supports(num_q_heads: i32, num_kv_heads: i32, head_dim: i32) -> bool {
        head_dim <= SPLIT_HEAD_DIMS[1]
            && num_q_heads % num_kv_heads == 0
            && num_q_heads / num_kv_heads <= SPLIT_TILE_VECTORS as i32
            && num_kv_heads as u32 <= SPLIT_TARGET_BLOCKS
    }

    fn launch(&self, stream: &CudaStream, call: SplitCall) -> Result<()> {
        let reach = call.tables.reach;
        if reach != Reach::Far {
            self.launch_parts(stream, call, 1, 0, Reach::NEAR_LEN as u32)?;
        }
        if reach != Reach::Near {
            let blocks_per_part = call.tables.users * call.num_kv_heads as u32;
            let parts = (SPLIT_TARGET_BLOCKS / blocks_per_part).clamp(1, self.max_parts);
            self.launch_parts(stream, call, parts, Reach::NEAR_LEN as u32, i32::MAX as u32)?;
        }
        Ok(())
    }

    fn launch_parts(
        &self,
        stream: &CudaStream,
        call: SplitCall,
        parts: u32,
        longer_than: u32,
        up_to: u32,
    ) -> Result<()> {
        let tiles = (SPLIT_MAX_BLOCKS / (parts * call.num_kv_heads as u32)).max(1);
        let chunk = tiles * call.tile_rows();
        for first in (0..call.tables.rows).step_by(chunk as usize) {
            let rows = chunk.min(call.tables.rows - first);
            self.launch_chunk(stream, call.slice_rows(first, rows), parts, longer_than, up_to)?;
        }
        Ok(())
    }

    fn launch_chunk(
        &self,
        stream: &CudaStream,
        call: SplitCall,
        parts: u32,
        longer_than: u32,
        up_to: u32,
    ) -> Result<()> {
        let SplitCall { mut num_q_heads, mut num_kv_heads, mut head_dim, mut scale, tables, .. } = call;
        let [mut q, mut k, mut v, mut table, mut row_table, mut lens, mut out, mut partials] = [
            call.q, call.k_cache, call.v_cache, tables.tables, tables.row_table, call.seq_len_ptr, call.out,
            call.partials,
        ]
        .map(|ptr| ptr.as_raw());
        let mut stride = tables.stride;
        let [mut rows, mut tile_rows, mut longer_than, mut up_to] =
            [tables.rows, call.tile_rows(), longer_than, up_to].map(|n| n as i32);
        let mut params: [*mut c_void; 17] = [
            ptr_arg(&mut q),
            ptr_arg(&mut k),
            ptr_arg(&mut v),
            ptr_arg(&mut table),
            ptr_arg(&mut row_table),
            ptr_arg(&mut stride),
            ptr_arg(&mut lens),
            ptr_arg(&mut out),
            ptr_arg(&mut num_q_heads),
            ptr_arg(&mut num_kv_heads),
            ptr_arg(&mut head_dim),
            ptr_arg(&mut scale),
            ptr_arg(&mut partials),
            ptr_arg(&mut rows),
            ptr_arg(&mut tile_rows),
            ptr_arg(&mut longer_than),
            ptr_arg(&mut up_to),
        ];
        let cfg = LaunchConfig {
            grid: [parts, tables.rows.div_ceil(call.tile_rows()) * call.num_kv_heads as u32, 1],
            block: [SPLIT_BLOCK_SIZE, 1, 1],
            shared_mem_bytes: 0,
        };
        let function = &self.functions[usize::from(call.head_dim > SPLIT_HEAD_DIMS[0])];
        // SAFETY: Parameter order and types match TANDEM_PAGED_GQA_SPLIT in kernels/attention.cu.
        unsafe { function.launch(stream, cfg, &mut params) }
    }
}

/// Rows of a batch that share a block table, in the layout `kernels/attention.cu` reads.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionTile {
    pub first_row: u32,
    /// At most `MAX_ROWS`.
    pub rows: u32,
    pub table: u32,
    /// Longest sequence length among the tile's rows.
    pub max_len: u32,
}

impl AttentionTile {
    pub const MAX_ROWS: usize = 64;
    pub const WORDS: usize = 4;

    pub const fn words(&self) -> [u32; Self::WORDS] {
        [self.first_row, self.rows, self.table, self.max_len]
    }
}

/// Head sizes the tile kernels are compiled for. Larger heads would not fit in shared memory.
const TILE_HEAD_DIMS: [i32; 2] = [64, 128];
const TILE_BLOCK_SIZE: u32 = 128; // 4 warps with 16 rows each

pub struct AttentionOps {
    _module: CudaModule,
    fn_kv_cache_write_f16: CudaFunction,
    row_f16: PagedGqaRow,
    tile_f16: [CudaFunction; TILE_HEAD_DIMS.len()],
    fn_kv_cache_write_q8_0: CudaFunction,
    row_q8_0: PagedGqaRow,
    tile_q8_0: [CudaFunction; TILE_HEAD_DIMS.len()],
    split_f16: PagedGqaSplit,
    split_q8_0: PagedGqaSplit,
    partials: DeviceBuffer,
}

impl AttentionOps {
    pub const DEVICE_BYTES: usize = SPLIT_PARTIALS_BYTES;

    pub fn new(ctx: &CudaContext) -> Result<Self> {
        let module = ctx.load_ptx(ATTENTION_PTX)?;
        let fn_kv_cache_write_f16 = module.function("kv_cache_write_f16")?;
        let row_f16 = PagedGqaRow::new(&module, "f16", 16)?;
        let tile_f16 =
            [module.function("paged_gqa_tile_f16_d64")?, module.function("paged_gqa_tile_f16_d128")?];
        let fn_kv_cache_write_q8_0 = module.function("kv_cache_write_q8_0")?;
        let row_q8_0 = PagedGqaRow::new(&module, "q8_0", 32)?;
        let tile_q8_0 =
            [module.function("paged_gqa_tile_q8_0_d64")?, module.function("paged_gqa_tile_q8_0_d128")?];
        let split_f16 = PagedGqaSplit::new(&module, KvDType::F16)?;
        let split_q8_0 = PagedGqaSplit::new(&module, KvDType::Q8_0)?;
        let mut partials = ctx.alloc(SPLIT_PARTIALS_BYTES)?;
        partials.memset_u8(0)?;
        Ok(Self {
            _module: module,
            split_f16,
            split_q8_0,
            partials,
            fn_kv_cache_write_f16,
            row_f16,
            tile_f16,
            fn_kv_cache_write_q8_0,
            row_q8_0,
            tile_q8_0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write_f16(
        &self,
        stream: &CudaStream,
        k_in: DevicePtr,
        v_in: DevicePtr,
        k_cache: DevicePtr,
        v_cache: DevicePtr,
        block_table: DevicePtr,
        pos_ptr: DevicePtr,
        num_kv_heads: i32,
        head_dim: i32,
    ) -> Result<()> {
        ensure_non_null("AttentionOps::kv_cache_write_f16", "k_in", k_in)?;
        ensure_non_null("AttentionOps::kv_cache_write_f16", "v_in", v_in)?;
        ensure_non_null("AttentionOps::kv_cache_write_f16", "k_cache", k_cache)?;
        ensure_non_null("AttentionOps::kv_cache_write_f16", "v_cache", v_cache)?;
        ensure_non_null("AttentionOps::kv_cache_write_f16", "block_table", block_table)?;
        ensure_non_null("AttentionOps::kv_cache_write_f16", "pos_ptr", pos_ptr)?;
        if num_kv_heads <= 0 || head_dim <= 0 {
            return Err(TandemError::invalid_input(
                "AttentionOps::kv_cache_write_f16",
                "num_kv_heads and head_dim must be positive",
            ));
        }
        let mut k_in_r = k_in.as_raw();
        let mut v_in_r = v_in.as_raw();
        let mut k_cache_r = k_cache.as_raw();
        let mut v_cache_r = v_cache.as_raw();
        let mut bt_r = block_table.as_raw();
        let mut pos_r = pos_ptr.as_raw();
        let mut nkv = num_kv_heads;
        let mut hd = head_dim;
        let mut params: [*mut c_void; 8] = [
            ptr_arg(&mut k_in_r),
            ptr_arg(&mut v_in_r),
            ptr_arg(&mut k_cache_r),
            ptr_arg(&mut v_cache_r),
            ptr_arg(&mut bt_r),
            ptr_arg(&mut pos_r),
            ptr_arg(&mut nkv),
            ptr_arg(&mut hd),
        ];
        let total = (num_kv_heads as usize) * (head_dim as usize);
        let cfg = LaunchConfig::linear_1d(total, DEFAULT_BLOCK_SIZE)?;
        // SAFETY: Parameter order and types match kv_cache_write_f16 in kernels/attention.cu.
        unsafe { self.fn_kv_cache_write_f16.launch(stream, cfg, &mut params) }
    }

    /// Fails if no kernel can run the model's attention heads.
    pub fn check_heads(
        &self,
        kv_dtype: KvDType,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let row = match kv_dtype {
            KvDType::F16 => &self.row_f16,
            KvDType::Q8_0 => &self.row_q8_0,
        };
        let [heads, kv_heads, head_dim] = [num_heads, num_kv_heads, head_dim].map(|n| n as i32);
        row.for_heads(heads, kv_heads, head_dim).map(|_| ())
    }

    /// Whether `paged_gqa_tiles` can run heads of this size.
    pub const fn supports_tiles(head_dim: usize) -> bool {
        head_dim <= TILE_HEAD_DIMS[TILE_HEAD_DIMS.len() - 1] as usize
    }

    /// Attention for `tile_count` tiles. Row `r` of the batch reads its length from
    /// `seq_len_ptr[r]`.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_tiles(
        &self,
        stream: &CudaStream,
        kv_dtype: KvDType,
        q: DevicePtr,
        k_cache: DevicePtr,
        v_cache: DevicePtr,
        tables: KvTables,
        tiles: DevicePtr,
        tile_count: u32,
        seq_len_ptr: DevicePtr,
        out: DevicePtr,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> Result<()> {
        const CONTEXT: &str = "AttentionOps::paged_gqa_tiles";
        let pointers = [
            ("q", q),
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("tiles", tiles),
            ("seq_len_ptr", seq_len_ptr),
            ("out", out),
        ];
        pointers.into_iter().try_for_each(|(name, ptr)| ensure_non_null(CONTEXT, name, ptr))?;
        tables.validate(CONTEXT)?;
        ensure_positive_u32(CONTEXT, "tile_count", tile_count)?;
        let (row, functions) = match kv_dtype {
            KvDType::F16 => (&self.row_f16, &self.tile_f16),
            KvDType::Q8_0 => (&self.row_q8_0, &self.tile_q8_0),
        };
        row.for_heads(num_q_heads, num_kv_heads, head_dim)?;
        let size = TILE_HEAD_DIMS.iter().position(|&max| head_dim <= max).ok_or_else(|| {
            TandemError::invalid_input(CONTEXT, format!("head_dim {head_dim} is too large for a tile"))
        })?;

        let mut q_r = q.as_raw();
        let mut kc_r = k_cache.as_raw();
        let mut vc_r = v_cache.as_raw();
        let mut bt_r = tables.tables.as_raw();
        let mut tiles_r = tiles.as_raw();
        let mut stride = tables.stride;
        let mut sl_r = seq_len_ptr.as_raw();
        let mut out_r = out.as_raw();
        let mut nq = num_q_heads;
        let mut nkv = num_kv_heads;
        let mut hd = head_dim;
        let mut sc = scale;
        let mut params: [*mut c_void; 12] = [
            ptr_arg(&mut q_r),
            ptr_arg(&mut kc_r),
            ptr_arg(&mut vc_r),
            ptr_arg(&mut bt_r),
            ptr_arg(&mut tiles_r),
            ptr_arg(&mut stride),
            ptr_arg(&mut sl_r),
            ptr_arg(&mut out_r),
            ptr_arg(&mut nq),
            ptr_arg(&mut nkv),
            ptr_arg(&mut hd),
            ptr_arg(&mut sc),
        ];
        let cfg = LaunchConfig {
            grid: [num_q_heads as u32, tile_count, 1],
            block: [TILE_BLOCK_SIZE, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match TANDEM_PAGED_GQA_TILE in kernels/attention.cu.
        unsafe { functions[size].launch(stream, cfg, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode(
        &self,
        row: &PagedGqaRow,
        split: &PagedGqaSplit,
        stream: &CudaStream,
        q: DevicePtr,
        k_cache: DevicePtr,
        v_cache: DevicePtr,
        tables: KvTables,
        seq_len_ptr: DevicePtr,
        out: DevicePtr,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        const CONTEXT: &str = "AttentionOps::paged_gqa_decode";
        let pointers =
            [("q", q), ("k_cache", k_cache), ("v_cache", v_cache), ("seq_len_ptr", seq_len_ptr), ("out", out)];
        pointers.into_iter().try_for_each(|(name, ptr)| ensure_non_null(CONTEXT, name, ptr))?;
        tables.validate(CONTEXT)?;
        row.for_heads(num_q_heads, num_kv_heads, head_dim)?;
        if softcap != 0.0 || !PagedGqaSplit::supports(num_q_heads, num_kv_heads, head_dim) {
            return row.launch(
                stream, q, k_cache, v_cache, tables, seq_len_ptr, out, num_q_heads, num_kv_heads,
                head_dim, scale, softcap,
            );
        }
        let partials = self.partials.ptr();
        split.launch(
            stream,
            SplitCall {
                q, k_cache, v_cache, tables, seq_len_ptr, out, partials, num_q_heads, num_kv_heads, head_dim,
                scale,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_decode_f16(
        &self,
        stream: &CudaStream,
        q: DevicePtr,
        k_cache: DevicePtr,
        v_cache: DevicePtr,
        tables: KvTables,
        seq_len_ptr: DevicePtr,
        out: DevicePtr,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        self.decode(
            &self.row_f16, &self.split_f16, stream, q, k_cache, v_cache, tables, seq_len_ptr, out,
            num_q_heads, num_kv_heads, head_dim, scale, softcap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write_q8_0(
        &self,
        stream: &CudaStream,
        k_in_f32: DevicePtr,
        v_in_f32: DevicePtr,
        k_cache: DevicePtr,
        v_cache: DevicePtr,
        tables: KvTables,
        pos_ptr: DevicePtr,
        num_kv_heads: i32,
        head_dim: i32,
    ) -> Result<()> {
        ensure_non_null("AttentionOps::kv_cache_write_q8_0", "k_in_f32", k_in_f32)?;
        ensure_non_null("AttentionOps::kv_cache_write_q8_0", "v_in_f32", v_in_f32)?;
        ensure_non_null("AttentionOps::kv_cache_write_q8_0", "k_cache", k_cache)?;
        ensure_non_null("AttentionOps::kv_cache_write_q8_0", "v_cache", v_cache)?;
        tables.validate("AttentionOps::kv_cache_write_q8_0")?;
        ensure_non_null("AttentionOps::kv_cache_write_q8_0", "pos_ptr", pos_ptr)?;
        if num_kv_heads <= 0 || head_dim <= 0 || head_dim % 32 != 0 {
            return Err(TandemError::invalid_input(
                "AttentionOps::kv_cache_write_q8_0",
                "num_kv_heads must be positive and head_dim must be a positive multiple of 32",
            ));
        }
        let mut k_in_r = k_in_f32.as_raw();
        let mut v_in_r = v_in_f32.as_raw();
        let mut k_cache_r = k_cache.as_raw();
        let mut v_cache_r = v_cache.as_raw();
        let mut bt_r = tables.tables.as_raw();
        let mut rt_r = tables.row_table.as_raw();
        let mut stride = tables.stride;
        let mut pos_r = pos_ptr.as_raw();
        let mut nkv = num_kv_heads;
        let mut hd = head_dim;
        let mut params: [*mut c_void; 10] = [
            ptr_arg(&mut k_in_r),
            ptr_arg(&mut v_in_r),
            ptr_arg(&mut k_cache_r),
            ptr_arg(&mut v_cache_r),
            ptr_arg(&mut bt_r),
            ptr_arg(&mut rt_r),
            ptr_arg(&mut stride),
            ptr_arg(&mut pos_r),
            ptr_arg(&mut nkv),
            ptr_arg(&mut hd),
        ];
        let total_warps = (num_kv_heads as u32) * ((head_dim as u32) / 32);
        let warps_per_cta = DEFAULT_BLOCK_SIZE / 32;
        let grid_x = total_warps.div_ceil(warps_per_cta).max(1);
        let cfg = LaunchConfig {
            grid: [grid_x, tables.rows, 1],
            block: [DEFAULT_BLOCK_SIZE, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match kv_cache_write_q8_0 in kernels/attention.cu.
        unsafe { self.fn_kv_cache_write_q8_0.launch(stream, cfg, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_decode_q8_0(
        &self,
        stream: &CudaStream,
        q: DevicePtr,
        k_cache: DevicePtr,
        v_cache: DevicePtr,
        tables: KvTables,
        seq_len_ptr: DevicePtr,
        out: DevicePtr,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        self.decode(
            &self.row_q8_0, &self.split_q8_0, stream, q, k_cache, v_cache, tables, seq_len_ptr, out,
            num_q_heads, num_kv_heads, head_dim, scale, softcap,
        )
    }
}

pub struct FusedOps {
    _module: CudaModule,
    fn_fused_add_rmsnorm_f32: CudaFunction,
    fn_fused_add_rmsnorm_acts: CudaFunction,
    fn_fused_rmsnorm_acts: CudaFunction,
    fn_fused_swiglu_acts: CudaFunction,
    fn_fused_swiglu_f32: CudaFunction,
    fn_fused_heads_to_f16_cache: CudaFunction,
    fn_fused_heads_to_f32: CudaFunction,
}

impl FusedOps {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        let module = ctx.load_ptx(FUSED_OPS_PTX)?;
        let fn_fused_add_rmsnorm_f32 = module.function("fused_add_rmsnorm_f32")?;
        let fn_fused_add_rmsnorm_acts = module.function("fused_add_rmsnorm_acts")?;
        let fn_fused_rmsnorm_acts = module.function("fused_rmsnorm_acts")?;
        let fn_fused_swiglu_acts = module.function("fused_swiglu_acts")?;
        let fn_fused_swiglu_f32 = module.function("fused_swiglu_f32")?;
        let fn_fused_heads_to_f16_cache = module.function("fused_heads_to_f16_cache")?;
        let fn_fused_heads_to_f32 = module.function("fused_heads_to_f32")?;
        Ok(Self {
            _module: module,
            fn_fused_add_rmsnorm_f32,
            fn_fused_add_rmsnorm_acts,
            fn_fused_rmsnorm_acts,
            fn_fused_swiglu_acts,
            fn_fused_swiglu_f32,
            fn_fused_heads_to_f16_cache,
            fn_fused_heads_to_f32,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_add_rmsnorm_f32(
        &self,
        stream: &CudaStream,
        x: DevicePtr,
        residual: DevicePtr,
        weight_f32: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        self.launch_add_rmsnorm(
            "FusedOps::fused_add_rmsnorm_f32",
            &self.fn_fused_add_rmsnorm_f32,
            stream,
            x,
            residual,
            weight_f32,
            out,
            rows,
            cols,
            eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_add_rmsnorm_acts(
        &self,
        stream: &CudaStream,
        x: DevicePtr,
        residual: DevicePtr,
        weight_f32: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        self.launch_add_rmsnorm(
            "FusedOps::fused_add_rmsnorm_acts",
            &self.fn_fused_add_rmsnorm_acts,
            stream,
            x,
            residual,
            weight_f32,
            out,
            rows,
            cols,
            eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_add_rmsnorm(
        &self,
        context: &'static str,
        function: &CudaFunction,
        stream: &CudaStream,
        x: DevicePtr,
        residual: DevicePtr,
        weight_f32: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        validate_rmsnorm(context, x, weight_f32, out, rows, cols, eps)?;
        ensure_non_null(context, "residual", residual)?;
        let mut x_r = x.as_raw();
        let mut res_r = residual.as_raw();
        let mut w_r = weight_f32.as_raw();
        let mut out_r = out.as_raw();
        let mut rows_a = rows;
        let mut cols_a = cols;
        let mut eps_a = eps;
        let mut params: [*mut c_void; 7] = [
            ptr_arg(&mut x_r),
            ptr_arg(&mut res_r),
            ptr_arg(&mut w_r),
            ptr_arg(&mut out_r),
            ptr_arg(&mut rows_a),
            ptr_arg(&mut cols_a),
            ptr_arg(&mut eps_a),
        ];
        let cfg = LaunchConfig {
            grid: [rows, 1, 1],
            block: [norm_threads(cols), 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match fused_add_rmsnorm_f32 and fused_add_rmsnorm_acts
        // in kernels/fused_ops.cu.
        unsafe { function.launch(stream, cfg, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_acts(
        &self,
        stream: &CudaStream,
        x: DevicePtr,
        weight_f32: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        validate_rmsnorm("FusedOps::fused_rmsnorm_acts", x, weight_f32, out, rows, cols, eps)?;
        let (mut x, mut w, mut out) = (x.as_raw(), weight_f32.as_raw(), out.as_raw());
        let (mut rows_a, mut cols_a, mut eps_a) = (rows, cols, eps);
        let mut params: [*mut c_void; 6] = [
            ptr_arg(&mut x),
            ptr_arg(&mut w),
            ptr_arg(&mut out),
            ptr_arg(&mut rows_a),
            ptr_arg(&mut cols_a),
            ptr_arg(&mut eps_a),
        ];
        let cfg = LaunchConfig {
            grid: [rows, 1, 1],
            block: [norm_threads(cols), 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match fused_rmsnorm_acts in kernels/fused_ops.cu.
        unsafe { self.fn_fused_rmsnorm_acts.launch(stream, cfg, &mut params) }
    }

    pub fn fused_swiglu_acts(
        &self,
        stream: &CudaStream,
        gate_up: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        const CONTEXT: &str = "FusedOps::fused_swiglu_acts";
        ensure_non_null(CONTEXT, "gate_up", gate_up)?;
        ensure_non_null(CONTEXT, "out", out)?;
        let cfg = act_blocks_launch(CONTEXT, rows, cols)?;
        let (mut gate_up, mut out) = (gate_up.as_raw(), out.as_raw());
        let (mut rows_a, mut cols_a) = (rows, cols);
        let mut params: [*mut c_void; 4] =
            [ptr_arg(&mut gate_up), ptr_arg(&mut out), ptr_arg(&mut rows_a), ptr_arg(&mut cols_a)];
        // SAFETY: Parameter order and types match fused_swiglu_acts in kernels/fused_ops.cu.
        unsafe { self.fn_fused_swiglu_acts.launch(stream, cfg, &mut params) }
    }

    pub fn fused_swiglu_f32(
        &self,
        stream: &CudaStream,
        gate_up: DevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        const CONTEXT: &str = "FusedOps::fused_swiglu_f32";
        ensure_non_null(CONTEXT, "gate_up", gate_up)?;
        ensure_positive_u32(CONTEXT, "rows", rows)?;
        ensure_positive_u32(CONTEXT, "cols", cols)?;
        let cfg = with_rows(LaunchConfig::linear_1d(cols as usize, DEFAULT_BLOCK_SIZE)?, rows);
        let (mut gate_up, mut rows_a, mut cols_a) = (gate_up.as_raw(), rows, cols);
        let mut params: [*mut c_void; 3] =
            [ptr_arg(&mut gate_up), ptr_arg(&mut rows_a), ptr_arg(&mut cols_a)];
        // SAFETY: Parameter order and types match fused_swiglu_f32 in kernels/fused_ops.cu.
        unsafe { self.fn_fused_swiglu_f32.launch(stream, cfg, &mut params) }
    }

    pub fn fused_heads(&self, stream: &CudaStream, heads: &HeadProjection) -> Result<()> {
        const CONTEXT: &str = "FusedOps::fused_heads";
        let HeadProjection { shape, tables, rope, .. } = *heads;
        validate_rope(
            CONTEXT, heads.heads, heads.heads, heads.positions, 1, shape.num_q_heads,
            shape.num_kv_heads, shape.head_dim, rope.theta,
        )?;
        ensure_non_null(CONTEXT, "q_out", heads.q_out)?;
        ensure_positive_u32(CONTEXT, "rows", tables.rows)?;
        if !heads.eps.is_finite() || heads.eps <= 0.0 {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("eps must be finite and positive, got {}", heads.eps),
            ));
        }
        let (function, k_out, v_out, spread_bytes) = match heads.kv_out {
            HeadKvOut::CacheF16 { k_cache, v_cache } => {
                tables.validate(CONTEXT)?;
                (&self.fn_fused_heads_to_f16_cache, k_cache, v_cache, 0)
            }
            HeadKvOut::RowsF32 { k, v } => {
                (&self.fn_fused_heads_to_f32, k, v, shape.head_dim * size_of::<f32>() as u32)
            }
        };
        if shape.num_kv_heads > 0 {
            ensure_non_null(CONTEXT, "k_out", k_out)?;
            ensure_non_null(CONTEXT, "v_out", v_out)?;
        }
        let raw = |ptr: Option<DevicePtr>| ptr.map_or(0, DevicePtr::as_raw);
        let (mut x, mut bias) = (heads.heads.as_raw(), raw(heads.bias));
        let (mut q_norm, mut k_norm) = (raw(heads.q_norm), raw(heads.k_norm));
        let (mut q_out, mut k_out, mut v_out) = (heads.q_out.as_raw(), k_out.as_raw(), v_out.as_raw());
        let (mut block_tables, mut row_table) = (tables.tables.as_raw(), tables.row_table.as_raw());
        let (mut table_stride, mut positions) = (tables.stride, heads.positions.as_raw());
        let (mut num_q, mut num_kv, mut head_dim) =
            (shape.num_q_heads, shape.num_kv_heads, shape.head_dim);
        let (mut theta, mut interleaved, mut eps) = (rope.theta, rope.layout.as_flag(), heads.eps);
        let mut params: [*mut c_void; 17] = [
            ptr_arg(&mut x),
            ptr_arg(&mut bias),
            ptr_arg(&mut q_norm),
            ptr_arg(&mut k_norm),
            ptr_arg(&mut q_out),
            ptr_arg(&mut k_out),
            ptr_arg(&mut v_out),
            ptr_arg(&mut block_tables),
            ptr_arg(&mut row_table),
            ptr_arg(&mut table_stride),
            ptr_arg(&mut positions),
            ptr_arg(&mut num_q),
            ptr_arg(&mut num_kv),
            ptr_arg(&mut head_dim),
            ptr_arg(&mut theta),
            ptr_arg(&mut interleaved),
            ptr_arg(&mut eps),
        ];
        let cfg = LaunchConfig {
            grid: [shape.num_q_heads + shape.num_kv_heads, tables.rows, 1],
            block: [(shape.head_dim / 2).next_multiple_of(32).clamp(32, DEFAULT_BLOCK_SIZE), 1, 1],
            shared_mem_bytes: spread_bytes,
        };
        // SAFETY: Parameter order and types match both FUSED_HEADS kernels in kernels/fused_ops.cu.
        unsafe { function.launch(stream, cfg, &mut params) }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HeadShape {
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Rope {
    pub theta: f32,
    pub layout: RopeLayout,
}

#[derive(Debug, Clone, Copy)]
pub enum HeadKvOut {
    CacheF16 { k_cache: DevicePtr, v_cache: DevicePtr },
    RowsF32 { k: DevicePtr, v: DevicePtr },
}

#[derive(Debug, Clone, Copy)]
pub struct HeadProjection {
    pub heads: DevicePtr,
    pub bias: Option<DevicePtr>,
    pub q_norm: Option<DevicePtr>,
    pub k_norm: Option<DevicePtr>,
    pub eps: f32,
    pub q_out: DevicePtr,
    pub kv_out: HeadKvOut,
    pub tables: KvTables,
    pub positions: DevicePtr,
    pub shape: HeadShape,
    pub rope: Rope,
}

#[derive(Debug, Clone, Copy)]
pub struct RowBuffer {
    pub ptr: DevicePtr,
    pub stride: u32,
}

impl RowBuffer {
    pub const fn packed(ptr: DevicePtr, cols: u32) -> Self {
        Self { ptr, stride: cols }
    }

    pub(super) fn validate(self, context: &'static str, name: &'static str, cols: u32) -> Result<()> {
        ensure_non_null(context, name, self.ptr)?;
        if self.stride < cols {
            return Err(TandemError::invalid_input(
                context,
                format!("{name} has a stride of {} for rows of {cols} values", self.stride),
            ));
        }
        Ok(())
    }
}

pub struct GpuOps {
    _ops_module: CudaModule,
    _quant_module: CudaModule,
    fn_rmsnorm_f32_f16: CudaFunction,
    fn_rmsnorm_f32: CudaFunction,
    fn_rope_neox_f32: CudaFunction,
    fn_swiglu_f32: CudaFunction,
    fn_greedy_tokens_f32: CudaFunction,
    fn_greedy_tokens_stage1_f32: CudaFunction,
    fn_greedy_tokens_stage2_u64: CudaFunction,
    greedy_partials: DeviceBuffer,
    fn_softmax_rows_f32: CudaFunction,
    fn_add_residual_f32: CudaFunction,
    fn_f32_to_f16_vec: CudaFunction,
    fn_f16_to_f32_vec: CudaFunction,
    fn_embed_lookup_f32: CudaFunction,
    fn_embed_lookup_f16: CudaFunction,
    fn_gemv_f16_f32: CudaFunction,
    fn_gemm_f16_f32: CudaFunction,
    fn_dequant_q5_0_to_f16: CudaFunction,
}

impl GpuOps {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        Self::from_ptx(ctx, OPS_PTX, QUANT_GEMV_PTX)
    }

    pub fn from_ptx(ctx: &CudaContext, ops_ptx: &[u8], quant_gemv_ptx: &[u8]) -> Result<Self> {
        let ops_module = ctx.load_ptx(ops_ptx)?;
        let quant_module = ctx.load_ptx(quant_gemv_ptx)?;

        let fn_rmsnorm_f32_f16 = ops_module.function("rmsnorm_f32_f16")?;
        let fn_rmsnorm_f32 = ops_module.function("rmsnorm_f32")?;
        let fn_rope_neox_f32 = ops_module.function("rope_neox_f32")?;
        let fn_swiglu_f32 = ops_module.function("swiglu_f32")?;
        let fn_greedy_tokens_f32 = ops_module.function("greedy_tokens_f32")?;
        let fn_greedy_tokens_stage1_f32 = ops_module.function("greedy_tokens_stage1_f32")?;
        let fn_greedy_tokens_stage2_u64 = ops_module.function("greedy_tokens_stage2_u64")?;
        let greedy_partials_bytes = GREEDY_SPLIT_PARTIALS_U64 * size_of::<u64>();
        let greedy_partials = ctx.alloc(greedy_partials_bytes)?;
        let fn_softmax_rows_f32 = ops_module.function("softmax_rows_f32")?;
        let fn_add_residual_f32 = ops_module.function("add_residual_f32")?;
        let fn_f32_to_f16_vec = ops_module.function("f32_to_f16_vec")?;
        let fn_f16_to_f32_vec = ops_module.function("f16_to_f32_vec")?;
        let fn_embed_lookup_f32 = ops_module.function("embed_lookup_f32")?;
        let fn_embed_lookup_f16 = ops_module.function("embed_lookup_f16")?;

        let fn_gemv_f16_f32 = quant_module.function("gemv_f16_f32")?;
        let fn_gemm_f16_f32 = quant_module.function("gemm_f16_f32")?;
        let fn_dequant_q5_0_to_f16 = quant_module.function("dequant_q5_0_to_f16")?;

        Ok(Self {
            _ops_module: ops_module,
            _quant_module: quant_module,
            fn_rmsnorm_f32_f16,
            fn_rmsnorm_f32,
            fn_rope_neox_f32,
            fn_swiglu_f32,
            fn_greedy_tokens_f32,
            fn_greedy_tokens_stage1_f32,
            fn_greedy_tokens_stage2_u64,
            greedy_partials,
            fn_softmax_rows_f32,
            fn_add_residual_f32,
            fn_f32_to_f16_vec,
            fn_f16_to_f32_vec,
            fn_embed_lookup_f32,
            fn_embed_lookup_f16,
            fn_gemv_f16_f32,
            fn_gemm_f16_f32,
            fn_dequant_q5_0_to_f16,
        })
    }

    /// Computes the device pointer to `DeviceStepState::token_id` for CUDA-Graph-safe embedding lookup.
    pub fn token_id_ptr_from_step_state(step_state_ptr: DevicePtr) -> Result<DevicePtr> {
        ensure_non_null("GpuOps::token_id_ptr_from_step_state", "step_state_ptr", step_state_ptr)?;
        let off = offset_of!(DeviceStepState, token_id) as u64;
        step_state_ptr
            .as_raw()
            .checked_add(off)
            .map(DevicePtr)
            .ok_or_else(|| {
                TandemError::invalid_input(
                    "GpuOps::token_id_ptr_from_step_state",
                    "DeviceStepState::token_id pointer offset overflow",
                )
            })
    }

    /// Computes the device pointer to `DeviceStepState::pos` for CUDA-Graph-safe RoPE launches.
    pub fn pos_ptr_from_step_state(step_state_ptr: DevicePtr) -> Result<DevicePtr> {
        ensure_non_null("GpuOps::pos_ptr_from_step_state", "step_state_ptr", step_state_ptr)?;
        let pos_offset = offset_of!(DeviceStepState, pos) as u64;
        step_state_ptr
            .as_raw()
            .checked_add(pos_offset)
            .map(DevicePtr)
            .ok_or_else(|| {
                TandemError::invalid_input(
                    "GpuOps::pos_ptr_from_step_state",
                    "DeviceStepState::pos pointer offset overflow",
                )
            })
    }

    /// Computes the device pointer to `DeviceStepState::seq_len` for CUDA-Graph-safe paged attention.
    pub fn seq_len_ptr_from_step_state(step_state_ptr: DevicePtr) -> Result<DevicePtr> {
        ensure_non_null("GpuOps::seq_len_ptr_from_step_state", "step_state_ptr", step_state_ptr)?;
        let seq_offset = offset_of!(DeviceStepState, seq_len) as u64;
        step_state_ptr
            .as_raw()
            .checked_add(seq_offset)
            .map(DevicePtr)
            .ok_or_else(|| {
                TandemError::invalid_input(
                    "GpuOps::seq_len_ptr_from_step_state",
                    "DeviceStepState::seq_len pointer offset overflow",
                )
            })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_f16(
        &self,
        stream: &CudaStream,
        x: DevicePtr,
        weight_f32: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        validate_rmsnorm("GpuOps::rmsnorm_f16", x, weight_f32, out, rows, cols, eps)?;
        let mut x_raw = x.as_raw();
        let mut w_raw = weight_f32.as_raw();
        let mut out_raw = out.as_raw();
        let mut rows_arg = rows;
        let mut cols_arg = cols;
        let mut eps_arg = eps;
        let mut params: [*mut c_void; 6] = [
            ptr_arg(&mut x_raw),
            ptr_arg(&mut w_raw),
            ptr_arg(&mut out_raw),
            ptr_arg(&mut rows_arg),
            ptr_arg(&mut cols_arg),
            ptr_arg(&mut eps_arg),
        ];
        let cfg = LaunchConfig {
            grid: [rows, 1, 1],
            block: [DEFAULT_BLOCK_SIZE, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match rmsnorm_f32_f16 in kernels/ops.cu.
        unsafe { self.fn_rmsnorm_f32_f16.launch(stream, cfg, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_f32(
        &self,
        stream: &CudaStream,
        x: DevicePtr,
        weight_f32: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        validate_rmsnorm("GpuOps::rmsnorm_f32", x, weight_f32, out, rows, cols, eps)?;
        let mut x_raw = x.as_raw();
        let mut w_raw = weight_f32.as_raw();
        let mut out_raw = out.as_raw();
        let mut rows_arg = rows;
        let mut cols_arg = cols;
        let mut eps_arg = eps;
        let mut params: [*mut c_void; 6] = [
            ptr_arg(&mut x_raw),
            ptr_arg(&mut w_raw),
            ptr_arg(&mut out_raw),
            ptr_arg(&mut rows_arg),
            ptr_arg(&mut cols_arg),
            ptr_arg(&mut eps_arg),
        ];
        let cfg = LaunchConfig {
            grid: [rows, 1, 1],
            block: [DEFAULT_BLOCK_SIZE, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match rmsnorm_f32 in kernels/ops.cu.
        unsafe { self.fn_rmsnorm_f32.launch(stream, cfg, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_f32(
        &self,
        stream: &CudaStream,
        q: DevicePtr,
        k: DevicePtr,
        pos_ptr: DevicePtr,
        num_tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        theta: f32,
        layout: RopeLayout,
    ) -> Result<()> {
        validate_rope(
            "GpuOps::rope_f32",
            q,
            k,
            pos_ptr,
            num_tokens,
            num_q_heads,
            num_kv_heads,
            head_dim,
            theta,
        )?;
        let mut q_raw = q.as_raw();
        let mut k_raw = k.as_raw();
        let mut pos_raw = pos_ptr.as_raw();
        let mut nq = num_q_heads;
        let mut nkv = num_kv_heads;
        let mut hd = head_dim;
        let mut th = theta;
        let mut interleaved = layout.as_flag();
        let mut params: [*mut c_void; 8] = [
            ptr_arg(&mut q_raw),
            ptr_arg(&mut k_raw),
            ptr_arg(&mut pos_raw),
            ptr_arg(&mut nq),
            ptr_arg(&mut nkv),
            ptr_arg(&mut hd),
            ptr_arg(&mut th),
            ptr_arg(&mut interleaved),
        ];
        let cfg = LaunchConfig {
            grid: [num_q_heads + num_kv_heads, num_tokens, 1],
            block: [(head_dim / 2).clamp(32, DEFAULT_BLOCK_SIZE), 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match rope_neox_f32 in kernels/ops.cu.
        unsafe { self.fn_rope_neox_f32.launch(stream, cfg, &mut params) }
    }

    pub fn swiglu_f32(
        &self,
        stream: &CudaStream,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> Result<()> {
        ensure_non_null("GpuOps::swiglu_f32", "gate", gate)?;
        ensure_non_null("GpuOps::swiglu_f32", "up", up)?;
        ensure_non_null("GpuOps::swiglu_f32", "out", out)?;
        ensure_positive_u32("GpuOps::swiglu_f32", "n", n)?;

        let mut gate_raw = gate.as_raw();
        let mut up_raw = up.as_raw();
        let mut out_raw = out.as_raw();
        let mut n_arg = n;
        let mut params: [*mut c_void; 4] = [
            ptr_arg(&mut gate_raw),
            ptr_arg(&mut up_raw),
            ptr_arg(&mut out_raw),
            ptr_arg(&mut n_arg),
        ];
        let cfg = LaunchConfig::linear_1d(n as usize, DEFAULT_BLOCK_SIZE)?;
        // SAFETY: Parameter order and types match swiglu_f32 in kernels/ops.cu.
        unsafe { self.fn_swiglu_f32.launch(stream, cfg, &mut params) }
    }

    pub fn greedy_tokens_f32(
        &self,
        stream: &CudaStream,
        logits: DevicePtr,
        tokens: DevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        const CONTEXT: &str = "GpuOps::greedy_tokens_f32";
        ensure_non_null(CONTEXT, "logits", logits)?;
        ensure_non_null(CONTEXT, "tokens", tokens)?;
        ensure_positive_u32(CONTEXT, "rows", rows)?;
        ensure_positive_u32(CONTEXT, "cols", cols)?;

        if rows <= GREEDY_SPLIT_MAX_ROWS && cols >= GREEDY_SPLIT_MIN_COLS {
            let parts = if rows <= 32 { GREEDY_SPLIT_MAX_PARTS } else { GREEDY_SPLIT_MAX_PARTS / 2 };
            debug_assert!((rows * parts) as usize <= GREEDY_SPLIT_PARTIALS_U64);
            let mut logits_raw = logits.as_raw();
            let mut partials_raw = self.greedy_partials.ptr().as_raw();
            let mut rows_arg = rows;
            let mut cols_arg = cols;
            let mut params1: [*mut c_void; 4] = [
                ptr_arg(&mut logits_raw),
                ptr_arg(&mut partials_raw),
                ptr_arg(&mut rows_arg),
                ptr_arg(&mut cols_arg),
            ];
            let cfg1 = LaunchConfig {
                grid: [parts, rows, 1],
                block: [DEFAULT_BLOCK_SIZE, 1, 1],
                shared_mem_bytes: 0,
            };
            // SAFETY: Parameter order and types match greedy_tokens_stage1_f32 in kernels/ops.cu.
            unsafe { self.fn_greedy_tokens_stage1_f32.launch(stream, cfg1, &mut params1) }?;

            let mut partials_raw = self.greedy_partials.ptr().as_raw();
            let mut tokens_raw = tokens.as_raw();
            let mut rows_arg = rows;
            let mut parts_arg = parts;
            let mut params2: [*mut c_void; 4] = [
                ptr_arg(&mut partials_raw),
                ptr_arg(&mut tokens_raw),
                ptr_arg(&mut rows_arg),
                ptr_arg(&mut parts_arg),
            ];
            let cfg2 = LaunchConfig {
                grid: [rows, 1, 1],
                block: [32, 1, 1],
                shared_mem_bytes: 0,
            };
            // SAFETY: Parameter order and types match greedy_tokens_stage2_u64 in kernels/ops.cu.
            return unsafe { self.fn_greedy_tokens_stage2_u64.launch(stream, cfg2, &mut params2) };
        }

        let mut logits_raw = logits.as_raw();
        let mut tokens_raw = tokens.as_raw();
        let mut rows_arg = rows;
        let mut cols_arg = cols;
        let mut params: [*mut c_void; 4] = [
            ptr_arg(&mut logits_raw),
            ptr_arg(&mut tokens_raw),
            ptr_arg(&mut rows_arg),
            ptr_arg(&mut cols_arg),
        ];
        let cfg = LaunchConfig {
            grid: [rows, 1, 1],
            block: [DEFAULT_BLOCK_SIZE, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match greedy_tokens_f32 in kernels/ops.cu.
        unsafe { self.fn_greedy_tokens_f32.launch(stream, cfg, &mut params) }
    }

    pub fn softmax_rows_f32(
        &self,
        stream: &CudaStream,
        x: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        ensure_non_null("GpuOps::softmax_rows_f32", "x", x)?;
        ensure_non_null("GpuOps::softmax_rows_f32", "out", out)?;
        ensure_positive_u32("GpuOps::softmax_rows_f32", "rows", rows)?;
        ensure_positive_u32("GpuOps::softmax_rows_f32", "cols", cols)?;

        let mut x_raw = x.as_raw();
        let mut out_raw = out.as_raw();
        let mut rows_arg = rows;
        let mut cols_arg = cols;
        let mut params: [*mut c_void; 4] = [
            ptr_arg(&mut x_raw),
            ptr_arg(&mut out_raw),
            ptr_arg(&mut rows_arg),
            ptr_arg(&mut cols_arg),
        ];
        let cfg = LaunchConfig {
            grid: [rows, 1, 1],
            block: [DEFAULT_BLOCK_SIZE, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match softmax_rows_f32 in kernels/ops.cu.
        unsafe { self.fn_softmax_rows_f32.launch(stream, cfg, &mut params) }
    }

    pub fn add_residual_f32(
        &self,
        stream: &CudaStream,
        a: DevicePtr,
        b: DevicePtr,
        n: u32,
    ) -> Result<()> {
        ensure_non_null("GpuOps::add_residual_f32", "a", a)?;
        ensure_non_null("GpuOps::add_residual_f32", "b", b)?;
        ensure_positive_u32("GpuOps::add_residual_f32", "n", n)?;

        let mut a_raw = a.as_raw();
        let mut b_raw = b.as_raw();
        let mut n_arg = n;
        let mut params: [*mut c_void; 3] = [
            ptr_arg(&mut a_raw),
            ptr_arg(&mut b_raw),
            ptr_arg(&mut n_arg),
        ];
        let cfg = LaunchConfig::linear_1d(n as usize, DEFAULT_BLOCK_SIZE)?;
        // SAFETY: Parameter order and types match add_residual_f32 in kernels/ops.cu.
        unsafe { self.fn_add_residual_f32.launch(stream, cfg, &mut params) }
    }

    pub fn gemv_f16_f32(
        &self,
        stream: &CudaStream,
        w_f16: DevicePtr,
        x_f32: DevicePtr,
        y_f32: DevicePtr,
        out_dim: u32,
        in_dim: u32,
    ) -> Result<()> {
        validate_gemv("GpuOps::gemv_f16_f32", w_f16, x_f32, y_f32, out_dim, in_dim, 1)?;
        launch_gemv(&self.fn_gemv_f16_f32, stream, w_f16, x_f32, y_f32, out_dim, in_dim)
    }

    pub fn f32_to_f16_vec(
        &self,
        stream: &CudaStream,
        src: DevicePtr,
        dst: DevicePtr,
        n: u32,
    ) -> Result<()> {
        ensure_non_null("GpuOps::f32_to_f16_vec", "src", src)?;
        ensure_non_null("GpuOps::f32_to_f16_vec", "dst", dst)?;
        ensure_positive_u32("GpuOps::f32_to_f16_vec", "n", n)?;

        let mut src_raw = src.as_raw();
        let mut dst_raw = dst.as_raw();
        let mut n_arg = n;
        let mut params: [*mut c_void; 3] = [
            ptr_arg(&mut src_raw),
            ptr_arg(&mut dst_raw),
            ptr_arg(&mut n_arg),
        ];
        let cfg = LaunchConfig::linear_1d(n as usize, DEFAULT_BLOCK_SIZE)?;
        // SAFETY: Parameter order and types match f32_to_f16_vec in kernels/ops.cu.
        unsafe { self.fn_f32_to_f16_vec.launch(stream, cfg, &mut params) }
    }

    pub fn f16_to_f32_vec(
        &self,
        stream: &CudaStream,
        src: DevicePtr,
        dst: DevicePtr,
        n: u32,
    ) -> Result<()> {
        ensure_non_null("GpuOps::f16_to_f32_vec", "src", src)?;
        ensure_non_null("GpuOps::f16_to_f32_vec", "dst", dst)?;
        ensure_positive_u32("GpuOps::f16_to_f32_vec", "n", n)?;

        let mut src_raw = src.as_raw();
        let mut dst_raw = dst.as_raw();
        let mut n_arg = n;
        let mut params: [*mut c_void; 3] = [
            ptr_arg(&mut src_raw),
            ptr_arg(&mut dst_raw),
            ptr_arg(&mut n_arg),
        ];
        let cfg = LaunchConfig::linear_1d(n as usize, DEFAULT_BLOCK_SIZE)?;
        // SAFETY: Parameter order and types match f16_to_f32_vec in kernels/ops.cu.
        unsafe { self.fn_f16_to_f32_vec.launch(stream, cfg, &mut params) }
    }

    /// Writes the embedding of `token_ids[r]` into row `r` of `out_f32[rows, dim]`.
    pub fn embed_lookup(
        &self,
        stream: &CudaStream,
        table: &TensorView,
        token_ids: DevicePtr,
        out_f32: DevicePtr,
        rows: u32,
    ) -> Result<()> {
        ensure_non_null("GpuOps::embed_lookup", "token_ids", token_ids)?;
        ensure_positive_u32("GpuOps::embed_lookup", "rows", rows)?;
        ensure_non_null("GpuOps::embed_lookup", "out_f32", out_f32)?;
        if table.rank != 2 {
            return Err(TandemError::invalid_input(
                "GpuOps::embed_lookup",
                format!("expected rank-2 embedding table, got rank {}", table.rank),
            ));
        }
        let table_ptr = table.device_ptr()?;
        let vocab_size = u32::try_from(table.shape[0]).map_err(|_| {
            TandemError::invalid_input("GpuOps::embed_lookup", "vocab_size exceeds u32::MAX")
        })?;
        let dim = u32::try_from(table.shape[1]).map_err(|_| {
            TandemError::invalid_input("GpuOps::embed_lookup", "dim exceeds u32::MAX")
        })?;
        ensure_positive_u32("GpuOps::embed_lookup", "vocab_size", vocab_size)?;
        ensure_positive_u32("GpuOps::embed_lookup", "dim", dim)?;

        let kernel = match table.dtype {
            DType::F32 => &self.fn_embed_lookup_f32,
            DType::F16 => &self.fn_embed_lookup_f16,
            other => {
                return Err(TandemError::invalid_input(
                    "GpuOps::embed_lookup",
                    format!("unsupported embedding table dtype {other}"),
                ));
            }
        };
        let mut t_raw = table_ptr.as_raw();
        let mut id_raw = token_ids.as_raw();
        let mut out_raw = out_f32.as_raw();
        let mut dim_arg = dim;
        let mut vocab_arg = vocab_size;
        let mut params: [*mut c_void; 5] = [
            ptr_arg(&mut t_raw),
            ptr_arg(&mut id_raw),
            ptr_arg(&mut out_raw),
            ptr_arg(&mut dim_arg),
            ptr_arg(&mut vocab_arg),
        ];
        let cfg = with_rows(LaunchConfig::linear_1d(dim as usize, DEFAULT_BLOCK_SIZE)?, rows);
        // SAFETY: Parameter order and types match embed_lookup_* in kernels/ops.cu.
        unsafe { kernel.launch(stream, cfg, &mut params) }
    }

    pub fn multiply_dense(
        &self,
        stream: &CudaStream,
        weight: &TensorView,
        x: RowBuffer,
        y: RowBuffer,
        rows: u32,
    ) -> Result<()> {
        const CONTEXT: &str = "GpuOps::multiply_dense";
        if weight.rank != 2 || weight.dtype != DType::F16 {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("expected a rank-2 F16 weight, got rank {} {}", weight.rank, weight.dtype),
            ));
        }
        let dim = |axis: usize| {
            u32::try_from(weight.shape[axis])
                .map_err(|_| TandemError::invalid_input(CONTEXT, "weight dimension exceeds u32::MAX"))
        };
        let (mut out_dim, mut in_dim, mut n_rows) = (dim(0)?, dim(1)?, rows);
        let w = weight.device_ptr()?;
        if rows == 1 {
            return self.gemv_f16_f32(stream, w, x.ptr, y.ptr, out_dim, in_dim);
        }
        ensure_positive_u32(CONTEXT, "rows", rows)?;
        x.validate(CONTEXT, "x", in_dim)?;
        y.validate(CONTEXT, "y", out_dim)?;
        validate_gemv(CONTEXT, w, x.ptr, y.ptr, out_dim, in_dim, 1)?;
        let (mut w, mut x_stride, mut y_stride) = (w.as_raw(), x.stride, y.stride);
        let (mut x, mut y) = (x.ptr.as_raw(), y.ptr.as_raw());
        let cfg = LaunchConfig {
            grid: [rows.div_ceil(DENSE_TILE_ROWS), out_dim.div_ceil(DEFAULT_BLOCK_SIZE / 32), 1],
            block: [DEFAULT_BLOCK_SIZE, 1, 1],
            shared_mem_bytes: 0,
        };
        let mut params: [*mut c_void; 8] = [
            ptr_arg(&mut w),
            ptr_arg(&mut x),
            ptr_arg(&mut x_stride),
            ptr_arg(&mut y),
            ptr_arg(&mut y_stride),
            ptr_arg(&mut out_dim),
            ptr_arg(&mut in_dim),
            ptr_arg(&mut n_rows),
        ];
        // SAFETY: Parameter order and types match gemm_f16_f32 in kernels/quant_gemv.cu.
        unsafe { self.fn_gemm_f16_f32.launch(stream, cfg, &mut params) }
    }

    pub fn dequant_q5_0_to_f16(
        &self,
        stream: &CudaStream,
        src_q5_0: DevicePtr,
        dst_f16: DevicePtr,
        num_blocks: u32,
    ) -> Result<()> {
        ensure_non_null("GpuOps::dequant_q5_0_to_f16", "src_q5_0", src_q5_0)?;
        ensure_non_null("GpuOps::dequant_q5_0_to_f16", "dst_f16", dst_f16)?;
        ensure_positive_u32("GpuOps::dequant_q5_0_to_f16", "num_blocks", num_blocks)?;

        let mut src_raw = src_q5_0.as_raw();
        let mut dst_raw = dst_f16.as_raw();
        let mut count_arg = num_blocks;
        let mut params: [*mut c_void; 3] = [
            ptr_arg(&mut src_raw),
            ptr_arg(&mut dst_raw),
            ptr_arg(&mut count_arg),
        ];
        let total_elems = (num_blocks as usize)
            .checked_mul(QK5_0 as usize)
            .ok_or_else(|| {
                TandemError::invalid_input("GpuOps::dequant_q5_0_to_f16", "element count overflow")
            })?;
        let cfg = LaunchConfig::linear_1d(total_elems, DEFAULT_BLOCK_SIZE)?;
        // SAFETY: Parameter order and types match dequant_q5_0_to_f16 in kernels/quant_gemv.cu.
        unsafe { self.fn_dequant_q5_0_to_f16.launch(stream, cfg, &mut params) }
    }

}

/// Repeats a one-dimensional launch once per batch row along `gridDim.y`.
fn norm_threads(cols: u32) -> u32 {
    cols.min(MAX_BLOCK_THREADS).next_multiple_of(32)
}

pub(crate) fn with_rows(cfg: LaunchConfig, rows: u32) -> LaunchConfig {
    LaunchConfig { grid: [cfg.grid[0], rows, 1], ..cfg }
}

fn launch_gemv(
    kernel: &CudaFunction,
    stream: &CudaStream,
    w: DevicePtr,
    x: DevicePtr,
    y: DevicePtr,
    out_dim: u32,
    in_dim: u32,
) -> Result<()> {
    let mut w_raw = w.as_raw();
    let mut x_raw = x.as_raw();
    let mut y_raw = y.as_raw();
    let mut out_arg = out_dim;
    let mut in_arg = in_dim;
    let mut params: [*mut c_void; 5] = [
        ptr_arg(&mut w_raw),
        ptr_arg(&mut x_raw),
        ptr_arg(&mut y_raw),
        ptr_arg(&mut out_arg),
        ptr_arg(&mut in_arg),
    ];
    let grid_x = out_dim.div_ceil(GEMV_WARPS_PER_BLOCK);
    let cfg = LaunchConfig {
        grid: [grid_x, 1, 1],
        block: [GEMV_BLOCK_SIZE, 1, 1],
        shared_mem_bytes: 0,
    };
    // SAFETY: Parameter order and types match gemv_* kernels in kernels/quant_gemv.cu.
    unsafe { kernel.launch(stream, cfg, &mut params) }
}

fn validate_rmsnorm(
    context: &'static str,
    x: DevicePtr,
    weight_f32: DevicePtr,
    out: DevicePtr,
    rows: u32,
    cols: u32,
    eps: f32,
) -> Result<()> {
    ensure_non_null(context, "x", x)?;
    ensure_non_null(context, "weight_f32", weight_f32)?;
    ensure_non_null(context, "out", out)?;
    ensure_positive_u32(context, "rows", rows)?;
    ensure_positive_u32(context, "cols", cols)?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(TandemError::invalid_input(
            context,
            format!("eps must be finite and positive, got {eps}"),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_rope(
    context: &'static str,
    q: DevicePtr,
    k: DevicePtr,
    pos_ptr: DevicePtr,
    num_tokens: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    theta: f32,
) -> Result<()> {
    ensure_non_null(context, "pos_ptr", pos_ptr)?;
    ensure_positive_u32(context, "num_tokens", num_tokens)?;
    if num_q_heads == 0 && num_kv_heads == 0 {
        return Err(TandemError::invalid_input(
            context,
            "at least one of num_q_heads or num_kv_heads must be greater than 0",
        ));
    }
    if num_q_heads > 0 {
        ensure_non_null(context, "q", q)?;
    }
    if num_kv_heads > 0 {
        ensure_non_null(context, "k", k)?;
    }
    if head_dim < 2 || head_dim % 2 != 0 {
        return Err(TandemError::invalid_input(
            context,
            format!("head_dim must be a positive even integer, got {head_dim}"),
        ));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(TandemError::invalid_input(
            context,
            format!("theta must be finite and positive, got {theta}"),
        ));
    }
    Ok(())
}

fn validate_gemv(
    context: &'static str,
    w: DevicePtr,
    x: DevicePtr,
    y: DevicePtr,
    out_dim: u32,
    in_dim: u32,
    in_dim_multiple: u32,
) -> Result<()> {
    ensure_non_null(context, "w", w)?;
    ensure_non_null(context, "x", x)?;
    ensure_non_null(context, "y", y)?;
    ensure_positive_u32(context, "out_dim", out_dim)?;
    ensure_positive_u32(context, "in_dim", in_dim)?;
    if in_dim % in_dim_multiple != 0 {
        return Err(TandemError::invalid_input(
            context,
            format!("in_dim={in_dim} must be a multiple of {in_dim_multiple}"),
        ));
    }
    Ok(())
}

pub(super) fn ensure_non_null(context: &'static str, name: &'static str, ptr: DevicePtr) -> Result<()> {
    if ptr.is_null() {
        return Err(TandemError::invalid_input(
            context,
            format!("device pointer '{name}' must be non-null"),
        ));
    }
    Ok(())
}

pub(super) fn ensure_positive_u32(context: &'static str, name: &'static str, val: u32) -> Result<()> {
    if val == 0 {
        return Err(TandemError::invalid_input(
            context,
            format!("'{name}' must be greater than 0"),
        ));
    }
    Ok(())
}

pub(super) fn ptr_arg<T>(val: &mut T) -> *mut c_void {
    (val as *mut T).cast::<c_void>()
}
