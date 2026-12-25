use std::ffi::c_void;

use crate::cuda::{CudaContext, CudaFunction, CudaModule, CudaStream, DevicePtr, LaunchConfig};
use crate::error::{Result, TandemError};
use crate::ops::gpu::{RowBuffer, ensure_non_null, ensure_positive_u32, ptr_arg, with_rows};
use crate::tensor::DType;

pub const PACKED_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/packed.ptx"));

pub const GROUP_OUTS: usize = 16;
const CHUNK_VALUES: usize = 64;
const ACT_UNIT_VALUES: usize = 128;
const ACT_UNIT_BYTES: usize = 1152;
const ACT_BLOCK_VALUES: u32 = 32;
const ROWS_PER_TILE: u32 = 8;
const WARP: u32 = 32;
const LAUNCH_WARPS: u32 = 4;
const WIDE_WARPS: u32 = 8;
const SPLIT_KERNELS: [&str; 4] = ["r8", "r16", "r24", "r32"];
const MANY_TILES: u32 = 8;
const MAX_SPLIT_WARP_TILES: u32 = 128;

#[derive(Debug, Clone, Copy)]
struct Shape {
    name: &'static str,
    chunks_per_unit: usize,
    unit_bytes: usize,
    in_dim_multiple: usize,
    many_groups: u32,
}

fn shape(context: &'static str, dtype: DType) -> Result<Shape> {
    let (name, chunks_per_unit, unit_bytes, in_dim_multiple, many_groups) = match dtype {
        DType::Q4K => ("q4_k", 4, 2304, 256, 2),
        DType::Q5_0 => ("q5_0", 1, 704, 32, 2),
        DType::Q6K => ("q6_k", 4, 3360, 256, 1),
        DType::Q8_0 => ("q8_0", 1, 1088, 32, 2),
        other => {
            return Err(TandemError::invalid_input(context, format!("{other} has no packed layout")));
        }
    };
    Ok(Shape { name, chunks_per_unit, unit_bytes, in_dim_multiple, many_groups })
}

impl Shape {
    fn group_bytes(&self, context: &'static str, in_dim: usize) -> Result<usize> {
        if in_dim == 0 || in_dim % self.in_dim_multiple != 0 {
            return Err(TandemError::invalid_input(
                context,
                format!("in_dim={in_dim} must be a positive multiple of {}", self.in_dim_multiple),
            ));
        }
        Ok(in_dim.div_ceil(CHUNK_VALUES) / self.chunks_per_unit * self.unit_bytes)
    }
}

pub fn packed_weight_bytes(dtype: DType, out_dim: usize, in_dim: usize) -> Result<usize> {
    const CONTEXT: &str = "packed_weight_bytes";
    shape(CONTEXT, dtype)?
        .group_bytes(CONTEXT, in_dim)?
        .checked_mul(out_dim.div_ceil(GROUP_OUTS))
        .ok_or_else(|| TandemError::invalid_input(CONTEXT, "packed weight size overflow"))
}

pub fn packed_acts_bytes(rows: usize, cols: usize) -> usize {
    rows.div_ceil(ROWS_PER_TILE as usize) * cols.div_ceil(ACT_UNIT_VALUES) * ACT_UNIT_BYTES
}

pub(crate) fn act_blocks_launch(context: &'static str, rows: u32, cols: u32) -> Result<LaunchConfig> {
    ensure_positive_u32(context, "rows", rows)?;
    ensure_positive_u32(context, "cols", cols)?;
    let blocks_per_row = cols.div_ceil(ACT_UNIT_VALUES as u32) * (ACT_UNIT_VALUES as u32 / ACT_BLOCK_VALUES);
    let blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| TandemError::invalid_input(context, "activation block count overflow"))?;
    Ok(LaunchConfig {
        grid: [blocks.div_ceil(WIDE_WARPS), 1, 1],
        block: [WIDE_WARPS * WARP, 1, 1],
        shared_mem_bytes: 0,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct PackedWeight {
    ptr: DevicePtr,
    dtype: DType,
    out_dim: u32,
    in_dim: u32,
}

impl PackedWeight {
    pub fn new(ptr: DevicePtr, dtype: DType, out_dim: usize, in_dim: usize) -> Result<Self> {
        const CONTEXT: &str = "PackedWeight::new";
        ensure_non_null(CONTEXT, "ptr", ptr)?;
        packed_weight_bytes(dtype, out_dim, in_dim)?;
        let narrow = |dim: usize| {
            u32::try_from(dim).map_err(|_| TandemError::invalid_input(CONTEXT, "dimension exceeds u32::MAX"))
        };
        let (out_dim, in_dim) = (narrow(out_dim)?, narrow(in_dim)?);
        ensure_positive_u32(CONTEXT, "out_dim", out_dim)?;
        Ok(Self { ptr, dtype, out_dim, in_dim })
    }

    fn group_ptr(&self, group: usize) -> Result<DevicePtr> {
        const CONTEXT: &str = "PackedWeight::group_ptr";
        let group_bytes = shape(CONTEXT, self.dtype)?.group_bytes(CONTEXT, self.in_dim as usize)?;
        Ok(self.ptr.byte_add(group * group_bytes))
    }
}

struct Kernels {
    pack: CudaFunction,
    embed: CudaFunction,
    split: Vec<CudaFunction>,
    many: CudaFunction,
    gated: Option<CudaFunction>,
}

impl Kernels {
    fn load(module: &CudaModule, dtype: DType) -> Result<Self> {
        let Shape { name, many_groups, .. } = shape("PackedOps::new", dtype)?;
        Ok(Self {
            pack: module.function(&format!("pack_{name}"))?,
            embed: module.function(&format!("embed_{name}"))?,
            split: SPLIT_KERNELS
                .iter()
                .map(|rows| module.function(&format!("packed_{name}_{rows}")))
                .collect::<Result<_>>()?,
            many: module.function(&format!("packed_{name}_many"))?,
            gated: (many_groups == 2).then(|| module.function(&format!("packed_{name}_gated"))).transpose()?,
        })
    }
}

pub struct PackedOps {
    q4_k: Kernels,
    q5_0: Kernels,
    q6_k: Kernels,
    q8_0: Kernels,
    quantize: CudaFunction,
    quantize_f16: CudaFunction,
    _module: CudaModule,
}

impl PackedOps {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        let module = ctx.load_ptx(PACKED_PTX)?;
        Ok(Self {
            q4_k: Kernels::load(&module, DType::Q4K)?,
            q5_0: Kernels::load(&module, DType::Q5_0)?,
            q6_k: Kernels::load(&module, DType::Q6K)?,
            q8_0: Kernels::load(&module, DType::Q8_0)?,
            quantize: module.function("quantize_acts")?,
            quantize_f16: module.function("quantize_acts_f16")?,
            _module: module,
        })
    }

    fn kernels(&self, context: &'static str, dtype: DType) -> Result<(&Kernels, Shape)> {
        let kernels = match dtype {
            DType::Q4K => &self.q4_k,
            DType::Q5_0 => &self.q5_0,
            DType::Q6K => &self.q6_k,
            _ => &self.q8_0,
        };
        Ok((kernels, shape(context, dtype)?))
    }

    pub fn pack_rows(
        &self,
        stream: &CudaStream,
        src: DevicePtr,
        weight: &PackedWeight,
        first_row: usize,
        n_rows: usize,
    ) -> Result<()> {
        const CONTEXT: &str = "PackedOps::pack_rows";
        ensure_non_null(CONTEXT, "src", src)?;
        let out_dim = weight.out_dim as usize;
        if n_rows == 0 || first_row % GROUP_OUTS != 0 || n_rows > out_dim.saturating_sub(first_row) {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("rows {first_row}+{n_rows} do not start a group of {GROUP_OUTS} inside {out_dim}"),
            ));
        }
        let (kernels, _) = self.kernels(CONTEXT, weight.dtype)?;
        let mut dst = weight.group_ptr(first_row / GROUP_OUTS)?.as_raw();
        let (mut src, mut rows, mut in_dim) = (src.as_raw(), n_rows as u32, weight.in_dim);
        let mut params: [*mut c_void; 4] =
            [ptr_arg(&mut src), ptr_arg(&mut dst), ptr_arg(&mut rows), ptr_arg(&mut in_dim)];
        let cfg = LaunchConfig {
            grid: [n_rows.div_ceil(GROUP_OUTS) as u32, 1, 1],
            block: [LAUNCH_WARPS * WARP, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter order and types match every pack_* kernel in kernels/packed.cu.
        unsafe { kernels.pack.launch(stream, cfg, &mut params) }
    }

    pub fn embed(
        &self,
        stream: &CudaStream,
        table: &PackedWeight,
        token_ids: DevicePtr,
        out_f32: DevicePtr,
        rows: u32,
    ) -> Result<()> {
        const CONTEXT: &str = "PackedOps::embed";
        ensure_non_null(CONTEXT, "token_ids", token_ids)?;
        ensure_non_null(CONTEXT, "out_f32", out_f32)?;
        ensure_positive_u32(CONTEXT, "rows", rows)?;
        let (kernels, _) = self.kernels(CONTEXT, table.dtype)?;
        let (mut w, mut ids, mut out) = (table.ptr.as_raw(), token_ids.as_raw(), out_f32.as_raw());
        let (mut dim, mut vocab) = (table.in_dim, table.out_dim);
        let mut params: [*mut c_void; 5] = [
            ptr_arg(&mut w),
            ptr_arg(&mut ids),
            ptr_arg(&mut out),
            ptr_arg(&mut dim),
            ptr_arg(&mut vocab),
        ];
        let cfg = with_rows(LaunchConfig::linear_1d(dim as usize, WIDE_WARPS * WARP)?, rows);
        // SAFETY: Parameter order and types match every embed_* kernel in kernels/packed.cu.
        unsafe { kernels.embed.launch(stream, cfg, &mut params) }
    }

    pub fn quantize(
        &self,
        stream: &CudaStream,
        x_f32: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        self.launch_quantize("PackedOps::quantize", &self.quantize, stream, x_f32, out, rows, cols)
    }

    pub fn quantize_f16(
        &self,
        stream: &CudaStream,
        x_f16: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        self.launch_quantize("PackedOps::quantize_f16", &self.quantize_f16, stream, x_f16, out, rows, cols)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_quantize(
        &self,
        context: &'static str,
        kernel: &CudaFunction,
        stream: &CudaStream,
        x: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        ensure_non_null(context, "x", x)?;
        ensure_non_null(context, "out", out)?;
        let cfg = act_blocks_launch(context, rows, cols)?;
        let (mut x, mut out, mut rows, mut cols) = (x.as_raw(), out.as_raw(), rows, cols);
        let mut params: [*mut c_void; 4] =
            [ptr_arg(&mut x), ptr_arg(&mut out), ptr_arg(&mut rows), ptr_arg(&mut cols)];
        // SAFETY: Parameter order and types match both quantize_acts kernels in kernels/packed.cu.
        unsafe { kernel.launch(stream, cfg, &mut params) }
    }

    pub fn multiply(
        &self,
        stream: &CudaStream,
        weight: &PackedWeight,
        acts: DevicePtr,
        y: RowBuffer,
        n_rows: u32,
    ) -> Result<()> {
        const CONTEXT: &str = "PackedOps::multiply";
        ensure_non_null(CONTEXT, "acts", acts)?;
        y.validate(CONTEXT, "y", weight.out_dim)?;
        ensure_positive_u32(CONTEXT, "n_rows", n_rows)?;
        let (kernels, shape) = self.kernels(CONTEXT, weight.dtype)?;
        let (kernel, grid) = select(kernels, shape, weight.out_dim, n_rows);
        let (mut w, mut x) = (weight.ptr.as_raw(), acts.as_raw());
        let (mut y, mut y_stride) = (y.ptr.as_raw(), y.stride);
        let (mut out_dim, mut in_dim, mut n_rows) = (weight.out_dim, weight.in_dim, n_rows);
        let mut params: [*mut c_void; 7] = [
            ptr_arg(&mut w),
            ptr_arg(&mut x),
            ptr_arg(&mut y),
            ptr_arg(&mut y_stride),
            ptr_arg(&mut out_dim),
            ptr_arg(&mut in_dim),
            ptr_arg(&mut n_rows),
        ];
        let cfg = LaunchConfig { grid, block: [LAUNCH_WARPS * WARP, 1, 1], shared_mem_bytes: 0 };
        // SAFETY: Parameter order and types match MULTIPLY_KERNEL in kernels/packed.cu.
        unsafe { kernel.launch(stream, cfg, &mut params) }
    }

    pub fn can_gate(&self, gate_up: &PackedWeight, n_rows: u32) -> bool {
        let gates = gate_up.out_dim / (2 * GROUP_OUTS as u32);
        gate_up.out_dim % (2 * ACT_UNIT_VALUES as u32) == 0
            && gates % LAUNCH_WARPS == 0
            && !fits_split(gate_up.out_dim, n_rows)
            && self.kernels("PackedOps::can_gate", gate_up.dtype).is_ok_and(|(kernels, _)| kernels.gated.is_some())
    }

    pub fn multiply_gated(
        &self,
        stream: &CudaStream,
        gate_up: &PackedWeight,
        acts: DevicePtr,
        gated_acts: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        const CONTEXT: &str = "PackedOps::multiply_gated";
        ensure_non_null(CONTEXT, "acts", acts)?;
        ensure_non_null(CONTEXT, "gated_acts", gated_acts)?;
        ensure_positive_u32(CONTEXT, "n_rows", n_rows)?;
        let gated = self.kernels(CONTEXT, gate_up.dtype)?.0.gated.as_ref();
        let kernel = gated.filter(|_| self.can_gate(gate_up, n_rows)).ok_or_else(|| {
            let PackedWeight { dtype, out_dim, .. } = gate_up;
            TandemError::invalid_input(CONTEXT, format!("no gated kernel for {dtype}, {out_dim} outputs, {n_rows} rows"))
        })?;
        let (mut w, mut x, mut out) = (gate_up.ptr.as_raw(), acts.as_raw(), gated_acts.as_raw());
        let (mut out_dim, mut in_dim, mut rows) = (gate_up.out_dim, gate_up.in_dim, n_rows);
        let mut params: [*mut c_void; 6] = [
            ptr_arg(&mut w),
            ptr_arg(&mut x),
            ptr_arg(&mut out),
            ptr_arg(&mut out_dim),
            ptr_arg(&mut in_dim),
            ptr_arg(&mut rows),
        ];
        let gates = out_dim / (2 * GROUP_OUTS as u32);
        let grid = [n_rows.div_ceil(ROWS_PER_TILE * MANY_TILES), gates.div_ceil(LAUNCH_WARPS), 1];
        let cfg = LaunchConfig { grid, block: [LAUNCH_WARPS * WARP, 1, 1], shared_mem_bytes: 0 };
        // SAFETY: Parameter order and types match GATED_KERNEL in kernels/packed.cu.
        unsafe { kernel.launch(stream, cfg, &mut params) }
    }
}

fn fits_split(out_dim: u32, n_rows: u32) -> bool {
    let tiles = n_rows.div_ceil(ROWS_PER_TILE);
    tiles <= SPLIT_KERNELS.len() as u32
        || out_dim.div_ceil(GROUP_OUTS as u32) * tiles.div_ceil(MANY_TILES) <= MAX_SPLIT_WARP_TILES
}

fn select(kernels: &Kernels, shape: Shape, out_dim: u32, n_rows: u32) -> (&CudaFunction, [u32; 3]) {
    let groups = out_dim.div_ceil(GROUP_OUTS as u32);
    let tiles = n_rows.div_ceil(ROWS_PER_TILE);
    if fits_split(out_dim, n_rows) {
        let split_tiles = tiles.min(SPLIT_KERNELS.len() as u32);
        (&kernels.split[split_tiles as usize - 1], [groups, tiles.div_ceil(split_tiles), 1])
    } else {
        let groups_per_block = LAUNCH_WARPS * shape.many_groups;
        (&kernels.many, [tiles.div_ceil(MANY_TILES), groups.div_ceil(groups_per_block), 1])
    }
}
