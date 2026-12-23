use std::ffi::c_void;

use crate::cuda::{CudaContext, CudaFunction, CudaModule, CudaStream, DevicePtr, LaunchConfig};
use crate::error::{Result, TandemError};
use crate::ops::gpu::{ensure_non_null, ensure_positive_u32, ptr_arg, with_rows};
use crate::ops::packed::act_blocks_launch;

pub const DFLASH_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dflash.ptx"));

pub const SELECTOR_TOP_K: usize = 16;
const ACT_UNIT_VALUES: u32 = 128;
const BEGIN_THREADS: u32 = 64;
const CONV_THREADS: usize = 256;
const CANDIDATE_THREADS: u32 = 256;
const WALK_THREADS: u32 = 32 * SELECTOR_TOP_K as u32;

#[derive(Debug, Clone, Copy)]
pub struct DraftRows {
    pub token_ids: DevicePtr,
    pub positions: DevicePtr,
    pub seq_lens: DevicePtr,
    pub row_table: DevicePtr,
    pub tile: DevicePtr,
    pub anchor: DevicePtr,
    pub count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct CaptureSlot {
    pub index: u32,
    pub count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct BlockConv {
    pub hidden: DevicePtr,
    pub dynamic: DevicePtr,
    pub base: DevicePtr,
    pub rows: u32,
    pub cols: u32,
    pub taps: u32,
    pub group: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct SelectorWalk {
    pub tokens: DevicePtr,
    pub values: DevicePtr,
    pub previous: DevicePtr,
    pub next: DevicePtr,
    pub gate: DevicePtr,
    pub out_tokens: DevicePtr,
    pub out_chances: DevicePtr,
    pub steps: u32,
    pub rank: u32,
}

pub struct DflashOps {
    begin: CudaFunction,
    capture: CudaFunction,
    conv_acts: CudaFunction,
    conv_add: CudaFunction,
    candidates: CudaFunction,
    walk: CudaFunction,
    _module: CudaModule,
}

fn all_non_null(context: &'static str, pointers: &[(&'static str, DevicePtr)]) -> Result<()> {
    pointers.iter().try_for_each(|&(name, ptr)| ensure_non_null(context, name, ptr))
}

fn one_block(threads: u32) -> LaunchConfig {
    LaunchConfig { grid: [1, 1, 1], block: [threads, 1, 1], shared_mem_bytes: 0 }
}

impl DflashOps {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        let module = ctx.load_ptx(DFLASH_PTX)?;
        Ok(Self {
            begin: module.function("dflash_begin")?,
            capture: module.function("dflash_capture")?,
            conv_acts: module.function("dflash_conv_acts")?,
            conv_add: module.function("dflash_conv_add")?,
            candidates: module.function("dflash_candidates")?,
            walk: module.function("dflash_walk")?,
            _module: module,
        })
    }

    pub fn begin(&self, stream: &CudaStream, request: DevicePtr, rows: &DraftRows) -> Result<()> {
        const CONTEXT: &str = "DflashOps::begin";
        all_non_null(
            CONTEXT,
            &[
                ("request", request),
                ("token_ids", rows.token_ids),
                ("positions", rows.positions),
                ("seq_lens", rows.seq_lens),
                ("row_table", rows.row_table),
                ("tile", rows.tile),
                ("anchor", rows.anchor),
            ],
        )?;
        if rows.count == 0 || rows.count > BEGIN_THREADS {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("{} draft rows, expected 1 to {BEGIN_THREADS}", rows.count),
            ));
        }
        let mut pointers = [
            request, rows.token_ids, rows.positions, rows.seq_lens, rows.row_table, rows.tile, rows.anchor,
        ]
        .map(DevicePtr::as_raw);
        let mut count = rows.count;
        let [request, tokens, positions, lens, table, tile, anchor] = &mut pointers;
        let mut params: [*mut c_void; 8] = [
            ptr_arg(request),
            ptr_arg(tokens),
            ptr_arg(positions),
            ptr_arg(lens),
            ptr_arg(table),
            ptr_arg(tile),
            ptr_arg(anchor),
            ptr_arg(&mut count),
        ];
        // SAFETY: Parameter order and types match dflash_begin in kernels/dflash.cu.
        unsafe { self.begin.launch(stream, one_block(BEGIN_THREADS), &mut params) }
    }

    pub fn capture(
        &self,
        stream: &CudaStream,
        x: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
        slot: CaptureSlot,
    ) -> Result<()> {
        const CONTEXT: &str = "DflashOps::capture";
        all_non_null(CONTEXT, &[("x", x), ("out", out)])?;
        if cols % ACT_UNIT_VALUES != 0 || slot.index >= slot.count {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("{cols} columns in slot {} of {}", slot.index, slot.count),
            ));
        }
        let cfg = act_blocks_launch(CONTEXT, rows, cols)?;
        let (mut x, mut out) = (x.as_raw(), out.as_raw());
        let (mut rows, mut cols, mut index, mut count) = (rows, cols, slot.index, slot.count);
        let mut params: [*mut c_void; 6] = [
            ptr_arg(&mut x),
            ptr_arg(&mut out),
            ptr_arg(&mut rows),
            ptr_arg(&mut cols),
            ptr_arg(&mut index),
            ptr_arg(&mut count),
        ];
        // SAFETY: Parameter order and types match dflash_capture in kernels/dflash.cu.
        unsafe { self.capture.launch(stream, cfg, &mut params) }
    }

    pub fn conv_acts(&self, stream: &CudaStream, conv: &BlockConv, out_acts: DevicePtr) -> Result<()> {
        const CONTEXT: &str = "DflashOps::conv_acts";
        let cfg = act_blocks_launch(CONTEXT, conv.rows, conv.cols)?;
        launch_conv(CONTEXT, &self.conv_acts, stream, conv, out_acts, cfg)
    }

    pub fn conv_add(&self, stream: &CudaStream, conv: &BlockConv, x: DevicePtr) -> Result<()> {
        const CONTEXT: &str = "DflashOps::conv_add";
        ensure_positive_u32(CONTEXT, "rows", conv.rows)?;
        let cfg = with_rows(LaunchConfig::linear_1d(conv.cols as usize, CONV_THREADS as u32)?, conv.rows);
        launch_conv(CONTEXT, &self.conv_add, stream, conv, x, cfg)
    }

    pub fn candidates(
        &self,
        stream: &CudaStream,
        logits: DevicePtr,
        tokens: DevicePtr,
        values: DevicePtr,
        rows: u32,
        vocab: u32,
    ) -> Result<()> {
        const CONTEXT: &str = "DflashOps::candidates";
        all_non_null(CONTEXT, &[("logits", logits), ("tokens", tokens), ("values", values)])?;
        ensure_positive_u32(CONTEXT, "rows", rows)?;
        ensure_positive_u32(CONTEXT, "vocab", vocab)?;
        let (mut logits, mut tokens, mut values) = (logits.as_raw(), tokens.as_raw(), values.as_raw());
        let (mut row_arg, mut vocab) = (rows, vocab);
        let mut params: [*mut c_void; 5] = [
            ptr_arg(&mut logits),
            ptr_arg(&mut tokens),
            ptr_arg(&mut values),
            ptr_arg(&mut row_arg),
            ptr_arg(&mut vocab),
        ];
        let cfg = LaunchConfig { grid: [rows, 1, 1], ..one_block(CANDIDATE_THREADS) };
        // SAFETY: Parameter order and types match dflash_candidates in kernels/dflash.cu.
        unsafe { self.candidates.launch(stream, cfg, &mut params) }
    }

    pub fn walk(&self, stream: &CudaStream, walk: &SelectorWalk) -> Result<()> {
        const CONTEXT: &str = "DflashOps::walk";
        let named = [
            ("tokens", walk.tokens),
            ("values", walk.values),
            ("previous", walk.previous),
            ("next", walk.next),
            ("gate", walk.gate),
            ("out_tokens", walk.out_tokens),
            ("out_chances", walk.out_chances),
        ];
        all_non_null(CONTEXT, &named)?;
        ensure_positive_u32(CONTEXT, "steps", walk.steps)?;
        ensure_positive_u32(CONTEXT, "rank", walk.rank)?;
        let mut pointers = named.map(|(_, ptr)| ptr.as_raw());
        let (mut steps, mut rank) = (walk.steps, walk.rank);
        let [tokens, values, previous, next, gate, out_tokens, out_chances] = &mut pointers;
        let mut params: [*mut c_void; 9] = [
            ptr_arg(tokens),
            ptr_arg(values),
            ptr_arg(previous),
            ptr_arg(next),
            ptr_arg(gate),
            ptr_arg(out_tokens),
            ptr_arg(out_chances),
            ptr_arg(&mut steps),
            ptr_arg(&mut rank),
        ];
        // SAFETY: Parameter order and types match dflash_walk in kernels/dflash.cu.
        unsafe { self.walk.launch(stream, one_block(WALK_THREADS), &mut params) }
    }
}

fn launch_conv(
    context: &'static str,
    kernel: &CudaFunction,
    stream: &CudaStream,
    conv: &BlockConv,
    out: DevicePtr,
    cfg: LaunchConfig,
) -> Result<()> {
    let named = [("hidden", conv.hidden), ("dynamic", conv.dynamic), ("base", conv.base), ("out", out)];
    all_non_null(context, &named)?;
    if conv.taps == 0 || conv.group == 0 || conv.cols % conv.group != 0 || conv.cols % ACT_UNIT_VALUES != 0 {
        return Err(TandemError::invalid_input(
            context,
            format!("{} taps over {} columns in groups of {}", conv.taps, conv.cols, conv.group),
        ));
    }
    let mut pointers = named.map(|(_, ptr)| ptr.as_raw());
    let (mut rows, mut cols, mut taps, mut group) = (conv.rows, conv.cols, conv.taps, conv.group);
    let [hidden, dynamic, base, out] = &mut pointers;
    let mut params: [*mut c_void; 8] = [
        ptr_arg(hidden),
        ptr_arg(dynamic),
        ptr_arg(base),
        ptr_arg(out),
        ptr_arg(&mut rows),
        ptr_arg(&mut cols),
        ptr_arg(&mut taps),
        ptr_arg(&mut group),
    ];
    // SAFETY: Parameter order and types match both dflash_conv kernels in kernels/dflash.cu.
    unsafe { kernel.launch(stream, cfg, &mut params) }
}
