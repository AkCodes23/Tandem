use crate::cpu::dequantize_row;
use crate::cuda::{CudaContext, CudaStream, DevicePtr, PinnedHostBuffer};
use crate::error::{Result, TandemError};
use crate::model::gpu_pass::GpuKernels;
use crate::model::scratch::MAX_BATCH_ROWS;
use crate::model::{CpuTensor, LoadedModel, MatrixWeight};

const CONTEXT: &str = "TokenTable";
const F32_BYTES: usize = size_of::<f32>();

#[derive(Debug, Clone)]
pub enum TokenTable {
    Gpu(MatrixWeight),
    MainMemory(CpuTensor),
}

impl TokenTable {
    pub fn is_on_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    pub(super) fn launch_lookup(
        &self,
        kernels: &GpuKernels,
        stream: &CudaStream,
        token_ids: DevicePtr,
        out_f32: DevicePtr,
        rows: u32,
    ) -> Result<()> {
        match self {
            Self::Gpu(MatrixWeight::Dense(table)) => kernels.ops.embed_lookup(stream, table, token_ids, out_f32, rows),
            Self::Gpu(MatrixWeight::Packed(table)) => kernels.packed.embed(stream, table, token_ids, out_f32, rows),
            Self::MainMemory(_) => Ok(()),
        }
    }
}

fn read_row(table: &CpuTensor, token: u32, out: &mut [f32]) -> Result<()> {
    let row_bytes = table.data.len() / table.rows;
    let row = table.data.chunks_exact(row_bytes).nth(token as usize).ok_or_else(|| {
        TandemError::invalid_input(CONTEXT, format!("token {token} is outside the table of {} rows", table.rows))
    })?;
    dequantize_row(table.dtype, row, out)
}

pub(super) struct TableRows {
    pinned: PinnedHostBuffer,
}

impl TableRows {
    pub fn for_model(ctx: &CudaContext, model: &LoadedModel) -> Result<Option<Self>> {
        if model.weights.token_embd.is_on_gpu() {
            return Ok(None);
        }
        let pinned = ctx.alloc_pinned(MAX_BATCH_ROWS * model.config.hidden_dim * F32_BYTES)?;
        Ok(Some(Self { pinned }))
    }

    pub fn send(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        model: &mut LoadedModel,
        tokens: &[u32],
    ) -> Result<()> {
        let TokenTable::MainMemory(table) = &model.weights.token_embd else {
            return Ok(());
        };
        if tokens.len() > MAX_BATCH_ROWS {
            return Err(TandemError::invalid_input(CONTEXT, format!("{} rows, limit is {MAX_BATCH_ROWS}", tokens.len())));
        }
        stream.synchronize()?;
        let hidden = model.config.hidden_dim;
        // SAFETY: every bit pattern is a valid f32.
        let (_, values, _) = unsafe { self.pinned.as_mut_slice().align_to_mut::<f32>() };
        for (&token, row) in tokens.iter().zip(values.chunks_exact_mut(hidden)) {
            read_row(table, token, row)?;
        }
        let rows = &self.pinned.as_slice()[..tokens.len() * hidden * F32_BYTES];
        // SAFETY: the next `send` synchronizes `stream` before it writes to `rows`, and the engine synchronizes it before it is dropped.
        unsafe { model.arena.copy_from_host_async_at(ctx, model.scratch.x_f32_offset, rows, stream) }
    }
}
