use std::ops::Range;

use crate::cpu::CpuThreadPool;
use crate::cuda::{CudaContext, CudaEvent, CudaStream, DevicePtr};
use crate::error::{Result, TandemError};
use crate::memory::vram_arena::{ArenaSlice, align_up};
use crate::memory::{GPU_ALIGNMENT_BYTES, PinnedRingPool, VramArena};
use crate::model::gpu_pass::{GpuKernels, GpuLayer, GpuPass, RowInputs};
use crate::model::upload::{is_packed, joins};
use crate::model::upload_ring::UploadRing;
use crate::model::{
    CpuLayerWeights, CpuTensor, KvDType, LayerWeights, LoadedModel, MatrixWeight, StackedPart,
    StackedWeight,
};
use crate::ops::packed::GROUP_OUTS;
use crate::ops::{PackedOps, PackedWeight, packed_weight_bytes};
use crate::tensor::{DType, TensorView};

const CONTEXT: &str = "LayerStream";
const STAGING_BYTES: usize = 8 * 1024 * 1024;
const STAGING_CHUNKS: usize = 3;
const COPY_CHUNK_BYTES: usize = 64 * 1024;
const SLOTS: usize = 2;

pub(super) const STREAM_MIN_ROWS: usize = 48;

#[derive(Debug, Clone, Copy)]
pub struct StreamSlots {
    region: ArenaSlice,
    weight_bytes: usize,
    plane_bytes: usize,
}

impl StreamSlots {
    pub(super) fn required_bytes(weight_bytes: usize, plane_bytes: usize) -> Option<usize> {
        plane_bytes
            .checked_mul(2)?
            .checked_add(weight_bytes)?
            .checked_mul(SLOTS)?
            .checked_add(STAGING_CHUNKS * STAGING_BYTES)
    }

    pub(super) fn allocate(arena: &mut VramArena, weight_bytes: usize, plane_bytes: usize) -> Result<Self> {
        let byte_len = Self::required_bytes(weight_bytes, plane_bytes)
            .ok_or_else(|| TandemError::invalid_input(CONTEXT, "stream slot size overflow"))?;
        Ok(Self { region: arena.alloc_weights(byte_len)?, weight_bytes, plane_bytes })
    }

    fn slice(&self, at: usize, byte_len: usize) -> ArenaSlice {
        ArenaSlice {
            ptr: self.region.ptr.byte_add(at),
            byte_offset: self.region.byte_offset + at,
            byte_len,
        }
    }

    fn staging(&self) -> [ArenaSlice; STAGING_CHUNKS] {
        std::array::from_fn(|chunk| self.slice(chunk * STAGING_BYTES, STAGING_BYTES))
    }

    fn slot_start(&self, layer: usize) -> usize {
        STAGING_CHUNKS * STAGING_BYTES + layer % SLOTS * (self.weight_bytes + 2 * self.plane_bytes)
    }

    fn weights(&self, layer: usize) -> ArenaSlice {
        self.slice(self.slot_start(layer), self.weight_bytes)
    }

    fn kv_planes(&self, layer: usize) -> [ArenaSlice; 2] {
        let first = self.slot_start(layer) + self.weight_bytes;
        [first, first + self.plane_bytes].map(|at| self.slice(at, self.plane_bytes))
    }
}

pub(super) struct WeightLane {
    ring: UploadRing,
    packing: CudaStream,
    packed: Vec<CudaEvent>,
}

impl WeightLane {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        let pinned = PinnedRingPool::with_config(ctx, STAGING_CHUNKS * STAGING_BYTES, STAGING_BYTES, false)?;
        Ok(Self {
            ring: UploadRing::new(ctx, pinned)?,
            packing: ctx.create_stream()?,
            packed: (0..STAGING_CHUNKS).map(|_| ctx.create_event()).collect::<Result<_>>()?,
        })
    }

    fn drain(&self) -> Result<()> {
        self.ring.stream().synchronize().and(self.packing.synchronize())
    }
}

pub(super) struct TouchedBlocks {
    pub used: Range<usize>,
    pub written: Range<usize>,
}

pub(super) struct StreamPass<'a> {
    pub ctx: &'a CudaContext,
    pub kernels: &'a GpuKernels,
    pub compute: &'a CudaStream,
    pub lane: &'a mut WeightLane,
    pub pool: &'a CpuThreadPool,
    pub model: &'a mut LoadedModel,
    pub rows: RowInputs,
    pub greedy_out: DevicePtr,
    pub slots: StreamSlots,
    pub blocks: TouchedBlocks,
}

impl StreamPass<'_> {
    pub fn run(mut self) -> Result<u64> {
        let sent = self.run_layers();
        let drained = self.lane.drain().and(self.compute.synchronize());
        sent.and_then(|bytes| drained.map(|()| bytes))
    }

    fn run_layers(&mut self) -> Result<u64> {
        let layers = self.model.cpu_layers.len();
        let (mut weights, mut sent) = self.send(0)?;
        self.lane.drain()?;
        for layer in 0..layers {
            self.launch(layer, &weights)?;
            if layer + 1 < layers {
                let (next, bytes) = self.send(layer + 1)?;
                weights = next;
                sent += bytes;
            }
            self.compute.synchronize()?;
            self.fetch_kv(layer)?;
            self.lane.drain()?;
        }
        Ok(sent)
    }

    fn launch(&self, layer: usize, weights: &LayerWeights) -> Result<()> {
        let [k_pool, v_pool] = self.slots.kv_planes(layer).map(|plane| plane.ptr);
        let pass = GpuPass {
            kernels: self.kernels,
            stream: self.compute,
            model: self.model,
            rows: self.rows,
            greedy_out: self.greedy_out,
        };
        pass.run_layer(&GpuLayer {
            weights,
            kv_dtype: KvDType::F16,
            k_pool,
            v_pool,
            residual_pending: self.model.split_plan.gpu_layers + layer > 0,
        })
    }

    fn send(&mut self, layer: usize) -> Result<(LayerWeights, u64)> {
        let model = &mut *self.model;
        let mut upload = LayerUpload {
            ctx: self.ctx,
            lane: self.lane,
            pool: self.pool,
            packed: &self.kernels.packed,
            arena: &mut model.arena,
            staging: self.slots.staging(),
            free: self.slots.weights(layer),
            sent: 0,
        };
        let weights = upload.layer(&model.cpu_layers[layer])?;
        let sent = upload.sent;
        let kv = model.cpu_kv_cache.as_mut().ok_or_else(no_cpu_layers)?;
        let start = self.blocks.used.start * kv.block_bytes();
        let planes = kv.blocks_mut(layer, self.blocks.used.clone());
        for (plane, to) in planes.into_iter().zip(self.slots.kv_planes(layer)) {
            upload.send(half_bytes(plane), to.byte_offset + start)?;
        }
        Ok((weights, sent))
    }

    fn fetch_kv(&mut self, layer: usize) -> Result<()> {
        let kv = self.model.cpu_kv_cache.as_mut().ok_or_else(no_cpu_layers)?;
        let start = self.blocks.written.start * kv.block_bytes();
        let planes = kv.blocks_mut(layer, self.blocks.written.clone());
        for (plane, from) in planes.into_iter().zip(self.slots.kv_planes(layer)) {
            self.model.arena.copy_to_host_at(self.ctx, from.byte_offset + start, half_bytes_mut(plane))?;
        }
        Ok(())
    }
}

struct LayerUpload<'a> {
    ctx: &'a CudaContext,
    lane: &'a mut WeightLane,
    pool: &'a CpuThreadPool,
    packed: &'a PackedOps,
    arena: &'a mut VramArena,
    staging: [ArenaSlice; STAGING_CHUNKS],
    free: ArenaSlice,
    sent: u64,
}

impl LayerUpload<'_> {
    fn layer(&mut self, layer: &CpuLayerWeights) -> Result<LayerWeights> {
        Ok(LayerWeights {
            attn_norm: self.vector(&[&layer.attn_norm])?,
            attn_qkv: self.stack(&[&layer.attn_q, &layer.attn_k, &layer.attn_v])?,
            attn_qkv_bias: match (&layer.attn_q_bias, &layer.attn_k_bias, &layer.attn_v_bias) {
                (Some(q), Some(k), Some(v)) => Some(self.vector(&[q, k, v])?),
                (None, None, None) => None,
                _ => return Err(TandemError::invalid_input(CONTEXT, "expected all or none of the Q, K and V biases")),
            },
            attn_q_norm: layer.attn_q_norm.as_ref().map(|norm| self.vector(&[norm])).transpose()?,
            attn_k_norm: layer.attn_k_norm.as_ref().map(|norm| self.vector(&[norm])).transpose()?,
            attn_output: self.matrix(&layer.attn_output)?,
            ffn_norm: self.vector(&[&layer.ffn_norm])?,
            ffn_gate_up: self.stack(&[&layer.ffn_gate, &layer.ffn_up])?,
            ffn_down: self.matrix(&layer.ffn_down)?,
        })
    }

    fn take(&mut self, byte_len: usize) -> Result<ArenaSlice> {
        let step = align_up(byte_len, GPU_ALIGNMENT_BYTES)?;
        if step > self.free.byte_len {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("{step} bytes do not fit the {} left in a stream slot", self.free.byte_len),
            ));
        }
        let taken = ArenaSlice { byte_len, ..self.free };
        self.free = ArenaSlice {
            ptr: self.free.ptr.byte_add(step),
            byte_offset: self.free.byte_offset + step,
            byte_len: self.free.byte_len - step,
        };
        Ok(taken)
    }

    fn send(&mut self, bytes: &[u8], arena_offset: usize) -> Result<()> {
        self.sent += bytes.len() as u64;
        let chunk_bytes = self.lane.ring.chunk_bytes();
        for (index, chunk) in bytes.chunks(chunk_bytes).enumerate() {
            let at = arena_offset + index * chunk_bytes;
            self.lane.ring.send(self.ctx, self.arena, at, chunk.len(), |staged| {
                self.pool.for_each_chunk(staged, COPY_CHUNK_BYTES, |part, out| {
                    let from = part * COPY_CHUNK_BYTES;
                    out.copy_from_slice(&chunk[from..from + out.len()]);
                });
                Ok(())
            })?;
        }
        Ok(())
    }

    fn view(&self, slice: ArenaSlice, dtype: DType, dims: &[u64]) -> Result<TensorView> {
        TensorView::contiguous(
            slice.ptr.as_raw(), dtype, self.arena.device(), dims, slice.byte_offset, self.arena.total_bytes(),
        )
    }

    fn vector(&mut self, parts: &[&[f32]]) -> Result<TensorView> {
        let len: usize = parts.iter().map(|part| part.len()).sum();
        let slice = self.take(len * size_of::<f32>())?;
        let mut at = slice.byte_offset;
        for part in parts {
            let bytes = f32_bytes(part);
            self.send(bytes, at)?;
            at += bytes.len();
        }
        self.view(slice, DType::F32, &[len as u64])
    }

    fn matrix(&mut self, tensor: &CpuTensor) -> Result<MatrixWeight> {
        if is_packed(tensor.dtype) {
            return self.pack(&[tensor]).map(MatrixWeight::Packed);
        }
        let slice = self.take(tensor.data.len())?;
        self.send(&tensor.data, slice.byte_offset)?;
        self.view(slice, tensor.dtype, &[tensor.rows as u64, tensor.cols as u64]).map(MatrixWeight::Dense)
    }

    fn stack(&mut self, tensors: &[&CpuTensor]) -> Result<StackedWeight> {
        let shape = |t: &CpuTensor| is_packed(t.dtype).then_some((t.dtype, t.rows, t.cols));
        let (mut parts, mut out_dim) = (Vec::new(), 0usize);
        for run in tensors.chunk_by(|a, b| joins(shape(a), shape(b))) {
            let weight = match run {
                [only] => self.matrix(only)?,
                run => MatrixWeight::Packed(self.pack(run)?),
            };
            parts.push(StackedPart { first_out: out_dim, weight });
            out_dim += run.iter().map(|tensor| tensor.rows).sum::<usize>();
        }
        Ok(StackedWeight { parts, out_dim })
    }

    fn pack(&mut self, stack: &[&CpuTensor]) -> Result<PackedWeight> {
        let (dtype, in_dim) = (stack[0].dtype, stack[0].cols);
        let out_dim = stack.iter().map(|tensor| tensor.rows).sum();
        let slice = self.take(packed_weight_bytes(dtype, out_dim, in_dim)?)?;
        let mut offset = 0usize;
        for tensor in stack {
            let weight = PackedWeight::new(slice.ptr.byte_add(offset), dtype, tensor.rows, in_dim)?;
            self.pack_rows(&weight, tensor)?;
            offset += packed_weight_bytes(dtype, tensor.rows, in_dim)?;
        }
        PackedWeight::new(slice.ptr, dtype, out_dim, in_dim)
    }

    fn pack_rows(&mut self, weight: &PackedWeight, tensor: &CpuTensor) -> Result<()> {
        let row_bytes = tensor.data.len() / tensor.rows;
        let chunk_rows = STAGING_BYTES / row_bytes / GROUP_OUTS * GROUP_OUTS;
        if chunk_rows == 0 {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("{GROUP_OUTS} rows of {row_bytes} bytes do not fit the staging buffer"),
            ));
        }
        for (chunk, bytes) in tensor.data.chunks(chunk_rows * row_bytes).enumerate() {
            let slot = self.lane.ring.next_slot();
            let staging = self.staging[slot];
            self.lane.ring.stream().wait(&self.lane.packed[slot])?;
            self.send(bytes, staging.byte_offset)?;
            let WeightLane { ring, packing, packed } = &*self.lane;
            packing.wait(ring.copied(slot))?;
            let rows = bytes.len() / row_bytes;
            self.packed.pack_rows(packing, staging.ptr, weight, chunk * chunk_rows, rows)?;
            packed[slot].record(packing)?;
        }
        Ok(())
    }
}

fn no_cpu_layers() -> TandemError {
    TandemError::invalid_input(CONTEXT, "no CPU layers")
}

fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: every f32 is four initialized bytes, and u8 has no alignment requirement.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

fn half_bytes(values: &[u16]) -> &[u8] {
    // SAFETY: every u16 is two initialized bytes, and u8 has no alignment requirement.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

fn half_bytes_mut(values: &mut [u16]) -> &mut [u8] {
    // SAFETY: any byte pattern is a valid u16, and u8 has no alignment requirement.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), size_of_val(values)) }
}
