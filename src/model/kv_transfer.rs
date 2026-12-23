use std::ffi::c_void;

use crate::cuda::DevicePtr;
use crate::cuda::driver::CudaDriverApi;
use crate::error::{Result, TandemError};
use crate::kv_cache::BlockId;
use crate::model::LoadedModel;
use crate::model::forward::InferenceEngine;
use crate::prefix_store::{KvBlockIo, PlaneCopy, PlaneShape, SegmentWindow};

const CONTEXT: &str = "KvBlockIo";

#[derive(Clone, Copy)]
struct KvShape {
    gpu: PlaneShape,
    cpu: PlaneShape,
}

impl KvShape {
    fn of(model: &LoadedModel) -> Self {
        let pool_blocks = model.kv_manager.total_blocks();
        let layers = model.config.num_layers.max(1);
        Self {
            gpu: PlaneShape {
                planes: 2 * model.split_plan.gpu_layers,
                block_bytes: model.kv_manager.bytes_per_block() / (2 * layers),
                pool_blocks,
            },
            cpu: PlaneShape {
                planes: 2 * model.split_plan.cpu_layers,
                block_bytes: model.cpu_kv_cache.as_ref().map_or(0, |cache| cache.block_bytes()),
                pool_blocks,
            },
        }
    }

    fn gpu_block_bytes(&self) -> usize {
        self.gpu.planes * self.gpu.block_bytes
    }

    fn block_bytes(&self) -> usize {
        self.gpu_block_bytes() + self.cpu.planes * self.cpu.block_bytes
    }

    fn copies(
        &self,
        window: SegmentWindow,
        blocks: &[BlockId],
        payload_bytes: usize,
    ) -> Result<(Vec<PlaneCopy>, Vec<PlaneCopy>)> {
        let cpu_base = window.segment_blocks * self.gpu_block_bytes();
        Ok((
            self.gpu.copies(window, blocks, 0, payload_bytes)?,
            self.cpu.copies(window, blocks, cpu_base, payload_bytes)?,
        ))
    }
}

fn device_address(model: &LoadedModel, copy: &PlaneCopy) -> Result<DevicePtr> {
    let pools = if copy.plane % 2 == 0 { &model.k_pools } else { &model.v_pools };
    pools
        .get(copy.plane / 2)
        .filter(|_| copy.plane_bytes.end <= model.kv_layer_plane_bytes)
        .map(|pool| pool.byte_add(copy.plane_bytes.start))
        .ok_or_else(|| TandemError::invalid_input(CONTEXT, format!("{copy:?} is outside the KV pools")))
}

impl KvBlockIo for InferenceEngine {
    fn block_bytes(&self) -> usize {
        KvShape::of(&self.model).block_bytes()
    }

    fn copy_out(&mut self, window: SegmentWindow, blocks: &[BlockId], payload: &mut [u8]) -> Result<()> {
        let shape = KvShape::of(&self.model);
        let (gpu, cpu) = shape.copies(window, blocks, payload.len())?;
        self.ctx.make_current()?;
        let driver = CudaDriverApi::load()?;
        let queued = gpu.iter().try_for_each(|copy| {
            let source = device_address(&self.model, copy)?.as_raw();
            let target = &mut payload[copy.payload.clone()];
            let (pointer, len) = (target.as_mut_ptr().cast::<c_void>(), target.len());
            // SAFETY: both ranges are in bounds and `payload` outlives the synchronize call below.
            let status = unsafe { (driver.cu_memcpy_dtoh_async_v2)(pointer, source, len, self.stream.raw()) };
            driver.check("cuMemcpyDtoHAsync_v2", status)
        });
        self.stream.synchronize()?;
        queued?;
        for copy in &cpu {
            let source = self.cpu_plane(shape, copy)?;
            for (bytes, value) in payload[copy.payload.clone()].as_chunks_mut::<2>().0.iter_mut().zip(source) {
                *bytes = value.to_le_bytes();
            }
        }
        Ok(())
    }

    fn copy_in(&mut self, window: SegmentWindow, blocks: &[BlockId], payload: &[u8]) -> Result<()> {
        let shape = KvShape::of(&self.model);
        let (gpu, cpu) = shape.copies(window, blocks, payload.len())?;
        self.ctx.make_current()?;
        let driver = CudaDriverApi::load()?;
        let queued = gpu.iter().try_for_each(|copy| {
            let target = device_address(&self.model, copy)?.as_raw();
            let source = &payload[copy.payload.clone()];
            let (pointer, len) = (source.as_ptr().cast::<c_void>(), source.len());
            // SAFETY: both ranges are in bounds and `payload` outlives the synchronize call below.
            let status = unsafe { (driver.cu_memcpy_htod_async_v2)(target, pointer, len, self.stream.raw()) };
            driver.check("cuMemcpyHtoDAsync_v2", status)
        });
        self.stream.synchronize()?;
        queued?;
        for copy in &cpu {
            let target = self.cpu_plane(shape, copy)?;
            for (value, bytes) in target.iter_mut().zip(payload[copy.payload.clone()].as_chunks::<2>().0) {
                *value = u16::from_le_bytes(*bytes);
            }
        }
        Ok(())
    }
}

impl InferenceEngine {
    fn cpu_plane(&mut self, shape: KvShape, copy: &PlaneCopy) -> Result<&mut [u16]> {
        let cache = self
            .model
            .cpu_kv_cache
            .as_mut()
            .ok_or_else(|| TandemError::invalid_input(CONTEXT, "the model keeps no KV in host memory"))?;
        let blocks = copy.plane_bytes.start / shape.cpu.block_bytes..copy.plane_bytes.end / shape.cpu.block_bytes;
        let [k, v] = cache.blocks_mut(copy.plane / 2, blocks);
        Ok(if copy.plane % 2 == 0 { k } else { v })
    }
}
