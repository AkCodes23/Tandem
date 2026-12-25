use std::ffi::c_void;
use std::ops::Range;

use crate::cuda::DevicePtr;
use crate::cuda::driver::CudaDriverApi;
use crate::error::{Result, TandemError};
use crate::kv_cache::BlockId;
use crate::model::LoadedModel;
use crate::model::dflash::DraftModel;
use crate::model::forward::InferenceEngine;
use crate::prefix_store::{KvBlockIo, PlaneCopy, PlaneShape, SegmentWindow};

const CONTEXT: &str = "KvBlockIo";

#[derive(Clone, Copy)]
struct KvShape {
    gpu: PlaneShape,
    drafter: PlaneShape,
    cpu: PlaneShape,
}

struct Copies {
    device: Vec<(DevicePtr, Range<usize>)>,
    cpu: Vec<PlaneCopy>,
}

fn plane_set_bytes(shape: &PlaneShape) -> usize {
    shape.planes * shape.block_bytes
}

impl KvShape {
    fn of(model: &LoadedModel, drafter: Option<&DraftModel>) -> Self {
        let pool_blocks = model.kv_manager.ready_blocks();
        let layers = model.config.num_layers.max(1);
        Self {
            gpu: PlaneShape {
                planes: 2 * model.split_plan.gpu_layers,
                block_bytes: model.kv_manager.bytes_per_block() / (2 * layers),
                pool_blocks,
            },
            drafter: drafter.map_or(PlaneShape { planes: 0, block_bytes: 0, pool_blocks }, |drafter| {
                drafter.kv_shape(pool_blocks)
            }),
            cpu: PlaneShape {
                planes: 2 * model.split_plan.cpu_layers,
                block_bytes: model.cpu_kv_cache.as_ref().map_or(0, |cache| cache.block_bytes()),
                pool_blocks,
            },
        }
    }

    fn block_bytes(&self) -> usize {
        [self.gpu, self.drafter, self.cpu].iter().map(plane_set_bytes).sum()
    }
}

fn outside_the_pools(copy: &PlaneCopy) -> TandemError {
    TandemError::invalid_input(CONTEXT, format!("{copy:?} is outside the KV pools"))
}

fn device_address(model: &LoadedModel, copy: &PlaneCopy) -> Result<DevicePtr> {
    let pools = if copy.plane % 2 == 0 { &model.k_pools } else { &model.v_pools };
    pools
        .get(copy.plane / 2)
        .filter(|_| copy.plane_bytes.end <= model.kv_layer_plane_bytes)
        .map(|pool| pool.byte_add(copy.plane_bytes.start))
        .ok_or_else(|| outside_the_pools(copy))
}

impl KvBlockIo for InferenceEngine {
    fn block_bytes(&self) -> usize {
        KvShape::of(&self.model, self.drafter.as_ref()).block_bytes()
    }

    fn copy_out(&mut self, window: SegmentWindow, blocks: &[BlockId], payload: &mut [u8]) -> Result<()> {
        let Copies { device, cpu } = self.copies(window, blocks, payload.len())?;
        self.ctx.make_current()?;
        let driver = CudaDriverApi::load()?;
        let queued = device.into_iter().try_for_each(|(source, range)| {
            let target = &mut payload[range];
            let (pointer, len) = (target.as_mut_ptr().cast::<c_void>(), target.len());
            // SAFETY: both ranges are in bounds and `payload` outlives the synchronize call below.
            let status = unsafe { (driver.cu_memcpy_dtoh_async_v2)(pointer, source.as_raw(), len, self.stream.raw()) };
            driver.check("cuMemcpyDtoHAsync_v2", status)
        });
        self.stream.synchronize()?;
        queued?;
        for copy in &cpu {
            let source = self.cpu_plane(copy)?;
            for (bytes, value) in payload[copy.payload.clone()].as_chunks_mut::<2>().0.iter_mut().zip(source) {
                *bytes = value.to_le_bytes();
            }
        }
        Ok(())
    }

    fn copy_in(&mut self, window: SegmentWindow, blocks: &[BlockId], payload: &[u8]) -> Result<()> {
        let Copies { device, cpu } = self.copies(window, blocks, payload.len())?;
        self.ctx.make_current()?;
        let driver = CudaDriverApi::load()?;
        let queued = device.into_iter().try_for_each(|(target, range)| {
            let source = &payload[range];
            let (pointer, len) = (source.as_ptr().cast::<c_void>(), source.len());
            // SAFETY: both ranges are in bounds and `payload` outlives the synchronize call below.
            let status = unsafe { (driver.cu_memcpy_htod_async_v2)(target.as_raw(), pointer, len, self.stream.raw()) };
            driver.check("cuMemcpyHtoDAsync_v2", status)
        });
        self.stream.synchronize()?;
        queued?;
        for copy in &cpu {
            let target = self.cpu_plane(copy)?;
            for (value, bytes) in target.iter_mut().zip(payload[copy.payload.clone()].as_chunks::<2>().0) {
                *value = u16::from_le_bytes(*bytes);
            }
        }
        Ok(())
    }
}

impl InferenceEngine {
    fn copies(&self, window: SegmentWindow, blocks: &[BlockId], payload_bytes: usize) -> Result<Copies> {
        let shape = KvShape::of(&self.model, self.drafter.as_ref());
        let drafter_base = window.segment_blocks * plane_set_bytes(&shape.gpu);
        let cpu_base = drafter_base + window.segment_blocks * plane_set_bytes(&shape.drafter);
        let of_drafter = |copy: &PlaneCopy| self.drafter.as_ref().and_then(|drafter| drafter.kv_address(copy));
        let mut device = Vec::new();
        for copy in shape.gpu.copies(window, blocks, 0, payload_bytes)? {
            device.push((device_address(&self.model, &copy)?, copy.payload));
        }
        for copy in shape.drafter.copies(window, blocks, drafter_base, payload_bytes)? {
            device.push((of_drafter(&copy).ok_or_else(|| outside_the_pools(&copy))?, copy.payload));
        }
        Ok(Copies { device, cpu: shape.cpu.copies(window, blocks, cpu_base, payload_bytes)? })
    }

    fn cpu_plane(&mut self, copy: &PlaneCopy) -> Result<&mut [u16]> {
        let cache = self
            .model
            .cpu_kv_cache
            .as_mut()
            .ok_or_else(|| TandemError::invalid_input(CONTEXT, "the model keeps no KV in host memory"))?;
        let block_bytes = cache.block_bytes();
        let blocks = copy.plane_bytes.start / block_bytes..copy.plane_bytes.end / block_bytes;
        let [k, v] = cache.blocks_mut(copy.plane / 2, blocks);
        Ok(if copy.plane % 2 == 0 { k } else { v })
    }
}
