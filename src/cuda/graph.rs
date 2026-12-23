use std::cell::{Cell, RefCell};
use std::mem::{align_of, size_of};

use crate::cuda::{
    CapturedGraph, CudaContext, CudaEvent, CudaStream, DeviceBuffer, DevicePtr, PinnedHostBuffer,
    ensure_same_context,
};
use crate::error::{Result, TandemError};

/// Size of the pinned host staging slot owned by `CudaGraphRunner` (one 64-byte cache line).
pub const STEP_STATE_STAGING_BYTES: usize = 64;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceStepState {
    pub token_id: u32,
    pub pos: u32,
    pub seq_len: u32,
    pub batch_size: u32,
    pub block_table_ptr: u64,
    pub block_table_stride: u32,
    pub _pad: u32,
}

const _: () = assert!(size_of::<DeviceStepState>() == 32);
const _: () = assert!(align_of::<DeviceStepState>() == 8);
const _: () = assert!(STEP_STATE_STAGING_BYTES >= size_of::<DeviceStepState>());

impl DeviceStepState {
    pub const BYTE_LEN: usize = size_of::<Self>();

    pub fn to_le_bytes(&self) -> [u8; Self::BYTE_LEN] {
        let mut buf = [0u8; Self::BYTE_LEN];
        buf[0..4].copy_from_slice(&self.token_id.to_le_bytes());
        buf[4..8].copy_from_slice(&self.pos.to_le_bytes());
        buf[8..12].copy_from_slice(&self.seq_len.to_le_bytes());
        buf[12..16].copy_from_slice(&self.batch_size.to_le_bytes());
        buf[16..24].copy_from_slice(&self.block_table_ptr.to_le_bytes());
        buf[24..28].copy_from_slice(&self.block_table_stride.to_le_bytes());
        buf[28..32].copy_from_slice(&self._pad.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: [u8; Self::BYTE_LEN]) -> Self {
        Self {
            token_id: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            pos: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            seq_len: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            batch_size: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            block_table_ptr: u64::from_le_bytes([
                buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
            ]),
            block_table_stride: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            _pad: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
        }
    }
}

/// Manages CUDA Graph capture, fixed-address `DeviceStepState` async updates, and zero-allocation replay.
pub struct CudaGraphRunner {
    step_state_device: RefCell<DeviceBuffer>,
    step_state_ptr: DevicePtr,
    staging_host: RefCell<PinnedHostBuffer>,
    staging_copy_done: CudaEvent,
    staging_copy_pending: Cell<bool>,
    captured: Option<CapturedGraph>,
    pub captures: u64,
    pub replays: u64,
}

impl CudaGraphRunner {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        let mut step_state_device = ctx.alloc(DeviceStepState::BYTE_LEN)?;
        step_state_device.memset_u8(0)?;
        let step_state_ptr = step_state_device.ptr();

        let staging_host = ctx.alloc_pinned(STEP_STATE_STAGING_BYTES)?;
        let staging_copy_done = ctx.create_event()?;

        Ok(Self {
            step_state_device: RefCell::new(step_state_device),
            step_state_ptr,
            staging_host: RefCell::new(staging_host),
            staging_copy_done,
            staging_copy_pending: Cell::new(false),
            captured: None,
            captures: 0,
            replays: 0,
        })
    }

    /// Fixed device pointer to the runner's `DeviceStepState` buffer (constant for runner lifetime).
    pub fn step_state_ptr(&self) -> DevicePtr {
        self.step_state_ptr
    }

    pub fn is_captured(&self) -> bool {
        self.captured.is_some()
    }

    pub fn captures(&self) -> u64 {
        self.captures
    }

    pub fn replays(&self) -> u64 {
        self.replays
    }

    /// Asynchronously stages `state` into the pinned 64-byte host slot and queues an H2D copy
    /// to the fixed-address `DeviceStepState` buffer on `stream`.
    ///
    /// Synchronizes only on the prior 32-byte staging DMA completion event (if pending) so the
    /// pinned slot is never overwritten while an earlier DMA transfer is still reading it.
    pub fn update_step_state(&self, stream: &CudaStream, state: &DeviceStepState) -> Result<()> {
        let mut dev = self.step_state_device.borrow_mut();
        ensure_same_context("CudaGraphRunner::update_step_state", &dev.ctx, &stream.ctx)?;

        if self.staging_copy_pending.get() {
            self.staging_copy_done.synchronize()?;
            self.staging_copy_pending.set(false);
        }

        let bytes = state.to_le_bytes();
        {
            let mut staging = self.staging_host.borrow_mut();
            staging.as_mut_slice()[..DeviceStepState::BYTE_LEN].copy_from_slice(&bytes);
        }

        let staging = self.staging_host.borrow();
        let src_slice = &staging.as_slice()[..DeviceStepState::BYTE_LEN];
        // SAFETY: staging_host is owned by self, kept live past drop via staging_copy_done sync,
        // and not mutated again until staging_copy_done completes.
        unsafe {
            dev.copy_from_host_async(src_slice, stream)?;
        }
        self.staging_copy_done.record(stream)?;
        self.staging_copy_pending.set(true);
        Ok(())
    }

    /// Synchronously reads back the current `DeviceStepState` from device memory.
    pub fn read_step_state(&self) -> Result<DeviceStepState> {
        if self.staging_copy_pending.get() {
            self.staging_copy_done.synchronize()?;
            self.staging_copy_pending.set(false);
        }
        let mut buf = [0u8; DeviceStepState::BYTE_LEN];
        self.step_state_device.borrow().copy_to_host(&mut buf)?;
        Ok(DeviceStepState::from_le_bytes(buf))
    }

    /// Captures stream operations recorded by `f` into an executable CUDA Graph.
    ///
    /// If capture fails, any previously captured graph remains intact.
    pub fn capture<F>(&mut self, stream: &CudaStream, f: F) -> Result<()>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        {
            let dev = self.step_state_device.borrow();
            ensure_same_context("CudaGraphRunner::capture", &dev.ctx, &stream.ctx)?;
        }
        let graph = stream.capture(f)?;
        self.captured = Some(graph);
        self.captures += 1;
        Ok(())
    }

    /// Launches the captured CUDA Graph on `stream` without allocating device memory.
    ///
    /// # Safety
    /// All device buffers and modules referenced by kernels captured in this graph must remain
    /// live until execution completes on `stream`.
    pub unsafe fn replay(&mut self, stream: &CudaStream) -> Result<()> {
        let graph = self.captured.as_ref().ok_or_else(|| {
            TandemError::invalid_input("CudaGraphRunner::replay", "no CUDA graph is captured")
        })?;
        // SAFETY: Caller upholds lifetime contract for all device pointers referenced by the graph.
        unsafe {
            graph.launch(stream)?;
        }
        self.replays += 1;
        Ok(())
    }

    /// Releases the currently captured graph while preserving the fixed `DeviceStepState` buffer.
    pub fn reset(&mut self) {
        self.captured = None;
    }
}

impl Drop for CudaGraphRunner {
    fn drop(&mut self) {
        if self.staging_copy_pending.get() {
            let _ = self.staging_copy_done.synchronize();
            self.staging_copy_pending.set(false);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;

    use super::*;
    use crate::cuda::nvrtc::NvrtcCompiler;
    use crate::cuda::{DeviceOrdinal, LaunchConfig};

    const STEP_STATE_TEST_KERNEL: &str = r#"
struct DeviceStepState {
    unsigned int token_id;
    unsigned int pos;
    unsigned int seq_len;
    unsigned int batch_size;
    unsigned long long block_table_ptr;
    unsigned int block_table_stride;
    unsigned int _pad;
};

extern "C" __global__ void step_state_accum(
    const DeviceStepState* __restrict__ state,
    unsigned long long* __restrict__ out
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        out[0] += (unsigned long long)state->token_id
                + (unsigned long long)state->pos
                + (unsigned long long)state->seq_len
                + (unsigned long long)state->batch_size
                + (unsigned long long)state->block_table_stride;
        out[1] = state->block_table_ptr;
    }
}
"#;

    #[test]
    fn device_step_state_layout_is_32_bytes_and_roundtrips() {
        assert_eq!(size_of::<DeviceStepState>(), 32);
        assert_eq!(align_of::<DeviceStepState>(), 8);

        let state = DeviceStepState {
            token_id: 42,
            pos: 127,
            seq_len: 128,
            batch_size: 1,
            block_table_ptr: 0x0000_7F12_3456_7800,
            block_table_stride: 16,
            _pad: 0,
        };
        let bytes = state.to_le_bytes();
        assert_eq!(bytes.len(), 32);
        assert_eq!(DeviceStepState::from_le_bytes(bytes), state);
    }

    #[test]
    fn graph_runner_capture_state_update_and_1000_replays_zero_extra_allocs() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context must initialize");
        let stream = ctx.create_stream().expect("stream creation must succeed");
        let mut runner = CudaGraphRunner::new(&ctx).expect("graph runner init must succeed");

        // Replay before capture must fail cleanly with InvalidInput.
        // SAFETY: No graph is captured; replay immediately returns Err.
        assert!(matches!(
            unsafe { runner.replay(&stream) },
            Err(TandemError::InvalidInput { .. })
        ));

        let compiler = NvrtcCompiler::load().expect("NVRTC must load");
        let ptx = compiler
            .compile_to_ptx(
                STEP_STATE_TEST_KERNEL,
                "step_state_test.cu",
                &[],
                &["--gpu-architecture=compute_120"],
            )
            .expect("test kernel PTX compilation must succeed");
        let module = ctx.load_ptx(&ptx).expect("test PTX must load");
        let func = module
            .function("step_state_accum")
            .expect("step_state_accum must resolve");

        let mut d_out = ctx.alloc(2 * size_of::<u64>()).expect("output alloc");
        d_out.memset_u8(0).expect("output zero init");

        let fixed_state_ptr = runner.step_state_ptr();
        let out_ptr_raw = d_out.ptr().as_raw();
        let cfg = LaunchConfig {
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_mem_bytes: 0,
        };

        runner
            .capture(&stream, |s| {
                let mut state_arg = fixed_state_ptr.as_raw();
                let mut out_arg = out_ptr_raw;
                let mut params: [*mut c_void; 2] = [
                    (&mut state_arg as *mut u64).cast::<c_void>(),
                    (&mut out_arg as *mut u64).cast::<c_void>(),
                ];
                // SAFETY: Kernel ABI matches `step_state_accum(const DeviceStepState*, unsigned long long*)`
                // and both fixed_state_ptr and d_out outlive all replays and sync.
                unsafe { func.launch(s, cfg, &mut params) }
            })
            .expect("graph capture must succeed");
        assert!(runner.is_captured());
        assert_eq!(runner.captures(), 1);
        assert_eq!(runner.replays(), 0);

        // One warmup launch with zero state settles one-time CUDA Graph executable upload before
        // snapshotting free VRAM for the 1,000-iteration zero-allocation assertion.
        runner
            .update_step_state(&stream, &DeviceStepState::default())
            .expect("warmup step state update must succeed");
        // SAFETY: runner's step_state_device, d_out, and module stay alive past sync.
        unsafe {
            runner.replay(&stream).expect("warmup replay must succeed");
        }
        stream.synchronize().expect("post-warmup sync");
        let free_before = ctx.mem_info().expect("mem_info before").free_bytes;

        let mut expected_sum: u64 = 0;
        let mut last_table_ptr: u64 = 0;
        for step in 0u32..1000 {
            let block_table_ptr = 0x1000_0000u64 + (step as u64) * 256;
            let state = DeviceStepState {
                token_id: 100 + step,
                pos: step,
                seq_len: step + 1,
                batch_size: 1,
                block_table_ptr,
                block_table_stride: 16,
                _pad: 0,
            };
            expected_sum += (state.token_id as u64)
                + (state.pos as u64)
                + (state.seq_len as u64)
                + (state.batch_size as u64)
                + (state.block_table_stride as u64);
            last_table_ptr = block_table_ptr;

            runner
                .update_step_state(&stream, &state)
                .expect("async step state update must succeed");
            // SAFETY: runner's step_state_device, d_out, and module all stay alive past sync.
            unsafe {
                runner.replay(&stream).expect("graph replay must succeed");
            }
        }

        stream.synchronize().expect("post-1000-replay sync");
        let free_after = ctx.mem_info().expect("mem_info after").free_bytes;

        assert_eq!(runner.step_state_ptr(), fixed_state_ptr);
        assert_eq!(runner.captures(), 1);
        assert_eq!(runner.replays(), 1001);
        assert_eq!(
            free_after, free_before,
            "1000-iteration graph replay must perform zero extra VRAM allocations"
        );

        let mut out_bytes = [0u8; 16];
        d_out.copy_to_host(&mut out_bytes).expect("readback must succeed");
        let accum = u64::from_le_bytes(out_bytes[0..8].try_into().unwrap());
        let observed_table_ptr = u64::from_le_bytes(out_bytes[8..16].try_into().unwrap());
        assert_eq!(accum, expected_sum);
        assert_eq!(observed_table_ptr, last_table_ptr);

        let last_state = runner.read_step_state().expect("read_step_state must succeed");
        assert_eq!(last_state.pos, 999);
        assert_eq!(last_state.block_table_ptr, last_table_ptr);

        // Reset clears captured graph without changing fixed DeviceStepState pointer.
        runner.reset();
        assert!(!runner.is_captured());
        assert_eq!(runner.step_state_ptr(), fixed_state_ptr);
        assert!(matches!(
            unsafe { runner.replay(&stream) },
            Err(TandemError::InvalidInput { .. })
        ));
    }
}
