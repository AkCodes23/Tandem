use std::marker::PhantomData;
use std::ptr;
use std::rc::Rc;
use std::time::Duration;

use crate::cuda::driver::{
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ALLOC_GRANULARITY_MINIMUM, CU_MEM_ALLOCATION_TYPE_PINNED,
    CU_MEM_LOCATION_TYPE_DEVICE, CUDA_ERROR_NOT_READY, CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS, CuMemAccessDesc,
    CuMemAllocationProp, CuMemLocation,
};
use crate::cuda::{ContextInner, CudaContext, DevicePtr};
use crate::error::{Result, TandemError};

pub const PIECE_BYTES: usize = 2 * 1024 * 1024;

const CONTEXT: &str = "AddressRange";
const FIRST_PAUSE: Duration = Duration::from_millis(1);
const LONGEST_WAIT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    Absent,
    Mapped,
    Ready,
}

pub struct AddressRange {
    ctx: Rc<ContextInner>,
    base: DevicePtr,
    pieces: Vec<Piece>,
    #[cfg(test)]
    pieces_until_failure: Option<usize>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl AddressRange {
    pub fn reserve(ctx: &CudaContext, byte_len: usize) -> Result<Self> {
        let pieces = byte_len.div_ceil(PIECE_BYTES);
        if pieces == 0 {
            return Err(TandemError::invalid_input(CONTEXT, "the range must hold at least one byte"));
        }
        let inner = &ctx.inner;
        inner.make_current()?;
        check_granularity(inner)?;
        let mut base = 0u64;
        let status =
            unsafe { (inner.driver.cu_mem_address_reserve)(&mut base, pieces * PIECE_BYTES, PIECE_BYTES, 0, 0) };
        inner.check("cuMemAddressReserve", status)?;
        Ok(Self {
            ctx: Rc::clone(inner),
            base: DevicePtr(base),
            pieces: vec![Piece::Absent; pieces],
            #[cfg(test)]
            pieces_until_failure: None,
            _not_send_sync: PhantomData,
        })
    }

    pub fn ptr(&self) -> DevicePtr {
        self.base
    }

    pub fn byte_len(&self) -> usize {
        self.pieces.len() * PIECE_BYTES
    }

    pub fn mapped_bytes(&self) -> usize {
        self.pieces.iter().filter(|&&piece| piece != Piece::Absent).count() * PIECE_BYTES
    }

    pub fn is_mapped(&self, index: usize) -> bool {
        self.pieces.get(index).is_some_and(|&piece| piece != Piece::Absent)
    }

    pub fn unmap_piece(&mut self, index: usize) -> Result<()> {
        let Some(&state) = self.pieces.get(index) else {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("piece {index} is outside a range of {} pieces", self.pieces.len()),
            ));
        };
        if state == Piece::Absent {
            return Ok(());
        }
        self.ctx.make_current()?;
        let at = self.address_of(index);
        let unmap = || unsafe { (self.ctx.driver.cu_mem_unmap)(at, PIECE_BYTES) };
        self.ctx.check("cuMemUnmap", retry_while_not_ready(unmap, std::thread::sleep))?;
        self.pieces[index] = Piece::Absent;
        Ok(())
    }

    pub fn map_piece(&mut self, index: usize) -> Result<()> {
        let Some(&state) = self.pieces.get(index) else {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("piece {index} is outside a range of {} pieces", self.pieces.len()),
            ));
        };
        if state == Piece::Ready {
            return Ok(());
        }
        #[cfg(test)]
        self.fail_if_asked()?;
        self.ctx.make_current()?;
        let at = self.address_of(index);
        if state == Piece::Absent {
            let backing = Backing::create(&self.ctx)?;
            let map = || unsafe { (self.ctx.driver.cu_mem_map)(at, PIECE_BYTES, 0, backing.handle, 0) };
            self.check_memory("cuMemMap", retry_while_not_ready(map, std::thread::sleep))?;
            self.pieces[index] = Piece::Mapped;
        }
        let access = CuMemAccessDesc { location: location_of(&self.ctx), flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
        let set_access = || unsafe { (self.ctx.driver.cu_mem_set_access)(at, PIECE_BYTES, &access, 1) };
        self.check_memory("cuMemSetAccess", retry_while_not_ready(set_access, std::thread::sleep))?;
        self.pieces[index] = Piece::Ready;
        Ok(())
    }

    fn address_of(&self, index: usize) -> u64 {
        self.base.byte_add(index * PIECE_BYTES).as_raw()
    }

    fn check_memory(&self, call: &'static str, status: i32) -> Result<()> {
        check_memory(&self.ctx, call, status)
    }
}

impl Drop for AddressRange {
    fn drop(&mut self) {
        self.ctx.synchronize_best_effort();
        let driver = &self.ctx.driver;
        let mapped = (0..self.pieces.len()).filter(|&index| self.pieces[index] != Piece::Absent);
        let unmapped = mapped.map(|index| self.address_of(index)).try_for_each(|at| {
            let unmap = || unsafe { (driver.cu_mem_unmap)(at, PIECE_BYTES) };
            self.ctx.check("cuMemUnmap", retry_while_not_ready(unmap, std::thread::sleep))
        });
        let freed = unmapped.and_then(|()| {
            let status = unsafe { (driver.cu_mem_address_free)(self.base.as_raw(), self.byte_len()) };
            self.ctx.check("cuMemAddressFree", status)
        });
        if let Err(error) = freed {
            eprintln!("warning: {error}");
        }
    }
}

struct Backing<'a> {
    ctx: &'a ContextInner,
    handle: u64,
}

impl<'a> Backing<'a> {
    fn create(ctx: &'a ContextInner) -> Result<Self> {
        let prop = device_memory(ctx);
        let mut handle = 0u64;
        let create = || unsafe { (ctx.driver.cu_mem_create)(&mut handle, PIECE_BYTES, &prop, 0) };
        let status = retry_while_not_ready(create, std::thread::sleep);
        check_memory(ctx, "cuMemCreate", status)?;
        Ok(Self { ctx, handle })
    }
}

impl Drop for Backing<'_> {
    fn drop(&mut self) {
        let release = || unsafe { (self.ctx.driver.cu_mem_release)(self.handle) };
        let status = retry_while_not_ready(release, std::thread::sleep);
        if status != CUDA_SUCCESS {
            eprintln!("warning: {}", self.ctx.error_for_code("cuMemRelease", status));
        }
    }
}

fn location_of(ctx: &ContextInner) -> CuMemLocation {
    CuMemLocation { kind: CU_MEM_LOCATION_TYPE_DEVICE, id: ctx.device }
}

fn device_memory(ctx: &ContextInner) -> CuMemAllocationProp {
    CuMemAllocationProp {
        kind: CU_MEM_ALLOCATION_TYPE_PINNED,
        requested_handle_types: 0,
        location: location_of(ctx),
        win32_handle_meta_data: ptr::null_mut(),
        alloc_flags: [0; 8],
    }
}

fn check_granularity(ctx: &ContextInner) -> Result<()> {
    let mut granularity = 0usize;
    let status = unsafe {
        (ctx.driver.cu_mem_get_allocation_granularity)(
            &mut granularity,
            &device_memory(ctx),
            CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        )
    };
    ctx.check("cuMemGetAllocationGranularity", status)?;
    if granularity == 0 || !PIECE_BYTES.is_multiple_of(granularity) {
        return Err(TandemError::invalid_input(
            CONTEXT,
            format!("this GPU maps memory in steps of {granularity} bytes, expected a divisor of {PIECE_BYTES}"),
        ));
    }
    Ok(())
}

fn check_memory(ctx: &ContextInner, call: &'static str, status: i32) -> Result<()> {
    match status {
        CUDA_ERROR_OUT_OF_MEMORY => Err(ctx.map_alloc_error(status, PIECE_BYTES)),
        _ => ctx.check(call, status),
    }
}

fn retry_while_not_ready(mut call: impl FnMut() -> i32, mut wait: impl FnMut(Duration)) -> i32 {
    let (mut pause, mut waited) = (FIRST_PAUSE, Duration::ZERO);
    loop {
        let status = call();
        if status != CUDA_ERROR_NOT_READY || waited >= LONGEST_WAIT {
            return status;
        }
        wait(pause);
        waited += pause;
        pause *= 2;
    }
}

#[cfg(test)]
impl AddressRange {
    pub fn fail_after(&mut self, pieces: usize) {
        self.pieces_until_failure = Some(pieces);
    }

    fn fail_if_asked(&mut self) -> Result<()> {
        match self.pieces_until_failure {
            Some(0) => {
                self.pieces_until_failure = None;
                Err(TandemError::OutOfVram { requested_bytes: PIECE_BYTES, available_bytes: 0 })
            }
            left => {
                self.pieces_until_failure = left.map(|pieces| pieces - 1);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;

    use super::*;
    use crate::cuda::{DeviceOrdinal, LaunchConfig, SMOKE_PTX, lock_gpu_for_tests};

    const FLOATS: usize = 2 * PIECE_BYTES / 4;

    fn context() -> CudaContext {
        CudaContext::new(DeviceOrdinal(0)).expect("CUDA context")
    }

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|value| value.to_le_bytes()).collect()
    }

    #[test]
    fn a_busy_driver_is_asked_again_with_longer_pauses_and_then_reported() {
        let mut answers = vec![CUDA_SUCCESS, CUDA_ERROR_NOT_READY, CUDA_ERROR_NOT_READY];
        let mut pauses = Vec::new();
        let status = retry_while_not_ready(|| answers.pop().expect("asked too often"), |pause| pauses.push(pause));
        assert_eq!((status, pauses), (CUDA_SUCCESS, vec![Duration::from_millis(1), Duration::from_millis(2)]));

        let mut waited = Duration::ZERO;
        assert_eq!(retry_while_not_ready(|| CUDA_ERROR_NOT_READY, |pause| waited += pause), CUDA_ERROR_NOT_READY);
        assert!((LONGEST_WAIT..2 * LONGEST_WAIT + FIRST_PAUSE).contains(&waited), "{waited:?}");

        let mut calls = 0;
        let refuse = || {
            calls += 1;
            CUDA_ERROR_OUT_OF_MEMORY
        };
        assert_eq!(retry_while_not_ready(refuse, |_| panic!("waited")), CUDA_ERROR_OUT_OF_MEMORY);
        assert_eq!(calls, 1);
    }

    #[test]
    fn a_graph_captured_before_a_piece_is_mapped_writes_to_it_afterwards() {
        let _gpu = lock_gpu_for_tests();
        let ctx = context();
        let stream = ctx.create_stream().expect("stream");
        let module = ctx.load_ptx(SMOKE_PTX).expect("module");
        let add = module.function("array_add_f32").expect("kernel");
        let values: Vec<f32> = (0..FLOATS).map(|index| index as f32).collect();
        let mut input = ctx.alloc(FLOATS * 4).expect("input");
        input.copy_from_host(&bytes(&values)).expect("upload");

        let mut range = AddressRange::reserve(&ctx, 3 * PIECE_BYTES).expect("reserve");
        assert_eq!((range.byte_len(), range.mapped_bytes()), (3 * PIECE_BYTES, 0));
        range.map_piece(0).expect("first piece");
        let base = range.ptr();
        let (mut a, mut b, mut out, mut n) = (input.ptr().as_raw(), input.ptr().as_raw(), base.as_raw(), FLOATS as u64);
        let mut params: [*mut c_void; 4] = [
            (&raw mut a).cast(),
            (&raw mut b).cast(),
            (&raw mut out).cast(),
            (&raw mut n).cast(),
        ];
        let config = LaunchConfig::linear_1d(FLOATS, 256).expect("launch");
        let graph =
            stream.capture(|stream| unsafe { add.launch(stream, config, &mut params) }).expect("capture");

        range.map_piece(1).expect("second piece");
        assert_eq!((range.ptr(), range.mapped_bytes()), (base, 2 * PIECE_BYTES));
        for _ in 0..2 {
            unsafe { graph.launch(&stream) }.expect("replay");
            stream.synchronize().expect("sync");
            range.map_piece(2).expect("third piece");
        }
        let mut read = vec![0u8; FLOATS * 4];
        let status = unsafe { (ctx.inner.driver.cu_memcpy_dtoh_v2)(read.as_mut_ptr().cast(), out, read.len()) };
        assert_eq!(status, CUDA_SUCCESS);
        let doubled: Vec<f32> = values.iter().map(|value| 2.0 * value).collect();
        assert!(read == bytes(&doubled), "the graph wrote other values");
        assert_eq!(ctx.failure(), None);
    }

    #[test]
    fn one_copy_may_cross_the_border_between_two_pieces() {
        let _gpu = lock_gpu_for_tests();
        let ctx = context();
        let stream = ctx.create_stream().expect("stream");
        let mut range = AddressRange::reserve(&ctx, 2 * PIECE_BYTES).expect("reserve");
        (0..2).for_each(|index| range.map_piece(index).expect("map"));
        let sent: Vec<u8> = (0..PIECE_BYTES).map(|index| (index * 7 % 251) as u8).collect();
        let mut read = vec![0u8; sent.len()];
        let at = range.ptr().byte_add(PIECE_BYTES / 2).as_raw();
        let driver = &ctx.inner.driver;
        let statuses = unsafe {
            [
                (driver.cu_memcpy_htod_async_v2)(at, sent.as_ptr().cast(), sent.len(), stream.raw()),
                (driver.cu_memcpy_dtoh_async_v2)(read.as_mut_ptr().cast(), at, read.len(), stream.raw()),
            ]
        };
        stream.synchronize().expect("sync");
        assert_eq!(statuses, [CUDA_SUCCESS; 2]);
        assert!(read == sent);
    }

    #[test]
    fn a_dropped_range_gives_its_memory_and_its_addresses_back() {
        let _gpu = lock_gpu_for_tests();
        let ctx = context();
        let cycle = || {
            let mut range = AddressRange::reserve(&ctx, 16 * PIECE_BYTES).expect("reserve");
            (0..16).for_each(|index| range.map_piece(index).expect("map"));
            range.map_piece(3).expect("a mapped piece stays");
            assert!(range.map_piece(16).is_err());
        };
        cycle();
        let before = ctx.mem_info().expect("memory").free_bytes;
        (0..20).for_each(|_| cycle());
        assert_eq!(ctx.mem_info().expect("memory").free_bytes, before);
        assert!(AddressRange::reserve(&ctx, 0).is_err());
    }
}
