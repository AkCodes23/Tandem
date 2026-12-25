use std::ffi::c_void;
use std::hint;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle, Thread};

use crate::error::{Result, TandemError};

/// Measured peak: 16 physical cores on Ryzen 9 8940HX (47.90 GB/s DDR5)
/// vs 32 SMT threads (25.84 GB/s due to LFB contention and OS preemption).
pub const DEFAULT_PHYSICAL_CORES: usize = 16;

/// Spins before parking to avoid wake/sleep overhead across consecutive transformer layers.
const SPIN_ITERS_BEFORE_PARK: usize = 20_000;

/// Short caller spin before sleeping on the completion condvar so waiting does not steal GPU TDP.
const CALLER_SPIN_ITERS: usize = 4_000;

/// Target dynamic chunks per active worker when claiming rows atomically.
const TARGET_CHUNKS_PER_WORKER: usize = 4;

/// Upper bound on rows claimed in one atomic increment so a preempted core delays at most one small slice.
const MAX_DYNAMIC_CHUNK_ROWS: usize = 16;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut c_void;
    fn SetThreadAffinityMask(h_thread: *mut c_void, dw_thread_affinity_mask: usize) -> usize;
}

/// Returns the default physical-core worker count (even SMT sibling spacing, capped to 16).
/// Never defaults to 32 logical SMT threads.
pub fn default_physical_core_count() -> usize {
    let logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    physical_core_count_from_logical(logical)
}

pub(crate) fn physical_core_count_from_logical(logical: usize) -> usize {
    let max_mask_bits = usize::BITS as usize;
    let half = (logical / 2).max(1);
    half.min(DEFAULT_PHYSICAL_CORES).min(max_mask_bits)
}

/// Maps workers to even logical CPUs, one per physical core, alternating between the two halves
/// of the chip. Each half is a CCD with its own link to memory, so even a few workers use both.
pub(crate) fn logical_cpu_for_worker(worker_id: usize, avail_logical: usize) -> Option<usize> {
    if avail_logical == 0 {
        return None;
    }
    let max_mask_bits = usize::BITS as usize;
    let cores = avail_logical / 2;
    let core = if cores.is_multiple_of(2) && worker_id < cores {
        worker_id % 2 * (cores / 2) + worker_id / 2
    } else {
        worker_id
    };
    let even = core.checked_mul(2)?;
    let cpu = if avail_logical >= 2 && even < avail_logical {
        even
    } else if worker_id < avail_logical {
        worker_id
    } else {
        return None;
    };
    if cpu < max_mask_bits {
        Some(cpu)
    } else {
        None
    }
}

#[cfg(windows)]
fn pin_current_thread_to_logical_cpu(logical_cpu: usize) -> bool {
    if logical_cpu >= usize::BITS as usize {
        return false;
    }
    let mask = 1usize << logical_cpu;
    // SAFETY: GetCurrentThread returns a valid pseudo-handle for the calling thread and
    // SetThreadAffinityMask accepts a non-zero bitmask within the active processor group.
    unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
}

#[cfg(not(windows))]
fn pin_current_thread_to_logical_cpu(_logical_cpu: usize) -> bool {
    false
}

/// Computes a small dynamic row chunk size so workers claim work incrementally via `fetch_add`
/// and one OS-preempted core cannot stall the rest of the pool on a large static share.
pub(crate) fn dynamic_chunk_rows(total_rows: usize, active_workers: usize) -> usize {
    if total_rows == 0 || active_workers == 0 {
        return 1;
    }
    let target = total_rows.div_ceil(active_workers.saturating_mul(TARGET_CHUNKS_PER_WORKER));
    target.clamp(1, MAX_DYNAMIC_CHUNK_ROWS)
}

pub(crate) fn zigzag_index(step: usize, total: usize) -> usize {
    if step % 2 == 0 {
        step / 2
    } else {
        total - 1 - step / 2
    }
}

#[repr(align(64))]
struct WorkerSlot {
    parked: AtomicBool,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            parked: AtomicBool::new(false),
        }
    }
}

type TaskTrampoline = unsafe fn(*const c_void, usize, usize, usize);

/// Low bits of `PoolShared::dispatch` that hold the active worker count (at most 64).
const ACTIVE_BITS: u32 = 8;

fn active_workers(dispatch: u64) -> usize {
    (dispatch & ((1 << ACTIVE_BITS) - 1)) as usize
}

#[repr(align(64))]
struct PoolShared {
    /// Task generation and active worker count in one word. A worker must read both together:
    /// a worker left out of a narrow task could otherwise pair that task's generation with the
    /// next task's width, then run the next task twice.
    dispatch: AtomicU64,
    shutdown: AtomicBool,
    done_count: AtomicUsize,
    caller_waiting: AtomicBool,
    done_lock: Mutex<()>,
    done_cond: Condvar,
    panicked: AtomicBool,
    total_rows: AtomicUsize,
    chunk_rows: AtomicUsize,
    next_chunk: AtomicUsize,
    task_ctx: AtomicPtr<c_void>,
    task_call: AtomicPtr<c_void>,
    slots: Vec<WorkerSlot>,
    worker_threads: Mutex<Vec<Thread>>,
    threads_ready: AtomicBool,
    /// Workers whose affinity call failed. They still run, but off their intended core, which
    /// shows up as uneven GEMV timings, so the count is reported instead of discarded.
    pin_failures: AtomicUsize,
}

impl PoolShared {
    fn new(num_workers: usize) -> Self {
        let mut slots = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            slots.push(WorkerSlot::new());
        }
        Self {
            dispatch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            done_count: AtomicUsize::new(0),
            caller_waiting: AtomicBool::new(false),
            done_lock: Mutex::new(()),
            done_cond: Condvar::new(),
            panicked: AtomicBool::new(false),
            total_rows: AtomicUsize::new(0),
            chunk_rows: AtomicUsize::new(1),
            next_chunk: AtomicUsize::new(0),
            task_ctx: AtomicPtr::new(std::ptr::null_mut()),
            task_call: AtomicPtr::new(std::ptr::null_mut()),
            slots,
            worker_threads: Mutex::new(Vec::with_capacity(num_workers)),
            threads_ready: AtomicBool::new(false),
            pin_failures: AtomicUsize::new(0),
        }
    }
}

/// Persistent physical-core-pinned worker pool for dual-CCD quantized GEMV execution.
pub struct CpuThreadPool {
    shared: Arc<PoolShared>,
    dispatch_lock: Mutex<()>,
    handles: Vec<JoinHandle<()>>,
    pinned_cpus: Vec<usize>,
    num_threads: usize,
    width: AtomicUsize,
    dispatch_count: AtomicU64,
}

impl CpuThreadPool {
    /// Creates a pool pinned to the default physical-core count (16 on Ryzen 9 8940HX).
    pub fn new_default() -> Result<Self> {
        Self::new(default_physical_core_count())
    }

    /// Creates a persistent pool with `num_threads` workers pinned across even logical indices.
    pub fn new(num_threads: usize) -> Result<Self> {
        if num_threads == 0 {
            return Err(TandemError::invalid_input(
                "CpuThreadPool::new",
                "num_threads must be greater than 0",
            ));
        }
        let max_mask_bits = usize::BITS as usize;
        if num_threads > max_mask_bits {
            return Err(TandemError::invalid_input(
                "CpuThreadPool::new",
                format!("num_threads={num_threads} exceeds single-group affinity width {max_mask_bits}"),
            ));
        }

        let avail_logical = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(num_threads);

        let shared = Arc::new(PoolShared::new(num_threads));
        let mut handles = Vec::with_capacity(num_threads);
        let mut threads = Vec::with_capacity(num_threads);
        let mut pinned_cpus = Vec::with_capacity(num_threads);

        for worker_id in 0..num_threads {
            let logical_cpu = logical_cpu_for_worker(worker_id, avail_logical);
            if let Some(cpu) = logical_cpu {
                pinned_cpus.push(cpu);
            }
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("tandem-cpu-{worker_id}"))
                .spawn(move || {
                    if let Some(cpu) = logical_cpu
                        && !pin_current_thread_to_logical_cpu(cpu)
                    {
                        shared_clone.pin_failures.fetch_add(1, Ordering::Relaxed);
                        eprintln!(
                            "warning: could not pin CPU worker {worker_id} to logical CPU {cpu}; \
                             it will run wherever Windows schedules it"
                        );
                    }
                    worker_loop(worker_id, &shared_clone);
                })
                .map_err(|err| {
                    TandemError::invalid_input(
                        "CpuThreadPool::new",
                        format!("failed to spawn worker {worker_id}: {err}"),
                    )
                })?;
            threads.push(handle.thread().clone());
            handles.push(handle);
        }

        {
            let mut guard = shared
                .worker_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *guard = threads;
        }
        shared.threads_ready.store(true, Ordering::Release);

        Ok(Self {
            shared,
            dispatch_lock: Mutex::new(()),
            handles,
            pinned_cpus,
            num_threads,
            width: AtomicUsize::new(num_threads),
            dispatch_count: AtomicU64::new(0),
        })
    }

    pub fn set_width(&self, workers: usize) {
        self.width.store(workers.clamp(1, self.num_threads), Ordering::Relaxed);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Logical CPU indices assigned to pool workers (even indices on SMT systems).
    pub fn pinned_logical_cpus(&self) -> &[usize] {
        &self.pinned_cpus
    }

    /// Workers whose affinity call failed. Non-zero means the pool is not core-pinned.
    pub fn pin_failure_count(&self) -> usize {
        self.shared.pin_failures.load(Ordering::Relaxed)
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count.load(Ordering::Relaxed)
    }

    /// Executes `f(worker_id, row_start, row_end)` over contiguous row slices covering `0..total_rows`.
    /// Performs zero heap allocations on the hot path.
    pub fn parallel_for_rows<F>(&self, total_rows: usize, f: F)
    where
        F: Fn(usize, usize, usize) + Sync,
    {
        if total_rows == 0 {
            return;
        }
        let active = total_rows.min(self.width.load(Ordering::Relaxed));
        if active <= 1 {
            f(0, 0, total_rows);
            return;
        }

        // Serialize concurrent callers so stack-borrowed closure pointer stays uniquely valid.
        let _dispatch_guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        unsafe fn trampoline<F: Fn(usize, usize, usize) + Sync>(
            ctx: *const c_void,
            worker_id: usize,
            row_start: usize,
            row_end: usize,
        ) {
            // SAFETY: ctx points to the live stack-allocated `f` on the caller thread, which
            // waits until `done_count == active` before returning or unwinding.
            let closure = unsafe { &*(ctx as *const F) };
            closure(worker_id, row_start, row_end);
        }

        let ctx_ptr = (&f as *const F) as *mut c_void;
        let call_ptr = (trampoline::<F> as TaskTrampoline) as *mut c_void;

        self.shared.done_count.store(0, Ordering::Relaxed);
        self.shared.caller_waiting.store(false, Ordering::Relaxed);
        self.shared.panicked.store(false, Ordering::Relaxed);
        self.shared.total_rows.store(total_rows, Ordering::Relaxed);
        self.shared
            .chunk_rows
            .store(dynamic_chunk_rows(total_rows, active), Ordering::Relaxed);
        self.shared.next_chunk.store(0, Ordering::Relaxed);
        self.shared.task_ctx.store(ctx_ptr, Ordering::Relaxed);
        self.shared.task_call.store(call_ptr, Ordering::Relaxed);

        // Publish task state before the dispatch word, with SeqCst to prevent missed wakeups.
        // `dispatch_lock` makes this thread the only writer.
        let generation = self.shared.dispatch.load(Ordering::Relaxed) >> ACTIVE_BITS;
        let dispatch = ((generation + 1) << ACTIVE_BITS) | active as u64;
        self.shared.dispatch.store(dispatch, Ordering::SeqCst);
        self.dispatch_count.fetch_add(1, Ordering::Relaxed);

        // Unpark only active workers that transitioned to parked state.
        if self.shared.threads_ready.load(Ordering::Acquire) {
            let threads = self
                .shared
                .worker_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for worker_id in 0..active {
                if self.shared.slots[worker_id].parked.load(Ordering::SeqCst) {
                    threads[worker_id].unpark();
                }
            }
        }

        // Wait until all active workers finish touching the stack-borrowed closure.
        // Spin briefly for low-latency dispatches, then sleep on the condvar so idle CPU spin
        // does not steal power budget from the GPU.
        wait_for_completion(&self.shared, active);

        self.shared.task_ctx.store(std::ptr::null_mut(), Ordering::Relaxed);
        self.shared.task_call.store(std::ptr::null_mut(), Ordering::Relaxed);

        if self.shared.panicked.load(Ordering::Acquire) {
            panic!("CpuThreadPool worker panicked during parallel_for_rows");
        }
    }

    /// Hands chunks out so that each worker gets a mix of low and high chunk indices, for loops
    /// whose cost grows with the index.
    pub fn for_each_chunk_zigzag<T: Send>(
        &self,
        data: &mut [T],
        chunk_len: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        let len = data.len();
        let chunks = len.div_ceil(chunk_len);
        let base = SharedMutPtr(data.as_mut_ptr());
        self.parallel_for_rows(chunks, |_, first, last| {
            for step in first..last {
                let index = zigzag_index(step, chunks);
                let start = index * chunk_len;
                let chunk_len = chunk_len.min(len - start);
                // SAFETY: `zigzag_index` is a bijection, so chunks are handed out once each and
                // never overlap, and `data` stays mutably borrowed until every worker is done.
                let chunk =
                    unsafe { std::slice::from_raw_parts_mut(base.get().add(start), chunk_len) };
                f(index, chunk);
            }
        });
    }

    /// Splits `data` into chunks of `chunk_len` elements and runs `f(chunk_index, chunk)` on each.
    pub fn for_each_chunk<T: Send>(
        &self,
        data: &mut [T],
        chunk_len: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        let len = data.len();
        let base = SharedMutPtr(data.as_mut_ptr());
        self.parallel_for_rows(len.div_ceil(chunk_len), |_, first, last| {
            for index in first..last {
                let start = index * chunk_len;
                let chunk_len = chunk_len.min(len - start);
                // SAFETY: chunk indices are handed out once each, so chunks never overlap, and
                // `data` stays mutably borrowed until every worker is done.
                let chunk = unsafe { std::slice::from_raw_parts_mut(base.get().add(start), chunk_len) };
                f(index, chunk);
            }
        });
    }
}

/// A pointer that workers may share because each writes elements no other worker touches.
pub(super) struct SharedMutPtr<T>(pub *mut T);

// SAFETY: every user upholds the disjoint-write rule above.
unsafe impl<T: Send> Sync for SharedMutPtr<T> {}

impl<T> SharedMutPtr<T> {
    pub fn get(&self) -> *mut T {
        self.0
    }
}

impl Drop for CpuThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        if self.shared.threads_ready.load(Ordering::Acquire) {
            let threads = self
                .shared
                .worker_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for t in threads.iter() {
                t.unpark();
            }
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(worker_id: usize, shared: &PoolShared) {
    let mut seen = 0u64;
    while let Some(dispatch) = wait_for_dispatch(worker_id, shared, seen) {
        seen = dispatch;
        let active = active_workers(dispatch);
        if worker_id < active {
            run_share(worker_id, shared);
            let finished = shared.done_count.fetch_add(1, Ordering::SeqCst) + 1;
            if finished == active && shared.caller_waiting.load(Ordering::SeqCst) {
                let _guard = shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                shared.done_cond.notify_all();
            }
        }
    }
}

/// Blocks until the dispatch word differs from `seen`. Returns `None` on shutdown.
fn wait_for_dispatch(worker_id: usize, shared: &PoolShared, seen: u64) -> Option<u64> {
    let mut spins = 0usize;
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            return None;
        }
        let dispatch = shared.dispatch.load(Ordering::Acquire);
        if dispatch != seen {
            return Some(dispatch);
        }
        if spins < SPIN_ITERS_BEFORE_PARK {
            hint::spin_loop();
            spins += 1;
            continue;
        }
        let parked = &shared.slots[worker_id].parked;
        parked.store(true, Ordering::SeqCst);
        if shared.dispatch.load(Ordering::SeqCst) == seen && !shared.shutdown.load(Ordering::SeqCst) {
            thread::park();
        }
        parked.store(false, Ordering::Release);
        spins = 0;
    }
}

/// Bounded short spin followed by condvar wait until all `active` workers report done.
/// Uses SeqCst on `caller_waiting` and `done_count` (Dekker pattern) so no wakeup can be lost.
fn wait_for_completion(shared: &PoolShared, active: usize) {
    for _ in 0..CALLER_SPIN_ITERS {
        if shared.done_count.load(Ordering::Acquire) >= active {
            return;
        }
        hint::spin_loop();
    }
    let mut guard = shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
    shared.caller_waiting.store(true, Ordering::SeqCst);
    while shared.done_count.load(Ordering::SeqCst) < active {
        guard = shared.done_cond.wait(guard).unwrap_or_else(|e| e.into_inner());
    }
    shared.caller_waiting.store(false, Ordering::Release);
}

fn run_share(worker_id: usize, shared: &PoolShared) {
    let total_rows = shared.total_rows.load(Ordering::Relaxed);
    let chunk_rows = shared.chunk_rows.load(Ordering::Relaxed);
    let num_chunks = total_rows.div_ceil(chunk_rows);
    let ctx = shared.task_ctx.load(Ordering::Relaxed);
    let call_ptr = shared.task_call.load(Ordering::Relaxed);
    // SAFETY: this worker counts towards `active`, so the caller keeps the task fields and the
    // closure behind `ctx` alive until `done_count` includes it. `call_ptr` was stored from a
    // matching TaskTrampoline.
    let call: TaskTrampoline = unsafe { std::mem::transmute(call_ptr) };
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        loop {
            if shared.panicked.load(Ordering::Relaxed) {
                break;
            }
            let chunk_idx = shared.next_chunk.fetch_add(1, Ordering::Relaxed);
            if chunk_idx >= num_chunks {
                break;
            }
            let row_start = chunk_idx * chunk_rows;
            let row_end = row_start.saturating_add(chunk_rows).min(total_rows);
            unsafe {
                call(ctx, worker_id, row_start, row_end);
            }
        }
    }));
    if result.is_err() {
        shared.panicked.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn physical_core_count_never_defaults_to_smt_32() {
        assert_eq!(physical_core_count_from_logical(32), 16);
        assert_eq!(physical_core_count_from_logical(64), 16);
        assert_eq!(physical_core_count_from_logical(16), 8);
        assert_eq!(physical_core_count_from_logical(8), 4);
        assert_eq!(physical_core_count_from_logical(2), 1);
        assert_eq!(physical_core_count_from_logical(1), 1);
        let default = default_physical_core_count();
        assert!((1..=DEFAULT_PHYSICAL_CORES).contains(&default));
    }

    #[test]
    fn worker_affinity_alternates_between_the_two_ccds() {
        let cpus: Vec<usize> = (0..16)
            .map(|id| logical_cpu_for_worker(id, 32).unwrap())
            .collect();
        assert_eq!(
            cpus,
            vec![0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30]
        );
    }

    #[test]
    fn dynamic_chunk_rows_is_small_and_bounded() {
        assert_eq!(dynamic_chunk_rows(0, 16), 1);
        assert_eq!(dynamic_chunk_rows(1, 16), 1);
        assert_eq!(dynamic_chunk_rows(5, 5), 1);
        assert_eq!(dynamic_chunk_rows(100, 16), 2);
        assert_eq!(dynamic_chunk_rows(4096, 16), MAX_DYNAMIC_CHUNK_ROWS);
        assert_eq!(dynamic_chunk_rows(100_000, 16), MAX_DYNAMIC_CHUNK_ROWS);
    }

    #[test]
    fn dynamic_claiming_covers_every_row_exactly_once() {
        let pool = CpuThreadPool::new(8).unwrap();
        let row_counts = [0usize, 1, 2, 3, 7, 8, 9, 17, 100, 256, 257, 1003, 10_000, 50_003];
        for width in [1usize, 3, 8] {
            pool.set_width(width);
            for &total_rows in &row_counts {
                let hits: Vec<AtomicUsize> = (0..total_rows).map(|_| AtomicUsize::new(0)).collect();
                pool.parallel_for_rows(total_rows, |worker_id, start, end| {
                    assert!(worker_id < width, "worker {worker_id} exceeded width {width}");
                    assert!(start < end, "empty chunk [{start}, {end}) for total_rows={total_rows}");
                    assert!(end <= total_rows, "chunk end {end} > total_rows={total_rows}");
                    for hit in &hits[start..end] {
                        hit.fetch_add(1, Ordering::Relaxed);
                    }
                });
                for (row, hit) in hits.iter().enumerate() {
                    assert_eq!(
                        hit.load(Ordering::Relaxed),
                        1,
                        "width={width} total_rows={total_rows} row={row} count != 1"
                    );
                }
            }
        }
    }

    #[test]
    fn thread_pool_rejects_zero_threads() {
        assert!(CpuThreadPool::new(0).is_err());
    }

    #[test]
    fn thread_pool_executes_parallel_rows_and_survives_park_wake() {
        let pool = CpuThreadPool::new_default().unwrap();
        let n = 1024usize;
        let out = vec![0u32; n];
        let out_ptr = out.as_ptr() as usize;

        pool.parallel_for_rows(n, |worker_id, start, end| {
            // SAFETY: worker ranges [start, end) are strictly disjoint.
            let base = out_ptr as *mut u32;
            for i in start..end {
                unsafe {
                    *base.add(i) = (i as u32) ^ ((worker_id as u32) << 16);
                }
            }
        });

        let seen = AtomicUsize::new(0);
        for (i, &val) in out.iter().enumerate() {
            assert_eq!(val & 0xFFFF, i as u32);
            seen.fetch_add(1, Ordering::Relaxed);
        }
        assert_eq!(seen.load(Ordering::Relaxed), n);

        // Second dispatch tests wake after spin window.
        thread::sleep(std::time::Duration::from_millis(5));
        let sum = AtomicU64::new(0);
        pool.parallel_for_rows(257, |_, start, end| {
            let mut local = 0u64;
            for i in start..end {
                local += i as u64;
            }
            sum.fetch_add(local, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (256 * 257) / 2);
        assert_eq!(pool.dispatch_count(), 2);
    }

    #[test]
    fn a_narrowed_pool_uses_only_that_many_workers() {
        let pool = CpuThreadPool::new(8).unwrap();
        let check = |pool: &CpuThreadPool, used: usize| {
            let mask = AtomicUsize::new(0);
            pool.parallel_for_rows(100, |worker, _, _| {
                mask.fetch_or(1usize << worker, Ordering::Relaxed);
            });
            let seen = mask.into_inner();
            assert_ne!(seen, 0, "no worker ran");
            assert_eq!(
                seen & !((1usize << used) - 1),
                0,
                "worker >= {used} ran: mask={seen:#b}"
            );
        };
        for (asked, used) in [(3, 3), (0, 1), (99, 8)] {
            pool.set_width(asked);
            check(&pool, used);
        }
    }

    #[test]
    fn narrow_task_followed_by_wide_task_runs_each_row_once() {
        let pool = CpuThreadPool::new(8).unwrap();
        for round in 0..20_000usize {
            let narrow = 2 + round % 3;
            pool.parallel_for_rows(narrow, |_, _, _| {});
            let hits: [AtomicUsize; 8] = std::array::from_fn(|_| AtomicUsize::new(0));
            pool.parallel_for_rows(8, |_, start, end| {
                for hit in &hits[start..end] {
                    hit.fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}: {hits:?}");
        }
    }

    #[test]
    fn for_each_chunk_visits_every_element_including_a_short_tail() {
        let pool = CpuThreadPool::new(4).unwrap();
        let mut data = vec![0usize; 103];
        pool.for_each_chunk(&mut data, 10, |index, chunk| {
            for (offset, value) in chunk.iter_mut().enumerate() {
                *value += index * 10 + offset;
            }
        });
        assert!(data.iter().enumerate().all(|(i, &v)| v == i));
    }
}

#[cfg(test)]
mod zigzag_tests {
    use super::zigzag_index;

    #[test]
    fn zigzag_visits_every_index_exactly_once() {
        for total in 1usize..40 {
            let mut seen = vec![false; total];
            for step in 0..total {
                let index = zigzag_index(step, total);
                assert!(!seen[index], "total={total} repeated {index}");
                seen[index] = true;
            }
        }
    }
}
