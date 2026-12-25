use std::collections::VecDeque;
use std::fmt::Display;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use crate::cuda::CudaContext;
use crate::error::{Result, TandemError};
use crate::io::ReadBuffer;
use crate::kv_cache::{BlockId, BlockState, KV_BLOCK_SIZE, PagedKvManager};
use crate::memory::{HostRamSnapshot, MIN_FREE_HOST_RAM_FLOOR_BYTES, PinnedSlots};
use crate::prefix_store::buffers::BufferPool;
use crate::prefix_store::disk::{ReadDone, ReadJob, ReadOutcome, SegmentDisk, WriteDone, WriteJob};
use crate::prefix_store::folder::{Opened, StoreFolder};
use crate::prefix_store::format::{MAX_SEGMENT_BLOCKS, SegmentHeader, StoreKey};
use crate::prefix_store::index::{PrefixChain, SegmentIndex, SegmentPlan, used_at};
use crate::prefix_store::transfer::SegmentWindow;
use crate::scheduler::ContinuousBatcher;
use crate::server::engine_loop::StepEngine;

const CONTEXT: &str = "PromptKeeper";
const SEGMENT_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
const STAGING_SLOTS: usize = 4;
const READER_THREADS: usize = 4;
const MIN_USEFUL_BLOCKS: usize = 8;
const IDLE_WAIT: Duration = Duration::from_millis(1);
const RESTORE_LIMIT: Duration = Duration::from_secs(2);
const CLOSE_LIMIT: Duration = Duration::from_secs(5);
const MAX_QUEUED_SAVES: usize = 16;
const FIRST_RESTORE_SEQUENCE: u64 = 1 << 63;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreOptions {
    pub dir: PathBuf,
    pub limit_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeeperCounters {
    pub restored_blocks: u64,
    pub saved_blocks: u64,
    pub refused_files: u64,
    pub files_of_other_settings: u64,
    pub failed_writes: u64,
    pub failed_deletes: u64,
}

struct Restore<T> {
    sequence: u64,
    since: Instant,
    limit: Duration,
    tokens: Vec<u32>,
    full_blocks: usize,
    waiting: T,
    running: Option<Running>,
}

impl<T> Restore<T> {
    fn is_overdue(&self, now: Instant) -> bool {
        now.duration_since(self.since) > self.limit
    }

    fn release(self) -> Released<T> {
        Released { waiting: self.waiting, since: self.since }
    }
}

#[derive(Debug)]
pub struct Released<T> {
    pub waiting: T,
    pub since: Instant,
}

struct Running {
    live_blocks: usize,
    blocks: Vec<BlockId>,
    plans: Vec<SegmentPlan>,
    requested: usize,
    settled: Vec<Option<bool>>,
}

impl Running {
    fn ready_blocks(&self) -> usize {
        let ready = self.plans.iter().zip(&self.settled).take_while(|(_, settled)| **settled == Some(true));
        ready.last().map_or(self.live_blocks, |(plan, _)| plan.end_block())
    }

    fn is_over(&self) -> bool {
        self.settled.iter().find(|settled| **settled != Some(true)).is_none_or(Option::is_some)
    }
}

struct Save {
    tokens: Vec<u32>,
    chain: PrefixChain,
    started: SystemTime,
    next_block: usize,
    replaces: Option<SegmentPlan>,
}

pub trait SavedPrompts<T> {
    fn has_work(&self) -> bool;
    fn hold(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        deadline: Duration,
        waiting: T,
        kv: &PagedKvManager,
        batcher: &ContinuousBatcher,
    ) -> Option<T>;
    fn remember(&mut self, tokens: &[u32]);
    fn pump<E: StepEngine>(
        &mut self,
        engine: &mut E,
        batcher: &mut ContinuousBatcher,
        idle: bool,
    ) -> Vec<Released<T>>;
    fn close<E: StepEngine>(&mut self, engine: &mut E, batcher: &ContinuousBatcher);
    fn take_held(&mut self) -> Vec<T>;
    fn counters(&self) -> Option<KeeperCounters> {
        None
    }
}

#[derive(Debug)]
pub enum NoPrompts {}

impl<T> SavedPrompts<T> for NoPrompts {
    fn has_work(&self) -> bool {
        match *self {}
    }

    fn hold(
        &mut self,
        _: &[u32],
        _: usize,
        _: Duration,
        _: T,
        _: &PagedKvManager,
        _: &ContinuousBatcher,
    ) -> Option<T> {
        match *self {}
    }

    fn remember(&mut self, _: &[u32]) {
        match *self {}
    }

    fn pump<E: StepEngine>(&mut self, _: &mut E, _: &mut ContinuousBatcher, _: bool) -> Vec<Released<T>> {
        match *self {}
    }

    fn close<E: StepEngine>(&mut self, _: &mut E, _: &ContinuousBatcher) {
        match *self {}
    }

    fn take_held(&mut self) -> Vec<T> {
        match *self {}
    }
}

pub struct PromptKeeper<T, P: BufferPool = PinnedSlots> {
    disk: SegmentDisk<P::Buffer>,
    slots: P,
    index: SegmentIndex,
    key: StoreKey,
    segment_blocks: usize,
    restores: VecDeque<Restore<T>>,
    queued_saves: VecDeque<Vec<u32>>,
    save: Option<Save>,
    bytes_in_flight: u64,
    writes_in_flight: usize,
    disk_moved: Instant,
    next_sequence: u64,
    counters: KeeperCounters,
    _folder_lock: Option<File>,
}

impl<T> PromptKeeper<T> {
    pub fn open(ctx: &CudaContext, options: &StoreOptions, key: StoreKey) -> Result<Opened<Self>> {
        let dir = &options.dir;
        let StoreFolder { owner, lock } = match StoreFolder::claim(dir)? {
            Opened::Ready(folder) => folder,
            Opened::Off(reason) => return Ok(Opened::Off(reason)),
        };
        let block_bytes = usize::try_from(key.block_bytes)
            .ok()
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| TandemError::invalid_input(CONTEXT, "the KV block size is out of range"))?;
        let segment_blocks = (SEGMENT_PAYLOAD_BYTES / block_bytes).clamp(1, MAX_SEGMENT_BLOCKS);
        let slot_bytes = segment_blocks * block_bytes;
        let available = HostRamSnapshot::query()?.available_physical_bytes;
        let slot_count = staging_slots(available, slot_bytes);
        if slot_count == 0 {
            return Ok(Opened::Off("its buffers would leave less than 1 GiB of memory free".to_string()));
        }
        let slots = PinnedSlots::new(ctx, slot_count, slot_bytes)?;
        let index = SegmentIndex::scan(dir, key, options.limit_bytes)?;
        let keeper = Self::with_parts(SegmentDisk::start(owner, READER_THREADS)?, slots, index, key, segment_blocks);
        Ok(Opened::Ready(Self { _folder_lock: Some(lock), ..keeper }))
    }
}

impl<T, P: BufferPool> PromptKeeper<T, P> {
    pub fn with_parts(
        disk: SegmentDisk<P::Buffer>,
        slots: P,
        index: SegmentIndex,
        key: StoreKey,
        segment_blocks: usize,
    ) -> Self {
        let counters = report_unused_files(&index);
        Self {
            disk,
            slots,
            index,
            key,
            segment_blocks,
            restores: VecDeque::new(),
            queued_saves: VecDeque::new(),
            save: None,
            bytes_in_flight: 0,
            writes_in_flight: 0,
            disk_moved: Instant::now(),
            next_sequence: FIRST_RESTORE_SEQUENCE,
            counters,
            _folder_lock: None,
        }
    }

    pub fn counters(&self) -> KeeperCounters {
        self.counters
    }

    pub fn stored_bytes(&self) -> u64 {
        self.index.total_bytes()
    }

    pub fn is_settled(&self) -> bool {
        self.restores.is_empty() && !self.is_saving() && self.writes_in_flight == 0
    }

    fn is_saving(&self) -> bool {
        self.save.is_some() || !self.queued_saves.is_empty()
    }

    fn is_stuck(&self) -> bool {
        self.slots.lent() > 0 && self.disk_moved.elapsed() > RESTORE_LIMIT
    }

    fn take_buffer(&mut self) -> Option<P::Buffer> {
        let was_idle = self.slots.lent() == 0;
        let buffer = self.slots.take()?;
        if was_idle {
            self.disk_moved = Instant::now();
        }
        Some(buffer)
    }

    fn give_back(&mut self, buffer: P::Buffer) {
        self.disk_moved = Instant::now();
        self.slots.give_back(buffer);
    }

    fn plan_restore(
        &self,
        tokens: &[u32],
        since: Instant,
        kv: &PagedKvManager,
        batcher: &ContinuousBatcher,
    ) -> Option<(usize, Vec<SegmentPlan>)> {
        let live_blocks = batcher.cached_prefix(tokens, kv);
        let live = live_blocks.len();
        let mut plans = self.index.lookup(&PrefixChain::new(tokens));
        plans.retain(|plan| plan.end_block() > live);
        let end = plans.last()?.end_block();
        let owed = batcher.active_count() + batcher.blocks_owed_since_before(since, kv);
        let leaves_room = leaves_room(tokens.len() + 2, &live_blocks, kv, owed);
        (end >= live + MIN_USEFUL_BLOCKS && leaves_room).then_some((live, plans))
    }

    fn start_restore(
        &mut self,
        restore: &Restore<T>,
        kv: &mut PagedKvManager,
        batcher: &ContinuousBatcher,
    ) -> Option<Running> {
        let (live_blocks, plans) = self.plan_restore(&restore.tokens, restore.since, kv, batcher)?;
        let end = plans.last()?.end_block();
        let hashes = PrefixChain::new(&restore.tokens).hashes;
        kv.prepare(end - live_blocks);
        kv.allocate_sequence(restore.sequence, 0).ok()?;
        let claimed = hashes[..live_blocks]
            .iter()
            .all(|&hash| matches!(kv.attach_prefix_block(restore.sequence, hash), Ok(Some(_))))
            && (live_blocks..end)
                .all(|block| kv.append_token_slot(restore.sequence, (block + 1) * KV_BLOCK_SIZE).is_ok());
        let blocks = kv.block_table(restore.sequence).map(<[BlockId]>::to_vec).filter(|_| claimed);
        let Some(blocks) = blocks else {
            kv.release_sequence(restore.sequence);
            return None;
        };
        let settled = vec![None; plans.len()];
        Some(Running { live_blocks, blocks, plans, requested: 0, settled })
    }

    fn advance_restore<E: StepEngine>(
        &mut self,
        sequence: u64,
        running: &mut Running,
        engine: &mut E,
        wait: Duration,
    ) -> Result<()> {
        self.request_reads(sequence, running)?;
        let mut wait = wait;
        while let Some(done) = self.disk.next_read(wait)? {
            wait = Duration::ZERO;
            self.settle_read(done, sequence, running, engine);
        }
        self.request_reads(sequence, running)
    }

    fn request_reads(&mut self, sequence: u64, running: &mut Running) -> Result<()> {
        let now = SystemTime::now();
        while running.requested < running.plans.len() && let Some(buffer) = self.take_buffer() {
            let segment = running.requested;
            let plan = running.plans[segment].clone();
            let used = used_at(now, plan.header.first_block);
            self.index.touch(&plan.path, used);
            self.disk.read(ReadJob { ticket: sequence, segment, plan, used, buffer })?;
            running.requested += 1;
        }
        Ok(())
    }

    fn settle_read<E: StepEngine>(
        &mut self,
        done: ReadDone<P::Buffer>,
        sequence: u64,
        running: &mut Running,
        engine: &mut E,
    ) {
        let (ticket, segment) = (done.ticket, done.segment);
        let Some(mut slot) = self.accept_read(done) else {
            if ticket == sequence {
                running.settled[segment] = Some(false);
            }
            return;
        };
        if ticket == sequence {
            let uploaded = upload(engine, running, segment, slot.bytes_mut());
            if let Err(err) = &uploaded {
                eprintln!("[tandem] could not restore a saved prompt, so it is read again: {err}");
            }
            running.settled[segment] = Some(uploaded.is_ok());
        }
        self.give_back(slot);
    }

    fn finish_restore<E: StepEngine>(
        &mut self,
        restore: &Restore<T>,
        running: &Running,
        engine: &mut E,
        batcher: &mut ContinuousBatcher,
    ) {
        let ready = running.ready_blocks();
        self.counters.restored_blocks += (ready - running.live_blocks) as u64;
        let tokens = &restore.tokens[..ready * KV_BLOCK_SIZE];
        batcher.publish_prefix(tokens, &running.blocks[..ready], engine.kv_mut());
        engine.kv_mut().release_sequence(restore.sequence);
    }

    fn pump_restores<E: StepEngine>(
        &mut self,
        engine: &mut E,
        batcher: &mut ContinuousBatcher,
        wait: Duration,
    ) -> Vec<Released<T>> {
        let now = Instant::now();
        let mut released = Vec::new();
        let mut promised = 0;
        while let Some(mut restore) = self.restores.pop_front() {
            promised += restore.full_blocks;
            let fits = released.is_empty() || promised + batcher.active_count() <= engine.kv().allocatable_blocks();
            if restore.running.is_none() && (self.is_stuck() || restore.is_overdue(now) || !fits) {
                released.push(restore.release());
                continue;
            }
            let running = restore.running.take().or_else(|| self.start_restore(&restore, engine.kv_mut(), batcher));
            if let Some(mut running) = running {
                let wait = if released.is_empty() { wait } else { Duration::ZERO };
                let advanced = self.advance_restore(restore.sequence, &mut running, engine, wait);
                let overdue = self.restores.iter().filter(|held| held.is_overdue(now)).map(|held| held.full_blocks);
                let owed = overdue.max().unwrap_or(0).max(batcher.active_count());
                let is_short_of_blocks = engine.kv().allocatable_blocks() < owed;
                let is_ending = running.is_over() || restore.is_overdue(now) || self.is_stuck() || is_short_of_blocks;
                if advanced.is_ok() && !is_ending {
                    self.restores.push_front(Restore { running: Some(running), ..restore });
                    break;
                }
                self.finish_restore(&restore, &running, engine, batcher);
            }
            released.push(restore.release());
        }
        let (overdue, held) = std::mem::take(&mut self.restores)
            .into_iter()
            .partition::<VecDeque<_>, _>(|restore| restore.running.is_none() && restore.is_overdue(now));
        self.restores = held;
        released.extend(overdue.into_iter().map(Restore::release));
        released
    }

    fn accept_read(&mut self, done: ReadDone<P::Buffer>) -> Option<P::Buffer> {
        let (ReadOutcome::Damaged(reason) | ReadOutcome::Unreadable(reason)) = done.outcome else {
            return Some(done.buffer);
        };
        report_refused(&done.path, &reason);
        self.index.remove(&done.path);
        done.left_behind.into_iter().for_each(|left| self.index.count_left_behind(left));
        self.counters.refused_files += 1;
        self.give_back(done.buffer);
        None
    }

    fn collect_late_reads(&mut self, wait: Duration) {
        let mut wait = wait;
        while let Ok(Some(done)) = self.disk.next_read(wait) {
            wait = Duration::ZERO;
            if let Some(slot) = self.accept_read(done) {
                self.give_back(slot);
            }
        }
    }

    fn wait_for_buffer(&mut self, wait: Duration) {
        if self.writes_in_flight > 0 {
            self.collect_writes(wait);
        } else {
            self.collect_late_reads(wait);
        }
    }

    fn pump_save<E: StepEngine>(&mut self, engine: &mut E, batcher: &ContinuousBatcher, wait: Duration) {
        let Some(mut save) = self.save.take() else {
            if self.writes_in_flight > 0 {
                self.collect_writes(wait);
            } else if let Some(tokens) = self.queued_saves.pop_front() {
                match self.plan_save(tokens) {
                    Ok(save) => self.save = save,
                    Err(err) => eprintln!("[tandem] could not save a prompt: {err}"),
                }
            }
            return;
        };
        let Some(slot) = self.take_buffer() else {
            self.save = Some(save);
            self.wait_for_buffer(wait);
            return;
        };
        match self.save_segment(&mut save, slot, engine, batcher) {
            Ok(true) => self.save = Some(save),
            Ok(false) => {}
            Err(err) => {
                eprintln!("[tandem] could not save a prompt: {err}");
                self.counters.failed_writes += 1;
            }
        }
    }

    fn plan_save(&mut self, tokens: Vec<u32>) -> Result<Option<Save>> {
        let chain = PrefixChain::new(&tokens);
        let stored = self.index.lookup(&chain);
        let now = SystemTime::now();
        let mut touch = Vec::with_capacity(stored.len());
        for plan in &stored {
            let used = used_at(now, plan.header.first_block);
            self.index.touch(&plan.path, used);
            touch.push((plan.path.clone(), used));
        }
        if !touch.is_empty() {
            self.disk.touch(touch)?;
        }
        let end = stored.last().map_or(0, SegmentPlan::end_block);
        if end >= chain.len() {
            return Ok(None);
        }
        let short_tail = stored.last().filter(|plan| {
            plan.usable_blocks == plan.header.blocks() && plan.usable_blocks < self.segment_blocks.div_ceil(2)
        });
        let next_block = short_tail.map_or(end, |plan| plan.header.first_block);
        let replaces = short_tail.cloned();
        Ok(Some(Save { tokens, chain, started: now, next_block, replaces }))
    }

    fn save_segment<E: StepEngine>(
        &mut self,
        save: &mut Save,
        mut slot: P::Buffer,
        engine: &mut E,
        batcher: &ContinuousBatcher,
    ) -> Result<bool> {
        let live = batcher.cached_prefix(&save.tokens, engine.kv());
        let end = live.len().min(save.next_block + self.segment_blocks);
        let segment = save.next_block..end.max(save.next_block);
        let header = SegmentHeader {
            key: self.key,
            first_block: segment.start,
            tokens: save.chain.tokens[..segment.end].to_vec(),
            payload_checksum: 0,
        };
        let bytes = header.file_bytes();
        let own = self.index.lookup(&save.chain);
        let already_saved = save.replaces.as_ref().map_or(segment.start, SegmentPlan::end_block);
        if segment.end <= already_saved || engine.block_io().is_none() {
            self.slots.give_back(slot);
            return Ok(false);
        }
        let window = SegmentWindow { segment_blocks: segment.len(), first: 0 };
        let copied = engine
            .block_io()
            .expect("checked block_io above")
            .copy_out(window, &live[segment.clone()], slot.bytes_mut());
        if let Err(err) = copied {
            self.slots.give_back(slot);
            return Err(err);
        }
        let Some(delete) = self.index.make_room(bytes + self.bytes_in_flight, &own) else {
            self.slots.give_back(slot);
            return Ok(false);
        };
        let path = self.index.path_for(&header, save.chain.hashes[segment.end - 1]);
        let used = used_at(save.started, segment.start);
        let replaces = save.replaces.take().map(|plan| plan.path);
        self.disk.write(WriteJob { path, header, used, buffer: slot, replaces, delete })?;
        self.writes_in_flight += 1;
        self.bytes_in_flight += bytes;
        save.next_block = segment.end;
        Ok(save.next_block < save.chain.len())
    }

    fn collect_writes(&mut self, wait: Duration) {
        let mut wait = wait;
        while self.writes_in_flight > 0 {
            let Ok(Some(done)) = self.disk.next_write(wait) else {
                return;
            };
            wait = Duration::ZERO;
            self.settle_write(done);
        }
    }

    fn settle_write(&mut self, done: WriteDone<P::Buffer>) {
        let WriteDone { path, header, used, replaces, buffer, outcome, left_behind } = done;
        self.give_back(buffer);
        self.writes_in_flight -= 1;
        let blocks = header.blocks() as u64;
        self.bytes_in_flight -= header.file_bytes();
        match outcome {
            Ok(bytes) => {
                self.counters.saved_blocks += blocks;
                self.index.insert(path, Arc::new(header), bytes, used);
                if let Some(old) = replaces {
                    self.index.remove(&old);
                }
            }
            Err(err) => {
                eprintln!("[tandem] could not save a prompt: {err}");
                self.counters.failed_writes += 1;
                self.save = None;
            }
        }
        self.counters.failed_deletes += left_behind.len() as u64;
        left_behind.into_iter().for_each(|left| self.index.count_left_behind(left));
    }
}

impl<T, P: BufferPool> SavedPrompts<T> for PromptKeeper<T, P> {
    fn has_work(&self) -> bool {
        let can_save = !self.is_stuck() && self.slots.lent() < self.slots.slot_count();
        !self.restores.is_empty() || (self.is_saving() && can_save)
    }

    fn hold(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        deadline: Duration,
        waiting: T,
        kv: &PagedKvManager,
        batcher: &ContinuousBatcher,
    ) -> Option<T> {
        let reusable = &prompt[..prompt.len().saturating_sub(1)];
        let since = Instant::now();
        if self.is_stuck() || self.plan_restore(reusable, since, kv, batcher).is_none() {
            return Some(waiting);
        }
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        self.restores.push_back(Restore {
            sequence,
            since,
            limit: RESTORE_LIMIT.min(deadline / 2),
            tokens: reusable.to_vec(),
            full_blocks: PagedKvManager::blocks_for_tokens(prompt.len().saturating_add(max_tokens)),
            waiting,
            running: None,
        });
        None
    }

    fn remember(&mut self, tokens: &[u32]) {
        if tokens.len() < MIN_USEFUL_BLOCKS * KV_BLOCK_SIZE {
            return;
        }
        if self.queued_saves.len() == MAX_QUEUED_SAVES {
            self.queued_saves.pop_front();
        }
        self.queued_saves.push_back(tokens.to_vec());
    }

    fn pump<E: StepEngine>(
        &mut self,
        engine: &mut E,
        batcher: &mut ContinuousBatcher,
        idle: bool,
    ) -> Vec<Released<T>> {
        let wait = if idle { IDLE_WAIT } else { Duration::ZERO };
        self.collect_writes(Duration::ZERO);
        if self.restores.is_empty() {
            self.collect_late_reads(Duration::ZERO);
            self.pump_save(engine, batcher, wait);
            return Vec::new();
        }
        let wait = if batcher.active_count() == 0 { IDLE_WAIT } else { Duration::ZERO };
        self.pump_restores(engine, batcher, wait)
    }

    fn close<E: StepEngine>(&mut self, engine: &mut E, batcher: &ContinuousBatcher) {
        let started = Instant::now();
        while (self.is_saving() || self.writes_in_flight > 0 || self.slots.lent() > 0)
            && started.elapsed() < CLOSE_LIMIT
        {
            if self.is_saving() {
                self.pump_save(engine, batcher, IDLE_WAIT);
            }
            self.collect_writes(IDLE_WAIT);
            self.collect_late_reads(Duration::ZERO);
        }
        self.disk.stop_workers();
        self.collect_writes(Duration::ZERO);
        self.collect_late_reads(Duration::ZERO);
    }

    fn take_held(&mut self) -> Vec<T> {
        self.restores.drain(..).map(|restore| restore.waiting).collect()
    }

    fn counters(&self) -> Option<KeeperCounters> {
        Some(self.counters)
    }
}

fn report_refused(path: &Path, reason: &dyn Display) {
    eprintln!("[tandem] ignoring saved prompt {}: {reason}", path.display());
}

fn report_unused_files(index: &SegmentIndex) -> KeeperCounters {
    index.refused().iter().chain(index.unreadable()).for_each(|(path, reason)| report_refused(path, reason));
    let others = index.of_other_settings();
    if others > 0 {
        eprintln!("[tandem] {others} files of saved prompts belong to another model, draft model, version, KV format or layer split and are not used");
    }
    KeeperCounters {
        refused_files: index.refused().len() as u64,
        files_of_other_settings: others as u64,
        ..KeeperCounters::default()
    }
}

fn leaves_room(tokens: usize, live: &[BlockId], kv: &PagedKvManager, owed: usize) -> bool {
    let is_shared = |block: &&BlockId| kv.block_meta(**block).is_some_and(|meta| meta.state == BlockState::Active);
    let shared = live.iter().filter(is_shared).count();
    let needed = PagedKvManager::blocks_for_tokens(tokens).saturating_sub(shared);
    needed + owed <= kv.allocatable_blocks()
}

fn staging_slots(available_bytes: usize, slot_bytes: usize) -> usize {
    (available_bytes.saturating_sub(MIN_FREE_HOST_RAM_FLOOR_BYTES) / slot_bytes).min(STAGING_SLOTS)
}

fn upload<E: StepEngine>(engine: &mut E, running: &Running, segment: usize, payload: &[u8]) -> Result<()> {
    let plan = &running.plans[segment];
    let first = running.live_blocks.max(plan.header.first_block);
    let window = SegmentWindow { segment_blocks: plan.header.blocks(), first: first - plan.header.first_block };
    let io = engine
        .block_io()
        .ok_or_else(|| TandemError::invalid_input(CONTEXT, "this engine cannot restore KV blocks"))?;
    io.copy_in(window, &running.blocks[first..plan.end_block()], payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buffers_never_take_the_last_gibibyte_of_memory() {
        let slot = 16 << 20;
        let floor = MIN_FREE_HOST_RAM_FLOOR_BYTES;
        assert_eq!(staging_slots(floor + 100 * slot, slot), STAGING_SLOTS);
        assert_eq!(staging_slots(floor + 2 * slot, slot), 2);
        assert_eq!(staging_slots(floor + slot, slot), 1);
        assert_eq!(staging_slots(floor + slot - 1, slot), 0);
        assert_eq!(staging_slots(0, slot), 0);
    }
}
