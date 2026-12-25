#[cfg(windows)]
use std::fs::OpenOptions;
use std::fs::{self, File, FileTimes};
use std::io::Write;
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

use crate::error::{Result, TandemError};
use crate::io::ReadBuffer;
use crate::io::parallel_read::{io_error, read_exact_at};
use crate::prefix_store::checksum::Checksum;
use crate::prefix_store::format::SegmentHeader;
use crate::prefix_store::index::{LeftBehind, SegmentIndex, SegmentPlan, is_unreadable, read_header_from};
use crate::prefix_store::private_file::OwnerOnly;

const CONTEXT: &str = "prefix_store::disk";
#[cfg(windows)]
const GENERIC_READ: u32 = 0x8000_0000;
#[cfg(windows)]
const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
const STOP_LIMIT: Duration = Duration::from_secs(5);
const STOP_POLL: Duration = Duration::from_millis(1);

pub struct ReadJob<B> {
    pub ticket: u64,
    pub segment: usize,
    pub plan: SegmentPlan,
    pub used: SystemTime,
    pub buffer: B,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadOutcome {
    Verified,
    Damaged(String),
    Unreadable(String),
}

pub trait SegmentRead: Fn(&SegmentPlan, SystemTime, &mut [u8]) -> ReadOutcome + Send + Sync + 'static {}

impl<F: Fn(&SegmentPlan, SystemTime, &mut [u8]) -> ReadOutcome + Send + Sync + 'static> SegmentRead for F {}

pub struct ReadDone<B> {
    pub ticket: u64,
    pub segment: usize,
    pub path: PathBuf,
    pub buffer: B,
    pub outcome: ReadOutcome,
    pub left_behind: Option<LeftBehind>,
}

pub struct WriteJob<B> {
    pub path: PathBuf,
    pub header: SegmentHeader,
    pub used: SystemTime,
    pub buffer: B,
    pub replaces: Option<PathBuf>,
    pub delete: Vec<PathBuf>,
}

enum WriterJob<B> {
    Touch(Vec<(PathBuf, SystemTime)>),
    Write(WriteJob<B>),
}

pub struct WriteDone<B> {
    pub path: PathBuf,
    pub header: SegmentHeader,
    pub used: SystemTime,
    pub replaces: Option<PathBuf>,
    pub buffer: B,
    pub outcome: Result<u64>,
    pub left_behind: Vec<LeftBehind>,
}

pub struct SegmentDisk<B> {
    reads: Option<Sender<ReadJob<B>>>,
    read_done: Receiver<ReadDone<B>>,
    writes: Option<Sender<WriterJob<B>>>,
    write_done: Receiver<WriteDone<B>>,
    threads: Vec<JoinHandle<()>>,
}

impl<B: ReadBuffer + 'static> SegmentDisk<B> {
    pub fn start(owner: OwnerOnly, readers: usize) -> Result<Self> {
        Self::start_with(owner, readers, read_segment)
    }

    pub fn start_with(owner: OwnerOnly, readers: usize, read: impl SegmentRead) -> Result<Self> {
        let (reads, read_jobs) = channel::<ReadJob<B>>();
        let (read_results, read_done) = channel();
        let (writes, write_jobs) = channel::<WriterJob<B>>();
        let (write_results, write_done) = channel();
        let read_jobs = Arc::new(Mutex::new(read_jobs));
        let read = Arc::new(read);
        let mut threads = Vec::with_capacity(readers + 1);
        for _ in 0..readers.max(1) {
            let (jobs, results, read) = (Arc::clone(&read_jobs), read_results.clone(), Arc::clone(&read));
            threads.push(spawn("tandem-prompt-read", move || serve_reads(&jobs, &results, &*read))?);
        }
        threads.push(spawn("tandem-prompt-write", move || serve_writes(&owner, &write_jobs, &write_results))?);
        Ok(Self { reads: Some(reads), read_done, writes: Some(writes), write_done, threads })
    }

    pub fn read(&self, job: ReadJob<B>) -> Result<()> {
        let sent = self.reads.as_ref().is_some_and(|reads| reads.send(job).is_ok());
        sent.then_some(()).ok_or_else(stopped)
    }

    pub fn write(&self, job: WriteJob<B>) -> Result<()> {
        self.send_to_writer(WriterJob::Write(job))
    }

    pub fn touch(&self, files: Vec<(PathBuf, SystemTime)>) -> Result<()> {
        self.send_to_writer(WriterJob::Touch(files))
    }

    fn send_to_writer(&self, job: WriterJob<B>) -> Result<()> {
        let sent = self.writes.as_ref().is_some_and(|writes| writes.send(job).is_ok());
        sent.then_some(()).ok_or_else(stopped)
    }

    pub fn next_read(&self, wait: Duration) -> Result<Option<ReadDone<B>>> {
        next(&self.read_done, wait)
    }

    pub fn next_write(&self, wait: Duration) -> Result<Option<WriteDone<B>>> {
        next(&self.write_done, wait)
    }
}

impl<B> SegmentDisk<B> {
    pub fn stop_workers(&mut self) {
        self.reads = None;
        self.writes = None;
        let started = Instant::now();
        while self.threads.iter().any(|thread| !thread.is_finished()) && started.elapsed() < STOP_LIMIT {
            thread::sleep(STOP_POLL);
        }
        for thread in self.threads.drain(..) {
            if thread.is_finished() {
                let _ = thread.join();
            } else {
                eprintln!("[tandem] prompt store worker did not stop within {:?}; detaching", STOP_LIMIT);
            }
        }
    }
}

impl<B> Drop for SegmentDisk<B> {
    fn drop(&mut self) {
        self.stop_workers();
    }
}

fn next<T>(results: &Receiver<T>, wait: Duration) -> Result<Option<T>> {
    match results.recv_timeout(wait) {
        Ok(done) => Ok(Some(done)),
        Err(RecvTimeoutError::Timeout) => Ok(None),
        Err(RecvTimeoutError::Disconnected) => Err(stopped()),
    }
}

fn spawn(name: &str, work: impl FnOnce() + Send + 'static) -> Result<JoinHandle<()>> {
    thread::Builder::new()
        .name(name.to_string())
        .spawn(work)
        .map_err(|err| TandemError::invalid_input(CONTEXT, format!("cannot start {name}: {err}")))
}

fn stopped() -> TandemError {
    TandemError::invalid_input(CONTEXT, "a prompt store thread stopped early")
}

fn serve_reads<B: ReadBuffer>(
    jobs: &Mutex<Receiver<ReadJob<B>>>,
    results: &Sender<ReadDone<B>>,
    read: &impl SegmentRead,
) {
    loop {
        let job = jobs.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok(ReadJob { ticket, segment, plan, used, mut buffer }) = job else {
            return;
        };
        let outcome = read(&plan, used, buffer.bytes_mut());
        let left_behind = match &outcome {
            ReadOutcome::Verified => None,
            ReadOutcome::Damaged(_) => LeftBehind::after_delete(&plan.path),
            ReadOutcome::Unreadable(_) => LeftBehind::at(&plan.path),
        };
        if results.send(ReadDone { ticket, segment, path: plan.path, buffer, outcome, left_behind }).is_err() {
            return;
        }
    }
}

#[cfg(windows)]
fn open_segment(path: &Path) -> std::io::Result<File> {
    OpenOptions::new().access_mode(GENERIC_READ | FILE_WRITE_ATTRIBUTES).open(path)
}

#[cfg(windows)]
fn open_to_set_times(path: &Path) -> std::io::Result<File> {
    OpenOptions::new().access_mode(FILE_WRITE_ATTRIBUTES).open(path)
}

#[cfg(not(windows))]
fn open_segment(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

#[cfg(not(windows))]
fn open_to_set_times(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

pub fn read_segment(plan: &SegmentPlan, used: SystemTime, buffer: &mut [u8]) -> ReadOutcome {
    let file = match open_segment(&plan.path) {
        Ok(file) => file,
        Err(err) => return ReadOutcome::Unreadable(err.to_string()),
    };
    match load_payload(&file, plan, buffer) {
        Ok(()) => {
            let _ = file.set_times(FileTimes::new().set_modified(used));
            ReadOutcome::Verified
        }
        Err(err) if is_unreadable(&err) => ReadOutcome::Unreadable(err.to_string()),
        Err(err) => ReadOutcome::Damaged(err.to_string()),
    }
}

fn load_payload(file: &File, plan: &SegmentPlan, buffer: &mut [u8]) -> Result<()> {
    let damaged = |reason: &str| TandemError::invalid_input(CONTEXT, reason);
    let header = &*plan.header;
    if read_header_from(file, &plan.path)? != *header {
        return Err(damaged("the header changed since the folder was listed"));
    }
    let payload = header.payload_bytes().and_then(|len| buffer.get_mut(..len));
    let payload = payload.ok_or_else(|| damaged("the segment does not fit the read buffer"))?;
    read_exact_at(file, &plan.path, header.head_bytes() as u64, payload)?;
    if Checksum::of(payload) != header.payload_checksum {
        return Err(damaged("payload checksum mismatch"));
    }
    Ok(())
}

fn set_used(path: &Path, used: SystemTime) {
    let _ = open_to_set_times(path).and_then(|file| file.set_times(FileTimes::new().set_modified(used)));
}

fn serve_writes<B: ReadBuffer>(owner: &OwnerOnly, jobs: &Receiver<WriterJob<B>>, results: &Sender<WriteDone<B>>) {
    while let Ok(job) = jobs.recv() {
        let WriteJob { path, mut header, used, mut buffer, replaces, delete } = match job {
            WriterJob::Write(job) => job,
            WriterJob::Touch(files) => {
                files.iter().for_each(|(path, used)| set_used(path, *used));
                continue;
            }
        };
        let mut left_behind: Vec<_> = delete.iter().filter_map(|old| LeftBehind::after_delete(old)).collect();
        let replaces = replaces.filter(|old| *old != path);
        let outcome = write_segment(owner, &path, &mut header, used, buffer.bytes_mut());
        if let (Ok(_), Some(old)) = (&outcome, &replaces) {
            left_behind.extend(LeftBehind::after_delete(old));
        }
        if results.send(WriteDone { path, header, used, replaces, buffer, outcome, left_behind }).is_err() {
            return;
        }
    }
}

pub fn write_segment(
    owner: &OwnerOnly,
    path: &Path,
    header: &mut SegmentHeader,
    used: SystemTime,
    buffer: &[u8],
) -> Result<u64> {
    let payload = header.payload_bytes().and_then(|len| buffer.get(..len));
    let payload = payload.ok_or_else(|| {
        TandemError::invalid_input(CONTEXT, format!("{} blocks do not fit the write buffer", header.blocks()))
    })?;
    header.payload_checksum = Checksum::of(payload);
    let head = header.encode()?;
    let temp = SegmentIndex::temp_path_for(path);
    let written = create_temp(owner, &temp)
        .and_then(|mut file| {
            file.write_all(&head)?;
            file.write_all(payload)?;
            file.set_modified(used)
        })
        .and_then(|()| fs::rename(&temp, path));
    written.map(|()| header.file_bytes()).map_err(|err| {
        let _ = fs::remove_file(&temp);
        io_error("WriteFile", path, 0, &err)
    })
}

fn create_temp(owner: &OwnerOnly, temp: &Path) -> std::io::Result<File> {
    match fs::remove_file(temp) {
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => Err(err),
        _ => owner.create_file(temp),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_store::format::StoreKey;
    use crate::prefix_store::index::PrefixChain;

    const BLOCK_BYTES: usize = 6000;
    const BLOCKS: usize = 5;
    const PAYLOAD_BYTES: usize = BLOCKS * BLOCK_BYTES;
    const HEAD_BYTES: usize = 4096;
    const WAIT: Duration = Duration::from_secs(20);

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("tandem_disk_{name}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create folder");
            Self(path)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn key(model_content: u64) -> StoreKey {
        StoreKey { model_content, block_bytes: BLOCK_BYTES as u64, ..StoreKey::default() }
    }

    fn prompt() -> PrefixChain {
        PrefixChain::new(&(0..(BLOCKS * 16) as u32).collect::<Vec<_>>())
    }

    fn filled_buffer() -> Vec<u8> {
        let mut buffer = vec![0u8; PAYLOAD_BYTES.next_multiple_of(4096)];
        let bytes = buffer.as_mut_slice().iter_mut().enumerate();
        bytes.for_each(|(i, byte)| *byte = (i * 31 % 253) as u8);
        buffer
    }

    fn save(folder: &Path) -> PathBuf {
        save_over(folder, |_| None)
    }

    fn save_over(folder: &Path, replaces: impl FnOnce(&Path) -> Option<PathBuf>) -> PathBuf {
        let index = SegmentIndex::scan(folder, key(1), 1 << 30).expect("scan");
        let chain = prompt();
        let header = SegmentHeader {
            key: key(1),
            first_block: 0,
            tokens: chain.tokens.clone(),
            payload_checksum: 0,
        };
        let path = index.path_for(&header, chain.hashes[BLOCKS - 1]);
        let disk = SegmentDisk::start(OwnerOnly::current_user().expect("user"), 2).expect("start");
        let job = WriteJob {
            path: path.clone(),
            header,
            used: SystemTime::now(),
            buffer: filled_buffer(),
            replaces: replaces(&path),
            delete: Vec::new(),
        };
        disk.write(job).expect("queue the write");
        let done = disk.next_write(WAIT).expect("writer alive").expect("written in time");
        assert_eq!(done.outcome.expect("written"), (HEAD_BYTES + PAYLOAD_BYTES) as u64);
        path
    }

    fn restore(plan: SegmentPlan) -> (ReadOutcome, Vec<u8>) {
        let disk = SegmentDisk::start(OwnerOnly::current_user().expect("user"), 2).expect("start");
        let buffer = vec![0u8; filled_buffer().as_slice().len()];
        disk.read(ReadJob { ticket: 7, segment: 3, plan, used: SystemTime::now(), buffer }).expect("queue the read");
        let done = disk.next_read(WAIT).expect("reader alive").expect("read in time");
        assert_eq!((done.ticket, done.segment), (7, 3));
        (done.outcome, done.buffer[..PAYLOAD_BYTES].to_vec())
    }

    fn lookup(folder: &Path, key: StoreKey) -> Vec<SegmentPlan> {
        SegmentIndex::scan(folder, key, 1 << 30).expect("scan").lookup(&prompt())
    }

    #[test]
    fn a_saved_segment_is_found_after_a_restart_and_holds_the_same_bytes() {
        let folder = Folder::new("roundtrip");
        save(&folder.0);

        let plans = lookup(&folder.0, key(1));

        assert_eq!(plans.len(), 1);
        let (outcome, payload) = restore(plans[0].clone());
        assert_eq!(outcome, ReadOutcome::Verified);
        assert!(payload == filled_buffer()[..PAYLOAD_BYTES]);
        assert_eq!(fs::read_dir(&folder.0).expect("list").count(), 1, "no temporary file stays behind");
    }

    #[test]
    fn another_model_kv_format_or_layer_split_never_loads_the_segment() {
        let folder = Folder::new("key");
        let mut path = save(&folder.0);
        let header = crate::prefix_store::index::read_header(&path).expect("header");
        let others = [
            StoreKey { model_content: 2, ..key(1) },
            StoreKey { kv_dtype: 9, ..key(1) },
            StoreKey { gpu_layers: 3, ..key(1) },
            StoreKey { program: 4, ..key(1) },
        ];
        for other in others {
            assert!(lookup(&folder.0, other).is_empty());
            assert!(path.exists(), "another setup keeps its files");

            let index = SegmentIndex::scan(&folder.0, other, 1 << 30).expect("scan");
            let disguised = index.path_for(&header, prompt().hashes[BLOCKS - 1]);
            fs::rename(&path, &disguised).expect("rename");
            assert!(lookup(&folder.0, other).is_empty(), "the header decides, not the file name");
            assert!(!disguised.exists());
            path = save(&folder.0);
        }
    }

    #[test]
    fn files_of_other_setups_and_unfinished_files_count_toward_the_limit_and_can_be_dropped() {
        let folder = Folder::new("limit");
        let unfinished = SegmentIndex::temp_path_for(&save(&folder.0));
        let other_setup = save(&folder.0);
        fs::copy(&other_setup, &unfinished).expect("leave an unfinished file");
        let bytes = fs::metadata(&other_setup).expect("metadata").len();

        let mut index = SegmentIndex::scan(&folder.0, key(2), 2 * bytes).expect("scan");

        assert_eq!(index.total_bytes(), 2 * bytes);
        let mut dropped = index.make_room(2 * bytes, &[]).expect("room");
        dropped.sort();
        let mut expected = vec![unfinished, other_setup];
        expected.sort();
        assert_eq!(dropped, expected);
        assert_eq!(index.total_bytes(), 0);
    }

    #[test]
    fn damage_anywhere_in_the_payload_is_a_miss_and_removes_the_file() {
        for at in [HEAD_BYTES, HEAD_BYTES + 12_345, HEAD_BYTES + PAYLOAD_BYTES - 1] {
            let folder = Folder::new(&format!("damage{at}"));
            let path = save(&folder.0);
            let mut bytes = fs::read(&path).expect("read");
            bytes[at] ^= 0x40;
            fs::write(&path, &bytes).expect("damage the file");
            let plans = lookup(&folder.0, key(1));

            let (outcome, _) = restore(plans[0].clone());

            assert!(matches!(outcome, ReadOutcome::Damaged(_)), "{outcome:?}");
            assert!(!path.exists());
        }
    }

    #[test]
    fn a_file_cut_short_is_a_miss_before_and_after_the_folder_is_listed() {
        for left in [0, 100, HEAD_BYTES, HEAD_BYTES + BLOCK_BYTES] {
            let folder = Folder::new(&format!("cut{left}"));
            let path = save(&folder.0);
            let plans = lookup(&folder.0, key(1));
            let bytes = fs::read(&path).expect("read");
            fs::write(&path, &bytes[..left]).expect("cut the file");

            assert!(matches!(restore(plans[0].clone()).0, ReadOutcome::Damaged(_)));

            fs::write(&path, &bytes[..left]).expect("cut the file again");
            assert!(lookup(&folder.0, key(1)).is_empty());
            assert!(!path.exists());
        }
    }

    #[test]
    fn a_file_of_an_older_format_is_never_loaded() {
        let folder = Folder::new("older");
        let path = save(&folder.0);
        let mut bytes = fs::read(&path).expect("read");
        assert!(bytes[8] > 1 && bytes[9..12] == [0; 3]);
        bytes[8] -= 1;
        fs::write(&path, &bytes).expect("write the older version");

        assert!(lookup(&folder.0, key(1)).is_empty());
        assert!(!path.exists());
    }

    #[test]
    fn a_segment_written_over_itself_is_not_deleted() {
        let folder = Folder::new("itself");
        let path = save_over(&folder.0, |path| Some(path.to_path_buf()));

        assert!(path.exists());
        assert_eq!(lookup(&folder.0, key(1)).len(), 1);
    }

    #[test]
    fn a_stuck_read_does_not_keep_the_server_from_stopping() {
        let folder = Folder::new("stop");
        save(&folder.0);
        let plan = lookup(&folder.0, key(1)).remove(0);
        let (release, held) = channel::<()>();
        let held = Mutex::new(held);
        let read = move |_: &SegmentPlan, _: SystemTime, _: &mut [u8]| {
            let _ = held.lock().expect("gate").recv();
            ReadOutcome::Unreadable("the drive is gone".to_string())
        };
        let disk = SegmentDisk::start_with(OwnerOnly::current_user().expect("user"), 1, read).expect("start");
        let used = SystemTime::now();
        disk.read(ReadJob { ticket: 1, segment: 0, plan, used, buffer: filled_buffer() }).expect("queue the read");

        let (stopped, has_stopped) = channel();
        thread::spawn(move || {
            drop(disk);
            let _ = stopped.send(());
        });

        let outcome = has_stopped.recv_timeout(2 * STOP_LIMIT);
        drop(release);
        assert!(outcome.is_ok(), "stopping waited for a stuck read");
    }

    #[test]
    fn a_missing_file_is_reported_and_an_abandoned_temporary_file_is_ignored() {
        let folder = Folder::new("missing");
        let path = save(&folder.0);
        let plans = lookup(&folder.0, key(1));
        fs::rename(&path, SegmentIndex::temp_path_for(&path)).expect("leave only a temporary file");

        assert!(matches!(restore(plans[0].clone()).0, ReadOutcome::Unreadable(_)));
        assert!(lookup(&folder.0, key(1)).is_empty());
    }
}
