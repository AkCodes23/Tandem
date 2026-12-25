use std::cmp::Reverse;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use crate::error::{Result, TandemError};
use crate::io::parallel_read::{io_error, read_exact_at};
use crate::kv_cache::KV_BLOCK_SIZE;
use crate::prefix_store::format::{BlockTokens, PREAMBLE_BYTES, Preamble, SegmentHeader, StoreKey};
use crate::scheduler::hash_prefix_chain;

const FILE_PREFIX: &str = "tandem-";
const ENTRY_SUFFIX: &str = ".kv";
const TEMP_SUFFIX: &str = ".tmp";
const CONTEXT: &str = "prefix_store::index";
const ROOT_PARENT: u64 = 0;
const STALE_TEMP_AGE: Duration = Duration::from_secs(3600);
const MAX_UNUSED_AGE: Duration = Duration::from_secs(30 * 24 * 3600);
const RECENCY_STEP: Duration = Duration::from_micros(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixChain {
    pub tokens: Vec<BlockTokens>,
    pub hashes: Vec<u64>,
}

impl PrefixChain {
    pub fn new(tokens: &[u32]) -> Self {
        let (blocks, _) = tokens.as_chunks::<KV_BLOCK_SIZE>();
        Self { tokens: blocks.to_vec(), hashes: hash_prefix_chain(tokens) }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn parent(&self, block: usize) -> u64 {
        parent_of(&self.hashes, block)
    }
}

fn parent_of(hashes: &[u64], block: usize) -> u64 {
    block.checked_sub(1).map_or(ROOT_PARENT, |before| hashes[before])
}

#[derive(Debug, Clone)]
pub struct SegmentPlan {
    pub path: PathBuf,
    pub header: Arc<SegmentHeader>,
    pub usable_blocks: usize,
}

impl SegmentPlan {
    pub fn end_block(&self) -> usize {
        self.header.first_block + self.usable_blocks
    }
}

pub fn used_at(now: SystemTime, first_block: usize) -> SystemTime {
    now - RECENCY_STEP * first_block as u32
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftBehind {
    pub path: PathBuf,
    pub bytes: u64,
}

impl LeftBehind {
    pub fn at(path: &Path) -> Option<Self> {
        let bytes = fs::metadata(path).ok()?.len();
        Some(Self { path: path.to_path_buf(), bytes })
    }

    pub fn after_delete(path: &Path) -> Option<Self> {
        fs::remove_file(path).err().and_then(|_| Self::at(path))
    }
}

struct Stored {
    header: Arc<SegmentHeader>,
    hashes: Vec<u64>,
}

impl Stored {
    fn new(header: Arc<SegmentHeader>) -> Self {
        let hashes = hash_prefix_chain(header.tokens.as_flattened());
        Self { header, hashes }
    }

    fn start(&self) -> (usize, u64) {
        let first = self.header.first_block;
        (first, parent_of(&self.hashes, first))
    }

    fn block_ends(&self) -> impl Iterator<Item = (usize, u64)> {
        let first = self.header.first_block;
        self.hashes.iter().enumerate().skip(first).map(|(block, &hash)| (block + 1, hash))
    }
}

struct Entry {
    bytes: u64,
    used: SystemTime,
    stored: Option<Stored>,
}

pub struct SegmentIndex {
    dir: PathBuf,
    key: StoreKey,
    limit_bytes: u64,
    total_bytes: u64,
    entries: HashMap<PathBuf, Entry>,
    by_start: HashMap<(usize, u64), Vec<PathBuf>>,
    refused: Vec<(PathBuf, TandemError)>,
    of_other_settings: usize,
    unreadable: Vec<(PathBuf, TandemError)>,
}

impl SegmentIndex {
    pub fn scan(dir: &Path, key: StoreKey, limit_bytes: u64) -> Result<Self> {
        let mut index = Self {
            dir: dir.to_path_buf(),
            key,
            limit_bytes,
            total_bytes: 0,
            entries: HashMap::new(),
            by_start: HashMap::new(),
            refused: Vec::new(),
            of_other_settings: 0,
            unreadable: Vec::new(),
        };
        let listing = fs::read_dir(dir).map_err(|err| io_error("FindFirstFile", dir, 0, &err))?;
        for item in listing.flatten() {
            let name = item.file_name().to_string_lossy().into_owned();
            let Ok(metadata) = item.metadata() else {
                continue;
            };
            let used = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            if !metadata.is_file() || !name.starts_with(FILE_PREFIX) {
                continue;
            }
            if name.ends_with(TEMP_SUFFIX) {
                let stale = used.elapsed().is_ok_and(|age| age > STALE_TEMP_AGE);
                if !stale || fs::remove_file(item.path()).is_err() {
                    index.add(item.path(), Entry { bytes: metadata.len(), used, stored: None });
                }
            } else if name.ends_with(ENTRY_SUFFIX) {
                index.admit_found(item.path(), &name, metadata.len(), used);
            }
        }
        index.delete_old_and_excess();
        Ok(index)
    }

    fn delete_old_and_excess(&mut self) {
        for (used, path) in self.oldest_first() {
            let is_old = used.elapsed().is_ok_and(|age| age > MAX_UNUSED_AGE);
            if !is_old && self.total_bytes <= self.limit_bytes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                self.remove(&path);
            }
        }
    }

    fn admit_found(&mut self, path: PathBuf, name: &str, bytes: u64, used: SystemTime) {
        let mut entry = Entry { bytes, used, stored: None };
        if !name.starts_with(&self.name_start()) {
            self.of_other_settings += 1;
            self.add(path, entry);
            return;
        }
        match read_header(&path).and_then(|header| self.check_key(header)) {
            Ok(header) => entry.stored = Some(Stored::new(Arc::new(header))),
            Err(err) if is_unreadable(&err) => self.unreadable.push((path.clone(), err)),
            Err(err) => {
                self.refused.push((path.clone(), err));
                if fs::remove_file(&path).is_ok() {
                    return;
                }
            }
        }
        self.add(path, entry);
    }

    fn check_key(&self, header: SegmentHeader) -> Result<SegmentHeader> {
        match header.key == self.key {
            true => Ok(header),
            false => Err(TandemError::invalid_input(CONTEXT, "it belongs to another model, drafter or cache format")),
        }
    }

    pub fn refused(&self) -> &[(PathBuf, TandemError)] {
        &self.refused
    }

    pub fn unreadable(&self) -> &[(PathBuf, TandemError)] {
        &self.unreadable
    }

    pub fn of_other_settings(&self) -> usize {
        self.of_other_settings
    }

    fn name_start_of_any_setting(&self) -> String {
        format!("{FILE_PREFIX}{:016x}-", self.key.of_any_setting().digest())
    }

    fn name_start(&self) -> String {
        format!("{}{:016x}-", self.name_start_of_any_setting(), self.key.digest())
    }

    pub fn path_for(&self, header: &SegmentHeader, end_hash: u64) -> PathBuf {
        let (first, blocks) = (header.first_block, header.blocks());
        self.dir.join(format!("{}{end_hash:016x}-{first}-{blocks}{ENTRY_SUFFIX}", self.name_start()))
    }

    pub fn temp_path_for(path: &Path) -> PathBuf {
        path.with_extension(format!("{}{TEMP_SUFFIX}", std::process::id()))
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn lookup(&self, chain: &PrefixChain) -> Vec<SegmentPlan> {
        let mut plans = Vec::new();
        let mut at = 0usize;
        while at < chain.len() {
            let candidates = self.by_start.get(&(at, chain.parent(at))).map_or(&[][..], Vec::as_slice);
            let best = candidates
                .iter()
                .filter_map(|path| {
                    let header = &self.entries.get(path)?.stored.as_ref()?.header;
                    let (before, own) = header.tokens.split_at(at);
                    let pairs = own.iter().zip(&chain.tokens[at..]).filter(|_| before == &chain.tokens[..at]);
                    let usable_blocks = pairs.take_while(|(stored, wanted)| stored == wanted).count();
                    Some(SegmentPlan { path: path.clone(), header: Arc::clone(header), usable_blocks })
                })
                .max_by_key(|plan| plan.usable_blocks)
                .filter(|plan| plan.usable_blocks > 0);
            let Some(plan) = best else {
                break;
            };
            at = plan.end_block();
            plans.push(plan);
        }
        plans
    }

    pub fn insert(&mut self, path: PathBuf, header: Arc<SegmentHeader>, bytes: u64, used: SystemTime) {
        self.remove(&path);
        self.add(path, Entry { bytes, used, stored: Some(Stored::new(header)) });
    }

    fn add(&mut self, path: PathBuf, entry: Entry) {
        self.total_bytes += entry.bytes;
        if let Some(stored) = &entry.stored {
            self.by_start.entry(stored.start()).or_default().push(path.clone());
        }
        self.entries.insert(path, entry);
    }

    pub fn remove(&mut self, path: &Path) {
        let Some(entry) = self.entries.remove(path) else {
            return;
        };
        self.total_bytes -= entry.bytes;
        if let Some(stored) = entry.stored
            && let Some(paths) = self.by_start.get_mut(&stored.start())
        {
            paths.retain(|other| other != path);
        }
    }

    pub fn count_left_behind(&mut self, left: LeftBehind) {
        self.remove(&left.path);
        self.add(left.path, Entry { bytes: left.bytes, used: SystemTime::now(), stored: None });
    }

    pub fn touch(&mut self, path: &Path, used: SystemTime) {
        if let Some(entry) = self.entries.get_mut(path) {
            entry.used = used;
        }
    }

    pub fn make_room(&mut self, bytes: u64, keep: &[SegmentPlan]) -> Option<Vec<PathBuf>> {
        let excess = (self.total_bytes + bytes).saturating_sub(self.limit_bytes);
        let mut dropped = Vec::new();
        if excess == 0 {
            return Some(dropped);
        }
        let mut freed = 0;
        for (_, path) in self.oldest_first() {
            if freed >= excess {
                break;
            }
            if keep.iter().all(|plan| plan.path != path) {
                freed += self.entries[&path].bytes;
                dropped.push(path);
            }
        }
        if freed < excess {
            return None;
        }
        dropped.iter().for_each(|path| self.remove(path));
        Some(dropped)
    }

    fn oldest_first(&self) -> Vec<(SystemTime, PathBuf)> {
        let first_block = |entry: &Entry| entry.stored.as_ref().map_or(0, |stored| stored.header.first_block);
        let mut deepest_first: Vec<_> = self.entries.iter().collect();
        deepest_first.sort_by_key(|(path, entry)| (Reverse(first_block(entry)), *path));
        let mut last_use: HashMap<(usize, u64), SystemTime> = HashMap::new();
        let mut order = Vec::with_capacity(deepest_first.len());
        for (path, entry) in deepest_first {
            let mut used = entry.used;
            if let Some(stored) = &entry.stored {
                used = stored.block_ends().filter_map(|end| last_use.get(&end).copied()).fold(used, SystemTime::max);
                let latest = last_use.entry(stored.start()).or_insert(used);
                *latest = used.max(*latest);
            }
            order.push((used, path.clone()));
        }
        order.sort_by_key(|(used, _)| *used);
        order
    }
}

pub fn is_unreadable(err: &TandemError) -> bool {
    matches!(err, TandemError::Win32Io { os_error: 1.., .. })
}

pub fn read_header(path: &Path) -> Result<SegmentHeader> {
    let file = File::open(path).map_err(|err| io_error("File::open", path, 0, &err))?;
    read_header_from(&file, path)
}

pub fn read_header_from(file: &File, path: &Path) -> Result<SegmentHeader> {
    let file_bytes = file.metadata().map_err(|err| io_error("GetFileSize", path, 0, &err))?.len();
    let mut head = vec![0u8; PREAMBLE_BYTES];
    read_exact_at(file, path, 0, &mut head)?;
    head.resize(Preamble::parse(&head, file_bytes)?.head_bytes(), 0);
    read_exact_at(file, path, 0, &mut head)?;
    SegmentHeader::decode(&head, file_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_store::fakes::{Folder, KEY};

    fn empty_index(limit_bytes: u64) -> SegmentIndex {
        SegmentIndex {
            dir: PathBuf::from("store"),
            key: StoreKey { block_bytes: 100, ..StoreKey::default() },
            limit_bytes,
            total_bytes: 0,
            entries: HashMap::new(),
            by_start: HashMap::new(),
            refused: Vec::new(),
            of_other_settings: 0,
            unreadable: Vec::new(),
        }
    }

    fn add_segment(index: &mut SegmentIndex, chain: &PrefixChain, first: usize, end: usize) -> PathBuf {
        let header = SegmentHeader {
            key: index.key,
            first_block: first,
            tokens: chain.tokens[..end].to_vec(),
            payload_checksum: 0,
        };
        let path = index.path_for(&header, chain.hashes[end - 1]);
        index.insert(path.clone(), Arc::new(header), 1000, SystemTime::now());
        path
    }

    fn write_segment(dir: &Path, key: StoreKey, name_key: StoreKey) -> PathBuf {
        let chain = PrefixChain::new(&tokens(2, 1));
        let header = SegmentHeader { key, first_block: 0, tokens: chain.tokens.clone(), payload_checksum: 0 };
        let mut bytes = header.encode().expect("encode");
        bytes.resize(header.file_bytes() as usize, 0);
        let index = SegmentIndex { dir: dir.to_path_buf(), key: name_key, ..empty_index(0) };
        let path = index.path_for(&header, chain.hashes[1]);
        fs::write(&path, bytes).expect("write");
        path
    }

    fn scan(folder: &Folder, key: StoreKey) -> SegmentIndex {
        SegmentIndex::scan(&folder.0, key, 1 << 30).expect("scan")
    }

    #[test]
    fn files_of_other_settings_models_and_builds_are_counted_and_kept() {
        let folder = Folder::new("settings");
        let others = [
            StoreKey { drafter_content: 1, block_bytes: 2 * KEY.block_bytes, ..KEY },
            StoreKey { kv_dtype: KEY.kv_dtype + 1, block_bytes: KEY.block_bytes / 2, ..KEY },
            StoreKey { gpu_layers: KEY.gpu_layers + 1, ..KEY },
        ];
        let strangers = [StoreKey { model_content: 99, ..KEY }, StoreKey { program: 99, ..KEY }];
        for key in others.iter().chain(&strangers).copied().chain([KEY]) {
            write_segment(&folder.0, key, key);
        }

        let index = scan(&folder, KEY);

        assert_eq!((index.of_other_settings(), index.refused().len()), (others.len() + strangers.len(), 0));
        assert_eq!(index.lookup(&PrefixChain::new(&tokens(2, 1))).len(), 1);
        assert_eq!((folder.files().len(), index.total_bytes()), (6, folder.bytes()));
    }

    #[test]
    fn a_renamed_file_of_another_draft_model_is_refused_by_its_header() {
        let folder = Folder::new("renamed");
        let (ours, other) = (StoreKey { drafter_content: 1, ..KEY }, StoreKey { drafter_content: 2, ..KEY });
        let path = write_segment(&folder.0, other, ours);

        let index = scan(&folder, ours);

        let [(refused, reason)] = index.refused() else { panic!("{} files refused", index.refused().len()) };
        assert_eq!(refused, &path);
        assert!(reason.to_string().contains("another model, drafter"), "{reason}");
        assert!(index.lookup(&PrefixChain::new(&tokens(2, 1))).is_empty());
        assert!(!path.exists());
    }

    #[test]
    fn files_named_by_older_versions_are_kept_and_never_used() {
        let folder = Folder::new("old_names");
        let written = write_segment(&folder.0, KEY, KEY);
        let end = PrefixChain::new(&tokens(2, 1)).hashes[1];
        for digest in [KEY.digest(), KEY.of_any_setting().digest(), 7] {
            fs::copy(&written, folder.0.join(format!("tandem-{digest:016x}-{end:016x}-0-2.kv"))).expect("copy");
        }
        fs::remove_file(written).expect("remove");

        let index = scan(&folder, KEY);

        assert!(index.lookup(&PrefixChain::new(&tokens(2, 1))).is_empty());
        assert_eq!((index.of_other_settings(), index.refused().len()), (3, 0));
        assert_eq!((folder.files().len(), index.total_bytes()), (3, folder.bytes()));
    }

    fn tokens(blocks: usize, salt: u32) -> Vec<u32> {
        (0..(blocks * KV_BLOCK_SIZE) as u32).map(|i| i * 7 + salt).collect()
    }

    #[test]
    fn lookup_follows_a_chain_and_prefers_the_longest_match() {
        let chain = PrefixChain::new(&tokens(12, 1));
        let mut index = empty_index(1 << 30);
        add_segment(&mut index, &chain, 0, 4);
        add_segment(&mut index, &chain, 4, 5);
        add_segment(&mut index, &chain, 4, 8);
        add_segment(&mut index, &chain, 9, 12);

        let plans = index.lookup(&chain);

        assert_eq!(plans.iter().map(SegmentPlan::end_block).collect::<Vec<_>>(), [4, 8]);
    }

    #[test]
    fn a_conversation_that_branches_uses_only_the_shared_blocks() {
        let stored = PrefixChain::new(&tokens(8, 1));
        let mut index = empty_index(1 << 30);
        add_segment(&mut index, &stored, 0, 8);
        let mut other = tokens(8, 1);
        other[5 * KV_BLOCK_SIZE + 3] += 1;

        let branched = index.lookup(&PrefixChain::new(&other));
        other[0] += 1;

        assert_eq!(branched.iter().map(SegmentPlan::end_block).collect::<Vec<_>>(), [5]);
        assert!(index.lookup(&PrefixChain::new(&other)).is_empty());
    }

    #[test]
    fn equal_hashes_with_different_tokens_never_match() {
        let chain = PrefixChain::new(&tokens(4, 1));
        let mut index = empty_index(1 << 30);
        add_segment(&mut index, &chain, 0, 4);
        let forged = PrefixChain { tokens: PrefixChain::new(&tokens(4, 9)).tokens, hashes: chain.hashes };

        assert!(index.lookup(&forged).is_empty());
    }

    #[test]
    fn a_segment_behind_other_tokens_with_an_equal_hash_never_matches() {
        let stored = PrefixChain::new(&tokens(8, 1));
        let mut index = empty_index(1 << 30);
        add_segment(&mut index, &stored, 4, 8);
        let mut other = tokens(8, 1);
        other[0] += 1;
        let forged = PrefixChain { tokens: PrefixChain::new(&other).tokens, hashes: stored.hashes.clone() };
        add_segment(&mut index, &PrefixChain::new(&other), 0, 4);
        let ends = |plans: Vec<SegmentPlan>| plans.iter().map(SegmentPlan::end_block).collect::<Vec<_>>();

        assert_eq!(ends(index.lookup(&forged)), [4]);
        add_segment(&mut index, &stored, 0, 4);
        assert_eq!(ends(index.lookup(&stored)), [4, 8]);
    }

    #[test]
    fn room_is_made_by_dropping_the_least_recently_used_files() {
        let mut index = empty_index(3500);
        let chains: Vec<_> = (0..3).map(|salt| PrefixChain::new(&tokens(2, salt))).collect();
        let paths: Vec<_> = chains.iter().map(|chain| add_segment(&mut index, chain, 0, 2)).collect();
        for (age, path) in [(3, &paths[1]), (2, &paths[2]), (1, &paths[0])] {
            index.touch(path, SystemTime::now() - Duration::from_secs(age));
        }

        assert_eq!(index.make_room(500, &[]), Some(vec![]));
        assert_eq!(index.make_room(1600, &[]), Some(vec![paths[1].clone(), paths[2].clone()]));
        assert_eq!(index.total_bytes(), 1000);
        assert_eq!(index.make_room(3501, &[]), None);
        assert_eq!(index.lookup(&chains[0]).len(), 1);
        assert!(index.lookup(&chains[1]).is_empty());
    }

    #[test]
    fn a_segment_goes_only_after_everything_that_continues_it() {
        let mut index = empty_index(4000);
        let chain = PrefixChain::new(&tokens(12, 1));
        let mut other = tokens(12, 1);
        other[6 * KV_BLOCK_SIZE] += 1;
        let branch = PrefixChain::new(&other);
        let head = add_segment(&mut index, &chain, 0, 4);
        let middle = add_segment(&mut index, &chain, 4, 8);
        let end = add_segment(&mut index, &chain, 8, 12);
        let branched = add_segment(&mut index, &branch, 6, 12);
        for (age, path) in [(40, &head), (30, &middle), (20, &branched), (10, &end)] {
            index.touch(path, SystemTime::now() - Duration::from_secs(age));
        }

        let order: Vec<_> = index.oldest_first().into_iter().map(|(_, path)| path).collect();

        assert_eq!(order, [branched, end, middle, head]);
    }

    #[test]
    fn a_save_that_cannot_fit_beside_its_own_start_evicts_nothing() {
        let mut index = empty_index(3000);
        let own = PrefixChain::new(&tokens(8, 1));
        add_segment(&mut index, &own, 0, 4);
        add_segment(&mut index, &own, 4, 8);
        let other = add_segment(&mut index, &PrefixChain::new(&tokens(4, 9)), 0, 4);
        let keep = index.lookup(&own);

        assert_eq!(index.make_room(1001, &keep), None);
        assert_eq!(index.total_bytes(), 3000);
        assert_eq!(index.make_room(1000, &keep), Some(vec![other]));
    }
}
