use std::fs::File;
use std::path::Path;
use std::time::UNIX_EPOCH;

use crate::error::{Result, TandemError};
use crate::io::parallel_read::{io_error, read_exact_at};
use crate::model::forward::InferenceEngine;
use crate::prefix_store::checksum::Checksum;
use crate::prefix_store::format::StoreKey;
use crate::prefix_store::transfer::KvBlockIo;

const SAMPLES: u64 = 4096;
const SAMPLE_BYTES: u64 = 4096;
pub const KV_LAYOUT_ABI_VERSION: u64 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFingerprint {
    pub bytes: u64,
    pub modified: u64,
    pub content: u64,
}

impl ModelFingerprint {
    pub fn of(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|err| io_error("File::open", path, 0, &err))?;
        let metadata = file.metadata().map_err(|err| io_error("GetFileInformation", path, 0, &err))?;
        let modified = metadata
            .modified()
            .map_err(|err| io_error("GetFileTime", path, 0, &err))?
            .duration_since(UNIX_EPOCH)
            .map_err(|err| TandemError::invalid_input("ModelFingerprint::of", err.to_string()))?;
        let bytes = metadata.len();
        let stride = (bytes / SAMPLES).max(SAMPLE_BYTES);
        let mut content = Checksum::default();
        let mut sample = [0u8; SAMPLE_BYTES as usize];
        for start in (0..bytes).step_by(stride as usize) {
            let len = SAMPLE_BYTES.min(bytes - start) as usize;
            read_exact_at(&file, path, start, &mut sample[..len])?;
            content.update(&sample[..len]);
        }
        Ok(Self { bytes, modified: modified.as_nanos() as u64, content: content.finish() })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFingerprints {
    pub model: ModelFingerprint,
    pub drafter: Option<ModelFingerprint>,
}

impl ModelFingerprints {
    pub fn of(model: &Path, drafter: Option<&Path>) -> Result<Self> {
        let drafter = drafter.map(ModelFingerprint::of).transpose()?;
        Ok(Self { model: ModelFingerprint::of(model)?, drafter })
    }
}

pub fn fingerprint_around<T>(
    model: &Path,
    drafter: Option<&Path>,
    load: impl FnOnce() -> Result<T>,
) -> Result<(T, Option<ModelFingerprints>)> {
    let before = ModelFingerprints::of(model, drafter).ok();
    let loaded = load()?;
    let after = ModelFingerprints::of(model, drafter).ok();
    Ok((loaded, after.filter(|_| before == after)))
}

pub fn store_key(files: ModelFingerprints, engine: &InferenceEngine) -> Result<StoreKey> {
    let config = engine.config();
    let cache = StoreKey {
        program: KV_LAYOUT_ABI_VERSION,
        kv_dtype: engine.kv().config().dtype as u64,
        layers: config.num_layers as u64,
        gpu_layers: engine.gpu_layer_count() as u64,
        kv_values_per_token: (config.num_kv_heads * config.head_dim) as u64,
        block_bytes: engine.block_bytes() as u64,
        ..StoreKey::default()
    };
    key_of_files(files, engine.draft_block_size().is_some(), cache)
}

fn key_of_files(files: ModelFingerprints, has_drafter: bool, cache: StoreKey) -> Result<StoreKey> {
    let ModelFingerprints { model, drafter } = files;
    if drafter.is_some() != has_drafter {
        return Err(TandemError::invalid_input("store_key", "the draft model and its file do not belong together"));
    }
    let drafter = drafter.unwrap_or(ModelFingerprint { bytes: 0, modified: 0, content: 0 });
    Ok(StoreKey {
        model_bytes: model.bytes,
        model_modified: model.modified,
        model_content: model.content,
        drafter_bytes: drafter.bytes,
        drafter_modified: drafter.modified,
        drafter_content: drafter.content,
        ..cache
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    #[test]
    fn a_model_file_that_changes_during_the_load_has_no_fingerprint() {
        let path = std::env::temp_dir().join(format!("tandem_swapped_{}", std::process::id()));
        std::fs::write(&path, vec![1u8; 50_000]).expect("write");
        let swap = || {
            std::fs::write(&path, vec![2u8; 50_000]).expect("swap");
            Ok(7)
        };

        let steady = fingerprint_around(&path, None, || Ok(7)).expect("steady");
        let swapped = fingerprint_around(&path, None, swap).expect("swapped");

        assert_eq!(steady.0, 7);
        assert!(steady.1.is_some());
        assert_eq!(swapped, (7, None));
        std::fs::remove_file(&path).expect("clean up");
    }

    #[test]
    fn a_draft_model_that_changes_during_the_load_leaves_no_fingerprint_either() {
        let named = |name: &str| std::env::temp_dir().join(format!("tandem_{name}_{}", std::process::id()));
        let (model, drafter) = (named("beside_model"), named("beside_drafter"));
        std::fs::write(&model, vec![1u8; 50_000]).expect("write");
        std::fs::write(&drafter, vec![1u8; 50_000]).expect("write");
        let around = |load: &dyn Fn() -> Result<u8>| fingerprint_around(&model, Some(&drafter), load).expect("load").1;

        let expected = ModelFingerprints::of(&model, Some(&drafter)).expect("fingerprints");
        let swap = || {
            std::fs::write(&drafter, vec![2u8; 50_000]).expect("swap");
            Ok(7)
        };

        assert_eq!(around(&|| Ok(7)), Some(expected));
        assert_eq!(around(&swap), None);
        assert_ne!(ModelFingerprints::of(&model, Some(&drafter)).expect("fingerprints"), expected);
        for path in [model, drafter] {
            std::fs::remove_file(path).expect("clean up");
        }
    }

    #[test]
    fn every_part_of_both_fingerprints_reaches_the_key() {
        let print = |bytes, modified, content| ModelFingerprint { bytes, modified, content };
        let changes = [print(9, 2, 3), print(1, 9, 3), print(1, 2, 9)];
        let same = print(1, 2, 3);
        let cache = StoreKey { block_bytes: 7, ..StoreKey::default() };
        let key = |model, drafter| {
            key_of_files(ModelFingerprints { model, drafter }, drafter.is_some(), cache).expect("key")
        };

        let of_drafters = changes.map(|other| key(same, Some(other)));
        let of_models = changes.map(|other| key(other, Some(same)));
        let keys = [key(same, None), key(same, Some(same))].into_iter().chain(of_drafters).chain(of_models);
        let digests: std::collections::HashSet<u64> = keys.map(|key| key.digest()).collect();

        assert_eq!(digests.len(), 8);
        assert_eq!(key(same, Some(same)).block_bytes, 7);
    }

    #[test]
    fn a_draft_model_without_its_file_or_a_file_without_its_draft_model_gives_no_key() {
        let print = ModelFingerprint { bytes: 1, modified: 2, content: 3 };
        for drafter in [None, Some(print)] {
            let files = ModelFingerprints { model: print, drafter };
            let key = |has_drafter| key_of_files(files, has_drafter, StoreKey::default());

            assert!(key(drafter.is_some()).is_ok());
            assert!(key(drafter.is_none()).is_err());
        }
    }

    #[test]
    fn an_unreadable_model_file_still_loads_and_has_no_fingerprint() {
        let missing = std::env::temp_dir().join(format!("tandem_missing_{}", std::process::id()));

        assert_eq!(fingerprint_around(&missing, None, || Ok(7)).expect("loaded"), (7, None));
        assert!(fingerprint_around(&missing, None, || Err::<u8, _>(TandemError::invalid_input("load", "broken"))).is_err());
    }

    #[test]
    fn kv_layout_abi_version_is_nonzero_and_stable() {
        assert_ne!(KV_LAYOUT_ABI_VERSION, 0);
        let print = ModelFingerprint { bytes: 1, modified: 2, content: 3 };
        let files = ModelFingerprints { model: print, drafter: None };
        let cache = StoreKey { program: KV_LAYOUT_ABI_VERSION, ..StoreKey::default() };
        let key = key_of_files(files, false, cache).expect("key");
        assert_eq!(key.program, KV_LAYOUT_ABI_VERSION);
    }

    #[test]
    fn a_changed_model_file_gets_another_fingerprint() {
        let path = std::env::temp_dir().join(format!("tandem_fingerprint_{}", std::process::id()));
        let mut bytes: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        let written = SystemTime::now() - Duration::from_secs(60);
        let fingerprint = |bytes: &[u8], modified: SystemTime| {
            std::fs::write(&path, bytes).expect("write");
            File::options().write(true).open(&path).expect("open").set_modified(modified).expect("set time");
            ModelFingerprint::of(&path).expect("fingerprint")
        };
        let first = fingerprint(&bytes, written);

        assert_eq!(fingerprint(&bytes, written), first);
        assert_ne!(fingerprint(&bytes, written + Duration::from_secs(1)), first);
        assert_ne!(fingerprint(&bytes[..99_999], written).content, first.content);
        bytes[50_000] ^= 1;
        assert_ne!(fingerprint(&bytes, written).content, first.content);
        std::fs::remove_file(&path).expect("clean up");
    }
}
