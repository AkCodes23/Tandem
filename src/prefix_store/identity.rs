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

pub fn fingerprint_around<T>(
    path: &Path,
    load: impl FnOnce() -> Result<T>,
) -> Result<(T, Option<ModelFingerprint>)> {
    let before = ModelFingerprint::of(path).ok();
    let loaded = load()?;
    let after = ModelFingerprint::of(path).ok();
    Ok((loaded, after.filter(|_| before == after)))
}

fn program_fingerprint(path: &Path) -> Result<u64> {
    let program = std::fs::read(path).map_err(|err| io_error("ReadFile", path, 0, &err))?;
    Ok(Checksum::of(&program))
}

pub fn store_key(model: ModelFingerprint, engine: &InferenceEngine) -> Result<StoreKey> {
    let program = std::env::current_exe().map_err(|err| io_error("GetModuleFileName", Path::new(""), 0, &err))?;
    let config = engine.config();
    Ok(StoreKey {
        model_bytes: model.bytes,
        model_modified: model.modified,
        model_content: model.content,
        program: program_fingerprint(&program)?,
        kv_dtype: engine.kv().config().dtype as u64,
        layers: config.num_layers as u64,
        gpu_layers: engine.gpu_layer_count() as u64,
        kv_values_per_token: (config.num_kv_heads * config.head_dim) as u64,
        block_bytes: engine.block_bytes() as u64,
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

        let steady = fingerprint_around(&path, || Ok(7)).expect("steady");
        let swapped = fingerprint_around(&path, swap).expect("swapped");

        assert_eq!(steady.0, 7);
        assert!(steady.1.is_some());
        assert_eq!(swapped, (7, None));
        std::fs::remove_file(&path).expect("clean up");
    }

    #[test]
    fn an_unreadable_model_file_still_loads_and_has_no_fingerprint() {
        let missing = std::env::temp_dir().join(format!("tandem_missing_{}", std::process::id()));

        assert_eq!(fingerprint_around(&missing, || Ok(7)).expect("loaded"), (7, None));
        assert!(fingerprint_around(&missing, || Err::<u8, _>(TandemError::invalid_input("load", "broken"))).is_err());
    }

    #[test]
    fn a_change_anywhere_in_the_program_gives_it_another_fingerprint() {
        let path = std::env::temp_dir().join(format!("tandem_program_{}", std::process::id()));
        let program: Vec<u8> = (0..300_001u32).map(|i| (i % 253) as u8).collect();
        let fingerprint = |program: &[u8]| {
            std::fs::write(&path, program).expect("write");
            program_fingerprint(&path).expect("fingerprint")
        };
        let first = fingerprint(&program);

        assert_eq!(fingerprint(&program), first);
        for changed in [0, 7_001, 150_000, 300_000] {
            let mut other = program.clone();
            other[changed] ^= 1;
            assert_ne!(fingerprint(&other), first, "byte {changed}");
        }
        std::fs::remove_file(&path).expect("clean up");
        assert!(program_fingerprint(&path).is_err());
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
