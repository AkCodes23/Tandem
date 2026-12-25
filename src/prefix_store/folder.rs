use std::fs::{File, OpenOptions, TryLockError};
use std::path::Path;

use crate::error::Result;
use crate::io::parallel_read::io_error;
use crate::prefix_store::private_file::{OwnerOnly, volume_keeps_permissions};

const LOCK_NAME: &str = "tandem.lock";

#[derive(Debug)]
pub enum Opened<T> {
    Ready(T),
    Off(String),
}

pub struct StoreFolder {
    pub owner: OwnerOnly,
    pub lock: File,
}

impl StoreFolder {
    pub fn claim(dir: &Path) -> Result<Opened<Self>> {
        let owner = OwnerOnly::current_user().map_err(|err| io_error("OpenProcessToken", dir, 0, &err))?;
        match owner.create_dir(dir).and_then(|()| volume_keeps_permissions(dir)) {
            Ok(true) => {}
            Ok(false) => {
                let reason = "is on a drive without file permissions, so prompts there would not be private";
                return Ok(Opened::Off(format!("{} {reason}", dir.display())));
            }
            Err(err) => return Ok(Opened::Off(format!("cannot open {}: {err}", dir.display()))),
        }
        let lock = OpenOptions::new().write(true).create(true).truncate(false).open(dir.join(LOCK_NAME));
        let locked = lock.map_err(TryLockError::Error).and_then(|lock| lock.try_lock().map(|()| lock));
        Ok(match locked {
            Ok(lock) => Opened::Ready(Self { owner, lock }),
            Err(TryLockError::WouldBlock) => Opened::Off(format!("another server is using {}", dir.display())),
            Err(TryLockError::Error(err)) => Opened::Off(format!("cannot write to {}: {err}", dir.display())),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_store::fakes::Folder;
    #[cfg(windows)]
    use crate::prefix_store::fakes::ReadOnly;

    fn is_ready(dir: &Path) -> bool {
        matches!(StoreFolder::claim(dir).expect("claim"), Opened::Ready(_))
    }

    #[test]
    fn only_one_server_uses_a_folder_at_a_time() {
        let folder = Folder::new("two_servers");
        let other = Folder::new("two_servers_other");
        let first = StoreFolder::claim(&folder.0).expect("claim");
        assert!(matches!(first, Opened::Ready(_)));

        assert!(!is_ready(&folder.0));
        assert!(is_ready(&other.0));
        drop(first);
        assert!(is_ready(&folder.0));
    }

    #[cfg(windows)]
    #[test]
    fn a_read_only_folder_turns_the_store_off_instead_of_failing() {
        let folder = Folder::new("claim_read_only");
        let read_only = ReadOnly::new(&folder.0);

        assert!(!is_ready(&folder.0));
        drop(read_only);
        assert!(is_ready(&folder.0));
    }

    #[cfg(not(windows))]
    #[test]
    fn a_path_that_cannot_hold_a_folder_turns_the_store_off_instead_of_failing() {
        let folder = Folder::new("claim_file");
        let file = folder.0.join("not_a_folder");
        std::fs::write(&file, b"x").expect("write");

        assert!(!is_ready(&file));
    }

    #[cfg(windows)]
    #[test]
    fn a_missing_drive_turns_the_store_off_instead_of_failing() {
        let roots = ('D'..='Z').map(|letter| format!("{letter}:\\"));
        let missing = roots.into_iter().find(|root| !Path::new(root).exists()).expect("an unused drive letter");

        assert!(!is_ready(&Path::new(&missing).join("prompts")));
    }
}
