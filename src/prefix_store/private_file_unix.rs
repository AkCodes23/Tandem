use std::fs::{DirBuilder, File, OpenOptions};
use std::io;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::Path;

const OWNER_ONLY_DIR: u32 = 0o700;
const OWNER_ONLY_FILE: u32 = 0o600;

pub struct OwnerOnly;

impl OwnerOnly {
    pub fn current_user() -> io::Result<Self> {
        Ok(Self)
    }

    pub fn create_dir(&self, path: &Path) -> io::Result<()> {
        DirBuilder::new().recursive(true).mode(OWNER_ONLY_DIR).create(path)
    }

    pub fn create_file(&self, path: &Path) -> io::Result<File> {
        OpenOptions::new().write(true).create_new(true).mode(OWNER_ONLY_FILE).open(path)
    }
}

pub fn volume_keeps_permissions(_dir: &Path) -> io::Result<bool> {
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn files_and_folders_grant_access_to_the_current_user_only() {
        let root = std::env::temp_dir().join(format!("tandem_private_{}", std::process::id()));
        let dir = root.join("nested");
        let owner = OwnerOnly::current_user().expect("current user");
        owner.create_dir(&dir).expect("create both folders");
        owner.create_dir(&dir).expect("an existing folder is fine");
        let file = dir.join("entry");
        owner.create_file(&file).expect("create file").write_all(b"text").expect("write");
        assert!(owner.create_file(&file).is_err(), "an existing file is never reused");
        assert_eq!(std::fs::read(&file).expect("read"), b"text");

        for (path, mode) in [(&root, OWNER_ONLY_DIR), (&dir, OWNER_ONLY_DIR), (&file, OWNER_ONLY_FILE)] {
            let permissions = std::fs::metadata(path).expect("metadata").permissions();
            assert_eq!(permissions.mode() & 0o777, mode, "{path:?}");
        }
        std::fs::remove_dir_all(&root).expect("clean up");
    }
}
