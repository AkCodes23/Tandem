use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::ptr;

const TOKEN_QUERY: u32 = 0x0008;
const TOKEN_USER_CLASS: u32 = 1;
const SDDL_REVISION: u32 = 1;
const GENERIC_WRITE: u32 = 0x4000_0000;
const CREATE_NEW: u32 = 1;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_PERSISTENT_ACLS: u32 = 0x0000_0008;
const ERROR_ALREADY_EXISTS: i32 = 183;
const TOKEN_USER_BYTES: usize = 256;

#[repr(C)]
struct SecurityAttributes {
    length: u32,
    descriptor: *mut c_void,
    inherit_handle: i32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn LocalFree(memory: *mut c_void) -> *mut c_void;
    fn CreateDirectoryW(path: *const u16, attributes: *const SecurityAttributes) -> i32;
    fn CreateFileW(
        path: *const u16,
        access: u32,
        share: u32,
        attributes: *mut c_void,
        disposition: u32,
        flags: u32,
        template: *mut c_void,
    ) -> *mut c_void;
    fn GetVolumeInformationByHandleW(
        file: *mut c_void,
        name: *mut u16,
        name_len: u32,
        serial: *mut u32,
        max_component: *mut u32,
        flags: *mut u32,
        file_system: *mut u16,
        file_system_len: u32,
    ) -> i32;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn OpenProcessToken(process: *mut c_void, access: u32, token: *mut *mut c_void) -> i32;
    fn GetTokenInformation(
        token: *mut c_void,
        class: u32,
        information: *mut c_void,
        len: u32,
        needed: *mut u32,
    ) -> i32;
    fn ConvertSidToStringSidW(sid: *mut c_void, text: *mut *mut u16) -> i32;
    fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
        text: *const u16,
        revision: u32,
        descriptor: *mut *mut c_void,
        len: *mut u32,
    ) -> i32;
}

struct LocalMemory(*mut c_void);

impl Drop for LocalMemory {
    fn drop(&mut self) {
        // SAFETY: the pointer came from an API that allocates with LocalAlloc, and is freed once.
        unsafe { LocalFree(self.0) };
    }
}

fn wide(text: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    text.as_ref().encode_wide().chain([0]).collect()
}

fn check(status: i32) -> io::Result<()> {
    if status == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

fn current_user_sid() -> io::Result<String> {
    let mut raw = ptr::null_mut();
    // SAFETY: the pseudo handle needs no close, and `raw` is a valid out-pointer.
    check(unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw) })?;
    // SAFETY: OpenProcessToken returned a handle this function now owns.
    let token = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut user = [0u64; TOKEN_USER_BYTES / 8];
    let mut needed = 0u32;
    // SAFETY: `user` is writable for the length given and aligned for TOKEN_USER.
    check(unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TOKEN_USER_CLASS,
            user.as_mut_ptr().cast(),
            TOKEN_USER_BYTES as u32,
            &mut needed,
        )
    })?;
    let mut text = ptr::null_mut::<u16>();
    // SAFETY: TOKEN_USER starts with the SID pointer, which points into `user`.
    check(unsafe { ConvertSidToStringSidW(user[0] as *mut c_void, &mut text) })?;
    let owned = LocalMemory(text.cast());
    // SAFETY: the call above stored a NUL-terminated UTF-16 string.
    let units = unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        std::slice::from_raw_parts(text, len)
    };
    let sid = String::from_utf16_lossy(units);
    drop(owned);
    Ok(sid)
}

pub struct OwnerOnly {
    descriptor: LocalMemory,
}

// SAFETY: the descriptor is immutable after creation and freed once.
unsafe impl Send for OwnerOnly {}

impl OwnerOnly {
    pub fn current_user() -> io::Result<Self> {
        let sid = current_user_sid()?;
        let text = wide(format!("O:{sid}D:P(A;OICI;FA;;;{sid})"));
        let mut descriptor = ptr::null_mut();
        // SAFETY: `text` is NUL-terminated and `descriptor` is a valid out-pointer.
        check(unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                text.as_ptr(),
                SDDL_REVISION,
                &mut descriptor,
                ptr::null_mut(),
            )
        })?;
        Ok(Self { descriptor: LocalMemory(descriptor) })
    }

    fn attributes(&self) -> SecurityAttributes {
        SecurityAttributes {
            length: size_of::<SecurityAttributes>() as u32,
            descriptor: self.descriptor.0,
            inherit_handle: 0,
        }
    }

    pub fn create_dir(&self, path: &Path) -> io::Result<()> {
        if path.is_dir() {
            return Ok(());
        }
        if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            self.create_dir(parent)?;
        }
        let name = wide(path);
        // SAFETY: the path is NUL-terminated and the attributes outlive the call.
        match check(unsafe { CreateDirectoryW(name.as_ptr(), &self.attributes()) }) {
            Err(err) if err.raw_os_error() != Some(ERROR_ALREADY_EXISTS) => Err(err),
            _ => Ok(()),
        }
    }

    pub fn create_file(&self, path: &Path) -> io::Result<File> {
        let name = wide(path);
        let mut attributes = self.attributes();
        // SAFETY: the path is NUL-terminated and the attributes outlive the call.
        let raw = unsafe {
            CreateFileW(
                name.as_ptr(),
                GENERIC_WRITE,
                0,
                (&raw mut attributes).cast(),
                CREATE_NEW,
                FILE_ATTRIBUTE_NORMAL,
                ptr::null_mut(),
            )
        };
        if raw.is_null() || raw as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: CreateFileW returned a valid handle that nothing else owns.
        Ok(unsafe { File::from_raw_handle(raw) })
    }
}

pub fn volume_keeps_permissions(dir: &Path) -> io::Result<bool> {
    let dir = OpenOptions::new().read(true).custom_flags(FILE_FLAG_BACKUP_SEMANTICS).open(dir)?;
    let mut flags = 0u32;
    // SAFETY: the handle is open, `flags` is writable, and every other output is optional.
    check(unsafe {
        GetVolumeInformationByHandleW(
            dir.as_raw_handle(),
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut flags,
            ptr::null_mut(),
            0,
        )
    })?;
    Ok(flags & FILE_PERSISTENT_ACLS != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::Command;

    fn grants(path: &Path) -> Vec<String> {
        let output = Command::new("icacls").arg(path).output().expect("run icacls");
        let text = String::from_utf8_lossy(&output.stdout).replace(&path.display().to_string(), "");
        text.lines().map(str::trim).filter(|line| line.contains(":(")).map(str::to_string).collect()
    }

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
        assert!(volume_keeps_permissions(&dir).expect("volume flags"));

        let user = std::env::var("USERNAME").expect("USERNAME").to_lowercase();
        for path in [&root, &dir, &file] {
            let grants = grants(path);
            assert_eq!(grants.len(), 1, "{path:?}: {grants:?}");
            assert!(grants[0].to_lowercase().contains(&user), "{grants:?}");
            assert!(!grants[0].contains("(I)"), "{grants:?}");
        }
        std::fs::remove_dir_all(&root).expect("clean up");
    }
}
