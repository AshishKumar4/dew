//! Handle-relative no-follow, size-bounded filesystem I/O and atomic temp-file publication.
//!
//! Single audited OS boundary shared by `rime-algebra::store` (`RIMEDER1` derivation records and
//! `RIMEMLP1`/JSON verdicts) and `rime-ffi::registry` (`.rimekb`/`.rimeref` persistent image cache)
//! so every store enforces the same parent/entry no-follow contract, exclusive same-directory
//! temp-file creation, mode preservation, and atomic rename while compiler crates stay
//! `#![forbid(unsafe_code)]`.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::io::Read;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum FsError {
    #[error("entry {0} not found")]
    NotFound(String),
    #[error("entry refused: {0}")]
    Refused(String),
    #[error("filesystem I/O error: {0}")]
    Io(String),
}

fn has_trailing_separator(path: &Path) -> bool {
    let raw = path.as_os_str().as_encoded_bytes();
    #[cfg(windows)]
    {
        matches!(raw.last(), Some(b'/' | b'\\'))
    }
    #[cfg(not(windows))]
    {
        matches!(raw.last(), Some(b'/'))
    }
}

fn split_checked_entry_path(path: &Path) -> Result<(&Path, &std::ffi::OsStr), FsError> {
    if has_trailing_separator(path) {
        return Err(FsError::Refused(
            "entry path ends with a directory separator".into(),
        ));
    }
    let Some(Component::Normal(file_name)) = path.components().next_back() else {
        return Err(FsError::Refused("entry path has no normal file name".into()));
    };
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    Ok((parent, file_name))
}

/// Generates a fixed-length hidden ASCII temporary filename mixing OS CSPRNG entropy (via `std`'s
/// `RandomState`), process ID, monotonic counter, and retry attempt so concurrent writers across
/// containers/hosts sharing storage and PIDs never share a temp inode or exceed `NAME_MAX`.
fn unique_tmp_name(pid: u32, attempt: u64) -> String {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let hi = RandomState::new().hash_one((pid, seq, attempt, 0u8));
    let lo = RandomState::new().hash_one((pid, seq, attempt, 1u8));
    format!(".rime.{pid}.{seq}.{hi:016x}{lo:016x}.tmp")
}

/// Reads an already-opened regular file handle, refusing non-regular files and enforcing
/// `max_bytes` before allocation and during reading when `Some(limit)` is supplied.
pub fn read_regular_file(
    mut file: std::fs::File,
    max_bytes: Option<usize>,
) -> Result<Vec<u8>, FsError> {
    let open_meta = file.metadata().map_err(|err| FsError::Io(err.to_string()))?;
    if !open_meta.is_file() {
        return Err(FsError::Refused("entry path is not a regular file".into()));
    }
    if let Some(limit) = max_bytes {
        let limit_u64 = limit as u64;
        if open_meta.len() > limit_u64 {
            return Err(FsError::Refused(format!(
                "entry exceeds maximum size ({} > {limit} bytes)",
                open_meta.len()
            )));
        }
        let initial_cap = usize::try_from(open_meta.len().min(64 * 1024)).unwrap_or(0);
        let mut raw = Vec::with_capacity(initial_cap);
        file.take(limit_u64.saturating_add(1))
            .read_to_end(&mut raw)
            .map_err(|err| FsError::Io(err.to_string()))?;
        if raw.len() > limit {
            return Err(FsError::Refused(format!(
                "entry exceeds maximum size ({} > {limit} bytes)",
                raw.len()
            )));
        }
        Ok(raw)
    } else {
        let initial_cap = usize::try_from(open_meta.len().min(64 * 1024)).unwrap_or(0);
        let mut raw = Vec::with_capacity(initial_cap);
        file.read_to_end(&mut raw)
            .map_err(|err| FsError::Io(err.to_string()))?;
        Ok(raw)
    }
}

/// Opens `path` relative to its verified non-symlink parent directory, refuses symlinks and
/// non-regular files, and reads its bytes (enforcing `max_bytes` when `Some`).
pub fn read_regular_nofollow(path: &Path, max_bytes: Option<usize>) -> Result<Vec<u8>, FsError> {
    let file = open_regular_nofollow(path)?;
    read_regular_file(file, max_bytes)
}

/// Returns `Ok(true)` if `path` exists as a regular file inside a non-symlink parent directory,
/// `Ok(false)` on a clean miss (`NotFound`), or `Err(FsError::Refused | FsError::Io)` otherwise.
pub fn exists_regular_nofollow(path: &Path) -> Result<bool, FsError> {
    match open_regular_nofollow(path) {
        Ok(_) => Ok(true),
        Err(FsError::NotFound(_)) => Ok(false),
        Err(err) => Err(err),
    }
}

#[cfg(all(unix, not(miri)))]
mod unix_fs_io {
    use std::ffi::CString;
    use std::io::Write;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    use std::os::unix::io::{AsRawFd, FromRawFd};
    use std::path::Path;

    use super::{FsError, split_checked_entry_path, unique_tmp_name};

    fn open_checked_parent_dir(
        parent: &Path,
        missing_display: &Path,
    ) -> Result<std::fs::File, FsError> {
        match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(parent)
        {
            Ok(dir) => Ok(dir),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                Err(FsError::NotFound(missing_display.display().to_string()))
            }
            Err(err) => {
                if matches!(err.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)) {
                    return Err(FsError::Refused(
                        "entry parent directory is a symlink or non-directory".into(),
                    ));
                }
                Err(FsError::Io(err.to_string()))
            }
        }
    }

    fn ensure_checked_parent_dir(
        parent: &Path,
        missing_display: &Path,
    ) -> Result<std::fs::File, FsError> {
        match open_checked_parent_dir(parent, missing_display) {
            Ok(dir) => return Ok(dir),
            Err(FsError::NotFound(_)) => {}
            Err(err) => return Err(err),
        }
        if let Some(grandparent) = parent.parent()
            && !grandparent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(grandparent).map_err(|err| FsError::Io(err.to_string()))?;
        }
        match std::fs::create_dir(parent) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(FsError::Io(err.to_string())),
        }
        open_checked_parent_dir(parent, missing_display)
    }

    pub fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, FsError> {
        let (parent, file_name) = split_checked_entry_path(path)?;
        let c_name = CString::new(file_name.as_bytes())
            .map_err(|_| FsError::Refused("entry file name contains NUL".into()))?;
        let dir = open_checked_parent_dir(parent, path)?;
        // SAFETY: `dir.as_raw_fd()` is a live open directory descriptor and `c_name` is a valid
        // NUL-terminated C string; on success the returned descriptor is immediately owned by `File`.
        let raw_fd = unsafe {
            libc::openat(
                dir.as_raw_fd(),
                c_name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if raw_fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::NotFound {
                return Err(FsError::NotFound(path.display().to_string()));
            }
            if err.raw_os_error() == Some(libc::ELOOP) {
                return Err(FsError::Refused("entry path is a symbolic link".into()));
            }
            return Err(FsError::Io(err.to_string()));
        }
        // SAFETY: `raw_fd >= 0` was returned by `openat` above and has no other owner.
        let file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
        let meta = file.metadata().map_err(|err| FsError::Io(err.to_string()))?;
        if !meta.is_file() {
            return Err(FsError::Refused("entry path is not a regular file".into()));
        }
        Ok(file)
    }

    pub fn write_atomic_nofollow(path: &Path, bytes: &[u8]) -> Result<(), FsError> {
        let (parent, file_name) = split_checked_entry_path(path)?;
        let c_name = CString::new(file_name.as_bytes())
            .map_err(|_| FsError::Refused("entry file name contains NUL".into()))?;
        let dir = ensure_checked_parent_dir(parent, path)?;

        // Probe existing destination inside the pinned directory so symlink/non-regular targets
        // are refused and existing regular-file mode bits (e.g. 0600 or 0400) are preserved.
        let existing_perms = {
            // SAFETY: `dir.as_raw_fd()` is a live open directory descriptor and `c_name` is a
            // valid NUL-terminated C string; on success `raw_fd` is owned solely by `File`.
            let raw_fd = unsafe {
                libc::openat(
                    dir.as_raw_fd(),
                    c_name.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if raw_fd >= 0 {
                // SAFETY: `raw_fd >= 0` was returned by `openat` above with no other owner.
                let existing = unsafe { std::fs::File::from_raw_fd(raw_fd) };
                let meta = existing
                    .metadata()
                    .map_err(|err| FsError::Io(err.to_string()))?;
                if !meta.is_file() {
                    return Err(FsError::Refused(
                        "entry destination is not a regular file".into(),
                    ));
                }
                Some(meta.permissions())
            } else {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::NotFound {
                    None
                } else if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(FsError::Refused(
                        "entry destination is a symbolic link".into(),
                    ));
                } else if err.kind() == std::io::ErrorKind::PermissionDenied {
                    // Existing regular entry is unreadable (e.g. mode 0200); proceed without
                    // cloning mode bits and let `renameat` enforce directory permissions.
                    None
                } else {
                    return Err(FsError::Io(err.to_string()));
                }
            }
        };

        // Never briefly loosen group/other bits on restricted files (e.g. 0600) while ensuring
        // owner-write succeeds on the fresh temp inode before finalizing exact permissions.
        let create_mode: libc::c_uint = match existing_perms {
            Some(ref perms) => ((perms.mode() & 0o777) | 0o200) as libc::c_uint,
            None => 0o666 as libc::c_uint,
        };

        let pid = std::process::id();
        let mut created: Option<(CString, std::fs::File)> = None;
        for attempt in 0..64u64 {
            let tmp_name = unique_tmp_name(pid, attempt);
            let c_tmp = CString::new(tmp_name.as_bytes())
                .map_err(|_| FsError::Refused("temp file name contains NUL".into()))?;
            // SAFETY: `dir.as_raw_fd()` is a live open directory descriptor and `c_tmp` is a valid
            // NUL-terminated C string; on success `tmp_fd` is owned solely by `File`.
            let tmp_fd = unsafe {
                libc::openat(
                    dir.as_raw_fd(),
                    c_tmp.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_NOFOLLOW
                        | libc::O_CLOEXEC,
                    create_mode,
                )
            };
            if tmp_fd >= 0 {
                // SAFETY: `tmp_fd >= 0` was returned by `openat` above with no other owner.
                let file = unsafe { std::fs::File::from_raw_fd(tmp_fd) };
                created = Some((c_tmp, file));
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::AlreadyExists {
                continue;
            }
            return Err(FsError::Io(err.to_string()));
        }
        let (c_tmp, mut tmp_file) = created.ok_or_else(|| {
            FsError::Io("failed to allocate unique exclusive temp file after 64 attempts".into())
        })?;
        if let Err(err) = tmp_file.write_all(bytes).and_then(|()| tmp_file.flush()) {
            drop(tmp_file);
            // SAFETY: `dir` is open and `c_tmp` is a valid NUL-terminated C string.
            let _ = unsafe { libc::unlinkat(dir.as_raw_fd(), c_tmp.as_ptr(), 0) };
            return Err(FsError::Io(err.to_string()));
        }
        if let Some(perms) = existing_perms
            && let Err(err) = tmp_file.set_permissions(perms)
        {
            drop(tmp_file);
            // SAFETY: `dir` is open and `c_tmp` is a valid NUL-terminated C string.
            let _ = unsafe { libc::unlinkat(dir.as_raw_fd(), c_tmp.as_ptr(), 0) };
            return Err(FsError::Io(err.to_string()));
        }
        drop(tmp_file);
        // SAFETY: `dir` is open and both `c_tmp` and `c_name` are valid NUL-terminated C strings.
        let rc = unsafe {
            libc::renameat(
                dir.as_raw_fd(),
                c_tmp.as_ptr(),
                dir.as_raw_fd(),
                c_name.as_ptr(),
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: `dir` is open and `c_tmp` is a valid NUL-terminated C string.
            let _ = unsafe { libc::unlinkat(dir.as_raw_fd(), c_tmp.as_ptr(), 0) };
            return Err(FsError::Io(err.to_string()));
        }
        Ok(())
    }
}

#[cfg(all(unix, not(miri)))]
pub use unix_fs_io::{open_regular_nofollow, write_atomic_nofollow};

#[cfg(all(windows, not(miri)))]
mod win_fs_io {
    use std::ffi::{OsStr, c_void};
    use std::io::Write;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::path::Path;
    use std::ptr::null_mut;

    use super::{FsError, split_checked_entry_path, unique_tmp_name};

    const FILE_ADD_FILE: u32 = 0x0000_0002;
    const FILE_TRAVERSE: u32 = 0x0000_0020;
    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const DELETE: u32 = 0x0001_0000;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const FILE_GENERIC_READ: u32 = 0x0012_0089;
    const FILE_GENERIC_WRITE: u32 = 0x0012_0116;

    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;

    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    const OBJ_CASE_INSENSITIVE: u32 = 0x0000_0040;
    const OBJ_DONT_REPARSE: u32 = 0x0000_1000;

    const FILE_OPEN: u32 = 1;
    const FILE_CREATE: u32 = 2;
    const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x0000_0020;
    const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;
    const FILE_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    const FILE_RENAME_INFORMATION: u32 = 10;
    const FILE_DISPOSITION_INFORMATION: u32 = 13;
    const FILE_RENAME_INFORMATION_EX: u32 = 65;
    const FILE_RENAME_FLAG_REPLACE_IF_EXISTS: u32 = 0x0000_0001;
    const FILE_RENAME_FLAG_POSIX_SEMANTICS: u32 = 0x0000_0002;

    const STATUS_STOPPED_ON_SYMLINK: i32 = 0x8000_002D_u32 as i32;
    const STATUS_INVALID_INFO_CLASS: i32 = 0xC000_0003_u32 as i32;
    const STATUS_INVALID_PARAMETER: i32 = 0xC000_000D_u32 as i32;
    const STATUS_OBJECT_NAME_NOT_FOUND: i32 = 0xC000_0034_u32 as i32;
    const STATUS_OBJECT_NAME_COLLISION: i32 = 0xC000_0035_u32 as i32;
    const STATUS_OBJECT_PATH_NOT_FOUND: i32 = 0xC000_003A_u32 as i32;
    const STATUS_FILE_IS_A_DIRECTORY: i32 = 0xC000_00BA_u32 as i32;
    const STATUS_NOT_SUPPORTED: i32 = 0xC000_00BB_u32 as i32;
    const STATUS_REPARSE_POINT_ENCOUNTERED: i32 = 0xC000_050B_u32 as i32;

    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *mut u16,
    }

    #[repr(C)]
    struct ObjectAttributes {
        length: u32,
        root_directory: *mut c_void,
        object_name: *mut UnicodeString,
        attributes: u32,
        security_descriptor: *mut c_void,
        security_quality_of_service: *mut c_void,
    }

    #[repr(C)]
    struct IoStatusBlock {
        status_or_ptr: *mut c_void,
        information: usize,
    }

    #[repr(C)]
    struct FileDispositionInfo {
        delete_file: u8,
    }

    #[repr(C)]
    struct FileRenameInfo {
        flags_or_replace: u32,
        root_directory: *mut c_void,
        file_name_length: u32,
        file_name: [u16; 1],
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtCreateFile(
            file_handle: *mut *mut c_void,
            desired_access: u32,
            object_attributes: *mut ObjectAttributes,
            io_status_block: *mut IoStatusBlock,
            allocation_size: *mut i64,
            file_attributes: u32,
            share_access: u32,
            create_disposition: u32,
            create_options: u32,
            ea_buffer: *mut c_void,
            ea_length: u32,
        ) -> i32;

        fn NtSetInformationFile(
            file_handle: *mut c_void,
            io_status_block: *mut IoStatusBlock,
            file_information: *const c_void,
            length: u32,
            file_information_class: u32,
        ) -> i32;

        fn RtlNtStatusToDosError(status: i32) -> u32;
    }

    fn nt_status_message(status: i32) -> String {
        // SAFETY: `RtlNtStatusToDosError` is a pure status-code lookup in ntdll.
        let dos = unsafe { RtlNtStatusToDosError(status) };
        std::io::Error::from_raw_os_error(dos as i32).to_string()
    }

    fn encode_single_utf16_component(name: &OsStr) -> Result<Vec<u16>, FsError> {
        let units: Vec<u16> = name.encode_wide().collect();
        if units.is_empty()
            || units == [u16::from(b'.')]
            || units == [u16::from(b'.'), u16::from(b'.')]
            || units.iter().any(|&u| {
                u == 0 || u == u16::from(b'\\') || u == u16::from(b'/') || u == u16::from(b':')
            })
        {
            return Err(FsError::Refused("entry path has invalid file name".into()));
        }
        let byte_len = units
            .len()
            .checked_mul(2)
            .ok_or_else(|| FsError::Refused("entry file name too long".into()))?;
        if byte_len > usize::from(u16::MAX) {
            return Err(FsError::Refused("entry file name too long".into()));
        }
        Ok(units)
    }

    fn open_checked_parent_dir(
        parent: &Path,
        missing_display: &Path,
        for_write: bool,
    ) -> Result<std::fs::File, FsError> {
        let access = if for_write {
            FILE_TRAVERSE | FILE_READ_ATTRIBUTES | FILE_ADD_FILE
        } else {
            FILE_TRAVERSE | FILE_READ_ATTRIBUTES
        };
        let dir = match std::fs::OpenOptions::new()
            .access_mode(access)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(parent)
        {
            Ok(dir) => dir,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(FsError::NotFound(missing_display.display().to_string()));
            }
            Err(err) => return Err(FsError::Io(err.to_string())),
        };
        let dir_meta = dir.metadata().map_err(|err| FsError::Io(err.to_string()))?;
        if !dir_meta.is_dir() || (dir_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(FsError::Refused(
                "entry parent directory is a reparse point or non-directory".into(),
            ));
        }
        Ok(dir)
    }

    fn ensure_checked_parent_dir(
        parent: &Path,
        missing_display: &Path,
    ) -> Result<std::fs::File, FsError> {
        match open_checked_parent_dir(parent, missing_display, true) {
            Ok(dir) => return Ok(dir),
            Err(FsError::NotFound(_)) => {}
            Err(err) => return Err(err),
        }
        if let Some(grandparent) = parent.parent()
            && !grandparent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(grandparent).map_err(|err| FsError::Io(err.to_string()))?;
        }
        match std::fs::create_dir(parent) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(FsError::Io(err.to_string())),
        }
        open_checked_parent_dir(parent, missing_display, true)
    }

    fn nt_open_relative_file(
        dir: &std::fs::File,
        name_utf16: &mut [u16],
        desired_access: u32,
        share_access: u32,
        create_disposition: u32,
    ) -> Result<std::fs::File, i32> {
        let byte_len = (name_utf16.len() * 2) as u16;
        let mut ustr = UnicodeString {
            length: byte_len,
            maximum_length: byte_len,
            buffer: name_utf16.as_mut_ptr(),
        };
        let mut oa = ObjectAttributes {
            length: std::mem::size_of::<ObjectAttributes>() as u32,
            root_directory: dir.as_raw_handle(),
            object_name: &mut ustr,
            attributes: OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE,
            security_descriptor: null_mut(),
            security_quality_of_service: null_mut(),
        };
        let mut iosb = IoStatusBlock {
            status_or_ptr: null_mut(),
            information: 0,
        };
        let mut handle: *mut c_void = null_mut();
        // SAFETY: `dir` is a live directory handle, `ustr` points to `name_utf16` for the duration
        // of the call, and `oa`/`iosb`/`handle` are properly aligned stack structs. On NT_SUCCESS
        // (`status >= 0`) with non-null `handle`, `handle` is wrapped immediately in `File`.
        let status = unsafe {
            NtCreateFile(
                &mut handle,
                desired_access,
                &mut oa,
                &mut iosb,
                null_mut(),
                FILE_ATTRIBUTE_NORMAL,
                share_access,
                create_disposition,
                FILE_OPEN_REPARSE_POINT | FILE_NON_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT,
                null_mut(),
                0,
            )
        };
        if status < 0 || handle.is_null() {
            return Err(if status < 0 {
                status
            } else {
                STATUS_REPARSE_POINT_ENCOUNTERED
            });
        }
        // SAFETY: `NtCreateFile` returned success with a fresh owned file handle.
        Ok(unsafe { std::fs::File::from_raw_handle(handle) })
    }

    fn nt_mark_delete_on_close(file: &std::fs::File) {
        let info = FileDispositionInfo { delete_file: 1 };
        let mut iosb = IoStatusBlock {
            status_or_ptr: null_mut(),
            information: 0,
        };
        // SAFETY: `file` is an open handle with `DELETE` access and `info`/`iosb` live through the call.
        let _ = unsafe {
            NtSetInformationFile(
                file.as_raw_handle(),
                &mut iosb,
                (&info as *const FileDispositionInfo).cast::<c_void>(),
                std::mem::size_of::<FileDispositionInfo>() as u32,
                FILE_DISPOSITION_INFORMATION,
            )
        };
    }

    fn nt_rename_relative_with_class(
        file: &std::fs::File,
        dir: &std::fs::File,
        target_utf16: &[u16],
        flags_or_replace: u32,
        info_class: u32,
    ) -> i32 {
        let name_offset = std::mem::offset_of!(FileRenameInfo, file_name);
        let name_bytes = target_utf16.len() * 2;
        let payload_bytes = (name_offset + name_bytes).max(std::mem::size_of::<FileRenameInfo>());
        let word_len = payload_bytes.div_ceil(std::mem::size_of::<usize>());
        let mut buf = vec![0usize; word_len];
        let base_ptr = buf.as_mut_ptr().cast::<u8>();
        let header = FileRenameInfo {
            flags_or_replace,
            root_directory: dir.as_raw_handle(),
            file_name_length: name_bytes as u32,
            file_name: [0],
        };
        let mut iosb = IoStatusBlock {
            status_or_ptr: null_mut(),
            information: 0,
        };
        // SAFETY: `buf` is `usize`-aligned (matching `align_of::<FileRenameInfo>()`), has size
        // `>= payload_bytes >= size_of::<FileRenameInfo>()` and `>= name_offset + name_bytes`,
        // and both `file` and `dir` are live handles for the duration of `NtSetInformationFile`.
        unsafe {
            std::ptr::write(base_ptr.cast::<FileRenameInfo>(), header);
            std::ptr::copy_nonoverlapping(
                target_utf16.as_ptr().cast::<u8>(),
                base_ptr.add(name_offset),
                name_bytes,
            );
            NtSetInformationFile(
                file.as_raw_handle(),
                &mut iosb,
                base_ptr.cast::<c_void>(),
                payload_bytes as u32,
                info_class,
            )
        }
    }

    fn nt_rename_relative(
        file: &std::fs::File,
        dir: &std::fs::File,
        target_utf16: &[u16],
    ) -> Result<(), i32> {
        let ex_status = nt_rename_relative_with_class(
            file,
            dir,
            target_utf16,
            FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS,
            FILE_RENAME_INFORMATION_EX,
        );
        if ex_status >= 0 {
            return Ok(());
        }
        if matches!(
            ex_status,
            STATUS_INVALID_INFO_CLASS | STATUS_INVALID_PARAMETER | STATUS_NOT_SUPPORTED
        ) {
            let legacy_status = nt_rename_relative_with_class(
                file,
                dir,
                target_utf16,
                1,
                FILE_RENAME_INFORMATION,
            );
            return if legacy_status >= 0 {
                Ok(())
            } else {
                Err(legacy_status)
            };
        }
        Err(ex_status)
    }

    pub fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, FsError> {
        let (parent, file_name) = split_checked_entry_path(path)?;
        let mut name_utf16 = encode_single_utf16_component(file_name)?;
        let dir = open_checked_parent_dir(parent, path, false)?;
        let file = match nt_open_relative_file(
            &dir,
            &mut name_utf16,
            FILE_GENERIC_READ | SYNCHRONIZE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_OPEN,
        ) {
            Ok(file) => file,
            Err(STATUS_OBJECT_NAME_NOT_FOUND | STATUS_OBJECT_PATH_NOT_FOUND) => {
                return Err(FsError::NotFound(path.display().to_string()));
            }
            Err(
                STATUS_REPARSE_POINT_ENCOUNTERED
                | STATUS_STOPPED_ON_SYMLINK
                | STATUS_FILE_IS_A_DIRECTORY,
            ) => {
                return Err(FsError::Refused(
                    "entry path is a reparse point or non-regular file".into(),
                ));
            }
            Err(status) => return Err(FsError::Io(nt_status_message(status))),
        };
        let file_meta = file.metadata().map_err(|err| FsError::Io(err.to_string()))?;
        if !file_meta.is_file() || (file_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        {
            return Err(FsError::Refused(
                "entry path is a reparse point or non-regular file".into(),
            ));
        }
        Ok(file)
    }

    pub fn write_atomic_nofollow(path: &Path, bytes: &[u8]) -> Result<(), FsError> {
        let (parent, file_name) = split_checked_entry_path(path)?;
        let target_utf16 = encode_single_utf16_component(file_name)?;
        let dir = ensure_checked_parent_dir(parent, path)?;
        let pid = std::process::id();
        let mut created: Option<std::fs::File> = None;
        for attempt in 0..64u64 {
            let tmp_name = unique_tmp_name(pid, attempt);
            let mut tmp_utf16 = encode_single_utf16_component(OsStr::new(&tmp_name))?;
            match nt_open_relative_file(
                &dir,
                &mut tmp_utf16,
                FILE_GENERIC_WRITE | DELETE | SYNCHRONIZE,
                0,
                FILE_CREATE,
            ) {
                Ok(file) => {
                    created = Some(file);
                    break;
                }
                Err(STATUS_OBJECT_NAME_COLLISION) => continue,
                Err(STATUS_REPARSE_POINT_ENCOUNTERED | STATUS_STOPPED_ON_SYMLINK) => {
                    return Err(FsError::Refused(
                        "entry parent directory became a reparse point".into(),
                    ));
                }
                Err(status) => return Err(FsError::Io(nt_status_message(status))),
            }
        }
        let mut tmp_file = created.ok_or_else(|| {
            FsError::Io("failed to allocate unique exclusive temp file after 64 attempts".into())
        })?;
        if let Err(err) = tmp_file.write_all(bytes).and_then(|()| tmp_file.flush()) {
            nt_mark_delete_on_close(&tmp_file);
            return Err(FsError::Io(err.to_string()));
        }
        if let Err(status) = nt_rename_relative(&tmp_file, &dir, &target_utf16) {
            nt_mark_delete_on_close(&tmp_file);
            if matches!(
                status,
                STATUS_REPARSE_POINT_ENCOUNTERED | STATUS_STOPPED_ON_SYMLINK
            ) {
                return Err(FsError::Refused(
                    "entry destination could not be published without reparsing".into(),
                ));
            }
            return Err(FsError::Io(nt_status_message(status)));
        }
        Ok(())
    }
}

#[cfg(all(windows, not(miri)))]
pub use win_fs_io::{open_regular_nofollow, write_atomic_nofollow};

// Miri does not implement Linux `O_DIRECTORY`/`O_NOFOLLOW` flags on `open64` or handle-relative
// `openat`/`renameat` syscalls, so under Miri (and non-Unix/Windows targets) enforce the same
// symlink/parent refusal and exclusive atomic-rename contract via portable `std::fs` calls.
#[cfg(any(miri, not(any(unix, windows))))]
mod fallback_fs_io {
    use std::io::Write;
    use std::path::Path;

    use super::{FsError, split_checked_entry_path, unique_tmp_name};

    fn check_parent_dir(parent: &Path, missing_display: &Path) -> Result<(), FsError> {
        let meta = match std::fs::symlink_metadata(parent) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(FsError::NotFound(missing_display.display().to_string()));
            }
            Err(err) => return Err(FsError::Io(err.to_string())),
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(FsError::Refused(
                "entry parent directory is a symlink or non-directory".into(),
            ));
        }
        Ok(())
    }

    fn ensure_parent_dir(parent: &Path, missing_display: &Path) -> Result<(), FsError> {
        match check_parent_dir(parent, missing_display) {
            Ok(()) => return Ok(()),
            Err(FsError::NotFound(_)) => {}
            Err(err) => return Err(err),
        }
        if let Some(grandparent) = parent.parent()
            && !grandparent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(grandparent).map_err(|err| FsError::Io(err.to_string()))?;
        }
        match std::fs::create_dir(parent) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(FsError::Io(err.to_string())),
        }
        check_parent_dir(parent, missing_display)
    }

    pub fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, FsError> {
        let (parent, _) = split_checked_entry_path(path)?;
        check_parent_dir(parent, path)?;
        let link_meta = match std::fs::symlink_metadata(path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(FsError::NotFound(path.display().to_string()));
            }
            Err(err) => return Err(FsError::Io(err.to_string())),
        };
        if link_meta.file_type().is_symlink() {
            return Err(FsError::Refused("entry path is a symbolic link".into()));
        }
        if !link_meta.is_file() {
            return Err(FsError::Refused("entry path is not a regular file".into()));
        }
        let file = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(FsError::NotFound(path.display().to_string()));
            }
            Err(err) => return Err(FsError::Io(err.to_string())),
        };
        let meta = file.metadata().map_err(|err| FsError::Io(err.to_string()))?;
        if !meta.is_file() {
            return Err(FsError::Refused("entry path is not a regular file".into()));
        }
        Ok(file)
    }

    pub fn write_atomic_nofollow(path: &Path, bytes: &[u8]) -> Result<(), FsError> {
        let (parent, _) = split_checked_entry_path(path)?;
        ensure_parent_dir(parent, path)?;
        let existing_perms = match std::fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(FsError::Refused(
                        "entry destination is a symbolic link".into(),
                    ));
                }
                if !meta.is_file() {
                    return Err(FsError::Refused(
                        "entry destination is not a regular file".into(),
                    ));
                }
                Some(meta.permissions())
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(FsError::Io(err.to_string())),
        };

        let pid = std::process::id();
        let mut created = None;
        for attempt in 0..64u64 {
            let tmp_path = parent.join(unique_tmp_name(pid, attempt));
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            if let Some(ref perms) = existing_perms {
                use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
                opts.mode((perms.mode() & 0o777) | 0o200);
            }
            match opts.open(&tmp_path) {
                Ok(file) => {
                    created = Some((tmp_path, file));
                    break;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(FsError::Io(err.to_string())),
            }
        }
        let (tmp_path, mut file) = created.ok_or_else(|| {
            FsError::Io("failed to allocate unique exclusive temp file after 64 attempts".into())
        })?;
        if let Err(err) = file.write_all(bytes).and_then(|()| file.flush()) {
            drop(file);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(FsError::Io(err.to_string()));
        }
        if let Some(perms) = existing_perms
            && let Err(err) = file.set_permissions(perms)
        {
            drop(file);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(FsError::Io(err.to_string()));
        }
        drop(file);
        if let Err(err) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(FsError::Io(err.to_string()));
        }
        Ok(())
    }
}

#[cfg(any(miri, not(any(unix, windows))))]
pub use fallback_fs_io::{open_regular_nofollow, write_atomic_nofollow};

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rime_fs_test_{tag}_{}_{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn roundtrip_bounds_existence_and_non_regular_refusal() {
        let root = test_root("roundtrip");
        let entry = root.join("nested").join("entry.bin");
        assert!(!exists_regular_nofollow(&entry).unwrap());
        assert!(matches!(
            read_regular_nofollow(&entry, None),
            Err(FsError::NotFound(_))
        ));

        let payload = b"rime-fs-atomic-payload-0123456789";
        write_atomic_nofollow(&entry, payload).unwrap();
        assert!(exists_regular_nofollow(&entry).unwrap());
        assert_eq!(read_regular_nofollow(&entry, None).unwrap(), payload);
        assert_eq!(
            read_regular_nofollow(&entry, Some(payload.len())).unwrap(),
            payload
        );
        assert!(matches!(
            read_regular_nofollow(&entry, Some(payload.len() - 1)),
            Err(FsError::Refused(_))
        ));

        // Directory and trailing separator paths are refused on both read and write.
        let dir_path = root.join("nested");
        assert!(matches!(
            read_regular_nofollow(&dir_path, None),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            write_atomic_nofollow(&dir_path, payload),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            write_atomic_nofollow(Path::new("trailing/"), payload),
            Err(FsError::Refused(_))
        ));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn unix_refuses_symlinks_linked_parents_and_preserves_modes() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let root = test_root("unix_nofollow");
        let real_dir = root.join("real");
        let outside_dir = root.join("outside");
        std::fs::create_dir_all(&real_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let outside_file = outside_dir.join("target.bin");
        std::fs::write(&outside_file, b"original-outside").unwrap();

        // Symlinked file inside real_dir is refused on read, existence, and write.
        let linked_file = real_dir.join("link.bin");
        symlink(&outside_file, &linked_file).unwrap();
        assert!(matches!(
            read_regular_nofollow(&linked_file, None),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            exists_regular_nofollow(&linked_file),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            write_atomic_nofollow(&linked_file, b"mutated"),
            Err(FsError::Refused(_))
        ));
        assert_eq!(std::fs::read(&outside_file).unwrap(), b"original-outside");

        // Symlinked parent directory is refused on read and write without mutating target.
        let linked_dir = root.join("linked_parent");
        symlink(&outside_dir, &linked_dir).unwrap();
        let through_linked = linked_dir.join("target.bin");
        assert!(matches!(
            read_regular_nofollow(&through_linked, None),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            write_atomic_nofollow(&through_linked, b"mutated"),
            Err(FsError::Refused(_))
        ));
        assert_eq!(std::fs::read(&outside_file).unwrap(), b"original-outside");

        // Broken symlink parent is refused without creating its target.
        let missing_target = root.join("never_created");
        let broken_link = root.join("broken_parent");
        symlink(&missing_target, &broken_link).unwrap();
        assert!(matches!(
            write_atomic_nofollow(&broken_link.join("x.bin"), b"data"),
            Err(FsError::Refused(_))
        ));
        assert!(!missing_target.exists());

        // Atomic overwrite preserves restricted modes (0600 and read-only 0400).
        for expected_mode in [0o600u32, 0o400u32] {
            let p = real_dir.join(format!("mode_{expected_mode:o}.bin"));
            std::fs::write(&p, b"old-torn").unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(expected_mode)).unwrap();
            write_atomic_nofollow(&p, b"repaired-body").unwrap();
            assert_eq!(read_regular_nofollow(&p, None).unwrap(), b"repaired-body");
            let actual = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(actual, expected_mode);
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn concurrent_writers_leave_valid_payload_and_zero_stray_tmps() {
        let root = test_root("concurrent");
        let shared = root.join("shared.bin");
        let (threads, iters) = if cfg!(miri) { (2usize, 2usize) } else { (8usize, 12usize) };
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let p = shared.clone();
            handles.push(std::thread::spawn(move || {
                let body = format!("writer-{tid:02}-{}", "a".repeat(48));
                for _ in 0..iters {
                    write_atomic_nofollow(&p, body.as_bytes()).unwrap();
                    let read_back = read_regular_nofollow(&p, None).unwrap();
                    assert!(read_back.starts_with(b"writer-"));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let leftover_tmps: Vec<_> = std::fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftover_tmps.is_empty(), "leftover tmp files: {leftover_tmps:?}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
