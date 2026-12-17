//! Handle-relative no-follow, size-bounded filesystem I/O for `RIMEDER1` verdict files.
//!
//! Shared by both the `_rime` verdict verifier/CLI bindings (`algebra_py.rs`) and the in-process
//! MILP verdict cache (`SafeDiskVerdictCache` in `native_algebra_py.rs`) so producer writes and
//! verifier reads enforce the exact same parent/entry no-follow contract and 16 MiB bound while
//! keeping `rime-algebra` strictly `#![forbid(unsafe_code)]`.

use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicU64;

use rime_algebra::milp::{
    DiskVerdictCache, MilpProposal, VerdictCache, VerdictLookup, decode_verdict_payload,
    encode_verdict_payload,
};
use rime_algebra::store::{self, StoreError};

static VERDICT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn split_checked_entry_path(path: &Path) -> Result<(&Path, &std::ffi::OsStr), StoreError> {
    let Some(Component::Normal(file_name)) = path.components().next_back() else {
        return Err(StoreError::Torn("entry path has no normal file name".into()));
    };
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    Ok((parent, file_name))
}

#[cfg(unix)]
fn open_checked_parent_dir(
    parent: &Path,
    missing_display: &Path,
) -> Result<std::fs::File, StoreError> {
    use std::os::unix::fs::OpenOptionsExt;

    match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(parent)
    {
        Ok(dir) => Ok(dir),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Err(StoreError::NotFound(missing_display.display().to_string()))
        }
        Err(err) => {
            if matches!(err.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)) {
                return Err(StoreError::Torn(
                    "entry parent directory is a symlink or non-directory".into(),
                ));
            }
            Err(StoreError::Io(err.to_string()))
        }
    }
}

#[cfg(unix)]
fn ensure_checked_parent_dir(
    parent: &Path,
    missing_display: &Path,
) -> Result<std::fs::File, StoreError> {
    match open_checked_parent_dir(parent, missing_display) {
        Ok(dir) => return Ok(dir),
        Err(StoreError::NotFound(_)) => {}
        Err(err) => return Err(err),
    }
    if let Some(grandparent) = parent.parent()
        && !grandparent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(grandparent).map_err(|err| StoreError::Io(err.to_string()))?;
    }
    match std::fs::create_dir(parent) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(err) => return Err(StoreError::Io(err.to_string())),
    }
    open_checked_parent_dir(parent, missing_display)
}

#[cfg(unix)]
pub(crate) fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, StoreError> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};

    let (parent, file_name) = split_checked_entry_path(path)?;
    let c_name = CString::new(file_name.as_bytes())
        .map_err(|_| StoreError::Torn("entry file name contains NUL".into()))?;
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
            return Err(StoreError::NotFound(path.display().to_string()));
        }
        if err.raw_os_error() == Some(libc::ELOOP) {
            return Err(StoreError::Torn("entry path is a symbolic link".into()));
        }
        return Err(StoreError::Io(err.to_string()));
    }
    // SAFETY: `raw_fd >= 0` was returned by `openat` above and has no other owner.
    Ok(unsafe { std::fs::File::from_raw_fd(raw_fd) })
}

#[cfg(unix)]
pub(crate) fn write_bounded_nofollow_file(
    path: &Path,
    key_digest: &[u8; 32],
    payload: &[u8],
    max_bytes: usize,
) -> Result<bool, StoreError> {
    use std::ffi::CString;
    use std::io::Write;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};
    use std::sync::atomic::Ordering;

    let Some(frame) = store::encode_bounded_entry(key_digest, payload, max_bytes) else {
        return Ok(false);
    };
    let (parent, file_name) = split_checked_entry_path(path)?;
    let c_name = CString::new(file_name.as_bytes())
        .map_err(|_| StoreError::Torn("entry file name contains NUL".into()))?;
    let dir = ensure_checked_parent_dir(parent, path)?;
    let pid = std::process::id();
    let mut created: Option<(CString, std::fs::File)> = None;
    for _ in 0..64 {
        let seq = VERDICT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut tmp_bytes = Vec::with_capacity(file_name.len() + 32);
        tmp_bytes.push(b'.');
        tmp_bytes.extend_from_slice(file_name.as_bytes());
        tmp_bytes.extend_from_slice(format!(".{pid}.{seq}.tmp").as_bytes());
        let c_tmp = CString::new(tmp_bytes)
            .map_err(|_| StoreError::Torn("entry file name contains NUL".into()))?;
        // SAFETY: `dir.as_raw_fd()` is a live open directory descriptor and `c_tmp` is a valid
        // NUL-terminated C string; on success `tmp_fd` is owned solely by `File`.
        let tmp_fd = unsafe {
            libc::openat(
                dir.as_raw_fd(),
                c_tmp.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o666 as libc::c_uint,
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
        return Err(StoreError::Io(err.to_string()));
    }
    let (c_tmp, mut tmp_file) = created.ok_or_else(|| {
        StoreError::Io("failed to allocate unique exclusive temp file after 64 attempts".into())
    })?;
    if let Err(err) = tmp_file.write_all(&frame).and_then(|()| tmp_file.flush()) {
        drop(tmp_file);
        // SAFETY: `dir` is open and `c_tmp` is a valid NUL-terminated C string.
        let _ = unsafe { libc::unlinkat(dir.as_raw_fd(), c_tmp.as_ptr(), 0) };
        return Err(StoreError::Io(err.to_string()));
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
        return Err(StoreError::Io(err.to_string()));
    }
    Ok(true)
}

#[cfg(windows)]
mod win_store_io {
    use std::ffi::{OsStr, OsString, c_void};
    use std::io::Write;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::path::Path;
    use std::ptr::null_mut;
    use std::sync::atomic::Ordering;

    use rime_algebra::store::{self, StoreError};

    use super::{VERDICT_TMP_SEQ, split_checked_entry_path};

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

    fn encode_single_utf16_component(name: &OsStr) -> Result<Vec<u16>, StoreError> {
        let units: Vec<u16> = name.encode_wide().collect();
        if units.is_empty()
            || units == [u16::from(b'.')]
            || units == [u16::from(b'.'), u16::from(b'.')]
            || units.iter().any(|&u| {
                u == 0 || u == u16::from(b'\\') || u == u16::from(b'/') || u == u16::from(b':')
            })
        {
            return Err(StoreError::Torn("entry path has invalid file name".into()));
        }
        let byte_len = units
            .len()
            .checked_mul(2)
            .ok_or_else(|| StoreError::Torn("entry file name too long".into()))?;
        if byte_len > usize::from(u16::MAX) {
            return Err(StoreError::Torn("entry file name too long".into()));
        }
        Ok(units)
    }

    fn open_checked_parent_dir(
        parent: &Path,
        missing_display: &Path,
        for_write: bool,
    ) -> Result<std::fs::File, StoreError> {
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
                return Err(StoreError::NotFound(missing_display.display().to_string()));
            }
            Err(err) => return Err(StoreError::Io(err.to_string())),
        };
        let dir_meta = dir.metadata().map_err(|err| StoreError::Io(err.to_string()))?;
        if !dir_meta.is_dir() || (dir_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(StoreError::Torn(
                "entry parent directory is a reparse point or non-directory".into(),
            ));
        }
        Ok(dir)
    }

    fn ensure_checked_parent_dir(
        parent: &Path,
        missing_display: &Path,
    ) -> Result<std::fs::File, StoreError> {
        match open_checked_parent_dir(parent, missing_display, true) {
            Ok(dir) => return Ok(dir),
            Err(StoreError::NotFound(_)) => {}
            Err(err) => return Err(err),
        }
        if let Some(grandparent) = parent.parent()
            && !grandparent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(grandparent).map_err(|err| StoreError::Io(err.to_string()))?;
        }
        match std::fs::create_dir(parent) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(StoreError::Io(err.to_string())),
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

    pub(super) fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, StoreError> {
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
                return Err(StoreError::NotFound(path.display().to_string()));
            }
            Err(
                STATUS_REPARSE_POINT_ENCOUNTERED
                | STATUS_STOPPED_ON_SYMLINK
                | STATUS_FILE_IS_A_DIRECTORY,
            ) => {
                return Err(StoreError::Torn(
                    "entry path is a reparse point or non-regular file".into(),
                ));
            }
            Err(status) => return Err(StoreError::Io(nt_status_message(status))),
        };
        let file_meta = file.metadata().map_err(|err| StoreError::Io(err.to_string()))?;
        if (file_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(StoreError::Torn("entry path is a reparse point".into()));
        }
        Ok(file)
    }

    pub(super) fn write_bounded_nofollow_file(
        path: &Path,
        key_digest: &[u8; 32],
        payload: &[u8],
        max_bytes: usize,
    ) -> Result<bool, StoreError> {
        let Some(frame) = store::encode_bounded_entry(key_digest, payload, max_bytes) else {
            return Ok(false);
        };
        let (parent, file_name) = split_checked_entry_path(path)?;
        let target_utf16 = encode_single_utf16_component(file_name)?;
        let dir = ensure_checked_parent_dir(parent, path)?;
        let pid = std::process::id();
        let mut created: Option<std::fs::File> = None;
        for _ in 0..64 {
            let seq = VERDICT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut tmp_name = OsString::from(".");
            tmp_name.push(file_name);
            tmp_name.push(format!(".{pid}.{seq}.tmp"));
            let mut tmp_utf16 = encode_single_utf16_component(&tmp_name)?;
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
                    return Err(StoreError::Torn(
                        "entry parent directory became a reparse point".into(),
                    ));
                }
                Err(status) => return Err(StoreError::Io(nt_status_message(status))),
            }
        }
        let mut tmp_file = created.ok_or_else(|| {
            StoreError::Io(
                "failed to allocate unique exclusive temp file after 64 attempts".into(),
            )
        })?;
        if let Err(err) = tmp_file.write_all(&frame).and_then(|()| tmp_file.flush()) {
            nt_mark_delete_on_close(&tmp_file);
            return Err(StoreError::Io(err.to_string()));
        }
        if let Err(status) = nt_rename_relative(&tmp_file, &dir, &target_utf16) {
            nt_mark_delete_on_close(&tmp_file);
            if matches!(status, STATUS_REPARSE_POINT_ENCOUNTERED | STATUS_STOPPED_ON_SYMLINK) {
                return Err(StoreError::Torn(
                    "entry destination could not be published without reparsing".into(),
                ));
            }
            return Err(StoreError::Io(nt_status_message(status)));
        }
        Ok(true)
    }
}

#[cfg(windows)]
pub(crate) use win_store_io::{open_regular_nofollow, write_bounded_nofollow_file};

#[cfg(not(any(unix, windows)))]
pub(crate) fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, StoreError> {
    match std::fs::File::open(path) {
        Ok(file) => Ok(file),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Err(StoreError::NotFound(path.display().to_string()))
        }
        Err(err) => Err(StoreError::Io(err.to_string())),
    }
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn write_bounded_nofollow_file(
    path: &Path,
    key_digest: &[u8; 32],
    payload: &[u8],
    max_bytes: usize,
) -> Result<bool, StoreError> {
    if store::encode_bounded_entry(key_digest, payload, max_bytes).is_none() {
        return Ok(false);
    }
    store::write_framed_file(path, key_digest, payload)?;
    Ok(true)
}

/// Handle-relative no-follow, 16 MiB bounded `RIMEMLP1` on-disk verdict cache used by `rime-py`'s
/// native extraction paths (`native_algebra_py.rs`).
#[derive(Debug, Clone)]
pub(crate) struct SafeDiskVerdictCache {
    writable_dir: Option<PathBuf>,
    search_dirs: Vec<PathBuf>,
}

impl SafeDiskVerdictCache {
    pub(crate) fn new(writable_dir: Option<PathBuf>, fallback_dirs: Vec<PathBuf>) -> Self {
        let mut search_dirs = Vec::with_capacity(fallback_dirs.len() + 1);
        if let Some(ref w) = writable_dir {
            search_dirs.push(w.clone());
        }
        search_dirs.extend(fallback_dirs);
        Self {
            writable_dir,
            search_dirs,
        }
    }
}

impl VerdictCache for SafeDiskVerdictCache {
    fn read(&self, key: &[u8; 32], width: usize) -> VerdictLookup {
        let fname = DiskVerdictCache::entry_filename(key);
        for dir in &self.search_dirs {
            let path = dir.join(&fname);
            let file = match open_regular_nofollow(&path) {
                Ok(file) => file,
                Err(StoreError::NotFound(_)) => continue,
                Err(_) => return VerdictLookup::Refused,
            };
            match store::read_bounded_regular_framed_file(file, key, store::MAX_VERDICT_BYTES) {
                Ok(payload) => match decode_verdict_payload(&payload, width) {
                    Some(proposal) => return VerdictLookup::Held(proposal),
                    None => return VerdictLookup::Refused,
                },
                Err(StoreError::NotFound(_)) => continue,
                Err(_) => return VerdictLookup::Refused,
            }
        }
        VerdictLookup::Missing
    }

    fn write(&self, key: &[u8; 32], proposal: &MilpProposal) {
        let Some(ref dir) = self.writable_dir else {
            return;
        };
        let Some(payload) = encode_verdict_payload(proposal) else {
            return;
        };
        let path = dir.join(DiskVerdictCache::entry_filename(key));
        // Best-effort cache write: an unusable/symlinked or oversized verdict never aborts a solve.
        let _ = write_bounded_nofollow_file(&path, key, &payload, store::MAX_VERDICT_BYTES);
    }
}
