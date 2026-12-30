use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use super::PullError;

pub(super) const LOCK_STALE_AFTER: Duration = Duration::from_secs(6 * 60 * 60);

const LOCK_STALE_RECOVERY_ATTEMPTS: usize = 4;

pub(crate) struct PullLock {
    pub(super) path: PathBuf,
}

impl PullLock {
    pub(super) fn acquire(path: &Path) -> Result<Self, PullError> {
        let mut stale_recoveries = 0_usize;
        let mut last_stale_error = None;
        loop {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(mut file) => {
                    writeln!(file, "pid={}", std::process::id()).map_err(|source| {
                        PullError::LockIo {
                            path: path.to_path_buf(),
                            source,
                        }
                    })?;
                    return Ok(Self {
                        path: path.to_path_buf(),
                    });
                }
                Err(source) if source.kind() == io::ErrorKind::AlreadyExists => {
                    if !lock_is_stale(path) {
                        return Err(PullError::LockHeld {
                            path: path.to_path_buf(),
                        });
                    }
                    if stale_recoveries >= LOCK_STALE_RECOVERY_ATTEMPTS {
                        let source = last_stale_error.unwrap_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::AlreadyExists,
                                format!(
                                    "stale pull lock persisted after {LOCK_STALE_RECOVERY_ATTEMPTS} recovery attempts"
                                ),
                            )
                        });
                        return Err(PullError::LockIo {
                            path: path.to_path_buf(),
                            source,
                        });
                    }
                    stale_recoveries += 1;
                    match fs::remove_file(path) {
                        Ok(()) => {}
                        Err(source) if source.kind() == io::ErrorKind::NotFound => {}
                        Err(source) => {
                            last_stale_error = Some(source);
                        }
                    }
                }
                Err(source) => {
                    return Err(PullError::LockIo {
                        path: path.to_path_buf(),
                        source,
                    });
                }
            }
        }
    }
}

impl Drop for PullLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub(super) fn lock_is_stale(path: &Path) -> bool {
    if lock_owner_is_gone(path) {
        return true;
    }
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    let Ok(modified) = metadata.modified() else {
        return false;
    };
    modified
        .elapsed()
        .is_ok_and(|elapsed| elapsed > LOCK_STALE_AFTER)
}

pub(super) fn lock_owner_is_gone(path: &Path) -> bool {
    let Ok(contents) = fs::read_to_string(path) else {
        return false;
    };
    let Some(pid) = contents
        .lines()
        .find_map(|line| line.strip_prefix("pid="))
        .and_then(|value| value.trim().parse::<u32>().ok())
    else {
        return false;
    };
    process_is_gone(pid)
}

/// Whether `pid` has certainly exited. Shared by stale-lock recovery and by
/// model-store garbage collection, which uses it to decide that a staging entry
/// no process can still finish is unconditionally garbage.
///
/// Always answers "still alive" when liveness cannot be established, so every
/// caller fails toward keeping state rather than deleting it.
#[cfg(unix)]
pub(crate) fn process_is_gone(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    let result = unsafe { libc::kill(pid, 0) };
    if result == 0 {
        return false;
    }
    io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

#[cfg(windows)]
pub(crate) fn process_is_gone(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    // STILL_ACTIVE (STATUS_PENDING): a process that has not exited reports this as
    // its "exit code". Any other value means it has terminated.
    const STILL_ACTIVE: u32 = 259;

    if pid == 0 {
        return false;
    }
    // SAFETY: OpenProcess with a query-only access right is a read-only probe.
    //
    // A null handle means the pid no longer maps to any process object, so the
    // owner is gone. But a non-null handle is NOT proof of life: a process that
    // has exited keeps its pid reserved as long as anyone still holds an open
    // handle to it (in production the desktop's DaemonSupervisor holds the
    // sidecar's child handle, so a crashed sidecar lingers as such a zombie).
    // Decide liveness by the exit code, not by OpenProcess succeeding: only
    // STILL_ACTIVE means the owner is truly running and the lock must be honored.
    // Matches the spirit of the unix `libc::kill(pid, 0)` path, including its
    // accepted pid-reuse window.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return true;
        }
        let mut exit_code: u32 = 0;
        let queried = GetExitCodeProcess(handle, &mut exit_code);
        CloseHandle(handle);
        // queried == 0 -> status unreadable; be conservative and treat as live.
        queried != 0 && exit_code != STILL_ACTIVE
    }
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn process_is_gone(_pid: u32) -> bool {
    false
}

/// Cross-process backend install lock. Unlike [`PullLock`], this deliberately
/// keeps a stable lock file and lets the operating system own the lock
/// lifetime. A Windows installer terminating the old Desktop process releases
/// the file handle immediately, so the replacement process can resume the
/// exact same content-addressed partial instead of waiting for a stale-file
/// timeout or deleting another process's state.
pub(super) struct BackendInstallLock {
    _file: File,
}

impl BackendInstallLock {
    pub(super) fn acquire(path: &Path) -> Result<Self, PullError> {
        #[cfg(windows)]
        let mut file = {
            use std::os::windows::fs::OpenOptionsExt;

            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .share_mode(0)
                .open(path)
                .map_err(|source| {
                    if matches!(source.raw_os_error(), Some(32 | 33)) {
                        PullError::LockHeld {
                            path: path.to_path_buf(),
                        }
                    } else {
                        PullError::LockIo {
                            path: path.to_path_buf(),
                            source,
                        }
                    }
                })?
        };

        #[cfg(unix)]
        let mut file = {
            use std::os::fd::AsRawFd;

            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .map_err(|source| PullError::LockIo {
                    path: path.to_path_buf(),
                    source,
                })?;
            // SAFETY: `file` owns a live descriptor for the duration of this
            // guard. LOCK_NB makes a concurrent installer fail closed instead
            // of blocking an application thread indefinitely.
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
                let source = io::Error::last_os_error();
                if matches!(
                    source.raw_os_error(),
                    Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN
                ) {
                    return Err(PullError::LockHeld {
                        path: path.to_path_buf(),
                    });
                }
                return Err(PullError::LockIo {
                    path: path.to_path_buf(),
                    source,
                });
            }
            file
        };

        #[cfg(not(any(unix, windows)))]
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|source| {
                if source.kind() == io::ErrorKind::AlreadyExists {
                    PullError::LockHeld {
                        path: path.to_path_buf(),
                    }
                } else {
                    PullError::LockIo {
                        path: path.to_path_buf(),
                        source,
                    }
                }
            })?;

        file.set_len(0).map_err(|source| PullError::LockIo {
            path: path.to_path_buf(),
            source,
        })?;
        writeln!(file, "pid={}", std::process::id()).map_err(|source| PullError::LockIo {
            path: path.to_path_buf(),
            source,
        })?;
        file.sync_all().map_err(|source| PullError::LockIo {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(Self { _file: file })
    }
}

/// Process-replacement-safe serialization for every mutation of the backend
/// plugin store. Per-artifact locks still prevent duplicate downloads, while
/// this outer lock prevents install promotion, activation-pointer commits,
/// and garbage collection from observing or deleting each other's partial
/// state. The stable file is intentionally never deleted: the operating
/// system releases the handle if NSIS terminates the old process.
pub(crate) struct BackendStoreMutationLock {
    _inner: BackendInstallLock,
}

impl BackendStoreMutationLock {
    pub(crate) fn acquire(home: &Path) -> Result<Self, PullError> {
        let locks_root = home.join("backends").join(".locks");
        fs::create_dir_all(&locks_root).map_err(|source| PullError::Io {
            path: locks_root.clone(),
            source,
        })?;
        Ok(Self {
            _inner: BackendInstallLock::acquire(&locks_root.join("lifecycle-v1.lock"))?,
        })
    }
}
