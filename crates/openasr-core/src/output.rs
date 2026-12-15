use std::fs;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::{
    ffi::CString,
    io::Write,
    os::unix::{
        ffi::OsStrExt,
        fs::OpenOptionsExt,
        io::{AsRawFd, FromRawFd},
    },
    sync::atomic::{AtomicU64, Ordering},
};
use thiserror::Error;

#[path = "output_atomic.rs"]
mod output_atomic;
#[path = "output_path.rs"]
mod output_path;
#[cfg(windows)]
#[path = "output_windows.rs"]
mod output_windows;

#[derive(Debug, Error)]
pub enum OutputWriteError {
    #[error(
        "Output directory not found: {parent}\nPlease create the directory or choose an existing directory."
    )]
    ParentNotFound { parent: PathBuf },
    #[error(
        "Could not read output directory: {parent}\nPlease check the path and directory permissions. Details: {source}"
    )]
    ParentMetadata {
        parent: PathBuf,
        source: std::io::Error,
    },
    #[error(
        "Output parent path is not a directory: {parent}\nPlease choose a path inside an existing directory."
    )]
    ParentNotDirectory { parent: PathBuf },
    #[error(
        "Could not create temporary output file next to: {path}\nPlease choose a writable output path. Details: {source}"
    )]
    CreateTemp {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(
        "Could not resolve symlinked output path: {path}\nPlease choose a writable output path. Details: {source}"
    )]
    ResolveSymlink {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(
        "Could not open existing output for writing: {path}\nThe final output was not replaced. Details: {source}"
    )]
    ExistingOutputNotWritable {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(
        "Could not prepare temporary output file next to: {path}\nThe final output was not replaced. Details: {source}"
    )]
    SetTempPermissions {
        path: PathBuf,
        source: std::io::Error,
        cleanup_warning: Option<String>,
    },
    #[error(
        "Could not write output to temporary file for: {path}\nThe final output was not replaced. Details: {source}"
    )]
    Write {
        path: PathBuf,
        source: std::io::Error,
        cleanup_warning: Option<String>,
    },
    #[error(
        "Could not flush temporary output file for: {path}\nThe final output was not replaced. Details: {source}"
    )]
    Flush {
        path: PathBuf,
        source: std::io::Error,
        cleanup_warning: Option<String>,
    },
    #[error(
        "Could not sync temporary output file for: {path}\nThe final output was not replaced. Details: {source}"
    )]
    Sync {
        path: PathBuf,
        source: std::io::Error,
        cleanup_warning: Option<String>,
    },
    #[error(
        "Output was published to {path}, but final synchronization failed. Inspect the destination before retrying. Details: {source}"
    )]
    PublishedSync {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(
        "Could not replace output atomically: {path}\nThe existing final output was left unchanged when possible. Details: {source}"
    )]
    Persist {
        path: PathBuf,
        source: std::io::Error,
        cleanup_warning: Option<String>,
    },
}

impl OutputWriteError {
    pub fn cleanup_warning(&self) -> Option<&str> {
        match self {
            Self::Write {
                cleanup_warning, ..
            }
            | Self::Flush {
                cleanup_warning, ..
            }
            | Self::Sync {
                cleanup_warning, ..
            }
            | Self::Persist {
                cleanup_warning, ..
            }
            | Self::SetTempPermissions {
                cleanup_warning, ..
            } => cleanup_warning.as_deref(),
            Self::ParentNotFound { .. }
            | Self::ParentMetadata { .. }
            | Self::ParentNotDirectory { .. }
            | Self::CreateTemp { .. }
            | Self::ResolveSymlink { .. }
            | Self::ExistingOutputNotWritable { .. }
            | Self::PublishedSync { .. } => None,
        }
    }
}

/// Resolve exactly the destination that [`atomic_write_text`] would replace.
///
/// Callers that publish a sibling artifact before the primary output can use
/// this to reject output aliases, including dangling symlink chains, without
/// duplicating the write path's security semantics.
pub fn resolve_output_target(path: impl AsRef<Path>) -> Result<PathBuf, OutputWriteError> {
    output_path::resolve_output_path(path.as_ref())
}

/// A single handle for a batch of generated filenames. Keeping the handle
/// across inference prevents a renamed directory or a changed ancestor from
/// redirecting later results. The caller may explicitly select a directory
/// through a symlink, but a generated child must never follow one.
#[derive(Debug)]
pub struct BatchOutputDirectory {
    path: PathBuf,
    directory: fs::File,
}

impl BatchOutputDirectory {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        #[cfg(unix)]
        let directory = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(path)?;
        #[cfg(windows)]
        let directory = output_windows::open_directory(&fs::canonicalize(path)?)?;
        #[cfg(not(any(unix, windows)))]
        let directory = fs::File::open(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            directory,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn child(&self, path: &Path) -> std::io::Result<ResolvedOutputTarget> {
        use std::io::{Error, ErrorKind};
        let name = path.file_name().ok_or(ErrorKind::InvalidInput)?;
        if path != self.path.join(name) || path.is_symlink() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "expected an ordinary batch output name",
            ));
        }
        // Report a stale destination instead of claiming the transcript is
        // available there. The write itself stays relative to the held handle
        // even if the path changes immediately after this comparison.
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let held = self.directory.metadata()?;
            let current = fs::metadata(&self.path)?;
            if (held.dev(), held.ino()) != (current.dev(), current.ino()) {
                return Err(Error::other("batch output directory changed"));
            }
        }
        #[cfg(windows)]
        {
            let current = Self::open(&self.path)?;
            if output_windows::identity(&self.directory)?
                != output_windows::identity(&current.directory)?
            {
                return Err(Error::other("batch output directory changed"));
            }
        }
        Ok(ResolvedOutputTarget {
            path: path.to_path_buf(),
            #[cfg(unix)]
            basename: CString::new(name.as_bytes())?,
            #[cfg(unix)]
            directory: self.directory.try_clone()?,
            #[cfg(windows)]
            _directories: vec![self.directory.try_clone()?],
        })
    }

    /// Compare inputs with entries under the handle held for publication.
    /// A temporary change to the directory path must not hide an existing file.
    pub fn conflicting_input<'a>(
        &self,
        inputs: &'a [PathBuf],
        names: impl Iterator<Item = &'a PathBuf>,
    ) -> std::io::Result<Option<&'a Path>> {
        let mut existing = std::collections::HashSet::new();
        for name in names {
            let target = self.child(&self.path.join(name))?;
            if let Some(key) = target.batch_identity()? {
                existing.insert(key);
            }
        }
        if !existing.is_empty() {
            for input in inputs {
                // Missing files keep their normal per-file error semantics.
                match input_identity(input) {
                    Ok(key) if existing.contains(&key) => return Ok(Some(input)),
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(None)
    }

    /// Ask this filesystem about case and normalization without touching the
    /// destination entries. Open the new scratch directory relative to the
    /// pinned directory and create each empty marker relative to that handle.
    pub fn name_collision<'a>(
        &self,
        names: impl Iterator<Item = &'a PathBuf>,
    ) -> std::io::Result<Option<&'a Path>> {
        use std::io::ErrorKind;
        let scratch = tempfile::tempdir_in(&self.path)?;
        let leaf = scratch.path().file_name().ok_or(ErrorKind::InvalidInput)?;
        #[cfg(unix)]
        let root = open_probe(&self.directory, leaf, libc::O_RDONLY | libc::O_DIRECTORY)?;
        #[cfg(windows)]
        let root =
            output_windows::relative_file(&self.directory, leaf, output_windows::Access::Read)?;
        #[cfg(not(any(unix, windows)))]
        return Err(ErrorKind::Unsupported.into());
        #[cfg(any(unix, windows))]
        for name in names {
            let leaf = name.file_name().ok_or(ErrorKind::InvalidInput)?;
            #[cfg(unix)]
            let marker = open_probe(&root, leaf, libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL);
            #[cfg(windows)]
            let marker = output_windows::relative_file(&root, leaf, output_windows::Access::Create);
            match marker {
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::AlreadyExists => return Ok(Some(name)),
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    }

    pub fn atomic_write_text(&self, path: &Path, text: &str) -> Result<(), OutputWriteError> {
        self.child(path)
            .map_err(|source| OutputWriteError::ResolveSymlink {
                path: path.to_path_buf(),
                source,
            })?
            .atomic_write_text(text)
    }
}

#[cfg(unix)]
fn open_probe(
    parent: &fs::File,
    leaf: &std::ffi::OsStr,
    flags: libc::c_int,
) -> std::io::Result<fs::File> {
    let name = CString::new(leaf.as_bytes())?;
    // SAFETY: both handles are live, leaf is one validated basename, and
    // the variadic mode is passed as a promoted integer for O_CREAT.
    let fd = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            name.as_ptr(),
            flags | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600 as libc::c_uint,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: openat transferred ownership of a fresh descriptor.
    Ok(unsafe { fs::File::from_raw_fd(fd) })
}

#[cfg(unix)]
fn input_identity(path: &Path) -> std::io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(path)?;
    Ok((meta.dev(), meta.ino()))
}

#[cfg(windows)]
fn input_identity(path: &Path) -> std::io::Result<(u32, u32, u32)> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_READ_ATTRIBUTES;
    let file = fs::OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .open(path)?;
    output_windows::identity(&file)
}

#[cfg(not(any(unix, windows)))]
fn input_identity(_path: &Path) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// A fixed output target rooted in a directory handle. Unix mutations stay
/// relative to the held directory FD, so renaming that directory and replacing
/// its old path with a symlink cannot redirect a receipt or trace publication.
pub struct ResolvedOutputTarget {
    path: PathBuf,
    #[cfg(unix)]
    directory: fs::File,
    #[cfg(unix)]
    basename: CString,
    #[cfg(windows)]
    _directories: Vec<fs::File>,
}

impl ResolvedOutputTarget {
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[cfg(unix)]
    fn batch_identity(&self) -> std::io::Result<Option<(u64, u64)>> {
        let Some(stat) = pinned_stat(self)? else {
            return Ok(None);
        };
        if stat.st_mode & libc::S_IFMT != libc::S_IFREG {
            return Err(std::io::Error::other("expected a regular batch output"));
        }
        #[allow(clippy::unnecessary_cast)]
        Ok(Some((stat.st_dev as u64, stat.st_ino as u64)))
    }

    #[cfg(windows)]
    fn batch_identity(&self) -> std::io::Result<Option<(u32, u32, u32)>> {
        use std::os::windows::fs::MetadataExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        let name = self
            .path
            .file_name()
            .ok_or(std::io::ErrorKind::InvalidInput)?;
        let parent = self._directories.last().expect("pinned Windows directory");
        match output_windows::relative_file(parent, name, output_windows::Access::Inspect) {
            Ok(file) => {
                let meta = file.metadata()?;
                if !meta.is_file() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                    return Err(std::io::Error::other("expected a regular batch output"));
                }
                output_windows::identity(&file).map(Some)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn batch_identity(&self) -> std::io::Result<Option<()>> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    /// Conservatively reject destination aliases before publishing siblings.
    pub fn same_destination(&self, other: &Self) -> Result<bool, OutputWriteError> {
        #[cfg(windows)]
        {
            output_windows::same_destination(self, other)
        }
        #[cfg(not(windows))]
        {
            Ok(self.path == other.path)
        }
    }

    #[cfg(unix)]
    pub fn atomic_write_text(&self, content: &str) -> Result<(), OutputWriteError> {
        write_relative_to_directory(self, content, false)
    }

    #[cfg(unix)]
    pub fn create_new_text_and_sync_parent(&self, content: &str) -> Result<(), OutputWriteError> {
        write_relative_to_directory(self, content, true)
    }

    #[cfg(windows)]
    pub fn atomic_write_text(&self, content: &str) -> Result<(), OutputWriteError> {
        output_windows::write(self, content, false)
    }

    #[cfg(windows)]
    pub fn create_new_text_and_sync_parent(&self, content: &str) -> Result<(), OutputWriteError> {
        output_windows::write(self, content, true)
    }

    #[cfg(not(any(unix, windows)))]
    pub fn atomic_write_text(&self, _content: &str) -> Result<(), OutputWriteError> {
        Err(unsupported_pinned_target(&self.path))
    }

    #[cfg(not(any(unix, windows)))]
    pub fn create_new_text_and_sync_parent(&self, _content: &str) -> Result<(), OutputWriteError> {
        Err(unsupported_pinned_target(&self.path))
    }
}

/// Resolve a target and bind it to a controlled parent directory handle.
/// Windows pins local-volume directory handles and uses root-relative IO;
/// other platforms fail closed rather than claiming equivalent path pinning.
pub fn resolve_output_target_handle(
    path: impl AsRef<Path>,
) -> Result<ResolvedOutputTarget, OutputWriteError> {
    ResolvedOutputTarget::pin_entry(resolve_output_target(path)?)
}

impl ResolvedOutputTarget {
    /// Bind an ordinary child name to a held parent. Unlike user-selected
    /// output paths, internal cache entries must never follow a final link.
    /// Ancestors above the immediate parent must be trusted by the caller.
    pub fn pin_entry(path: PathBuf) -> Result<Self, OutputWriteError> {
        #[cfg(unix)]
        {
            let parent = output_path::output_parent(&path);
            output_path::validate_output_parent(parent)?;
            let basename = CString::new(
                path.file_name()
                    .ok_or_else(|| OutputWriteError::ResolveSymlink {
                        path: path.clone(),
                        source: std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "output has no basename",
                        ),
                    })?
                    .as_bytes(),
            )
            .map_err(|source| OutputWriteError::ResolveSymlink {
                path: path.clone(),
                source: std::io::Error::new(std::io::ErrorKind::InvalidInput, source),
            })?;
            let directory = fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC | libc::O_NOFOLLOW)
                .open(parent)
                .map_err(|source| OutputWriteError::ResolveSymlink {
                    path: path.clone(),
                    source,
                })?;
            Ok(ResolvedOutputTarget {
                path,
                directory,
                basename,
            })
        }
        #[cfg(windows)]
        {
            output_windows::resolve(path)
        }
        #[cfg(not(any(unix, windows)))]
        {
            Err(unsupported_pinned_target(&path))
        }
    }

    /// Open an existing regular file relative to this handle. Do not follow
    /// a replacement symlink or wait for a writer if a FIFO was substituted.
    pub fn open_regular_file(&self) -> std::io::Result<fs::File> {
        #[cfg(unix)]
        {
            // SAFETY: the held directory FD and single NUL-terminated name
            // outlive openat. Successful calls transfer one owned descriptor.
            let fd = unsafe {
                libc::openat(
                    self.directory.as_raw_fd(),
                    self.basename.as_ptr(),
                    libc::O_RDONLY
                        | libc::O_NOFOLLOW
                        | libc::O_NONBLOCK
                        | libc::O_CLOEXEC
                        | libc::O_NOCTTY,
                )
            };
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: openat returned a new descriptor owned by this caller.
            let file = unsafe { fs::File::from_raw_fd(fd) };
            if !file.metadata()?.is_file() {
                return Err(std::io::Error::other("expected a regular file"));
            }
            Ok(file)
        }
        #[cfg(windows)]
        {
            output_windows::open_regular_file(self)
        }
        #[cfg(not(any(unix, windows)))]
        {
            Err(std::io::ErrorKind::Unsupported.into())
        }
    }
}

#[cfg(not(any(unix, windows)))]
fn unsupported_pinned_target(path: &Path) -> OutputWriteError {
    OutputWriteError::ResolveSymlink {
        path: path.to_path_buf(),
        source: std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "pinned directory handles are unavailable on this platform",
        ),
    }
}

#[cfg(unix)]
static PINNED_TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[cfg(unix)]
fn pinned_stat(target: &ResolvedOutputTarget) -> std::io::Result<Option<libc::stat>> {
    let mut stat = unsafe { std::mem::zeroed::<libc::stat>() };
    let result = unsafe {
        libc::fstatat(
            target.directory.as_raw_fd(),
            target.basename.as_ptr(),
            &mut stat,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if result != 0 {
        let source = std::io::Error::last_os_error();
        if source.raw_os_error() == Some(libc::ENOENT) {
            return Ok(None);
        }
        return Err(source);
    }
    Ok(Some(stat))
}

#[cfg(unix)]
fn pinned_existing_mode(
    target: &ResolvedOutputTarget,
) -> Result<Option<libc::mode_t>, OutputWriteError> {
    let Some(stat) =
        pinned_stat(target).map_err(|source| OutputWriteError::ExistingOutputNotWritable {
            path: target.path.clone(),
            source,
        })?
    else {
        return Ok(None);
    };
    let file_type = stat.st_mode & libc::S_IFMT;
    // A final-component symlink introduced after the directory was pinned is
    // an untrusted race, not a target to follow. `renameat` below replaces the
    // directory entry atomically, so accept it without inheriting permissions
    // from the symlink target.
    if file_type == libc::S_IFLNK {
        return Ok(None);
    }
    if file_type != libc::S_IFREG {
        return Err(OutputWriteError::ExistingOutputNotWritable {
            path: target.path.clone(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "existing pinned output is not a regular file",
            ),
        });
    }
    let mode = stat.st_mode & 0o777;
    if mode & 0o222 == 0 {
        return Err(OutputWriteError::ExistingOutputNotWritable {
            path: target.path.clone(),
            source: std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "existing pinned output has no writable permission bits",
            ),
        });
    }
    Ok(Some(mode))
}

#[cfg(unix)]
fn write_relative_to_directory(
    target: &ResolvedOutputTarget,
    content: &str,
    create_new: bool,
) -> Result<(), OutputWriteError> {
    let existing_mode = if create_new {
        None
    } else {
        pinned_existing_mode(target)?
    };
    let name = CString::new(format!(
        ".openasr-{}-{}",
        std::process::id(),
        PINNED_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ))
    .expect("generated temp name has no NUL");
    let fd = unsafe {
        libc::openat(
            target.directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC,
            0o666,
        )
    };
    if fd < 0 {
        return Err(OutputWriteError::CreateTemp {
            path: target.path.clone(),
            source: std::io::Error::last_os_error(),
        });
    }
    if let Some(mode) = existing_mode
        && unsafe { libc::fchmod(fd, mode) } != 0
    {
        let source = std::io::Error::last_os_error();
        unsafe {
            libc::close(fd);
            libc::unlinkat(target.directory.as_raw_fd(), name.as_ptr(), 0);
        }
        return Err(OutputWriteError::SetTempPermissions {
            path: target.path.clone(),
            source,
            cleanup_warning: None,
        });
    }
    let mut temp = unsafe { fs::File::from_raw_fd(fd) };
    if let Err(source) = temp
        .write_all(content.as_bytes())
        .and_then(|_| temp.sync_all())
    {
        unsafe { libc::unlinkat(target.directory.as_raw_fd(), name.as_ptr(), 0) };
        return Err(OutputWriteError::Write {
            path: target.path.clone(),
            source,
            cleanup_warning: None,
        });
    }
    drop(temp);
    let publish = if create_new {
        unsafe {
            libc::linkat(
                target.directory.as_raw_fd(),
                name.as_ptr(),
                target.directory.as_raw_fd(),
                target.basename.as_ptr(),
                0,
            )
        }
    } else {
        unsafe {
            libc::renameat(
                target.directory.as_raw_fd(),
                name.as_ptr(),
                target.directory.as_raw_fd(),
                target.basename.as_ptr(),
            )
        }
    };
    if publish != 0 {
        let source = std::io::Error::last_os_error();
        unsafe { libc::unlinkat(target.directory.as_raw_fd(), name.as_ptr(), 0) };
        return Err(OutputWriteError::Persist {
            path: target.path.clone(),
            source,
            cleanup_warning: None,
        });
    }
    if create_new {
        unsafe { libc::unlinkat(target.directory.as_raw_fd(), name.as_ptr(), 0) };
    }
    target
        .directory
        .sync_all()
        .map_err(|source| OutputWriteError::PublishedSync {
            path: target.path.clone(),
            source,
        })
}

/// Write through a target previously returned by [`resolve_output_target`]
/// without resolving a caller-controlled path again. A final symlink is
/// rejected; an atomic rename that races a later symlink swap replaces that
/// link rather than following it.
pub fn atomic_write_text_to_resolved_target(
    target: impl AsRef<Path>,
    content: &str,
) -> Result<(), OutputWriteError> {
    let path = target.as_ref();
    if fs::symlink_metadata(path)
        .map(|metadata| metadata.file_type().is_symlink())
        .unwrap_or(false)
    {
        return Err(OutputWriteError::ResolveSymlink {
            path: path.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "fixed output target became a symlink",
            ),
        });
    }
    let parent = output_path::output_parent(path);
    output_path::validate_output_parent(parent)?;
    output_atomic::validate_existing_output_writable(path)?;
    output_atomic::write_text_via_tempfile(path, parent, output_path::temp_prefix(path), content)
}

pub fn atomic_write_text(path: impl AsRef<Path>, content: &str) -> Result<(), OutputWriteError> {
    let resolved_path = resolve_output_target(path)?;
    atomic_write_text_to_resolved_target(resolved_path, content)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::FileTypeExt;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    #[test]
    fn batch_directory_writes_only_generated_children() {
        let temp = tempfile::tempdir().unwrap();
        let out = temp.path().join("out");
        fs::create_dir(&out).unwrap();
        let directory = BatchOutputDirectory::open(&out).unwrap();
        let recording = temp.path().join("clip.wav");
        fs::write(&recording, "audio").unwrap();
        let result = out.join("clip.wav.txt");
        directory.atomic_write_text(&result, "first").unwrap();
        directory.atomic_write_text(&result, "updated").unwrap();
        assert_eq!(fs::read_to_string(result).unwrap(), "updated");
        for outside in [recording.clone(), out.join("../clip.wav")] {
            assert!(directory.atomic_write_text(&outside, "bad").is_err());
        }
        assert_eq!(fs::read_to_string(recording).unwrap(), "audio");
    }

    #[test]
    fn batch_directory_preflight_checks_file_identity_and_volume_name_rules() {
        let temp = tempfile::tempdir().unwrap();
        let out = temp.path().join("out");
        fs::create_dir(&out).unwrap();
        let directory = BatchOutputDirectory::open(&out).unwrap();
        let input = temp.path().join("recording.wav");
        fs::write(&input, b"recording").unwrap();
        let names = [PathBuf::from("Clip.wav.txt"), PathBuf::from("clip.wav.txt")];
        fs::hard_link(&input, out.join(&names[0])).unwrap();
        assert_eq!(
            directory
                .conflicting_input(std::slice::from_ref(&input), names.iter())
                .unwrap(),
            Some(input.as_path())
        );
        assert_eq!(
            directory.name_collision(names.iter()).unwrap().is_some(),
            out.join(&names[1]).exists()
        );
        assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
        assert_eq!(fs::read(&input).unwrap(), b"recording");
    }

    #[cfg(unix)]
    #[test]
    fn batch_directory_cannot_be_redirected_between_check_and_publish() {
        let temp = tempfile::tempdir().unwrap();
        let selected = temp.path().join("selected");
        let original = temp.path().join("original");
        let foreign = temp.path().join("foreign");
        for folder in [&original, &foreign] {
            fs::create_dir_all(folder.join("out")).unwrap();
        }
        symlink(&original, &selected).unwrap();
        let out = selected.join("out");
        let file = "second.wav.txt";
        let input = foreign.join("out").join(file);
        fs::write(&input, "audio").unwrap();
        let directory = BatchOutputDirectory::open(&out).unwrap();
        let early = directory.child(&out.join(file)).unwrap();
        fs::remove_file(&selected).unwrap();
        symlink(&foreign, &selected).unwrap();
        // New writes detect the switch. An already admitted write stays
        // anchored to the original directory even after the last check.
        assert!(
            directory
                .atomic_write_text(&out.join(file), "late")
                .is_err()
        );
        early.atomic_write_text("early").unwrap();
        assert_eq!(
            fs::read_to_string(original.join("out").join(file)).unwrap(),
            "early"
        );
        assert_eq!(fs::read_to_string(input).unwrap(), "audio");
    }

    #[cfg(unix)]
    #[test]
    fn pinned_target_rejects_read_only_and_non_regular_existing_entries() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let readonly = temp.path().join("readonly.txt");
        fs::write(&readonly, "old").unwrap();
        fs::set_permissions(&readonly, fs::Permissions::from_mode(0o444)).unwrap();
        let target = resolve_output_target_handle(&readonly).unwrap();
        assert!(matches!(
            target.atomic_write_text("new"),
            Err(OutputWriteError::ExistingOutputNotWritable { .. })
        ));

        let directory = temp.path().join("directory");
        fs::create_dir(&directory).unwrap();
        let target = resolve_output_target_handle(&directory).unwrap();
        assert!(matches!(
            target.atomic_write_text("new"),
            Err(OutputWriteError::ExistingOutputNotWritable { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn pinned_target_preserves_existing_permissions_and_creates_new_output() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let existing = temp.path().join("existing.txt");
        fs::write(&existing, "old").unwrap();
        fs::set_permissions(&existing, fs::Permissions::from_mode(0o640)).unwrap();
        resolve_output_target_handle(&existing)
            .unwrap()
            .atomic_write_text("new")
            .unwrap();
        assert_eq!(
            fs::metadata(&existing).unwrap().permissions().mode() & 0o777,
            0o640
        );

        let created = temp.path().join("created.txt");
        resolve_output_target_handle(&created)
            .unwrap()
            .atomic_write_text("new")
            .unwrap();
        assert_ne!(
            fs::metadata(&created).unwrap().permissions().mode() & 0o200,
            0,
        );
    }

    #[test]
    fn atomic_write_text_writes_and_replaces_existing_file() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("transcript.txt");
        fs::write(&output, "old transcript\n").unwrap();

        atomic_write_text(&output, "new transcript\n").unwrap();

        assert_eq!(fs::read_to_string(&output).unwrap(), "new transcript\n");
        assert!(part_files(temp.path()).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_text_preserves_existing_output_permissions() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("transcript.txt");
        fs::write(&output, "old transcript\n").unwrap();
        fs::set_permissions(&output, fs::Permissions::from_mode(0o664)).unwrap();

        atomic_write_text(&output, "new transcript\n").unwrap();

        assert_eq!(fs::read_to_string(&output).unwrap(), "new transcript\n");
        assert_eq!(
            fs::metadata(&output).unwrap().permissions().mode() & 0o777,
            0o664
        );
        assert!(part_files(temp.path()).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_text_rejects_read_only_existing_output_without_replacing() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("transcript.txt");
        fs::write(&output, "old transcript\n").unwrap();
        fs::set_permissions(&output, fs::Permissions::from_mode(0o444)).unwrap();

        let error = atomic_write_text(&output, "new transcript\n").unwrap_err();

        fs::set_permissions(&output, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(
            error
                .to_string()
                .contains("Could not open existing output for writing:")
        );
        assert_eq!(fs::read_to_string(&output).unwrap(), "old transcript\n");
        assert!(part_files(temp.path()).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_text_preserves_symlink_and_updates_target() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target.txt");
        let link = temp.path().join("link.txt");
        fs::write(&target, "old transcript\n").unwrap();
        symlink("target.txt", &link).unwrap();

        atomic_write_text(&link, "new transcript\n").unwrap();

        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read_to_string(&target).unwrap(), "new transcript\n");
        assert_eq!(fs::read_to_string(&link).unwrap(), "new transcript\n");
        assert!(part_files(temp.path()).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_text_preserves_symlink_chain_and_updates_final_target() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target.txt");
        let middle = temp.path().join("middle.txt");
        let link = temp.path().join("link.txt");
        fs::write(&target, "old transcript\n").unwrap();
        symlink("target.txt", &middle).unwrap();
        symlink("middle.txt", &link).unwrap();

        atomic_write_text(&link, "new transcript\n").unwrap();

        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(
            fs::symlink_metadata(&middle)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read_to_string(&target).unwrap(), "new transcript\n");
        assert_eq!(fs::read_to_string(&middle).unwrap(), "new transcript\n");
        assert_eq!(fs::read_to_string(&link).unwrap(), "new transcript\n");
        assert!(part_files(temp.path()).is_empty());
    }

    #[test]
    fn atomic_write_text_reports_missing_parent_without_part_file() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("missing").join("transcript.txt");

        let error = atomic_write_text(&output, "transcript\n").unwrap_err();

        assert!(error.to_string().contains("Output directory not found:"));
        assert!(!output.exists());
        assert!(part_files(temp.path()).is_empty());
    }

    #[test]
    fn atomic_write_text_rejects_existing_directory_without_part_file() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("existing-output");
        fs::create_dir(&output).unwrap();

        let error = atomic_write_text(&output, "transcript\n").unwrap_err();

        assert!(
            error
                .to_string()
                .contains("Could not open existing output for writing:")
        );
        assert!(output.is_dir());
        assert!(part_files(temp.path()).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_text_rejects_fifo_without_part_file() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("transcript.pipe");
        let status = std::process::Command::new("mkfifo")
            .arg(&output)
            .status()
            .unwrap();
        assert!(status.success());

        let error = atomic_write_text(&output, "transcript\n").unwrap_err();

        assert!(
            error
                .to_string()
                .contains("Could not open existing output for writing:")
        );
        assert!(fs::symlink_metadata(&output).unwrap().file_type().is_fifo());
        assert!(part_files(temp.path()).is_empty());
    }

    fn part_files(dir: &Path) -> Vec<PathBuf> {
        fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.extension().and_then(|extension| extension.to_str()) == Some("part")
            })
            .collect()
    }
}
