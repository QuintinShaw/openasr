use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;
#[cfg(windows)]
use std::os::windows::{fs::MetadataExt as _, io::AsRawHandle as _};
#[cfg(windows)]
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_REPARSE_POINT, GetFileInformationByHandle,
};

use sha2::{Digest, Sha256};

use crate::{
    CatalogBackendFile, OPENASR_RUNTIME_PACK_EXTENSION, ResolvedCatalogPull, atomic_file,
    content_store,
    safety::{validate_safe_relative_path, validate_sha256},
};

use super::{PullError, download_policy::PullOptions, http_download::DOWNLOAD_BUFFER_BYTES};

#[derive(Clone, Debug)]
pub(super) struct PullTarget {
    pub(super) model_id: String,
    /// Present only for targets resolved from a signed catalog. Explicit
    /// legacy-store migration has no catalog assertion to invent; it trusts
    /// the route already proven from its admitted bytes.
    pub(super) expected_catalog_family_id: Option<String>,
    pub(super) display_name: String,
    pub(super) quant: String,
    pub(super) suffix: String,
    pub(super) pull: String,
    pub(super) filename: String,
    pub(super) url: String,
    pub(super) hf_revision: String,
    pub(super) sha256: String,
    pub(super) size_bytes: u64,
    pub(super) source: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) struct PullPaths {
    pub(super) dir: PathBuf,
    pub(super) final_path: PathBuf,
    pub(super) partial_path: PathBuf,
    pub(super) partial_meta_path: PathBuf,
    /// Segment-completion bitmap for the chunked-download path. Deliberately
    /// a separate file from `partial_meta_path` (rather than a new variant
    /// of the same file) so the existing single-stream `PartialMeta` format
    /// and its resume logic are untouched by this feature: a resume only
    /// ever reads the meta file matching the mode it is about to use, and
    /// `cleanup_partial` removes both unconditionally.
    pub(super) partial_segments_meta_path: PathBuf,
    pub(super) installed_meta_path: PathBuf,
    pub(super) lock_path: PathBuf,
}

pub(super) fn ensure_storage_dir_within_root(
    home: &Path,
    paths: &PullPaths,
) -> Result<(), PullError> {
    let root = models_root(home);
    let legacy_model_dir = root.join(
        paths
            .installed_meta_path
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .unwrap_or_default(),
    );
    let legacy_quant_dir = legacy_model_dir.join(
        paths
            .installed_meta_path
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or_default(),
    );
    for path in [
        &root,
        legacy_model_dir.as_path(),
        legacy_quant_dir.as_path(),
        paths.dir.as_path(),
        paths.partial_path.parent().expect("partial has parent"),
        paths.installed_meta_path.parent().expect("ref has parent"),
        paths.lock_path.parent().expect("lock has parent"),
        paths.final_path.parent().expect("object has parent"),
    ] {
        ensure_safe_directory_under_root(&root, path)?;
    }
    Ok(())
}

/// Create and walk storage one component at a time. A leaf-only symlink check
/// is not sufficient: `refs`, `objects`, or a model ancestor can be swapped for
/// a link after its child path is derived. Each existing component is rejected
/// when it is a symlink, and each canonicalized component must remain beneath
/// the canonical storage root.
pub(super) fn ensure_safe_directory_under_root(root: &Path, path: &Path) -> Result<(), PullError> {
    if !path.starts_with(root) {
        return Err(PullError::UnsafeStoragePath {
            path: path.to_path_buf(),
        });
    }
    fs::create_dir_all(root).map_err(|source| PullError::CreateDir {
        path: root.to_path_buf(),
        source,
    })?;
    reject_symlink(root)?;
    let canonical_root = fs::canonicalize(root).map_err(|source| PullError::Io {
        path: root.to_path_buf(),
        source,
    })?;
    let relative = path
        .strip_prefix(root)
        .map_err(|_| PullError::UnsafeStoragePath {
            path: path.to_path_buf(),
        })?;
    let mut current = root.to_path_buf();
    for component in relative.components() {
        let std::path::Component::Normal(component) = component else {
            return Err(PullError::UnsafeStoragePath {
                path: path.to_path_buf(),
            });
        };
        current.push(component);
        if current.exists() {
            reject_symlink(&current)?;
        } else {
            fs::create_dir(&current).map_err(|source| PullError::CreateDir {
                path: current.clone(),
                source,
            })?;
        }
        let canonical = fs::canonicalize(&current).map_err(|source| PullError::Io {
            path: current.clone(),
            source,
        })?;
        if !canonical.starts_with(&canonical_root) {
            return Err(PullError::UnsafeStoragePath { path: current });
        }
    }
    Ok(())
}

/// Recover the models root from already-derived paths. `dir` is the staging
/// directory (`<models>/staging`), which stays one level below the root
/// regardless of how deep the object layout nests.
pub(super) fn models_root_for_paths(paths: &PullPaths) -> PathBuf {
    paths
        .dir
        .parent()
        .expect("staging layout has models root")
        .to_path_buf()
}

pub(crate) fn reject_symlink(path: &Path) -> Result<(), PullError> {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return Ok(());
    };
    #[cfg(windows)]
    let is_reparse_point = metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0;
    #[cfg(not(windows))]
    let is_reparse_point = false;
    if metadata.file_type().is_symlink() || is_reparse_point {
        return Err(PullError::UnsafeStoragePath {
            path: path.to_path_buf(),
        });
    }
    Ok(())
}

pub(crate) fn reject_qualification_file_links(path: &Path) -> Result<(), PullError> {
    let metadata = fs::symlink_metadata(path).map_err(|source| PullError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(PullError::UnsafeStoragePath {
            path: path.to_path_buf(),
        });
    }
    #[cfg(unix)]
    if metadata.nlink() != 1 {
        return Err(PullError::UnsafeStoragePath {
            path: path.to_path_buf(),
        });
    }
    #[cfg(windows)]
    {
        if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(PullError::UnsafeStoragePath {
                path: path.to_path_buf(),
            });
        }
        let file = File::open(path).map_err(|source| PullError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut information = BY_HANDLE_FILE_INFORMATION::default();
        // SAFETY: `file` owns a live handle and `information` is writable for
        // the exact structure required by GetFileInformationByHandle.
        if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut information) } == 0
            || information.nNumberOfLinks != 1
        {
            return Err(PullError::UnsafeStoragePath {
                path: path.to_path_buf(),
            });
        }
    }
    #[cfg(not(any(unix, windows)))]
    return Err(PullError::UnsafeStoragePath {
        path: path.to_path_buf(),
    });
    #[cfg(any(unix, windows))]
    Ok(())
}

pub(super) fn pull_paths(home: &Path, target: &PullTarget) -> Result<PullPaths, PullError> {
    validate_safe_relative_path("model id", &target.model_id).map_err(|reason| {
        PullError::InvalidTarget {
            field: "model_id",
            reason,
        }
    })?;
    validate_safe_relative_path("quant", &target.quant).map_err(|reason| {
        PullError::InvalidTarget {
            field: "quant",
            reason,
        }
    })?;
    validate_safe_relative_path("filename", &target.filename).map_err(|reason| {
        PullError::InvalidTarget {
            field: "filename",
            reason,
        }
    })?;
    let root = models_root(home);
    let dir = root.join("staging");
    let staging_dir = dir.clone();
    let final_path = content_store::object_path(&root, &target.sha256)?;
    let ref_dir = root.join("refs").join(&target.model_id);
    Ok(PullPaths {
        partial_path: staging_dir.join(format!("{}-{}.partial", target.sha256, target.filename)),
        partial_meta_path: staging_dir.join(format!(
            "{}-{}.partial.meta.json",
            target.sha256, target.filename
        )),
        partial_segments_meta_path: dir.join(format!(
            "{}-{}.partial.segments.json",
            target.sha256, target.filename
        )),
        installed_meta_path: ref_dir.join(format!("{}.json", target.quant)),
        lock_path: dir.join(format!("{}-{}.lock", target.model_id, target.quant)),
        dir,
        final_path,
    })
}

/// The single resolution point every model-pack read/write path in this file
/// funnels through -- see `crate::config::models_dir`'s doc comment for the
/// full env/config/default priority. Loads `config.json` fresh on each call
/// (a small local file) rather than threading a loaded `OpenAsrConfig`
/// through every `home`-taking function in this module's public API; a
/// missing or unreadable config just falls back to the default `<home>/models`
/// root, matching this function's pre-override behavior.
pub(super) fn models_root(home: &Path) -> PathBuf {
    let config = crate::config::load_config(home).unwrap_or_default();
    crate::config::models_dir(home, &config)
}

pub(super) fn ensure_available_space(
    path: &Path,
    needed_bytes: u64,
    options: PullOptions,
) -> Result<(), PullError> {
    let available = options
        .available_space_override
        .or_else(|| available_space_bytes(path));
    if let Some(available_bytes) = available
        && available_bytes < needed_bytes
    {
        return Err(PullError::InsufficientSpace {
            path: path.to_path_buf(),
            needed_bytes,
            available_bytes,
        });
    }
    Ok(())
}

/// Best-effort free space (in bytes) on the filesystem containing `path`.
/// `None` means the platform/probe could not determine it -- callers should
/// treat that as "unknown" and stay permissive, matching how
/// [`ensure_available_space`] treats a `None` probe for model-pack pulls.
/// Exposed for other crates (e.g. `openasr-server`'s streaming upload path)
/// that need the same disk-headroom check pulls already rely on.
pub fn available_disk_space_bytes(path: &Path) -> Option<u64> {
    available_space_bytes(path)
}

pub(crate) fn file_size_and_sha256(path: &Path) -> Result<(u64, String), PullError> {
    let mut file = File::open(path).map_err(|source| PullError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let total = hash_file_range(&mut file, &mut hasher, None).map_err(|source| PullError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok((total, hex::encode(hasher.finalize())))
}

pub(super) fn hash_file_range(
    file: &mut File,
    hasher: &mut Sha256,
    max: Option<u64>,
) -> io::Result<u64> {
    let mut total = 0_u64;
    let mut buffer = vec![0_u8; DOWNLOAD_BUFFER_BYTES];
    loop {
        let read_limit = max
            .map(|max| max.saturating_sub(total).min(buffer.len() as u64) as usize)
            .unwrap_or(buffer.len());
        if read_limit == 0 {
            break;
        }
        let read = file.read(&mut buffer[..read_limit])?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        total = total.saturating_add(read as u64);
    }
    Ok(total)
}

pub(super) fn write_json_atomic(path: &Path, contents: &str) -> Result<(), PullError> {
    atomic_file::write_file_atomically(path, contents.as_bytes()).map_err(|source| PullError::Io {
        path: path.to_path_buf(),
        source,
    })
}

impl PullTarget {
    pub(super) fn from_resolved(resolved: &ResolvedCatalogPull) -> Result<Self, PullError> {
        validate_sha256("sha256", &resolved.sha256).map_err(|reason| PullError::InvalidTarget {
            field: "sha256",
            reason,
        })?;
        if resolved.size_bytes == 0 {
            return Err(PullError::InvalidTarget {
                field: "size_bytes",
                reason: "size_bytes must be greater than zero".to_string(),
            });
        }
        if resolved.catalog_family_id.trim().is_empty() {
            return Err(PullError::InvalidTarget {
                field: "catalog_family_id",
                reason: "catalog family id must not be empty".to_string(),
            });
        }
        if !resolved
            .filename
            .ends_with(&format!(".{OPENASR_RUNTIME_PACK_EXTENSION}"))
            || resolved.filename.contains('/')
            || resolved.filename.contains('\\')
        {
            return Err(PullError::InvalidTarget {
                field: "filename",
                reason: format!(
                    "filename must be a local basename ending with .{OPENASR_RUNTIME_PACK_EXTENSION}"
                ),
            });
        }
        Ok(Self {
            model_id: resolved.model_id.clone(),
            expected_catalog_family_id: Some(resolved.catalog_family_id.clone()),
            display_name: resolved.display_name.clone(),
            quant: resolved.quant.clone(),
            suffix: resolved.suffix.clone(),
            pull: resolved.pull.clone(),
            filename: resolved.filename.clone(),
            url: resolved.url.clone(),
            hf_revision: resolved.hf_revision.clone(),
            sha256: resolved.sha256.clone(),
            size_bytes: resolved.size_bytes,
            source: None,
        })
    }

    pub(super) fn with_url(&self, url: String) -> Self {
        Self {
            url,
            ..self.clone()
        }
    }

    pub(super) fn with_source(&self, source: impl Into<String>) -> Self {
        Self {
            source: Some(source.into()),
            ..self.clone()
        }
    }

    pub(super) fn for_backend_file(file: &CatalogBackendFile) -> Result<Self, PullError> {
        validate_sha256("sha256", &file.sha256).map_err(|reason| PullError::InvalidTarget {
            field: "backend.files.sha256",
            reason,
        })?;
        if file.size_bytes == 0 {
            return Err(PullError::InvalidTarget {
                field: "backend.files.size_bytes",
                reason: "size_bytes must be greater than zero".to_string(),
            });
        }
        if file.filename.contains('/') || file.filename.contains('\\') {
            return Err(PullError::InvalidTarget {
                field: "backend.files.filename",
                reason: "filename must be a local basename".to_string(),
            });
        }
        Ok(Self {
            model_id: "backend".to_string(),
            expected_catalog_family_id: None,
            display_name: file.filename.clone(),
            quant: "file".to_string(),
            suffix: String::new(),
            pull: file.filename.clone(),
            filename: file.filename.clone(),
            url: file.url.clone(),
            hf_revision: file.sha256.clone(),
            sha256: file.sha256.clone(),
            size_bytes: file.size_bytes,
            source: None,
        })
    }
}

pub(super) fn reserve_space_bytes(bytes: u64) -> u64 {
    let reserved = (u128::from(bytes) * 11).div_ceil(10);
    u64::try_from(reserved).unwrap_or(u64::MAX)
}

pub(super) fn unix_seconds_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(unix)]
fn available_space_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
    let result = unsafe { libc::statvfs(c_path.as_ptr(), stats.as_mut_ptr()) };
    if result != 0 {
        return None;
    }
    let stats = unsafe { stats.assume_init() };
    // Apple's `statvfs` (macOS and iOS share the same struct layout in libc's
    // `unix/bsd/apple` module) reports f_bavail/f_frsize as narrower integer
    // types than the POSIX-typical u64 used elsewhere (e.g. Linux); widen
    // before multiplying so the byte-count math cannot silently truncate.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        Some(u64::from(stats.f_bavail).saturating_mul(stats.f_frsize))
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        Some(stats.f_bavail.saturating_mul(stats.f_frsize))
    }
}

#[cfg(windows)]
pub(super) fn available_space_bytes(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    // GetDiskFreeSpaceExW takes a directory path as a NUL-terminated UTF-16
    // string. `path` is the (already-created) storage dir on the target volume.
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    wide.push(0);
    let mut free_to_caller: u64 = 0;
    // SAFETY: lpDirectoryName points at a valid NUL-terminated UTF-16 buffer that
    // outlives the call; lpFreeBytesAvailableToCaller is a valid out-pointer for a
    // ULARGE_INTEGER (u64); the two totals we don't need are passed as null, which
    // the API explicitly permits. A zero return means failure (e.g. the path's
    // volume is unavailable), in which case we report "unknown" like the no-op
    // fallback so the preflight stays permissive rather than blocking a pull.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_to_caller,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(free_to_caller)
}

#[cfg(not(any(unix, windows)))]
fn available_space_bytes(_path: &Path) -> Option<u64> {
    None
}
