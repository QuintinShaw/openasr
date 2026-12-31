use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{self, Read},
    path::Path,
};

use sha2::{Digest, Sha256};

use crate::{
    CatalogBackendFile, CatalogBackendFileRole, atomic_file, safety::validate_safe_relative_path,
};

use super::{
    PullError, PullProgress,
    backend_objects::backend_file_matches,
    download::{cleanup_partial, download_with_retries, read_partial_resume},
    download_policy::{PullOptions, is_source_fallback_error},
    file_size_and_sha256,
    http_download::{DownloadClient, ensure_https_url},
    parallel_download::ParallelDownloadConfig,
    storage::{PullPaths, PullTarget, hash_file_range},
};

/// The binary shape a downloaded backend-pack file must have, for the magic-byte
/// preflight ([`preflight_backend_file`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendFileFormat {
    /// A native shared library — the `ggml-<vendor>` plugin or a runtime
    /// satellite. Accepts PE (Windows), ELF (Linux), or Mach-O (macOS).
    NativeLibrary,
    /// A zip archive extracted post-verify (e.g. the rocBLAS Tensile set).
    ZipArchive,
}

/// Bytes read from the file head for the magic check. PE places its `PE\0\0`
/// signature at `e_lfanew`, comfortably inside the first 4 KiB for any real DLL.
const BACKEND_PREFLIGHT_HEAD_BYTES: u64 = 4096;

/// Preflight a downloaded backend-pack file by its magic bytes BEFORE it is
/// installed or loaded — the backend analogue of [`super::preflight_model_pack_for_install`]
/// for the model path. sha256 is the integrity boundary; this gate fails closed
/// on the common corruption mode a hash alone still accepts only after the fact:
/// a mirror that returns a 404 HTML page, a captive-portal redirect, or a
/// truncated/garbage body instead of the binary. Library files must be a
/// recognized native shared-library format (PE/ELF/Mach-O); archives must be a
/// PKZIP container. Only the file head is read.
pub fn preflight_backend_file(path: &Path, format: BackendFileFormat) -> Result<(), PullError> {
    let file = File::open(path).map_err(|source| PullError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let head = backend_head(path, file)?;
    check_backend_head(path, format, &head)
}

fn backend_head(path: &Path, file: impl Read) -> Result<Vec<u8>, PullError> {
    let mut head = Vec::with_capacity(BACKEND_PREFLIGHT_HEAD_BYTES as usize);
    file.take(BACKEND_PREFLIGHT_HEAD_BYTES)
        .read_to_end(&mut head)
        .map_err(|source| PullError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(head)
}

// Read the header from the very same stream as the signed digest. Keep
// verification independent on every activation, including after locking.
pub(super) fn hashed_backend_image(path: &Path) -> Result<(u64, String, Vec<u8>), PullError> {
    let io = |source| PullError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut file = File::open(path).map_err(io)?;
    let head = backend_head(path, &mut file)?;
    let mut hasher = Sha256::new();
    hasher.update(&head);
    let rest = hash_file_range(&mut file, &mut hasher, None).map_err(io)?;
    Ok((
        rest.saturating_add(head.len() as u64),
        hex::encode(hasher.finalize()),
        head,
    ))
}

pub(super) fn check_backend_head(
    path: &Path,
    format: BackendFileFormat,
    head: &[u8],
) -> Result<(), PullError> {
    let recognized = match format {
        BackendFileFormat::NativeLibrary => is_native_shared_library(head),
        BackendFileFormat::ZipArchive => is_zip_archive(head),
    };
    if recognized {
        return Ok(());
    }
    let preview: String = head
        .iter()
        .take(8)
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join(" ");
    Err(PullError::BackendFilePreflight {
        path: path.to_path_buf(),
        reason: format!(
            "expected {format:?} magic bytes but the file head was [{preview}] ({} bytes read)",
            head.len()
        ),
    })
}

/// PE (`MZ` + `PE\0\0` at `e_lfanew`), ELF, or Mach-O (thin/fat, either endian).
fn is_native_shared_library(head: &[u8]) -> bool {
    is_pe(head) || is_elf(head) || is_mach_o(head)
}

fn is_pe(head: &[u8]) -> bool {
    if head.len() < 0x40 || &head[..2] != b"MZ" {
        return false;
    }
    let e_lfanew = u32::from_le_bytes([head[0x3C], head[0x3D], head[0x3E], head[0x3F]]) as usize;
    matches!(head.get(e_lfanew..e_lfanew + 4), Some(b"PE\0\0"))
}

fn is_elf(head: &[u8]) -> bool {
    head.starts_with(&[0x7F, b'E', b'L', b'F'])
}

fn is_mach_o(head: &[u8]) -> bool {
    // MH_MAGIC/MH_CIGAM (32), MH_MAGIC_64/MH_CIGAM_64, FAT_MAGIC/FAT_CIGAM.
    const MACH_O_MAGICS: [[u8; 4]; 6] = [
        [0xFE, 0xED, 0xFA, 0xCE],
        [0xCE, 0xFA, 0xED, 0xFE],
        [0xFE, 0xED, 0xFA, 0xCF],
        [0xCF, 0xFA, 0xED, 0xFE],
        [0xCA, 0xFE, 0xBA, 0xBE],
        [0xBE, 0xBA, 0xFE, 0xCA],
    ];
    MACH_O_MAGICS.iter().any(|magic| head.starts_with(magic))
}

fn is_zip_archive(head: &[u8]) -> bool {
    // Local file header, empty archive (EOCD), or spanned-archive marker.
    head.starts_with(b"PK\x03\x04")
        || head.starts_with(b"PK\x05\x06")
        || head.starts_with(b"PK\x07\x08")
}

/// See [`super::backend_vendor_dirname`]'s doc comment: same fail-closed contract for
/// an unrecognized backend file `role`.
pub(super) fn backend_file_format(
    role: CatalogBackendFileRole,
) -> Result<BackendFileFormat, PullError> {
    Ok(match role {
        CatalogBackendFileRole::Plugin | CatalogBackendFileRole::Runtime => {
            BackendFileFormat::NativeLibrary
        }
        CatalogBackendFileRole::Archive => BackendFileFormat::ZipArchive,
        CatalogBackendFileRole::Unknown => {
            return Err(PullError::InvalidTarget {
                field: "backend.files[].role",
                reason: "backend pack file role is not recognized by this build".to_string(),
            });
        }
    })
}

pub(super) fn verified_backend_partial_len(file: &CatalogBackendFile, dest: &Path) -> u64 {
    let (Ok(target), Ok(paths)) = (
        PullTarget::for_backend_file(file),
        pull_paths_for_backend_dest(dest),
    ) else {
        return 0;
    };
    let Ok(Some(resume)) = read_partial_resume(&target, &paths) else {
        return 0;
    };
    if resume.bytes_done == file.size_bytes && !backend_file_matches(&paths.partial_path, file) {
        return 0;
    }
    resume.bytes_done
}

pub(super) fn pull_paths_for_backend_dest(dest: &Path) -> Result<PullPaths, PullError> {
    let stem = dest
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| PullError::InvalidTarget {
            field: "backend.files.filename",
            reason: format!("'{}' has no UTF-8 file name", dest.display()),
        })?;
    let dir = dest
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| PullError::InvalidTarget {
            field: "backend install path",
            reason: "destination has no parent".to_string(),
        })?;
    // The directory supplies the content namespace. Keep staging leaves
    // short for Windows tools with legacy path-length limits.
    Ok(PullPaths {
        partial_path: dest.with_file_name(format!(".{stem}.partial")),
        partial_meta_path: dest.with_file_name(format!(".{stem}.partial.json")),
        partial_segments_meta_path: dest.with_file_name(format!(".{stem}.partial.segments.json")),
        installed_meta_path: dest.with_file_name(format!(".{stem}.installed.json")),
        lock_path: dest.with_file_name(format!(".{stem}.pull.lock")),
        dir,
        final_path: dest.to_path_buf(),
    })
}

fn download_backend_candidate<C: DownloadClient>(
    client: &mut C,
    file: &CatalogBackendFile,
    paths: &PullPaths,
    progress: &mut impl FnMut(PullProgress),
    parallel: Option<&ParallelDownloadConfig>,
    options: &PullOptions,
) -> Result<(), PullError> {
    let dest = &paths.final_path;
    if backend_file_matches(dest, file) {
        return Ok(());
    }
    let target = PullTarget::for_backend_file(file)?;
    ensure_https_url(&target.url)?;
    let downloaded = download_with_retries(
        &target,
        paths,
        client,
        options.clone(),
        parallel,
        progress,
        &|| false,
        &|| false,
    )?;
    if downloaded.bytes_done != file.size_bytes {
        cleanup_partial(paths);
        return Err(PullError::SizeMismatch {
            path: dest.to_path_buf(),
            expected: file.size_bytes,
            actual: downloaded.bytes_done,
        });
    }
    if !downloaded.sha256.eq_ignore_ascii_case(&file.sha256) {
        cleanup_partial(paths);
        return Err(PullError::ShaMismatch {
            path: dest.to_path_buf(),
            expected: file.sha256.clone(),
            actual: downloaded.sha256,
        });
    }
    atomic_file::replace_file_atomically(&paths.partial_path, dest).map_err(|source| {
        PullError::Io {
            path: dest.to_path_buf(),
            source,
        }
    })?;
    let _ = fs::remove_file(&paths.partial_meta_path);
    let _ = fs::remove_file(&paths.partial_segments_meta_path);
    Ok(())
}

/// Try the signed sources in order, using the shared model/backend transfer.
/// The staged file must match the signed size and SHA-256 before publication.
pub(super) fn download_backend_file_from_signed_urls<C: DownloadClient>(
    client: &mut C,
    file: &CatalogBackendFile,
    urls: &[String],
    dest: &Path,
    progress: &mut impl FnMut(PullProgress),
    parallel: Option<&ParallelDownloadConfig>,
    options: &PullOptions,
) -> Result<(), PullError> {
    let urls = expand_artifact_fetch_urls(urls);
    if urls.is_empty() {
        return Err(PullError::InvalidTarget {
            field: "qualification artifact URLs",
            reason: "at least one signed URL is required".to_string(),
        });
    }
    let paths = pull_paths_for_backend_dest(dest)?;
    let mut last_error = None;
    for (index, url) in urls.iter().enumerate() {
        if index > 0 {
            cleanup_partial(&paths);
        }
        let mut candidate = file.clone();
        candidate.url.clone_from(url);
        match download_backend_candidate(client, &candidate, &paths, progress, parallel, options) {
            Ok(()) => return Ok(()),
            Err(error) if is_source_fallback_error(&error) => {
                last_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    Err(last_error.expect("non-empty signed URL list produced an error"))
}

fn expand_artifact_fetch_urls(urls: &[String]) -> Vec<String> {
    let mut expanded = Vec::new();
    for url in urls {
        for fetch in crate::transport::artifact_fetch_urls(url) {
            if !expanded.contains(&fetch) {
                expanded.push(fetch);
            }
        }
    }
    expanded
}

pub(super) fn download_backend_file<C: DownloadClient>(
    client: &mut C,
    file: &CatalogBackendFile,
    dest: &Path,
    progress: &mut impl FnMut(PullProgress),
    parallel: Option<&ParallelDownloadConfig>,
    options: &PullOptions,
) -> Result<(), PullError> {
    if backend_file_matches(dest, file) {
        return Ok(());
    }
    if !client.allows_backend_file(file) {
        return Err(PullError::BackendPlanChanged);
    }
    if file.url.starts_with("file://") {
        let local_path = file.url.strip_prefix("file://").unwrap_or(&file.url);
        return copy_local_backend_file(Path::new(local_path), dest, file, progress);
    }
    download_backend_file_from_signed_urls(
        client,
        file,
        std::slice::from_ref(&file.url),
        dest,
        progress,
        parallel,
        options,
    )
}

fn copy_local_backend_file(
    source: &Path,
    dest: &Path,
    file: &CatalogBackendFile,
    progress: &mut impl FnMut(PullProgress),
) -> Result<(), PullError> {
    progress(PullProgress::DownloadStarted {
        bytes_total: file.size_bytes,
        resume_from: 0,
    });
    let (size, sha256) = file_size_and_sha256(source)?;
    if size != file.size_bytes || !sha256.eq_ignore_ascii_case(&file.sha256) {
        return Err(PullError::InvalidTarget {
            field: "backend.files",
            reason: format!(
                "local file '{}' does not match the signed size/sha256",
                source.display()
            ),
        });
    }
    progress(PullProgress::Downloading {
        bytes_done: size,
        bytes_total: size,
    });
    progress(PullProgress::Verifying { bytes_done: size });
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|source_error| PullError::Io {
            path: parent.to_path_buf(),
            source: source_error,
        })?;
    }
    let staging = dest.with_extension("local-copy");
    fs::copy(source, &staging).map_err(|source_error| PullError::Io {
        path: staging.clone(),
        source: source_error,
    })?;
    atomic_file::replace_file_atomically(&staging, dest).map_err(|source_error| PullError::Io {
        path: dest.to_path_buf(),
        source: source_error,
    })?;
    Ok(())
}

/// Extract a verified zip archive into `<pack_dir>/<subdir>`, rejecting any entry
/// whose path escapes the destination (zip-slip). The archive's own sha256 was
/// already checked by the caller; this guards only the per-entry paths.
pub(super) fn extract_backend_archive_with_expected_size(
    zip_path: &Path,
    pack_dir: &Path,
    subdir: &str,
    expected_unpacked_size_bytes: Option<u64>,
) -> Result<(), PullError> {
    let dest_root = pack_dir.join(subdir);
    let file = File::open(zip_path).map_err(|source| PullError::Io {
        path: zip_path.to_path_buf(),
        source,
    })?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|error| PullError::BackendFilePreflight {
            path: zip_path.to_path_buf(),
            reason: format!("could not open zip archive: {error}"),
        })?;
    let mut seen_paths = BTreeSet::new();
    let mut unpacked_size_bytes = 0_u64;
    for index in 0..archive.len() {
        let mut entry =
            archive
                .by_index(index)
                .map_err(|error| PullError::BackendFilePreflight {
                    path: zip_path.to_path_buf(),
                    reason: format!("could not read zip entry {index}: {error}"),
                })?;
        let entry_name = entry
            .name()
            .map_err(|error| PullError::BackendFilePreflight {
                path: zip_path.to_path_buf(),
                reason: format!("could not decode zip entry {index} name: {error}"),
            })?
            .into_owned();
        // ZIP names use '/' even on Windows. A directory entry ends in '/'.
        let portable = entry_name.strip_suffix('/').unwrap_or(&entry_name);
        validate_safe_relative_path("backend archive entry", portable).map_err(|reason| {
            PullError::BackendFilePreflight {
                path: zip_path.to_path_buf(),
                reason,
            }
        })?;
        let Some(relative) = entry.enclosed_name() else {
            return Err(PullError::BackendFilePreflight {
                path: zip_path.to_path_buf(),
                reason: format!("zip entry '{entry_name}' escapes the extraction dir"),
            });
        };
        // Compare the normalized destinations, including on case-insensitive volumes.
        if !seen_paths.insert(relative.to_string_lossy().to_lowercase()) {
            return Err(PullError::BackendFilePreflight {
                path: zip_path.to_path_buf(),
                reason: format!(
                    "zip entry '{entry_name}' collides case-insensitively with another entry"
                ),
            });
        }
        if entry.unix_mode().is_some_and(|mode| {
            let kind = mode & 0o170000;
            kind != 0 && kind != 0o040000 && kind != 0o100000
        }) {
            return Err(PullError::BackendFilePreflight {
                path: zip_path.to_path_buf(),
                reason: format!("zip entry '{entry_name}' is not a regular file or directory"),
            });
        }
        let out_path = dest_root.join(&relative);
        if entry.is_dir() {
            fs::create_dir_all(&out_path).map_err(|source| PullError::Io {
                path: out_path.clone(),
                source,
            })?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(|source| PullError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let remaining = expected_unpacked_size_bytes
            .map(|expected| expected.saturating_sub(unpacked_size_bytes));
        if remaining.is_some_and(|remaining| entry.size() > remaining) {
            return Err(PullError::BackendFilePreflight {
                path: zip_path.to_path_buf(),
                reason: "archive exceeds its signed unpacked_size_bytes".to_string(),
            });
        }
        let mut out = File::create(&out_path).map_err(|source| PullError::Io {
            path: out_path.clone(),
            source,
        })?;
        let copied = match remaining {
            Some(remaining) => io::copy(&mut entry.take(remaining.saturating_add(1)), &mut out),
            None => io::copy(&mut entry, &mut out),
        }
        .map_err(|source| PullError::Io {
            path: out_path.clone(),
            source,
        })?;
        if remaining.is_some_and(|remaining| copied > remaining) {
            return Err(PullError::BackendFilePreflight {
                path: zip_path.to_path_buf(),
                reason: "archive exceeds its signed unpacked_size_bytes".to_string(),
            });
        }
        unpacked_size_bytes = unpacked_size_bytes.checked_add(copied).ok_or_else(|| {
            PullError::BackendFilePreflight {
                path: zip_path.to_path_buf(),
                reason: "archive unpacked size overflowed u64".to_string(),
            }
        })?;
    }
    if let Some(expected) = expected_unpacked_size_bytes
        && expected != unpacked_size_bytes
    {
        return Err(PullError::BackendFilePreflight {
            path: zip_path.to_path_buf(),
            reason: format!(
                "archive unpacked size mismatch: expected {expected}, got {unpacked_size_bytes}"
            ),
        });
    }
    Ok(())
}
