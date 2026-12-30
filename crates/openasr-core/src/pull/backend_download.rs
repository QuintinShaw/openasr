use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    CatalogBackendFile, CatalogBackendFileRole, atomic_file, safety::validate_safe_relative_path,
};

use super::{
    PullError, PullProgress,
    backend_objects::backend_file_matches,
    download_policy::{
        DOWNLOAD_MAX_RETRIES, LowSpeedWindow, METADATA_WRITE_INTERVAL_BYTES, PullOptions,
        is_retryable_download_error, is_source_fallback_error, sleep_backoff,
    },
    file_size_and_sha256,
    http_download::{
        ByteRange, DOWNLOAD_BUFFER_BYTES, DownloadClient, ensure_https_url,
        map_download_read_error, resume_content_range_matches,
    },
    model_download::{cleanup_partial, download_with_retries, hash_existing_partial},
    parallel_download::ParallelDownloadConfig,
    storage::{PullPaths, PullTarget, hash_file_range, unix_seconds_now, write_json_atomic},
};

pub(super) fn write_backend_partial_meta(
    path: &Path,
    file: &CatalogBackendFile,
    etag: Option<String>,
    bytes_done: u64,
) -> Result<(), PullError> {
    let meta = BackendPartialMeta::for_file(file, etag, bytes_done);
    let json = serde_json::to_string_pretty(&meta).map_err(|source| PullError::SerializeMeta {
        path: path.to_path_buf(),
        source,
    })?;
    write_json_atomic(path, &format!("{json}\n"))
}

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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct BackendPartialMeta {
    filename: String,
    sha256: String,
    size_bytes: u64,
    etag: Option<String>,
    bytes_done: u64,
    updated_at_unix_seconds: u64,
}

impl BackendPartialMeta {
    fn for_file(file: &CatalogBackendFile, etag: Option<String>, bytes_done: u64) -> Self {
        Self {
            filename: file.filename.clone(),
            sha256: file.sha256.clone(),
            size_bytes: file.size_bytes,
            etag,
            bytes_done,
            updated_at_unix_seconds: unix_seconds_now(),
        }
    }

    fn matches_file(&self, file: &CatalogBackendFile) -> bool {
        self.filename == file.filename
            && self.sha256 == file.sha256
            && self.size_bytes == file.size_bytes
    }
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

pub(super) fn backend_partial_paths(dest: &Path) -> Result<(PathBuf, PathBuf), PullError> {
    let stem = dest
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| PullError::InvalidTarget {
            field: "backend.files.filename",
            reason: format!("'{}' has no UTF-8 file name", dest.display()),
        })?;
    Ok((
        dest.with_file_name(format!(".{stem}.partial")),
        dest.with_file_name(format!(".{stem}.partial.json")),
    ))
}

pub(super) fn verified_backend_partial_len(file: &CatalogBackendFile, dest: &Path) -> u64 {
    let Ok((partial, partial_meta)) = backend_partial_paths(dest) else {
        return 0;
    };
    let Ok(meta_text) = fs::read_to_string(partial_meta) else {
        return 0;
    };
    let Ok(meta) = serde_json::from_str::<BackendPartialMeta>(&meta_text) else {
        return 0;
    };
    if !meta.matches_file(file) {
        return 0;
    }
    let len = fs::metadata(&partial)
        .ok()
        .map(|metadata| metadata.len())
        .filter(|len| *len <= file.size_bytes)
        .unwrap_or(0);
    if len == file.size_bytes && !backend_file_matches(&partial, file) {
        return 0;
    }
    len
}

fn pull_paths_for_backend_dest(dest: &Path) -> Result<PullPaths, PullError> {
    let (partial, partial_meta) = backend_partial_paths(dest)?;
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
    Ok(PullPaths {
        partial_path: partial,
        partial_meta_path: partial_meta,
        partial_segments_meta_path: dest.with_file_name(format!(".{stem}.partial.segments.json")),
        installed_meta_path: dest.with_file_name(format!(".{stem}.installed.json")),
        lock_path: dest.with_file_name(format!(".{stem}.pull.lock")),
        dir,
        final_path: dest.to_path_buf(),
    })
}

fn download_backend_file_via_pull<C: DownloadClient>(
    client: &mut C,
    file: &CatalogBackendFile,
    dest: &Path,
    progress: &mut impl FnMut(PullProgress),
    parallel: Option<&ParallelDownloadConfig>,
    options: &PullOptions,
) -> Result<(), PullError> {
    let target = PullTarget::for_backend_file(file)?;
    ensure_https_url(&target.url)?;
    let paths = pull_paths_for_backend_dest(dest)?;
    let downloaded = download_with_retries(
        &target,
        &paths,
        client,
        options.clone(),
        parallel,
        progress,
        &|| false,
        &|| false,
    )?;
    if !downloaded.sha256.eq_ignore_ascii_case(&file.sha256) {
        cleanup_partial(&paths);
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

/// Download a single backend-pack file (plugin binary or archive) to `dest`,
/// streamed to a `.partial` file and sha256-verified before the atomic
/// rename -- the backend-pack analogue of the model-pack single-stream path
/// (`download_with_retries` / `download_response`), sharing its retry
/// backoff, resume, and stall/low-speed detection rather than a second,
/// weaker re-derivation of that machinery (previously: any dropped
/// connection failed the whole ~150 MB backend pack permanently). Every
/// `DownloadClient::open` response already comes back wrapped in
/// `StallGuardedReader`, so `map_download_read_error` promotes a stalled
/// read into the retryable `PullError::Http` variant here exactly as it does
/// for model packs.
///
/// The partial and its metadata are keyed by the signed content identity, so
/// a replacement Desktop process can resume after NSIS terminates the old
/// process. The signed sha256 remains the final authority; ETag is only a
/// transport guard that prevents appending bytes from two representations.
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
    let mut last_error = None;
    for (index, url) in urls.iter().enumerate() {
        if index > 0 {
            let (partial, partial_meta) = backend_partial_paths(dest)?;
            discard_backend_partial(&partial, &partial_meta);
        }
        let mut candidate = file.clone();
        candidate.url.clone_from(url);
        match download_backend_file_once(client, &candidate, dest, progress, parallel, options) {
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

fn download_backend_file_once<C: DownloadClient>(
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
    if let Some(parallel) = parallel {
        return download_backend_file_via_pull(
            client,
            file,
            dest,
            progress,
            Some(parallel),
            options,
        );
    }
    // The parent pack/object directory is already keyed by the full artifact
    // digest. Keep the leaf short enough for Windows MAX_PATH-era tools while
    // the metadata still repeats and verifies the complete sha256 identity.
    let (partial, partial_meta) = backend_partial_paths(dest)?;

    let mut attempt = 0_usize;
    let (partial_len, mut expected_etag) =
        prepare_backend_partial_for_resume(file, &partial, &partial_meta)?;
    if partial_len == file.size_bytes {
        let verified = file_size_and_sha256(&partial).is_ok_and(|(size, sha256)| {
            size == file.size_bytes && sha256.eq_ignore_ascii_case(&file.sha256)
        });
        if verified {
            atomic_file::replace_file_atomically(&partial, dest).map_err(|source| {
                PullError::Io {
                    path: dest.to_path_buf(),
                    source,
                }
            })?;
            let _ = fs::remove_file(partial_meta);
            return Ok(());
        }
        discard_backend_partial(&partial, &partial_meta);
        expected_etag = None;
    }
    loop {
        match download_backend_file_attempt(
            client,
            file,
            dest,
            &partial,
            &partial_meta,
            &mut expected_etag,
            progress,
            options,
        ) {
            Ok(()) => return Ok(()),
            Err(error) if attempt < DOWNLOAD_MAX_RETRIES && is_retryable_download_error(&error) => {
                attempt += 1;
                sleep_backoff(&*options.time, attempt);
            }
            Err(error) => return Err(error),
        }
    }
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

fn discard_backend_partial(partial: &Path, partial_meta: &Path) {
    let _ = fs::remove_file(partial);
    let _ = fs::remove_file(partial_meta);
}

fn prepare_backend_partial_for_resume(
    file: &CatalogBackendFile,
    partial: &Path,
    partial_meta: &Path,
) -> Result<(u64, Option<String>), PullError> {
    if !partial.is_file() || !partial_meta.is_file() {
        discard_backend_partial(partial, partial_meta);
        return Ok((0, None));
    }
    let meta_text = match fs::read_to_string(partial_meta) {
        Ok(text) => text,
        Err(_) => {
            discard_backend_partial(partial, partial_meta);
            return Ok((0, None));
        }
    };
    let meta = match serde_json::from_str::<BackendPartialMeta>(&meta_text) {
        Ok(meta) if meta.matches_file(file) => meta,
        _ => {
            discard_backend_partial(partial, partial_meta);
            return Ok((0, None));
        }
    };
    let partial_len = fs::metadata(partial)
        .map_err(|source| PullError::Io {
            path: partial.to_path_buf(),
            source,
        })?
        .len();
    if partial_len > file.size_bytes {
        discard_backend_partial(partial, partial_meta);
        return Ok((0, None));
    }
    if meta.bytes_done != partial_len {
        write_backend_partial_meta(partial_meta, file, meta.etag.clone(), partial_len)?;
    }
    Ok((partial_len, meta.etag))
}

pub(super) fn download_backend_file_attempt<C: DownloadClient>(
    client: &mut C,
    file: &CatalogBackendFile,
    dest: &Path,
    partial: &Path,
    partial_meta: &Path,
    expected_etag: &mut Option<String>,
    progress: &mut impl FnMut(PullProgress),
    options: &PullOptions,
) -> Result<(), PullError> {
    let (resume_from, persisted_etag) =
        prepare_backend_partial_for_resume(file, partial, partial_meta)?;
    if expected_etag.is_none() {
        *expected_etag = persisted_etag;
    }
    let response = client.open(
        &file.url,
        (resume_from > 0).then(|| ByteRange::from_start(resume_from)),
    )?;

    if resume_from > 0
        && let (Some(expected), Some(actual)) = (expected_etag.as_deref(), response.etag.as_deref())
        && expected != actual
    {
        discard_backend_partial(partial, partial_meta);
        *expected_etag = None;
        return Err(PullError::RestartedPartial {
            url: file.url.clone(),
        });
    }
    if expected_etag.is_none() {
        *expected_etag = response.etag.clone();
    }

    let append = match (resume_from, response.status) {
        (0, 200 | 206) => false,
        (_, 206) => true,
        (_, 200) => false,
        (_, status) => {
            return Err(PullError::UnexpectedStatus {
                url: file.url.clone(),
                status,
            });
        }
    };
    if append && !resume_content_range_matches(file.size_bytes, &response, resume_from) {
        discard_backend_partial(partial, partial_meta);
        *expected_etag = None;
        return Err(PullError::RestartedPartial {
            url: file.url.clone(),
        });
    }
    let actual_resume = if append { resume_from } else { 0 };
    if resume_from > 0 && !append {
        discard_backend_partial(partial, partial_meta);
        *expected_etag = response.etag.clone();
    }
    if let Some(content_length) = response.content_length {
        let expected_body = file.size_bytes.saturating_sub(actual_resume);
        if content_length != expected_body {
            discard_backend_partial(partial, partial_meta);
            *expected_etag = None;
            return Err(PullError::SizeMismatch {
                path: dest.to_path_buf(),
                expected: expected_body,
                actual: content_length,
            });
        }
    }

    let mut hasher = Sha256::new();
    if append {
        hash_existing_partial(partial, &mut hasher)?;
    }
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(partial)
        .map_err(|source| PullError::Io {
            path: partial.to_path_buf(),
            source,
        })?;
    let mut reader = response.reader;
    let mut buffer = vec![0_u8; DOWNLOAD_BUFFER_BYTES];
    let mut bytes_done = actual_resume;
    write_backend_partial_meta(partial_meta, file, expected_etag.clone(), bytes_done)?;
    let mut last_meta_bytes = bytes_done;
    let mut low_speed = LowSpeedWindow::new(options);
    progress(PullProgress::DownloadStarted {
        bytes_total: file.size_bytes,
        resume_from: actual_resume,
    });
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|source| map_download_read_error(&file.url, partial, source))?;
        if read == 0 {
            break;
        }
        out.write_all(&buffer[..read])
            .map_err(|source| PullError::Io {
                path: partial.to_path_buf(),
                source,
            })?;
        hasher.update(&buffer[..read]);
        bytes_done = bytes_done.saturating_add(read as u64);
        if bytes_done.saturating_sub(last_meta_bytes) >= METADATA_WRITE_INTERVAL_BYTES {
            out.flush().map_err(|source| PullError::Io {
                path: partial.to_path_buf(),
                source,
            })?;
            write_backend_partial_meta(partial_meta, file, expected_etag.clone(), bytes_done)?;
            last_meta_bytes = bytes_done;
        }
        progress(PullProgress::Downloading {
            bytes_done,
            bytes_total: file.size_bytes,
        });
        low_speed.observe(&file.url, file.size_bytes, bytes_done, read as u64)?;
    }
    out.sync_all().map_err(|source| PullError::Io {
        path: partial.to_path_buf(),
        source,
    })?;
    drop(out);
    write_backend_partial_meta(partial_meta, file, expected_etag.clone(), bytes_done)?;
    let actual = hex::encode(hasher.finalize());
    if actual != file.sha256 {
        discard_backend_partial(partial, partial_meta);
        *expected_etag = None;
        return Err(PullError::ShaMismatch {
            path: dest.to_path_buf(),
            expected: file.sha256.clone(),
            actual,
        });
    }
    atomic_file::replace_file_atomically(partial, dest).map_err(|source| PullError::Io {
        path: dest.to_path_buf(),
        source,
    })?;
    let _ = fs::remove_file(partial_meta);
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
