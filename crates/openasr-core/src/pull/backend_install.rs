use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{self, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::Duration,
};

use crate::{
    BackendAvailability, CatalogBackendFile, CatalogBackendFileRole, ResolvedCatalogBackendPull,
};

use super::{
    BackendStoreMutationLock, INSTALLED_BACKEND_SCHEMA_VERSION, InstalledBackend,
    InstalledBackendMaterializedFile, PullError, PullProgress, backend_artifact_fingerprint,
    backend_download::{backend_file_format, download_backend_file},
    backend_objects::{
        backend_content_object_dir, backend_file_matches, ensure_backend_content_object,
        matching_installed_plugin, materialize_backend_content_object,
        verify_backend_content_object,
    },
    backend_pack_install_dir, backend_vendor_dirname,
    backend_verify::{installed_backend_file, validate_backend_pack_version},
    download_policy::{PullOptions, PullTime, WallClock},
    file_size_and_sha256,
    http_download::{ByteRange, DownloadClient, DownloadResponse, HttpDownloadClient},
    locks::BackendInstallLock,
    parallel_download::{BoxedDownloadClient, ParallelDownloadConfig, pull_connections_from_env},
    preflight_backend_file, read_and_verify_installed_backend, reject_symlink,
    storage::{unix_seconds_now, write_json_atomic},
    verify_installed_backend,
};

/// A provider may fetch only the content that was missing at confirmation.
/// Check before starting either the serial or the parallel transfer.
pub(super) struct ConfirmedDownloads<'a, C> {
    pub(super) client: C,
    pub(super) allowed: &'a BTreeSet<String>,
}

impl<C: DownloadClient> DownloadClient for ConfirmedDownloads<'_, C> {
    fn open(&mut self, url: &str, range: Option<ByteRange>) -> Result<DownloadResponse, PullError> {
        self.client.open(url, range)
    }

    fn allows_backend_file(&self, file: &CatalogBackendFile) -> bool {
        self.allowed.contains(&file.sha256)
    }
}

pub(super) fn backend_pack_staging_dir(
    home: &Path,
    resolved: &ResolvedCatalogBackendPull,
) -> Result<PathBuf, PullError> {
    validate_backend_pack_version(&resolved.version)?;
    let vendor = backend_vendor_dirname(resolved.vendor)?;
    Ok(home
        .join("backends")
        .join(".staging")
        .join(vendor)
        .join(&resolved.version)
        .join(backend_artifact_fingerprint(resolved)))
}

/// Download, verify, and install a resolved backend plugin pack into
/// `OPENASR_HOME/backends/<vendor>/<version>/`, where [`crate::ggml_runtime`]'s
/// `ensure_backends_loaded` later registers it with the ggml registry. Each file
/// is streamed to a `.partial`, sha256-verified, magic-preflighted by role
/// ([`preflight_backend_file`]), and atomically placed; archive files extract
/// into their `extract_subdir` (zip-slip-safe). Idempotent: a complete prior
/// install (marker + plugin present) short-circuits. The pack dir is locked for
/// the duration so concurrent pulls of the same pack serialize.
///
/// Index-agnostic: it consumes a [`ResolvedCatalogBackendPull`] regardless of
/// whether the feeder is the signed catalog or a GitHub-Releases manifest.
pub fn install_backend_pack(
    resolved: &ResolvedCatalogBackendPull,
    home: impl AsRef<Path>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledBackend, PullError> {
    let home = home.as_ref();
    let mut client = HttpDownloadClient::new()?;
    let worker = client.clone();
    let factory =
        move || -> Result<BoxedDownloadClient, PullError> { Ok(Box::new(worker.clone())) };
    let parallel = ParallelDownloadConfig {
        connections: pull_connections_from_env(),
        factory: &factory,
    };
    let _store_lock = BackendStoreMutationLock::acquire(home)?;
    install_backend_pack_with_client_locked(
        resolved,
        home,
        &mut client,
        progress,
        Some(&parallel),
        &PullOptions::default(),
    )
}

/// Installs one resolved pack while the caller holds the backend-store
/// mutation lock. This is intentionally crate-private: the only caller that
/// needs to extend the lock past installation is the production
/// install-and-activate transaction. Public install-only callers must use
/// [`install_backend_pack`], which acquires the same lock itself.
pub(crate) fn install_backend_pack_locked(
    resolved: &ResolvedCatalogBackendPull,
    home: &Path,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledBackend, PullError> {
    install_with_consent_locked(resolved, home, None, progress)
}

pub(crate) fn install_with_consent_locked(
    resolved: &ResolvedCatalogBackendPull,
    home: &Path,
    allowed: Option<&BTreeSet<String>>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledBackend, PullError> {
    let mut client = HttpDownloadClient::new()?;
    let worker = client.clone();
    let factory =
        move || -> Result<BoxedDownloadClient, PullError> { Ok(Box::new(worker.clone())) };
    let parallel = ParallelDownloadConfig {
        connections: pull_connections_from_env(),
        factory: &factory,
    };
    if let Some(allowed) = allowed {
        return install_backend_pack_with_client_locked(
            resolved,
            home,
            &mut ConfirmedDownloads { client, allowed },
            progress,
            Some(&parallel),
            &PullOptions::default(),
        );
    }
    install_backend_pack_with_client_locked(
        resolved,
        home,
        &mut client,
        progress,
        Some(&parallel),
        &PullOptions::default(),
    )
}

/// Install one already-resolved signed pack from a local file or folder,
/// using the same verification as a network install. Does not activate.
pub fn install_backend_pack_from_local_path(
    resolved: &ResolvedCatalogBackendPull,
    source: impl AsRef<Path>,
    home: impl AsRef<Path>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledBackend, PullError> {
    let home = home.as_ref();
    let local_files = collect_local_backend_import_files(source.as_ref())?;
    let mut files_by_url = BTreeMap::new();
    for file in &resolved.files {
        if let Some(path) = local_files.get(&file.sha256.to_ascii_lowercase()) {
            index_local_backend_import_urls(&mut files_by_url, file, path.clone());
            continue;
        }
        if matches!(
            file.role,
            CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive
        ) && verify_backend_content_object(&backend_content_object_dir(home, file), file).is_ok()
        {
            continue;
        }
        let reason = if file.role == CatalogBackendFileRole::Plugin {
            "not an official pack for this GPU vendor, or the plugin file is missing"
        } else {
            "the official pack is incomplete"
        };
        return Err(PullError::BackendImportRejected {
            reason: reason.to_string(),
        });
    }
    if !resolved.files.iter().any(|file| {
        file.role == CatalogBackendFileRole::Plugin && files_by_url.contains_key(&file.url)
    }) {
        return Err(PullError::BackendImportRejected {
            reason: "not an official pack for this GPU vendor, or the plugin file is missing"
                .to_string(),
        });
    }
    let mut client = LocalFileClient { files_by_url };
    let _store_lock = BackendStoreMutationLock::acquire(home)?;
    install_backend_pack_with_client_locked(
        resolved,
        home,
        &mut client,
        progress,
        None,
        &PullOptions::default(),
    )
}

pub(super) fn index_local_backend_import_urls(
    files_by_url: &mut BTreeMap<String, PathBuf>,
    file: &CatalogBackendFile,
    path: PathBuf,
) {
    files_by_url.insert(file.url.clone(), path.clone());
    // Local import is keyed by sha256, but the download client later fetches
    // through `artifact_fetch_urls` (GitHub first, then the catalog URL).
    // Index every rewritten origin so a USB/folder import does not fail closed
    // on the first alternate URL.
    for url in crate::transport::artifact_fetch_urls(&file.url) {
        files_by_url.entry(url).or_insert_with(|| path.clone());
    }
}

pub(super) fn collect_local_backend_import_files(
    source: &Path,
) -> Result<BTreeMap<String, PathBuf>, PullError> {
    let root = if source.is_file() {
        source.parent().unwrap_or(source)
    } else {
        source
    };
    if !root.exists() {
        return Err(PullError::BackendImportRejected {
            reason: "the selected path does not exist".to_string(),
        });
    }
    let mut files = BTreeMap::new();
    collect_local_backend_import_files_at(root, 0, &mut files)?;
    if files.is_empty() {
        return Err(PullError::BackendImportRejected {
            reason: "no importable files were found".to_string(),
        });
    }
    Ok(files)
}

fn collect_local_backend_import_files_at(
    path: &Path,
    depth: u8,
    files: &mut BTreeMap<String, PathBuf>,
) -> Result<(), PullError> {
    if depth > 6 {
        return Ok(());
    }
    let metadata = fs::symlink_metadata(path).map_err(|source| PullError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if metadata.file_type().is_symlink() {
        return Ok(());
    }
    if metadata.is_file() {
        if let Ok((_, sha)) = file_size_and_sha256(path) {
            files.entry(sha).or_insert_with(|| path.to_path_buf());
        }
        return Ok(());
    }
    if !metadata.is_dir() {
        return Ok(());
    }
    let entries = fs::read_dir(path).map_err(|source| PullError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| PullError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        collect_local_backend_import_files_at(&entry.path(), depth.saturating_add(1), files)?;
    }
    Ok(())
}

pub(super) struct LocalFileClient {
    pub(super) files_by_url: BTreeMap<String, PathBuf>,
}

impl DownloadClient for LocalFileClient {
    fn open(&mut self, url: &str, range: Option<ByteRange>) -> Result<DownloadResponse, PullError> {
        let path = self
            .files_by_url
            .get(url)
            .ok_or_else(|| PullError::BackendImportRejected {
                reason: "local files do not contain this official pack file".to_string(),
            })?
            .clone();
        let mut file = File::open(&path).map_err(|source| PullError::Io {
            path: path.clone(),
            source,
        })?;
        let total = file
            .metadata()
            .map_err(|source| PullError::Io {
                path: path.clone(),
                source,
            })?
            .len();
        let start = range.map(|range| range.start).unwrap_or(0);
        if start > total {
            return Err(PullError::BackendImportRejected {
                reason: "local file is smaller than the official pack".to_string(),
            });
        }
        if start > 0 {
            file.seek(SeekFrom::Start(start))
                .map_err(|source| PullError::Io {
                    path: path.clone(),
                    source,
                })?;
        }
        let remaining = total.saturating_sub(start);
        let (status, content_range) = if range.is_some() {
            let end = start.saturating_add(remaining).saturating_sub(1);
            (206, Some(format!("bytes {start}-{end}/{total}")))
        } else {
            (200, None)
        };
        Ok(DownloadResponse {
            status,
            content_length: Some(remaining),
            content_range,
            etag: Some("local-import".to_string()),
            reader: Box::new(file),
        })
    }
}

#[cfg(test)]
pub(super) fn install_backend_pack_with_client<C: DownloadClient>(
    resolved: &ResolvedCatalogBackendPull,
    home: &Path,
    client: &mut C,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledBackend, PullError> {
    ensure_backend_cli_version_for_install(resolved)?;
    let _store_lock = BackendStoreMutationLock::acquire(home)?;
    install_backend_pack_with_client_locked(
        resolved,
        home,
        client,
        progress,
        None,
        &PullOptions::for_tests(),
    )
}

fn ensure_backend_cli_version_for_install(
    resolved: &ResolvedCatalogBackendPull,
) -> Result<(), PullError> {
    if let BackendAvailability::RequiresUpdate {
        min_cli_version,
        current_cli_version,
    } = resolved.availability()
    {
        return Err(PullError::BackendRequiresNewerCli {
            backend_id: resolved.backend_id.clone(),
            min_cli_version,
            current_cli_version,
        });
    }
    Ok(())
}

fn install_backend_pack_with_client_locked<C: DownloadClient>(
    resolved: &ResolvedCatalogBackendPull,
    home: &Path,
    client: &mut C,
    mut progress: impl FnMut(PullProgress),
    parallel: Option<&ParallelDownloadConfig>,
    options: &PullOptions,
) -> Result<InstalledBackend, PullError> {
    ensure_backend_cli_version_for_install(resolved)?;
    let vendor = backend_vendor_dirname(resolved.vendor)?;
    validate_backend_pack_version(&resolved.version)?;
    let plugin_filename = resolved
        .files
        .iter()
        .find(|file| file.role == CatalogBackendFileRole::Plugin)
        .map(|file| file.filename.clone())
        .ok_or(PullError::InvalidTarget {
            field: "backend.files",
            reason: "pack declares no plugin file".to_string(),
        })?;

    let dir = backend_pack_install_dir(home, resolved)?;
    let fingerprint = backend_artifact_fingerprint(resolved);
    let locks_root = home.join("backends").join(".locks");
    fs::create_dir_all(&locks_root).map_err(|source| PullError::Io {
        path: locks_root.clone(),
        source,
    })?;
    let _lock = BackendInstallLock::acquire(&locks_root.join(format!("{fingerprint}.lock")))?;

    let marker_path = dir.join("backend.json");
    if marker_path.is_file()
        && let Ok(existing) = read_and_verify_installed_backend(&dir, resolved)
    {
        progress(PullProgress::UsingInstalled { path: dir.clone() });
        return Ok(existing);
    }

    // Never expose a partially materialized pack at its final path. The
    // stable content-keyed staging directory preserves resumable partials
    // across NSIS/process replacement; the final same-volume rename is the
    // only point at which runtime discovery can observe this artifact.
    let staging_dir = backend_pack_staging_dir(home, resolved)?;
    fs::create_dir_all(&staging_dir).map_err(|source| PullError::Io {
        path: staging_dir.clone(),
        source,
    })?;

    let mut installed_files = Vec::new();
    for file in &resolved.files {
        let materialized_files = match file.role {
            CatalogBackendFileRole::Plugin => {
                let dest = staging_dir.join(&file.filename);
                if !backend_file_matches(&dest, file)
                    && let Some(source) = matching_installed_plugin(&dir, file)
                {
                    // Create a separate inode. Mutating one target must not
                    // change a DLL already verified for a different target.
                    reject_symlink(&dest)?;
                    if dest.is_file() {
                        fs::remove_file(&dest).map_err(|source| PullError::Io {
                            path: dest.clone(),
                            source,
                        })?;
                    }
                    let mut input = File::open(&source).map_err(|error| PullError::Io {
                        path: source,
                        source: error,
                    })?;
                    File::create_new(&dest)
                        .and_then(|mut out| io::copy(&mut input, &mut out))
                        .map_err(|source| PullError::Io {
                            path: dest.clone(),
                            source,
                        })?;
                    if !backend_file_matches(&dest, file) {
                        return Err(PullError::InvalidTarget {
                            field: "backend.files",
                            reason: "shared plugin changed while staging".into(),
                        });
                    }
                }
                download_backend_file(client, file, &dest, &mut progress, parallel, options)?;
                preflight_backend_file(&dest, backend_file_format(file.role)?)?;
                vec![InstalledBackendMaterializedFile {
                    relative_path: file.filename.clone(),
                    sha256: file.sha256.to_ascii_lowercase(),
                    size_bytes: file.size_bytes,
                }]
            }
            CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive => {
                let object = ensure_backend_content_object(
                    client,
                    file,
                    home,
                    &mut progress,
                    parallel,
                    options,
                )?;
                materialize_backend_content_object(home, &staging_dir, file, &object)?
            }
            CatalogBackendFileRole::Unknown => {
                return Err(PullError::InvalidTarget {
                    field: "backend.files.role",
                    reason: "unknown backend file role".to_string(),
                });
            }
        };
        installed_files.push(installed_backend_file(file, materialized_files));
    }

    let record = InstalledBackend {
        schema_version: INSTALLED_BACKEND_SCHEMA_VERSION,
        backend_id: resolved.backend_id.clone(),
        vendor: vendor.to_string(),
        version: resolved.version.clone(),
        host_abi: resolved.host_abi.clone(),
        artifact_fingerprint: backend_artifact_fingerprint(resolved),
        dir: staging_dir.clone(),
        plugin_filename,
        files: installed_files,
        installed_at_unix_seconds: unix_seconds_now(),
    };
    verify_installed_backend(&staging_dir, &record, resolved)?;
    let staging_marker_path = staging_dir.join("backend.json");
    let json =
        serde_json::to_string_pretty(&record).map_err(|source| PullError::SerializeMeta {
            path: staging_marker_path.clone(),
            source,
        })?;
    write_json_atomic(&staging_marker_path, &format!("{json}\n"))?;
    read_and_verify_installed_backend(&staging_dir, resolved)?;
    promote_backend_directory(&staging_dir, &dir, &fingerprint)?;
    read_and_verify_installed_backend(&dir, resolved)
}

fn is_transient_lock_error(error: &io::Error) -> bool {
    #[cfg(windows)]
    {
        matches!(error.raw_os_error(), Some(5 | 32 | 33))
    }
    #[cfg(not(windows))]
    {
        let _ = error;
        false
    }
}

pub(super) fn retry_transient_io<T>(
    time: &dyn PullTime,
    mut op: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    const DELAYS_MS: [u64; 6] = [200, 400, 800, 1600, 3200, 6400];
    let mut attempt = 0usize;
    loop {
        match op() {
            Ok(value) => return Ok(value),
            Err(error) if attempt < DELAYS_MS.len() && is_transient_lock_error(&error) => {
                time.sleep(Duration::from_millis(DELAYS_MS[attempt]));
                attempt += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

fn copy_dir_all_retry(time: &dyn PullTime, from: &Path, to: &Path) -> io::Result<()> {
    retry_transient_io(time, || fs::create_dir_all(to))?;
    for entry in retry_transient_io(time, || fs::read_dir(from))? {
        let entry = entry?;
        let source = entry.path();
        reject_symlink(&source).map_err(|error| io::Error::other(error.to_string()))?;
        let destination = to.join(entry.file_name());
        let file_type = retry_transient_io(time, || entry.file_type())?;
        if file_type.is_dir() {
            copy_dir_all_retry(time, &source, &destination)?;
        } else if file_type.is_file() {
            retry_transient_io(time, || {
                fs::copy(&source, &destination)?;
                Ok(())
            })?;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "backend tree contains a non-file object",
            ));
        }
    }
    Ok(())
}

fn lock_exhausted_io(path: PathBuf, source: io::Error) -> PullError {
    PullError::Io {
        path,
        source: io::Error::new(
            source.kind(),
            format!(
                "{source}. Windows had the files open (antivirus real-time scanning is the usual cause). Retry the install. If it keeps failing, exclude the OpenASR backends folder from scanning. OpenASR does not change folder permissions."
            ),
        ),
    }
}

fn fs_rename(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to)
}

pub(super) fn fs_remove_dir_all(path: &Path) -> io::Result<()> {
    fs::remove_dir_all(path)
}

pub(super) fn promote_backend_directory(
    staging_dir: &Path,
    final_dir: &Path,
    fingerprint: &str,
) -> Result<(), PullError> {
    promote_backend_directory_with(
        staging_dir,
        final_dir,
        fingerprint,
        fs_rename,
        fs_remove_dir_all,
        &WallClock,
    )
}

pub(super) fn promote_backend_directory_with(
    staging_dir: &Path,
    final_dir: &Path,
    fingerprint: &str,
    rename: impl Fn(&Path, &Path) -> io::Result<()>,
    remove_dir_all: impl Fn(&Path) -> io::Result<()>,
    time: &dyn PullTime,
) -> Result<(), PullError> {
    let final_parent = final_dir.parent().ok_or_else(|| PullError::InvalidTarget {
        field: "backend install path",
        reason: "final backend directory has no parent".to_string(),
    })?;
    retry_transient_io(time, || fs::create_dir_all(final_parent)).map_err(|source| {
        PullError::Io {
            path: final_parent.to_path_buf(),
            source,
        }
    })?;
    let displaced = staging_dir
        .parent()
        .expect("content-keyed staging directory has a parent")
        .join(format!(".replaced-{fingerprint}-{}", unix_seconds_now()));
    let had_previous = final_dir.exists();
    if had_previous {
        retry_transient_io(time, || rename(final_dir, &displaced)).map_err(|source| {
            PullError::Io {
                path: final_dir.to_path_buf(),
                source,
            }
        })?;
    }
    match retry_transient_io(time, || rename(staging_dir, final_dir)) {
        Ok(()) => {}
        Err(source) if is_transient_lock_error(&source) => {
            if let Err(copy_error) = copy_dir_all_retry(time, staging_dir, final_dir) {
                let _ = retry_transient_io(time, || remove_dir_all(final_dir));
                if had_previous {
                    let _ = rename(&displaced, final_dir);
                }
                return Err(lock_exhausted_io(final_dir.to_path_buf(), copy_error));
            }
            let _ = retry_transient_io(time, || remove_dir_all(staging_dir));
        }
        Err(source) => {
            if had_previous {
                let _ = rename(&displaced, final_dir);
            }
            return Err(PullError::Io {
                path: final_dir.to_path_buf(),
                source,
            });
        }
    }
    if had_previous {
        let _ = retry_transient_io(time, || remove_dir_all(&displaced));
    }
    Ok(())
}
