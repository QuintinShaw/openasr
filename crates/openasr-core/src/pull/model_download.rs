use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    ResolvedCatalogPull,
    download_source::{self, DownloadSource},
    http,
};

use super::{
    InstalledPack, PullError, PullLock, PullProgress,
    download_policy::{
        DOWNLOAD_MAX_RETRIES, LowSpeedWindow, METADATA_WRITE_INTERVAL_BYTES, PullOptions,
        is_retryable_download_error, is_source_fallback_error, sleep_backoff,
    },
    file_size_and_sha256,
    http_download::{
        ByteRange, DOWNLOAD_BUFFER_BYTES, DownloadClient, DownloadResponse, HttpDownloadClient,
        ensure_https_url, map_download_read_error, resume_content_range_matches,
    },
    model_install::{installed_matches, verify_partial_and_install, write_installed_record},
    parallel_download::{
        BoxedDownloadClient, DOWNLOAD_SEGMENT_BYTES, ParallelAttemptOutcome,
        ParallelDownloadConfig, download_parallel_attempt, parallel_download_eligible,
        pull_connections_from_env,
    },
    storage::{
        PullPaths, PullTarget, ensure_available_space, ensure_storage_dir_within_root,
        hash_file_range, pull_paths, reserve_space_bytes, unix_seconds_now, write_json_atomic,
    },
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct PartialMeta {
    model_id: String,
    quant: String,
    filename: String,
    url: String,
    hf_revision: String,
    sha256: String,
    size_bytes: u64,
    etag: Option<String>,
    bytes_done: u64,
    updated_at_unix_seconds: u64,
}

#[derive(Debug)]
pub(super) struct DownloadedPartial {
    pub(super) bytes_done: u64,
    pub(super) sha256: String,
}

/// A download-and-install request for a resolved catalog model pack.
///
/// Build with [`PullModelPackRequest::new`], optionally override the download
/// source chain with [`sources`](Self::sources) and attach cancel/pause
/// controls with [`cancel`](Self::cancel) / [`pause`](Self::pause), then run it
/// with [`execute`](Self::execute). Without an explicit source chain the request
/// uses the environment-configured chain; without controls it never cancels or
/// pauses. For the common no-control, environment-source case use the
/// [`pull_model_pack`] convenience wrapper.
pub struct PullModelPackRequest<'a> {
    resolved: &'a ResolvedCatalogPull,
    home: &'a Path,
    sources: Option<&'a [DownloadSource]>,
    execution_services: Option<&'a crate::NativeExecutionServices>,
    should_cancel: Option<Box<dyn Fn() -> bool + 'a>>,
    should_pause: Option<Box<dyn Fn() -> bool + 'a>>,
}

impl<'a> PullModelPackRequest<'a> {
    /// Start a request for `resolved`, installing under `home`.
    pub fn new(resolved: &'a ResolvedCatalogPull, home: &'a Path) -> Self {
        Self {
            resolved,
            home,
            sources: None,
            execution_services: None,
            should_cancel: None,
            should_pause: None,
        }
    }

    /// Attach the execution-service root whose resident runtime caches should
    /// be reclaimed when this install replaces an already-loaded pack.
    ///
    /// Standalone pack-management tools that cannot have resident native
    /// runtimes may omit this. Long-lived hosts must pass the same service
    /// root they use for offline and streaming execution.
    pub fn execution_services(
        mut self,
        execution_services: &'a crate::NativeExecutionServices,
    ) -> Self {
        self.execution_services = Some(execution_services);
        self
    }

    /// Override the download source chain. Defaults to the environment chain.
    pub fn sources(mut self, sources: &'a [DownloadSource]) -> Self {
        self.sources = Some(sources);
        self
    }

    /// Attach a cancellation predicate polled during the download.
    pub fn cancel(mut self, should_cancel: impl Fn() -> bool + 'a) -> Self {
        self.should_cancel = Some(Box::new(should_cancel));
        self
    }

    /// Attach a pause predicate polled during the download.
    pub fn pause(mut self, should_pause: impl Fn() -> bool + 'a) -> Self {
        self.should_pause = Some(Box::new(should_pause));
        self
    }

    /// Run the request, reporting progress to `progress`.
    pub fn execute(self, progress: impl FnMut(PullProgress)) -> Result<InstalledPack, PullError> {
        let PullModelPackRequest {
            resolved,
            home,
            sources,
            execution_services,
            should_cancel,
            should_pause,
        } = self;
        let mut client = HttpDownloadClient::new()?;
        let env_sources;
        let sources = match sources {
            Some(sources) => sources,
            None => {
                env_sources = download_source::source_chain_from_env();
                &env_sources
            }
        };
        // Each worker thread gets its own clone of `client` (a cheap,
        // `Arc`-backed connection pool -- see `HttpDownloadClient`'s doc
        // comment) rather than an independently constructed client, so
        // concurrent segment requests to the same host can share keep-alive
        // connections instead of each opening a fresh one.
        let worker_client = client.clone();
        let factory = move || -> Result<BoxedDownloadClient, PullError> {
            Ok(Box::new(worker_client.clone()))
        };
        let parallel = ParallelDownloadConfig {
            connections: pull_connections_from_env(),
            factory: &factory,
        };
        pull_model_pack_with_client_sources_and_cancel(
            resolved,
            home,
            &mut client,
            PullOptions::default(),
            sources,
            Some(parallel),
            execution_services,
            progress,
            || should_cancel.as_ref().is_some_and(|f| f()),
            || should_pause.as_ref().is_some_and(|f| f()),
        )
    }
}

/// Convenience wrapper over [`PullModelPackRequest`] using the environment
/// download source chain and no cancel/pause controls.
pub fn pull_model_pack(
    resolved: &ResolvedCatalogPull,
    home: impl AsRef<Path>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    PullModelPackRequest::new(resolved, home.as_ref()).execute(progress)
}

#[cfg(test)]
pub(super) fn pull_model_pack_with_client<C: DownloadClient>(
    resolved: &ResolvedCatalogPull,
    home: &Path,
    client: &mut C,
    options: PullOptions,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    pull_model_pack_with_client_and_cancel(
        resolved,
        home,
        client,
        options,
        progress,
        || false,
        || false,
    )
}

#[cfg(test)]
pub(super) fn pull_model_pack_with_client_and_cancel<C: DownloadClient>(
    resolved: &ResolvedCatalogPull,
    home: &Path,
    client: &mut C,
    options: PullOptions,
    progress: impl FnMut(PullProgress),
    should_cancel: impl Fn() -> bool,
    should_pause: impl Fn() -> bool,
) -> Result<InstalledPack, PullError> {
    pull_model_pack_with_client_sources_and_cancel(
        resolved,
        home,
        client,
        options,
        &[DownloadSource::Hf],
        None,
        None,
        progress,
        should_cancel,
        should_pause,
    )
}

/// Test-only entry point that exercises the concurrent chunked-download path
/// (`pull_model_pack_with_client_and_cancel` / the production
/// `PullModelPackRequest::execute` never pass `parallel: None` in production,
/// but tests need to opt in explicitly with a mock client factory).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn pull_model_pack_with_client_parallel<C: DownloadClient>(
    resolved: &ResolvedCatalogPull,
    home: &Path,
    client: &mut C,
    options: PullOptions,
    parallel: ParallelDownloadConfig,
    progress: impl FnMut(PullProgress),
    should_cancel: impl Fn() -> bool,
    should_pause: impl Fn() -> bool,
) -> Result<InstalledPack, PullError> {
    pull_model_pack_with_client_sources_and_cancel(
        resolved,
        home,
        client,
        options,
        &[DownloadSource::Hf],
        Some(parallel),
        None,
        progress,
        should_cancel,
        should_pause,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pull_model_pack_with_client_sources_and_cancel<C: DownloadClient>(
    resolved: &ResolvedCatalogPull,
    home: &Path,
    client: &mut C,
    options: PullOptions,
    sources: &[DownloadSource],
    parallel: Option<ParallelDownloadConfig>,
    execution_services: Option<&crate::NativeExecutionServices>,
    mut progress: impl FnMut(PullProgress),
    should_cancel: impl Fn() -> bool,
    should_pause: impl Fn() -> bool,
) -> Result<InstalledPack, PullError> {
    let base_target = PullTarget::from_resolved(resolved)?;
    let source_targets = source_targets(resolved, &base_target, sources)?;
    let paths = pull_paths(home, &base_target)?;
    ensure_storage_dir_within_root(home, &paths)?;
    let _lock = PullLock::acquire(&paths.lock_path)?;

    if installed_matches(&base_target, &paths)? {
        let pack = write_installed_record(&base_target, &paths)?;
        progress(PullProgress::UsingInstalled {
            path: pack.path.clone(),
        });
        return Ok(pack);
    }

    let last_index = source_targets.len().saturating_sub(1);
    for (index, target) in source_targets.iter().enumerate() {
        let result = download_with_retries(
            target,
            &paths,
            client,
            options.clone(),
            parallel.as_ref(),
            &mut progress,
            &should_cancel,
            &should_pause,
        )
        .and_then(|downloaded| {
            if should_cancel() {
                cleanup_partial(&paths);
                return Err(PullError::Canceled {
                    reference: target.pull.clone(),
                });
            }
            verify_partial_and_install(
                target,
                &paths,
                Some(downloaded),
                execution_services,
                &should_cancel,
                &mut progress,
            )
        });
        match result {
            Ok(pack) => return Ok(pack),
            Err(error) if index < last_index && is_source_fallback_error(&error) => {
                cleanup_partial(&paths);
            }
            Err(error) => return Err(error),
        }
    }
    Err(PullError::InvalidTarget {
        field: "sources",
        reason: "no usable download sources were available".to_string(),
    })
}

pub(super) fn source_targets(
    resolved: &ResolvedCatalogPull,
    base_target: &PullTarget,
    sources: &[DownloadSource],
) -> Result<Vec<PullTarget>, PullError> {
    let default_sources = [DownloadSource::Hf];
    let sources = if sources.is_empty() {
        default_sources.as_slice()
    } else {
        sources
    };
    let mut targets = Vec::new();
    for source in sources {
        let Some(url) = source.url_for(resolved) else {
            continue;
        };
        ensure_https_url(&url)?;
        // Use the resolved request chain, not a process-wide locale. Preserve
        // both the signed identity and the international fallback.
        if *source == DownloadSource::Weights
            && sources.first() == Some(&DownloadSource::ModelScope)
            && let Some(path) = url.strip_prefix(http::WEIGHTS_ENDPOINT)
            && path.starts_with("/OpenASR/")
        {
            targets.push(base_target.with_url(format!("{}{path}", http::CHINA_WEIGHTS_ENDPOINT)));
        }
        targets.push(base_target.with_url(url));
    }
    if targets.is_empty() {
        return Err(PullError::InvalidTarget {
            field: "sources",
            reason: "no usable download source URL was available for this catalog entry"
                .to_string(),
        });
    }
    Ok(targets)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn download_with_retries<C: DownloadClient>(
    target: &PullTarget,
    paths: &PullPaths,
    client: &mut C,
    options: PullOptions,
    parallel: Option<&ParallelDownloadConfig>,
    progress: &mut impl FnMut(PullProgress),
    should_cancel: &impl Fn() -> bool,
    should_pause: &impl Fn() -> bool,
) -> Result<DownloadedPartial, PullError> {
    let segment_bytes = options
        .parallel_segment_bytes_override
        .unwrap_or(DOWNLOAD_SEGMENT_BYTES);
    // Sticky within this call: once a probe (or a mid-download segment
    // response) shows the source ignores Range, don't keep re-probing on
    // every retry -- fall back to the single-stream path for the rest of
    // this pull attempt.
    let mut range_supported = true;
    let mut attempt = 0_usize;
    loop {
        if should_cancel() {
            cleanup_partial(paths);
            return Err(PullError::Canceled {
                reference: target.pull.clone(),
            });
        }
        if should_pause() {
            return Err(PullError::Paused {
                reference: target.pull.clone(),
            });
        }

        if range_supported
            && let Some(parallel) = parallel
            && parallel_download_eligible(target, parallel.connections, segment_bytes)
        {
            match download_parallel_attempt(
                target,
                paths,
                client,
                parallel,
                segment_bytes,
                &options,
                progress,
                should_cancel,
                should_pause,
            ) {
                Ok(ParallelAttemptOutcome::Completed(downloaded)) => return Ok(downloaded),
                Ok(ParallelAttemptOutcome::RangeNotSupported) => {
                    range_supported = false;
                    cleanup_partial(paths);
                    // Fall through to the single-stream path below for this
                    // same loop iteration -- no wasted attempt/backoff.
                }
                Err(error)
                    if attempt < DOWNLOAD_MAX_RETRIES && is_retryable_download_error(&error) =>
                {
                    attempt += 1;
                    sleep_backoff(&*options.time, attempt);
                    continue;
                }
                Err(error) => return Err(error),
            }
        }

        let resume_from = prepare_partial_for_resume(target, paths)?;
        if resume_from == target.size_bytes {
            let (_, sha256) = file_size_and_sha256(&paths.partial_path)?;
            return Ok(DownloadedPartial {
                bytes_done: resume_from,
                sha256,
            });
        }
        let needed = reserve_space_bytes(target.size_bytes.saturating_sub(resume_from));
        ensure_available_space(&paths.dir, needed, options.clone())?;
        let result = client
            .open(
                &target.url,
                (resume_from > 0).then(|| ByteRange::from_start(resume_from)),
            )
            .and_then(|response| {
                download_response(
                    target,
                    paths,
                    resume_from,
                    response,
                    &options,
                    progress,
                    should_cancel,
                    should_pause,
                )
            });
        match result {
            Ok(downloaded) => return Ok(downloaded),
            Err(error) if attempt < DOWNLOAD_MAX_RETRIES && is_retryable_download_error(&error) => {
                attempt += 1;
                sleep_backoff(&*options.time, attempt);
            }
            Err(error) => return Err(error),
        }
    }
}

pub(super) fn download_response(
    target: &PullTarget,
    paths: &PullPaths,
    resume_from: u64,
    response: DownloadResponse,
    options: &PullOptions,
    progress: &mut impl FnMut(PullProgress),
    should_cancel: &impl Fn() -> bool,
    should_pause: &impl Fn() -> bool,
) -> Result<DownloadedPartial, PullError> {
    let append = match (resume_from, response.status) {
        (0, 200 | 206) => false,
        (_, 206) => true,
        (_, 200) => false,
        (_, status) => {
            return Err(PullError::UnexpectedStatus {
                url: target.url.clone(),
                status,
            });
        }
    };
    if append && !resume_content_range_matches(target.size_bytes, &response, resume_from) {
        let _ = fs::remove_file(&paths.partial_path);
        let _ = fs::remove_file(&paths.partial_meta_path);
        return Err(PullError::RestartedPartial {
            url: target.url.clone(),
        });
    }
    let actual_resume = if append { resume_from } else { 0 };
    if resume_from > 0 && !append {
        cleanup_partial(paths);
    }
    if let Some(content_length) = response.content_length {
        let expected_body = target.size_bytes.saturating_sub(actual_resume);
        if content_length != expected_body {
            cleanup_partial(paths);
            return Err(PullError::SizeMismatch {
                path: paths.partial_path.clone(),
                expected: expected_body,
                actual: content_length,
            });
        }
    }

    let mut hasher = Sha256::new();
    if append {
        hash_existing_partial(&paths.partial_path, &mut hasher)?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&paths.partial_path)
        .map_err(|source| PullError::Io {
            path: paths.partial_path.clone(),
            source,
        })?;
    let mut bytes_done = actual_resume;
    write_partial_meta(
        &paths.partial_meta_path,
        &PartialMeta::for_target(target, response.etag.clone(), bytes_done),
    )?;
    progress(PullProgress::DownloadStarted {
        bytes_total: target.size_bytes,
        resume_from: actual_resume,
    });

    let mut reader = response.reader;
    let mut buffer = vec![0_u8; DOWNLOAD_BUFFER_BYTES];
    let mut next_meta_write = bytes_done.saturating_add(METADATA_WRITE_INTERVAL_BYTES);
    let mut low_speed = LowSpeedWindow::new(options);
    loop {
        if should_cancel() {
            cleanup_partial(paths);
            return Err(PullError::Canceled {
                reference: target.pull.clone(),
            });
        }
        if should_pause() {
            file.sync_all().map_err(|source| PullError::Io {
                path: paths.partial_path.clone(),
                source,
            })?;
            write_partial_meta(
                &paths.partial_meta_path,
                &PartialMeta::for_target(target, response.etag.clone(), bytes_done),
            )?;
            return Err(PullError::Paused {
                reference: target.pull.clone(),
            });
        }
        let read = reader
            .read(&mut buffer)
            .map_err(|source| map_download_read_error(&target.url, &paths.partial_path, source))?;
        if read == 0 {
            break;
        }
        file.write_all(&buffer[..read])
            .map_err(|source| PullError::Io {
                path: paths.partial_path.clone(),
                source,
            })?;
        hasher.update(&buffer[..read]);
        bytes_done = bytes_done.saturating_add(read as u64);
        progress(PullProgress::Downloading {
            bytes_done,
            bytes_total: target.size_bytes,
        });
        low_speed.observe(&target.url, target.size_bytes, bytes_done, read as u64)?;
        if bytes_done >= next_meta_write {
            write_partial_meta(
                &paths.partial_meta_path,
                &PartialMeta::for_target(target, response.etag.clone(), bytes_done),
            )?;
            next_meta_write = bytes_done.saturating_add(METADATA_WRITE_INTERVAL_BYTES);
        }
    }
    file.sync_all().map_err(|source| PullError::Io {
        path: paths.partial_path.clone(),
        source,
    })?;

    let digest = hex::encode(hasher.finalize());
    write_partial_meta(
        &paths.partial_meta_path,
        &PartialMeta::for_target(target, response.etag, bytes_done),
    )?;
    Ok(DownloadedPartial {
        bytes_done,
        sha256: digest,
    })
}

pub(super) fn cleanup_partial(paths: &PullPaths) {
    let _ = fs::remove_file(&paths.partial_path);
    let _ = fs::remove_file(&paths.partial_meta_path);
    let _ = fs::remove_file(&paths.partial_segments_meta_path);
}

pub(super) fn prepare_partial_for_resume(
    target: &PullTarget,
    paths: &PullPaths,
) -> Result<u64, PullError> {
    if !paths.partial_path.exists() {
        return Ok(0);
    }
    let Ok(contents) = fs::read_to_string(&paths.partial_meta_path) else {
        let _ = fs::remove_file(&paths.partial_path);
        return Ok(0);
    };
    let meta: PartialMeta =
        serde_json::from_str(&contents).map_err(|source| PullError::ParseMeta {
            path: paths.partial_meta_path.clone(),
            source,
        })?;
    let partial_len = fs::metadata(&paths.partial_path)
        .map_err(|source| PullError::Io {
            path: paths.partial_path.clone(),
            source,
        })?
        .len();
    if !meta.matches_target(target)
        || meta.bytes_done != partial_len
        || partial_len > target.size_bytes
    {
        let _ = fs::remove_file(&paths.partial_path);
        let _ = fs::remove_file(&paths.partial_meta_path);
        return Ok(0);
    }
    Ok(partial_len)
}

pub(super) fn hash_existing_partial(path: &Path, hasher: &mut Sha256) -> Result<(), PullError> {
    let mut file = File::open(path).map_err(|source| PullError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    hash_file_range(&mut file, hasher, None)
        .map(|_| ())
        .map_err(|source| PullError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(())
}

pub(super) fn write_partial_meta(path: &Path, meta: &PartialMeta) -> Result<(), PullError> {
    let json = serde_json::to_string_pretty(meta).map_err(|source| PullError::SerializeMeta {
        path: path.to_path_buf(),
        source,
    })?;
    write_json_atomic(path, &format!("{json}\n"))
}

impl PartialMeta {
    pub(super) fn for_target(target: &PullTarget, etag: Option<String>, bytes_done: u64) -> Self {
        Self {
            model_id: target.model_id.clone(),
            quant: target.quant.clone(),
            filename: target.filename.clone(),
            url: target.url.clone(),
            hf_revision: target.hf_revision.clone(),
            sha256: target.sha256.clone(),
            size_bytes: target.size_bytes,
            etag,
            bytes_done,
            updated_at_unix_seconds: unix_seconds_now(),
        }
    }

    /// Partial identity is the content identity (pack + revision + digest),
    /// never the transport URL: mirror sources serve the same bytes under
    /// different hosts, and the source order can change between runs (locale,
    /// pinned source), so matching on URL would throw away resumable bytes.
    /// Content integrity is still enforced by the final sha256 verification.
    fn matches_target(&self, target: &PullTarget) -> bool {
        self.model_id == target.model_id
            && self.quant == target.quant
            && self.filename == target.filename
            && self.hf_revision == target.hf_revision
            && self.sha256 == target.sha256
            && self.size_bytes == target.size_bytes
    }
}
