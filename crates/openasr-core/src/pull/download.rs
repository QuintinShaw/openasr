use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    PullError, PullProgress,
    download_policy::{
        DOWNLOAD_MAX_RETRIES, LowSpeedWindow, METADATA_WRITE_INTERVAL_BYTES, PullOptions,
        is_retryable_download_error, sleep_backoff,
    },
    file_size_and_sha256,
    http_download::{
        ByteRange, DOWNLOAD_BUFFER_BYTES, DownloadClient, DownloadResponse,
        map_download_read_error, resume_content_range_matches,
    },
    parallel_download::{
        DOWNLOAD_SEGMENT_BYTES, ParallelAttemptOutcome, ParallelDownloadConfig,
        download_parallel_attempt, parallel_download_eligible,
    },
    storage::{
        PullPaths, PullTarget, ensure_available_space, hash_file_range, reserve_space_bytes,
        unix_seconds_now, write_json_atomic,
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

#[derive(Debug, Default)]
pub(super) struct ResumeState {
    pub(super) bytes_done: u64,
    etag: Option<String>,
}

/// Transfer into a staging file. Callers own verification and publication.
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
    // If a transfer failed while cancellation was requested, stop here with
    // the concrete failure instead of replacing it on the next iteration.
    let can_retry = |attempt, error: &PullError| {
        if attempt >= DOWNLOAD_MAX_RETRIES || !is_retryable_download_error(error) {
            return false;
        }
        if should_cancel() {
            cleanup_partial(paths);
            return false;
        }
        true
    };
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
                Err(error) if can_retry(attempt, &error) => {
                    attempt += 1;
                    sleep_backoff(&*options.time, attempt);
                    continue;
                }
                Err(error) => return Err(error),
            }
        }

        let mut resume = prepare_partial_for_resume(target, paths)?;
        if resume.bytes_done == target.size_bytes {
            let (bytes_done, sha256) = file_size_and_sha256(&paths.partial_path)?;
            if bytes_done == target.size_bytes && sha256.eq_ignore_ascii_case(&target.sha256) {
                return Ok(DownloadedPartial { bytes_done, sha256 });
            }
            // A complete-length partial is not necessarily the signed object.
            // A fresh request can repair it without issuing an unsatisfiable range.
            cleanup_partial(paths);
            resume = ResumeState::default();
        }
        let needed = reserve_space_bytes(target.size_bytes.saturating_sub(resume.bytes_done));
        ensure_available_space(&paths.dir, needed, options.clone())?;
        let result = client
            .open(
                &target.url,
                (resume.bytes_done > 0).then(|| ByteRange::from_start(resume.bytes_done)),
            )
            .and_then(|response| {
                download_response(
                    target,
                    paths,
                    resume,
                    response,
                    &options,
                    progress,
                    should_cancel,
                    should_pause,
                )
            });
        match result {
            Ok(downloaded) => return Ok(downloaded),
            Err(error) if can_retry(attempt, &error) => {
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
    resume: ResumeState,
    response: DownloadResponse,
    options: &PullOptions,
    progress: &mut impl FnMut(PullProgress),
    should_cancel: &impl Fn() -> bool,
    should_pause: &impl Fn() -> bool,
) -> Result<DownloadedPartial, PullError> {
    let resume_from = resume.bytes_done;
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
    let etag_changed = matches!(
        (resume.etag.as_deref(), response.etag.as_deref()),
        (Some(expected), Some(actual)) if expected != actual
    );
    if append
        && (etag_changed
            || !resume_content_range_matches(target.size_bytes, &response, resume_from))
    {
        cleanup_partial(paths);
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
    // A range response without an ETag cannot supersede a known validator.
    let etag = if append {
        response.etag.or(resume.etag)
    } else {
        response.etag
    };
    let mut bytes_done = actual_resume;
    write_partial_meta(
        &paths.partial_meta_path,
        &PartialMeta::for_target(target, etag.clone(), bytes_done),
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
            drop(file);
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
                &PartialMeta::for_target(target, etag.clone(), bytes_done),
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
                &PartialMeta::for_target(target, etag.clone(), bytes_done),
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
        &PartialMeta::for_target(target, etag, bytes_done),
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
) -> Result<ResumeState, PullError> {
    if let Some(resume) = read_partial_resume(target, paths)? {
        return Ok(resume);
    }
    cleanup_partial(paths);
    Ok(ResumeState::default())
}

/// Inspect resumable single-stream data without modifying it (also used in
/// backend download estimates).
pub(super) fn read_partial_resume(
    target: &PullTarget,
    paths: &PullPaths,
) -> Result<Option<ResumeState>, PullError> {
    // A parallel transfer preallocates the file; its length is not a prefix.
    if paths.partial_segments_meta_path.exists() {
        return Ok(None);
    }
    let Ok(contents) = fs::read_to_string(&paths.partial_meta_path) else {
        return Ok(None);
    };
    let Ok(meta) = serde_json::from_str::<PartialMeta>(&contents) else {
        return Ok(None);
    };
    if !meta.matches_target(target) {
        return Ok(None);
    }
    let metadata = match fs::metadata(&paths.partial_path) {
        Ok(metadata) => metadata,
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(PullError::Io {
                path: paths.partial_path.clone(),
                source,
            });
        }
    };
    if !metadata.is_file() || metadata.len() > target.size_bytes {
        return Ok(None);
    }
    // A process can die between metadata checkpoints. Rehash the actual
    // prefix, not the advisory bytes_done recorded in the last checkpoint.
    Ok(Some(ResumeState {
        bytes_done: metadata.len(),
        etag: meta.etag,
    }))
}

fn hash_existing_partial(path: &Path, hasher: &mut Sha256) -> Result<(), PullError> {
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
