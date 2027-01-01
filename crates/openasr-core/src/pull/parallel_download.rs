use std::{
    collections::VecDeque,
    fs::{self, OpenOptions},
    io,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use super::{
    PullError, PullProgress,
    download::{DownloadedPartial, cleanup_partial},
    download_policy::{PullOptions, SegmentLowSpeedWindow, SegmentThroughputReference},
    file_size_and_sha256,
    http_download::{ByteRange, DownloadClient},
    segment_worker::{
        SEGMENT_MAX_RETRIES, SegmentEvent, SegmentWriteOutcome, run_segment_worker,
        write_segment_body,
    },
    storage::{
        PullPaths, PullTarget, ensure_available_space, reserve_space_bytes, unix_seconds_now,
        write_json_atomic,
    },
};

/// Fixed segment size for concurrent chunked downloads. 8 MiB keeps
/// per-segment overhead modest while making typical OpenASR packs (tens of
/// MB) eligible for the default 4 connections (`parallel_download_eligible`
/// requires `size >= 2 * segment`). Previously 64 MiB, which left common
/// small packs on a single stream. Changing this must bump
/// `PARALLEL_META_FORMAT`.
pub(super) const DOWNLOAD_SEGMENT_BYTES: u64 = 8 * 1024 * 1024;

/// Default number of concurrent Range connections for chunked downloads.
const DEFAULT_PULL_CONNECTIONS: usize = 4;

/// Hard upper clamp on `OPENASR_PULL_CONNECTIONS` so a misconfigured
/// environment can't open an unbounded number of sockets against a download
/// source.
const MAX_PULL_CONNECTIONS: usize = 8;

/// Environment override for the concurrent chunked-download connection
/// count; clamped to `[1, MAX_PULL_CONNECTIONS]`. Setting it to `1` disables
/// concurrent chunking entirely (the single-stream path is always used when
/// `connections <= 1`), which doubles as the escape hatch for a source that
/// misbehaves under concurrent Range requests.
const PULL_CONNECTIONS_ENV_VAR: &str = "OPENASR_PULL_CONNECTIONS";

/// Discriminator stamped into the segmented-download partial-meta file so a
/// resume never misreads a legacy (pre-chunking) `PartialMeta` -- or a future
/// incompatible format -- as a valid segment bitmap. Bumping the segment size
/// or the bitmap's shape must also bump this string.
pub(super) const PARALLEL_META_FORMAT: &str = "segmented-v2";

/// A `DownloadClient` boxed for use across worker threads: each concurrent
/// segment worker owns one, produced fresh by a `ParallelDownloadConfig`
/// factory (see its doc comment for why -- `DownloadClient::open` takes
/// `&mut self`, so a single client instance can't be shared between threads).
pub(super) type BoxedDownloadClient = Box<dyn DownloadClient + Send>;

/// Concurrency knobs for the chunked-download path, threaded through from
/// `PullModelPackRequest::execute` (production, env-configured) or
/// constructed directly by tests. Absent (`None`) anywhere upstream simply
/// means "never chunk" -- the single-stream path is unconditionally correct
/// and is what every caller falls back to.
pub(super) struct ParallelDownloadConfig<'a> {
    /// Upper bound on simultaneous Range connections; the actual worker
    /// count is `min(connections, remaining segment count)`.
    pub(super) connections: usize,
    /// Produces one fresh, independently usable `DownloadClient` per worker
    /// thread. For `HttpDownloadClient` this clones the underlying
    /// `reqwest::blocking::Client`, which is an `Arc`-backed connection pool
    /// designed to be shared across threads -- so cloning it (rather than
    /// building a brand new pool per worker) lets concurrent segment
    /// requests to the same host reuse keep-alive connections.
    pub(super) factory: &'a dyn Fn() -> Result<BoxedDownloadClient, PullError>,
}

/// The env override for the chunked-download connection count, clamped to
/// `[1, MAX_PULL_CONNECTIONS]`. `connections <= 1` makes the download
/// unconditionally single-stream (see `parallel_download_eligible`).
pub(super) fn pull_connections_from_env() -> usize {
    std::env::var(PULL_CONNECTIONS_ENV_VAR)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|connections| *connections > 0)
        .unwrap_or(DEFAULT_PULL_CONNECTIONS)
        .min(MAX_PULL_CONNECTIONS)
}

/// A pack only benefits from chunking once it splits into at least 2
/// segments -- otherwise a single Range request already reads the whole
/// body, and going concurrent would only add a wasted probe request.
pub(super) fn parallel_download_eligible(
    target: &PullTarget,
    connections: usize,
    segment_bytes: u64,
) -> bool {
    connections > 1 && target.size_bytes >= segment_bytes.saturating_mul(2)
}

pub(super) fn segment_count(size_bytes: u64, segment_bytes: u64) -> usize {
    size_bytes.div_ceil(segment_bytes) as usize
}

/// The inclusive `[start, end]` byte range for segment `index`, clamped to
/// `size_bytes` for the final (possibly short) segment.
pub(super) fn segment_range(index: usize, size_bytes: u64, segment_bytes: u64) -> (u64, u64) {
    let start = index as u64 * segment_bytes;
    let end = start
        .saturating_add(segment_bytes)
        .saturating_sub(1)
        .min(size_bytes.saturating_sub(1));
    (start, end)
}

/// Per-segment completion bitmap for a chunked download, persisted next to
/// the (preallocated, full-size) `.partial` file as a distinct file from the
/// single-stream `PartialMeta` -- see `PullPaths::partial_segments_meta_path`.
///
/// Deliberately carries **no per-segment hash**: segments can complete out of
/// order across worker threads, so an incrementally-advancing hash cursor
/// (like the single-stream path's inline `Sha256`) would need to buffer or
/// stall on out-of-order bytes to hash them in file order, which defeats the
/// point of concurrency. Instead, integrity is checked once, the same way an
/// already-fully-resumed single-stream download is
/// (`download_with_retries`' complete-partial shortcut):
/// after every segment is marked done, `download_parallel_attempt` rereads
/// the whole file and compares its sha256 against the catalog-pinned digest
/// in `verify_partial_and_install`, exactly like every other pull path. The
/// cost is one extra full-file sequential read, which is fast relative to
/// network transfer (see the PR description for measured overhead).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct SegmentedPartialMeta {
    /// Discriminator against the single-stream `PartialMeta` format and
    /// against any future incompatible bitmap shape; see
    /// `PARALLEL_META_FORMAT`.
    pub(super) format: String,
    pub(super) model_id: String,
    pub(super) quant: String,
    pub(super) filename: String,
    pub(super) hf_revision: String,
    pub(super) sha256: String,
    pub(super) size_bytes: u64,
    /// The fixed segment size this bitmap was built against. A resume whose
    /// current `DOWNLOAD_SEGMENT_BYTES` no longer matches is invalidated
    /// (see `load_segmented_meta`) rather than reinterpreted, since segment
    /// boundaries -- and therefore bitmap indices -- would no longer align.
    pub(super) segment_bytes: u64,
    /// The ETag every segment's response is checked against
    /// (`fetch_segment_once`); `None` when the source sent no ETag at all,
    /// in which case cross-segment consistency can't be checked and the
    /// final sha256 comparison is the only integrity gate, as for a
    /// single-stream response without an ETag.
    pub(super) etag: Option<String>,
    pub(super) segments_done: Vec<bool>,
    pub(super) updated_at_unix_seconds: u64,
}

impl SegmentedPartialMeta {
    fn new(
        target: &PullTarget,
        segment_bytes: u64,
        etag: Option<String>,
        total_segments: usize,
    ) -> Self {
        Self {
            format: PARALLEL_META_FORMAT.to_string(),
            model_id: target.model_id.clone(),
            quant: target.quant.clone(),
            filename: target.filename.clone(),
            hf_revision: target.hf_revision.clone(),
            sha256: target.sha256.clone(),
            size_bytes: target.size_bytes,
            segment_bytes,
            etag,
            segments_done: vec![false; total_segments],
            updated_at_unix_seconds: unix_seconds_now(),
        }
    }

    /// Same content-identity comparison as `PartialMeta::matches_target` --
    /// see its doc comment for why the transport URL is intentionally
    /// excluded (mirrors serve the same bytes under different hosts).
    fn matches_target(&self, target: &PullTarget) -> bool {
        self.format == PARALLEL_META_FORMAT
            && self.model_id == target.model_id
            && self.quant == target.quant
            && self.filename == target.filename
            && self.hf_revision == target.hf_revision
            && self.sha256 == target.sha256
            && self.size_bytes == target.size_bytes
    }

    fn bytes_done(&self, size_bytes: u64, segment_bytes: u64) -> u64 {
        self.segments_done
            .iter()
            .enumerate()
            .filter(|(_, done)| **done)
            .map(|(index, _)| {
                let (start, end) = segment_range(index, size_bytes, segment_bytes);
                end - start + 1
            })
            .sum()
    }
}

pub(super) fn write_partial_segments_meta(
    path: &Path,
    meta: &SegmentedPartialMeta,
) -> Result<(), PullError> {
    let json = serde_json::to_string_pretty(meta).map_err(|source| PullError::SerializeMeta {
        path: path.to_path_buf(),
        source,
    })?;
    write_json_atomic(path, &format!("{json}\n"))
}

/// Load a usable segment bitmap for `target`/`segment_bytes`, or start fresh.
///
/// Backward/forward compatibility choice: a bitmap is reused only if it
/// parses as the current `SegmentedPartialMeta` shape, matches the target's
/// content identity, was built with the *same* `segment_bytes`, has exactly
/// `total_segments` entries, and the on-disk `.partial` file is already at
/// full size (this path always preallocates to `size_bytes` up front, so
/// anything else means the file predates this feature or is otherwise
/// inconsistent). Anything else -- including a legacy single-stream
/// `.partial` left by a version of OpenASR before chunked downloads existed
/// -- is **not** reinterpreted: its bytes were never segment-aligned, so
/// `cleanup_partial` wipes both partial files and the download restarts from
/// segment 0. This trades a possible redundant re-download of an
/// in-progress legacy partial for never having to guess at a foreign file's
/// layout.
fn load_segmented_meta(
    target: &PullTarget,
    paths: &PullPaths,
    segment_bytes: u64,
    total_segments: usize,
) -> Result<SegmentedPartialMeta, PullError> {
    let partial_len = fs::metadata(&paths.partial_path)
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let parsed = if paths.partial_path.exists() {
        fs::read_to_string(&paths.partial_segments_meta_path)
            .ok()
            .and_then(|contents| serde_json::from_str::<SegmentedPartialMeta>(&contents).ok())
    } else {
        None
    };
    if let Some(meta) = parsed
        && meta.matches_target(target)
        && meta.segment_bytes == segment_bytes
        && meta.segments_done.len() == total_segments
        && partial_len == target.size_bytes
    {
        return Ok(meta);
    }
    cleanup_partial(paths);
    Ok(SegmentedPartialMeta::new(
        target,
        segment_bytes,
        None,
        total_segments,
    ))
}

/// Outcome of one concurrent chunked-download attempt.
#[derive(Debug)]
pub(super) enum ParallelAttemptOutcome {
    /// Every segment verified complete; the caller feeds this straight into
    /// `verify_partial_and_install` exactly like the single-stream path.
    Completed(DownloadedPartial),
    /// The probe request got a `200` instead of `206`: the source is
    /// ignoring the `Range` header entirely. Concurrent chunking cannot work
    /// against this URL (writing a `200`'s from-byte-0 body into a
    /// mid-file segment window would corrupt the file), so the caller wipes
    /// the preallocated partial state and falls back to the existing
    /// single-stream path, which already handles a `200` response correctly.
    RangeNotSupported,
}

/// Run one attempt of the concurrent chunked-download path for `target`.
///
/// Sequence: reuse or initialize the segment bitmap: `load_segmented_meta`
/// -> if every segment is already done, skip the network entirely and
/// re-verify the file (same shortcut `download_with_retries` uses for a
/// fully-resumed single-stream download) -> otherwise probe the first
/// missing segment synchronously (confirms Range support and establishes the
/// reference ETag before any concurrency starts) -> spawn up to
/// `parallel.connections` worker threads pulling remaining segment indices
/// off a shared queue, each writing directly into its slice of the
/// preallocated file at the matching offset -> aggregate progress and
/// segment-done events over an `mpsc` channel on this (the caller's) thread,
/// which is also the only thread that polls `should_cancel`/`should_pause`
/// (matching how the single-stream path already confines those predicates to
/// one thread) -> once all workers finish, fsync and reread the whole file's
/// sha256 for the final integrity gate.
#[allow(clippy::too_many_arguments)]
pub(super) fn download_parallel_attempt<C: DownloadClient + ?Sized>(
    target: &PullTarget,
    paths: &PullPaths,
    probe_client: &mut C,
    parallel: &ParallelDownloadConfig,
    segment_bytes: u64,
    options: &PullOptions,
    progress: &mut impl FnMut(PullProgress),
    should_cancel: &impl Fn() -> bool,
    should_pause: &impl Fn() -> bool,
) -> Result<ParallelAttemptOutcome, PullError> {
    let total_segments = segment_count(target.size_bytes, segment_bytes);
    let mut meta = load_segmented_meta(target, paths, segment_bytes, total_segments)?;

    let missing: Vec<usize> = meta
        .segments_done
        .iter()
        .enumerate()
        .filter(|(_, done)| !**done)
        .map(|(index, _)| index)
        .collect();

    if missing.is_empty() {
        // A prior run already fetched every segment; this attempt only verifies.
        // Signal `Verifying` before the full-file hash for the same reason as the
        // completion paths below.
        progress(PullProgress::Verifying {
            bytes_done: target.size_bytes,
        });
        let (actual_size, sha256) = file_size_and_sha256(&paths.partial_path)?;
        return Ok(ParallelAttemptOutcome::Completed(DownloadedPartial {
            bytes_done: actual_size,
            sha256,
        }));
    }

    let resume_from = meta.bytes_done(target.size_bytes, segment_bytes);
    progress(PullProgress::DownloadStarted {
        bytes_total: target.size_bytes,
        resume_from,
    });

    ensure_available_space(
        &paths.dir,
        reserve_space_bytes((missing.len() as u64).saturating_mul(segment_bytes)),
        options.clone(),
    )?;

    // Shared low-speed guard state for this attempt, used by both the probe
    // (below) and every worker spawned later: one session-wide throughput
    // reference (see `SegmentThroughputReference`), one low-speed abandon
    // counter per segment index (a segment can be requeued and picked up by
    // a *different* worker than the one that abandoned it, so this can't
    // live in any single worker's local state), and one cooldown timestamp
    // per segment index (see `SEGMENT_LOW_SPEED_COOLDOWN`).
    let throughput_reference = Arc::new(SegmentThroughputReference::new());
    let low_speed_abandon_counts: Arc<Vec<AtomicUsize>> =
        Arc::new((0..total_segments).map(|_| AtomicUsize::new(0)).collect());
    let low_speed_cooldowns: Arc<Vec<Mutex<Option<Instant>>>> =
        Arc::new((0..total_segments).map(|_| Mutex::new(None)).collect());

    // Probe the first still-missing segment with a real, bounded Range
    // request before committing to concurrency. A single request both (a)
    // confirms the source honors Range (206) rather than ignoring it (200 --
    // handled by the caller falling back to the single-stream path) and (b)
    // establishes the reference ETag every other segment's response is
    // checked against, so this is not a wasted request: its bytes become the
    // probed segment's real data below.
    let probe_index = missing[0];
    let (probe_start, probe_end) = segment_range(probe_index, target.size_bytes, segment_bytes);
    let probe_response = probe_client.open(
        &target.url,
        Some(ByteRange::bounded(probe_start, probe_end)),
    )?;
    if probe_response.status == 200 {
        return Ok(ParallelAttemptOutcome::RangeNotSupported);
    }
    if probe_response.status != 206 {
        return Err(PullError::UnexpectedStatus {
            url: target.url.clone(),
            status: probe_response.status,
        });
    }
    if let Some(reference) = meta.etag.as_deref()
        && let Some(probe_etag) = probe_response.etag.as_deref()
        && reference != probe_etag
    {
        // A prior run's reference ETag no longer matches: the object behind
        // this URL changed since the segment bitmap was last written. Wipe
        // the whole partial state (bytes from two versions of the file can't
        // be selectively resumed) so the retry in `download_with_retries`
        // restarts clean from segment 0 with a fresh reference ETag.
        cleanup_partial(paths);
        return Err(PullError::EtagChanged {
            url: target.url.clone(),
        });
    }
    let reference_etag = meta.etag.clone().or_else(|| probe_response.etag.clone());
    meta.etag = reference_etag.clone();

    {
        // `truncate(false)`: a resumed download's `.partial` already holds
        // previously-written segment bytes at their correct offsets (see
        // `load_segmented_meta`) that must survive this open -- only a fresh
        // download hits `create(true)` for real, and `set_len` below is what
        // establishes the full preallocated size either way.
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&paths.partial_path)
            .map_err(|source| PullError::Io {
                path: paths.partial_path.clone(),
                source,
            })?;
        file.set_len(target.size_bytes)
            .map_err(|source| PullError::Io {
                path: paths.partial_path.clone(),
                source,
            })?;
    }
    write_partial_segments_meta(&paths.partial_segments_meta_path, &meta)?;

    let mut bytes_done = resume_from;
    {
        let mut file = OpenOptions::new()
            .write(true)
            .open(&paths.partial_path)
            .map_err(|source| PullError::Io {
                path: paths.partial_path.clone(),
                source,
            })?;
        // The probe segment downloads synchronously on this orchestrating
        // thread, before any worker thread exists to poll the controls, so it
        // must honor cancel/pause itself -- otherwise a cancel issued while the
        // probe is in flight would not take effect until the whole (up to
        // 64 MiB) probe segment finished, stranding the pull in `Downloading`
        // for seconds. `write_segment_body` stops early on the predicate above,
        // leaving a short segment, so these checks must come before the
        // size-mismatch check below (an intentional stop is not a mismatch).
        //
        // The probe also carries its own low-speed guard: it runs before any
        // worker exists and can just as easily land on a degraded connection
        // as a worker-fetched segment can. Unlike the worker path there's no
        // shared queue to requeue into here (there's exactly one prober), so
        // a low-speed trip just re-opens a fresh request for the same range
        // and retries in place, bounded by the same `SEGMENT_MAX_RETRIES` cap
        // every other segment failure mode uses -- past that cap, evaluation
        // is disabled and the probe simply finishes on its current
        // connection (see `SegmentLowSpeedWindow::disabled`), never a hard
        // failure.
        let mut probe_reader = probe_response.reader;
        let mut probe_abandon_count = 0_usize;
        let probe_cooldown = &low_speed_cooldowns[probe_index];
        let written = loop {
            let disabled = probe_abandon_count >= SEGMENT_MAX_RETRIES;
            let mut low_speed = SegmentLowSpeedWindow::new(
                options,
                &throughput_reference,
                probe_cooldown,
                disabled,
            );
            let outcome = write_segment_body(
                &mut file,
                &paths.partial_path,
                probe_start,
                probe_end,
                probe_reader,
                |delta| {
                    bytes_done = bytes_done.saturating_add(delta);
                    progress(PullProgress::Downloading {
                        bytes_done,
                        bytes_total: target.size_bytes,
                    });
                },
                &|| should_cancel() || should_pause(),
                &mut low_speed,
            )?;
            match outcome {
                SegmentWriteOutcome::Completed(written) => break written,
                SegmentWriteOutcome::AbortedByControl => {
                    if should_cancel() {
                        cleanup_partial(paths);
                        return Err(PullError::Canceled {
                            reference: target.pull.clone(),
                        });
                    }
                    // Keep the partial file and segment bitmap (segment not
                    // marked done) so a later resume re-probes and refetches
                    // this segment cleanly, exactly like a pause caught by
                    // the worker loop below.
                    return Err(PullError::Paused {
                        reference: target.pull.clone(),
                    });
                }
                SegmentWriteOutcome::LowSpeed(partial_written) => {
                    // Roll back the progress already reported for this
                    // abandoned attempt so bytes_done never double-counts
                    // once the retry below re-downloads the same range from
                    // scratch.
                    bytes_done = bytes_done.saturating_sub(partial_written);
                    progress(PullProgress::Downloading {
                        bytes_done,
                        bytes_total: target.size_bytes,
                    });
                    probe_abandon_count += 1;
                    if probe_abandon_count == SEGMENT_MAX_RETRIES {
                        eprintln!(
                            "openasr: warning: probe segment [{probe_start}-{probe_end}] for \
                             '{}' stayed a relative low-speed outlier after {probe_abandon_count} \
                             reconnect attempts; accepting it on its current connection",
                            target.url
                        );
                    }
                    let retry_response = probe_client.open(
                        &target.url,
                        Some(ByteRange::bounded(probe_start, probe_end)),
                    )?;
                    if retry_response.status != 206 {
                        return Err(PullError::UnexpectedStatus {
                            url: target.url.clone(),
                            status: retry_response.status,
                        });
                    }
                    probe_reader = retry_response.reader;
                }
            }
        };
        let expected = probe_end - probe_start + 1;
        if written != expected {
            cleanup_partial(paths);
            return Err(PullError::SegmentSizeMismatch {
                path: paths.partial_path.clone(),
                start: probe_start,
                end: probe_end,
                expected,
                actual: written,
            });
        }
    }
    meta.segments_done[probe_index] = true;
    write_partial_segments_meta(&paths.partial_segments_meta_path, &meta)?;

    let remaining: VecDeque<usize> = missing
        .into_iter()
        .filter(|index| *index != probe_index)
        .collect();
    if remaining.is_empty() {
        // Only the probe segment was missing and it just finished: the download
        // is complete. Same rationale as the main-loop completion below -- signal
        // `Verifying` before the full-file hash so the UI leaves the download
        // phase rather than freezing at 100%.
        progress(PullProgress::Verifying {
            bytes_done: target.size_bytes,
        });
        sync_partial_file(&paths.partial_path)?;
        let (actual_size, sha256) = file_size_and_sha256(&paths.partial_path)?;
        let _ = fs::remove_file(&paths.partial_segments_meta_path);
        return Ok(ParallelAttemptOutcome::Completed(DownloadedPartial {
            bytes_done: actual_size,
            sha256,
        }));
    }

    let remaining_count = remaining.len();
    let queue = Arc::new(Mutex::new(remaining));
    let abort = Arc::new(AtomicBool::new(false));
    let (sender, receiver) = mpsc::channel::<SegmentEvent>();
    // No lock needed yet: no worker thread exists before the spawn loop
    // below, so `remaining_count` (captured before `remaining` moved into
    // the mutex) is exact, not just a snapshot.
    let worker_count = parallel.connections.min(remaining_count).max(1);
    let size_bytes = target.size_bytes;
    // A factory failure must not leave earlier workers writing after return.
    let clients = (0..worker_count)
        .map(|_| (parallel.factory)())
        .collect::<Result<Vec<_>, _>>()?;
    let mut handles = Vec::with_capacity(worker_count);
    for worker_client in clients {
        let worker_queue = queue.clone();
        let worker_abort = abort.clone();
        let worker_sender = sender.clone();
        let worker_path = paths.partial_path.clone();
        let worker_url = target.url.clone();
        let worker_reference_etag = reference_etag.clone();
        let worker_options = options.clone();
        let worker_low_speed_abandon_counts = low_speed_abandon_counts.clone();
        let worker_throughput_reference = throughput_reference.clone();
        let worker_low_speed_cooldowns = low_speed_cooldowns.clone();
        handles.push(std::thread::spawn(move || {
            run_segment_worker(
                worker_client,
                worker_queue,
                worker_abort,
                worker_sender,
                worker_path,
                worker_url,
                size_bytes,
                segment_bytes,
                worker_reference_etag,
                worker_options,
                worker_low_speed_abandon_counts,
                worker_throughput_reference,
                worker_low_speed_cooldowns,
            );
        }));
    }
    drop(sender);

    let mut first_error: Option<PullError> = None;
    let mut control = None;
    let mut discard_partial = false;
    loop {
        match receiver.recv_timeout(Duration::from_millis(100)) {
            Ok(SegmentEvent::Progress(delta)) => {
                bytes_done = bytes_done.saturating_add(delta);
                progress(PullProgress::Downloading {
                    bytes_done,
                    bytes_total: target.size_bytes,
                });
            }
            Ok(SegmentEvent::ProgressRollback(delta)) => {
                // A worker abandoned a low-speed attempt after already
                // reporting some of its bytes via `Progress` above; undo
                // that now so the retry (which re-downloads the same range
                // from scratch) doesn't double-count them.
                bytes_done = bytes_done.saturating_sub(delta);
                progress(PullProgress::Downloading {
                    bytes_done,
                    bytes_total: target.size_bytes,
                });
            }
            Ok(SegmentEvent::Done(index)) => {
                meta.segments_done[index] = true;
                if let Err(error) =
                    write_partial_segments_meta(&paths.partial_segments_meta_path, &meta)
                {
                    first_error.get_or_insert(error);
                    abort.store(true, Ordering::SeqCst);
                }
            }
            Ok(SegmentEvent::Failed(error)) => {
                // No segment is resumable across an object swap.
                discard_partial |= matches!(error, PullError::EtagChanged { .. });
                first_error.get_or_insert(error);
                abort.store(true, Ordering::SeqCst);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if control.is_none() {
            if should_cancel() {
                discard_partial = true;
                control = Some(PullError::Canceled {
                    reference: target.pull.clone(),
                });
            } else if should_pause() {
                control = Some(PullError::Paused {
                    reference: target.pull.clone(),
                });
            }
            if control.is_some() {
                abort.store(true, Ordering::SeqCst);
            }
        }
    }
    for handle in handles {
        if handle.join().is_err() {
            first_error.get_or_insert_with(|| PullError::Io {
                path: paths.partial_path.clone(),
                source: io::Error::other("segment worker panicked"),
            });
        }
    }

    // Drain all writers before cleanup. Cancellation still discards the file,
    // but never replaces a real failure reported by an in-flight worker.
    if discard_partial {
        cleanup_partial(paths);
    }
    if let Some(error) = first_error.or(control) {
        return Err(error);
    }
    if meta.segments_done.iter().any(|done| !done) {
        // Unreachable in practice: every other exit path above requires the
        // work queue to have drained without cancellation, pause, or error.
        // Kept as a defensive fail-closed check so a future bug in the
        // orchestration above can never mistake a partially-filled file for
        // a complete one.
        return Err(PullError::Io {
            path: paths.partial_path.clone(),
            source: io::Error::other(
                "chunked download loop exited without completing every segment",
            ),
        });
    }

    // Every segment is on disk; the download is done. The integrity gate below
    // rereads and hashes the whole (up to multi-GB) file, which on a large pack
    // takes seconds with no byte progress to report. Signal `Verifying` first so
    // consumers leave the "downloading" phase instead of appearing frozen at
    // 100% while the hash runs (the single-stream path hashes incrementally as
    // it downloads and so never needs this). `verify_partial_and_install` emits
    // `Verifying` again after this returns; the repeat is idempotent.
    progress(PullProgress::Verifying {
        bytes_done: target.size_bytes,
    });
    sync_partial_file(&paths.partial_path)?;
    let (actual_size, sha256) = file_size_and_sha256(&paths.partial_path)?;
    let _ = fs::remove_file(&paths.partial_segments_meta_path);
    Ok(ParallelAttemptOutcome::Completed(DownloadedPartial {
        bytes_done: actual_size,
        sha256,
    }))
}

fn sync_partial_file(path: &Path) -> Result<(), PullError> {
    let file = OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|source| PullError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    file.sync_all().map_err(|source| PullError::Io {
        path: path.to_path_buf(),
        source,
    })
}
