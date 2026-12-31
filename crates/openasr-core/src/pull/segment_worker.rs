use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::Instant,
};

use super::{
    PullError,
    download_policy::{
        PullOptions, SegmentLowSpeedWindow, SegmentThroughputReference,
        is_retryable_download_error, sleep_backoff,
    },
    http_download::{ByteRange, DOWNLOAD_BUFFER_BYTES, DownloadClient, parse_content_range},
    parallel_download::{BoxedDownloadClient, segment_range},
};

/// Bounded per-segment retry attempts before the whole chunked attempt fails
/// and control returns to the outer `download_with_retries` retry loop
/// (which retries the whole attempt, resuming from the on-disk segment
/// bitmap). Deliberately smaller than `DOWNLOAD_MAX_RETRIES`: a segment this
/// persistently broken likely reflects a source-wide problem the outer loop
/// is already positioned to retry or fall back away from.
pub(super) const SEGMENT_MAX_RETRIES: usize = 3;

/// How [`write_segment_body`] stopped before reaching `expected_len`. The
/// `Completed` case is the only one where the caller may mark the segment
/// done; `LowSpeed` carries the partial byte count so the caller can roll
/// back whatever progress it already reported for this (now-discarded)
/// attempt before retrying. `AbortedByControl` needs no such rollback: a
/// cancel discards the whole partial download and a pause preserves it
/// on-disk exactly as-is (no retry follows), so there's nothing to correct.
pub(super) enum SegmentWriteOutcome {
    /// Read exactly `expected_len` bytes (the size check against
    /// `end_inclusive - start + 1` still happens at the call site, matching
    /// the pre-existing contract).
    Completed(u64),
    /// `should_abort` tripped (pause/cancel): stop silently, same as before.
    AbortedByControl,
    /// The per-segment low-speed window tripped: this attempt's connection
    /// is judged too slow to keep riding out; the caller should abandon it
    /// and get a fresh connection rather than treat this as a hard error.
    LowSpeed(u64),
}

/// Stream `reader` (already capped to the segment's expected length by the
/// caller's use of `.take`, applied inside this function) into `file` at
/// `[start, end_inclusive]`, calling `on_progress` with each chunk's byte
/// count as it's written. Stops early (without error) as soon as `should_abort`
/// returns true, leaving the segment's on-disk bytes incomplete but never
/// marked done by the caller. Checked once per buffer read so a stop request
/// is honored within a single `DOWNLOAD_BUFFER_BYTES` chunk rather than only
/// after the whole (up to 64 MiB) segment finishes. Shared by the synchronous
/// probe-segment write (main thread, whose predicate polls the pull's
/// cancel/pause controls directly) and every worker's per-segment fetch
/// (`fetch_segment_once`, whose predicate reads the shared `abort` flag), so
/// both paths write segments identically and stop identically. Also shared:
/// the per-segment low-speed guard (`low_speed`), so a lone tail segment
/// stuck on a degraded connection is caught the same way regardless of which
/// of the two call sites is currently downloading it (see
/// `SEGMENT_LOW_SPEED_TIMEOUT`).
pub(super) fn write_segment_body(
    file: &mut File,
    path_for_errors: &Path,
    start: u64,
    end_inclusive: u64,
    reader: Box<dyn Read>,
    mut on_progress: impl FnMut(u64),
    should_abort: &dyn Fn() -> bool,
    low_speed: &mut SegmentLowSpeedWindow,
) -> Result<SegmentWriteOutcome, PullError> {
    file.seek(SeekFrom::Start(start))
        .map_err(|source| PullError::Io {
            path: path_for_errors.to_path_buf(),
            source,
        })?;
    let expected_len = end_inclusive - start + 1;
    let mut reader = reader.take(expected_len);
    let mut buffer = vec![0_u8; DOWNLOAD_BUFFER_BYTES];
    let mut written = 0_u64;
    loop {
        if should_abort() {
            return Ok(SegmentWriteOutcome::AbortedByControl);
        }
        let read = reader.read(&mut buffer).map_err(|source| PullError::Io {
            path: path_for_errors.to_path_buf(),
            source,
        })?;
        if read == 0 {
            break;
        }
        file.write_all(&buffer[..read])
            .map_err(|source| PullError::Io {
                path: path_for_errors.to_path_buf(),
                source,
            })?;
        written = written.saturating_add(read as u64);
        on_progress(read as u64);
        if low_speed.observe(read as u64) {
            return Ok(SegmentWriteOutcome::LowSpeed(written));
        }
    }
    Ok(SegmentWriteOutcome::Completed(written))
}

/// Events a segment worker thread reports back to the orchestrating thread
/// over the `mpsc` channel. Kept intentionally minimal: only the
/// orchestrating thread touches `should_cancel`/`should_pause`, the segment
/// bitmap, and the `progress` callback, so workers never need anything more
/// than "here is a byte delta" / "undo this many previously-reported bytes"
/// / "this segment index is done" / "this segment failed".
pub(super) enum SegmentEvent {
    Progress(u64),
    /// A worker abandoned a low-speed attempt after already reporting
    /// `Progress` for some of its bytes; the orchestrator subtracts this
    /// from `bytes_done` so the (from-scratch) retry doesn't double-count
    /// them. See `run_segment_worker`'s `SegmentFetchOutcome::LowSpeed` arm.
    ProgressRollback(u64),
    Done(usize),
    Failed(PullError),
}

/// Outcome of one segment fetch attempt (one `client.open` + body read).
/// Distinguished from a hard `Err` because a low-speed trip is not a fatal
/// condition -- it means "this connection is bad, get a new one" -- so it is
/// handled by `run_segment_worker` requeuing the segment instead of by
/// `fetch_segment_with_retries`'s same-connection retry loop.
#[derive(Debug)]
pub(super) enum SegmentFetchOutcome {
    Done,
    /// Aborted mid-segment by cancel/pause; no event needed, the
    /// orchestrator already knows.
    AbortedByControl,
    /// The per-segment low-speed window tripped; carries the bytes written
    /// (and already reported via `SegmentEvent::Progress`) so the caller can
    /// roll that progress back before abandoning the connection.
    LowSpeed(u64),
}

/// One worker thread's loop: pop segment indices off the shared `queue`
/// until it's empty or `abort` is set, fetching and writing each with
/// `fetch_segment_with_retries`. Never panics on I/O failure -- every error
/// path reports a `SegmentEvent::Failed` and returns instead.
///
/// A segment that trips the per-segment low-speed guard is not retried
/// in place: it's pushed back onto the tail of the shared `queue` so the
/// next `client.open()` call for it (by this worker or another, once its
/// current segment finishes) starts a genuinely fresh connection rather than
/// riding out the same degraded one. `low_speed_abandon_counts` bounds how
/// many times any single segment index can be abandoned this way; past
/// `SEGMENT_MAX_RETRIES`, the *next* attempt on that index is constructed
/// with its low-speed guard disabled (see `SegmentLowSpeedWindow::disabled`),
/// so it can no longer trip -- the worst case degrades to "just let it
/// finish on whatever connection it's on", never a hard failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_segment_worker(
    mut client: BoxedDownloadClient,
    queue: Arc<Mutex<VecDeque<usize>>>,
    abort: Arc<AtomicBool>,
    sender: mpsc::Sender<SegmentEvent>,
    path: PathBuf,
    url: String,
    size_bytes: u64,
    segment_bytes: u64,
    reference_etag: Option<String>,
    options: PullOptions,
    low_speed_abandon_counts: Arc<Vec<AtomicUsize>>,
    throughput_reference: Arc<SegmentThroughputReference>,
    low_speed_cooldowns: Arc<Vec<Mutex<Option<Instant>>>>,
) {
    let mut file = match OpenOptions::new().write(true).open(&path) {
        Ok(file) => file,
        Err(source) => {
            let _ = sender.send(SegmentEvent::Failed(PullError::Io {
                path: path.clone(),
                source,
            }));
            return;
        }
    };
    loop {
        if abort.load(Ordering::SeqCst) {
            return;
        }
        let index = {
            let mut queue = queue.lock().unwrap();
            match queue.pop_front() {
                Some(index) => index,
                None => return,
            }
        };
        let (start, end) = segment_range(index, size_bytes, segment_bytes);
        // SeqCst: read-then-later-write of this same counter happens across
        // worker threads, so ordering must be total, not just
        // per-worker-relative.
        let disabled =
            low_speed_abandon_counts[index].load(Ordering::SeqCst) >= SEGMENT_MAX_RETRIES;
        match fetch_segment_with_retries(
            client.as_mut(),
            &mut file,
            &path,
            &url,
            start,
            end,
            reference_etag.as_deref(),
            &abort,
            &sender,
            &options,
            &throughput_reference,
            &low_speed_cooldowns[index],
            disabled,
        ) {
            Ok(SegmentFetchOutcome::Done) => {
                if sender.send(SegmentEvent::Done(index)).is_err() {
                    return;
                }
            }
            Ok(SegmentFetchOutcome::AbortedByControl) => return,
            Ok(SegmentFetchOutcome::LowSpeed(partial_written)) => {
                if sender
                    .send(SegmentEvent::ProgressRollback(partial_written))
                    .is_err()
                {
                    return;
                }
                let attempts = low_speed_abandon_counts[index].fetch_add(1, Ordering::SeqCst) + 1;
                if attempts == SEGMENT_MAX_RETRIES {
                    eprintln!(
                        "openasr: warning: segment [{start}-{end}] for '{url}' stayed a \
                         relative low-speed outlier after {attempts} reconnect attempts; \
                         accepting it on its current connection"
                    );
                }
                // Back of the queue, not the front: give any segments still
                // untouched a chance first, so a persistently bad source
                // doesn't get to monopolize every worker retrying the same
                // handful of unlucky indices in a tight loop.
                queue.lock().unwrap().push_back(index);
            }
            Err(error) => {
                let _ = sender.send(SegmentEvent::Failed(error));
                return;
            }
        }
    }
}

/// Retry one segment fetch up to `SEGMENT_MAX_RETRIES` times, backing off
/// between attempts exactly like the single-stream path's outer retry loop.
/// This loop only ever retries a hard `Err` (I/O, unexpected status, ...) on
/// the *same* connection -- a low-speed trip is a `SegmentFetchOutcome::
/// LowSpeed`, not an `Err`, so it passes straight back to the caller
/// (`run_segment_worker`) untouched, which is what routes it to the
/// requeue-for-a-new-connection handling instead.
#[allow(clippy::too_many_arguments)]
pub(super) fn fetch_segment_with_retries(
    client: &mut dyn DownloadClient,
    file: &mut File,
    path: &Path,
    url: &str,
    start: u64,
    end: u64,
    reference_etag: Option<&str>,
    abort: &AtomicBool,
    sender: &mpsc::Sender<SegmentEvent>,
    options: &PullOptions,
    throughput_reference: &SegmentThroughputReference,
    cooldown_slot: &Mutex<Option<Instant>>,
    low_speed_disabled: bool,
) -> Result<SegmentFetchOutcome, PullError> {
    if abort.load(Ordering::SeqCst) {
        return Ok(SegmentFetchOutcome::AbortedByControl);
    }
    let mut attempt = 0_usize;
    loop {
        match fetch_segment_once(
            client,
            file,
            path,
            url,
            start,
            end,
            reference_etag,
            abort,
            sender,
            options,
            throughput_reference,
            cooldown_slot,
            low_speed_disabled,
        ) {
            Ok(outcome) => return Ok(outcome),
            Err(error) if attempt < SEGMENT_MAX_RETRIES && is_retryable_download_error(&error) => {
                if abort.load(Ordering::SeqCst) {
                    return Err(error);
                }
                attempt += 1;
                sleep_backoff(&*options.time, attempt);
                if abort.load(Ordering::SeqCst) {
                    return Err(error);
                }
            }
            Err(error) => return Err(error),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fetch_segment_once(
    client: &mut dyn DownloadClient,
    file: &mut File,
    path: &Path,
    url: &str,
    start: u64,
    end: u64,
    reference_etag: Option<&str>,
    abort: &AtomicBool,
    sender: &mpsc::Sender<SegmentEvent>,
    options: &PullOptions,
    throughput_reference: &SegmentThroughputReference,
    cooldown_slot: &Mutex<Option<Instant>>,
    low_speed_disabled: bool,
) -> Result<SegmentFetchOutcome, PullError> {
    let response = client.open(url, Some(ByteRange::bounded(start, end)))?;
    if response.status != 206 {
        return Err(PullError::UnexpectedStatus {
            url: url.to_string(),
            status: response.status,
        });
    }
    if let (Some(reference), Some(etag)) = (reference_etag, response.etag.as_deref())
        && reference != etag
    {
        return Err(PullError::EtagChanged {
            url: url.to_string(),
        });
    }
    if let Some(content_range) = response.content_range.as_deref()
        && let Some(parsed) = parse_content_range(content_range)
        && parsed.start != start
    {
        // A 206 whose Content-Range doesn't start where we asked: a
        // misbehaving proxy/CDN, not a normal condition. Treated the same
        // way the single-stream path treats a resume Content-Range mismatch
        // -- restart rather than trust a response at the wrong offset.
        return Err(PullError::SegmentRangeMismatch {
            url: url.to_string(),
        });
    }
    let mut low_speed = SegmentLowSpeedWindow::new(
        options,
        throughput_reference,
        cooldown_slot,
        low_speed_disabled,
    );
    let write_outcome = write_segment_body(
        file,
        path,
        start,
        end,
        response.reader,
        |delta| {
            let _ = sender.send(SegmentEvent::Progress(delta));
        },
        &|| abort.load(Ordering::SeqCst),
        &mut low_speed,
    )?;
    let written = match write_outcome {
        SegmentWriteOutcome::Completed(written) => written,
        SegmentWriteOutcome::AbortedByControl => return Ok(SegmentFetchOutcome::AbortedByControl),
        SegmentWriteOutcome::LowSpeed(partial_written) => {
            return Ok(SegmentFetchOutcome::LowSpeed(partial_written));
        }
    };
    let expected = end - start + 1;
    if written != expected {
        return Err(PullError::SegmentSizeMismatch {
            path: path.to_path_buf(),
            start,
            end,
            expected,
            actual: written,
        });
    }
    Ok(SegmentFetchOutcome::Done)
}
