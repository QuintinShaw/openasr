#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use super::PullError;

pub(super) const METADATA_WRITE_INTERVAL_BYTES: u64 = 8 * 1024 * 1024;

pub(super) const DOWNLOAD_MAX_RETRIES: usize = 6;

const DOWNLOAD_LOW_SPEED_TIMEOUT: Duration = Duration::from_secs(60);

const DOWNLOAD_LOW_SPEED_MIN_BYTES: u64 = 64 * 1024;

/// Window length for the per-segment low-speed guard's rolling check (see
/// `SegmentLowSpeedWindow`). Shorter than the whole-file single-stream guard
/// (60s): abandoning a segment only discards that segment's in-flight bytes,
/// not the whole download, so it can afford to reevaluate more often.
const SEGMENT_LOW_SPEED_TIMEOUT: Duration = Duration::from_secs(15);

/// Outlier threshold for the per-segment low-speed guard: a segment is only
/// a candidate for abandonment once a window reads under this fraction of
/// the download session's own current reference throughput (see
/// `SegmentThroughputReference`). This is a *relative* judgment, not a fixed
/// floor -- a session where every connection tops out around, say, 200 KB/s
/// (a real, working, if modest network) must never trip this guard just
/// because 200 KB/s is a small number in absolute terms: no segment in that
/// session is an outlier relative to the others, so the ratio test alone
/// already never fires. Picked from a defensible "meaningfully behind its
/// siblings" range (roughly a seventh to a tenth of the reference) and
/// biased toward the lenient end to keep false positives rare.
const SEGMENT_LOW_SPEED_RELATIVE_RATIO: f64 = 0.15;

/// Second half of the low-speed AND, in absolute terms: bytes expected
/// within one `SEGMENT_LOW_SPEED_TIMEOUT` window, roughly a 273 KB/s floor.
/// Without this, the relative test alone could abandon a segment that's
/// merely somewhat slower than an *unusually fast* reference (say 300-400
/// KB/s in a session whose other segments hit several MB/s) even though
/// that speed is still a perfectly normal, working connection -- just not
/// this session's best. Requiring both conditions means only a segment that
/// is genuinely slow in real terms *and* a clear outlier among its own
/// siblings gets abandoned; this is what actually catches the reported
/// failure mode (a lone tail segment at ~90 KB/s while the rest of the
/// download ran at several MB/s) without ever penalizing a uniformly slow
/// session.
pub(super) const SEGMENT_LOW_SPEED_ABSOLUTE_FLOOR_BYTES: u64 = 4 * 1024 * 1024;

/// Cooldown after a segment is abandoned for low speed, before it's eligible
/// to be judged low-speed again: twice the window length, so a freshly
/// reconnected attempt gets at least two full observation windows before
/// being re-evaluated. Without this, a segment sitting right at the ratio
/// boundary could thrash -- reconnect, immediately look slow again next
/// window, reconnect again -- burning through `SEGMENT_MAX_RETRIES` on
/// connection churn instead of giving each fresh connection a fair chance.
const SEGMENT_LOW_SPEED_COOLDOWN: Duration = Duration::from_secs(30);

/// Minimum recorded windows before the session reference is trusted enough
/// to judge outliers against. Below this, a single (possibly unlucky) early
/// sample would effectively become "the reference", which can never
/// correctly identify an outlier -- it would just compare a segment against
/// itself. `SegmentThroughputReference::median` returns `None` (never judge
/// low-speed yet) until this many samples exist, which is also what keeps a
/// download's very first segments from ever being penalized cold.
const SEGMENT_LOW_SPEED_MIN_REFERENCE_SAMPLES: usize = 3;

/// Bounds how many recent per-window byte counts the session reference
/// keeps: large enough for a stable median, small enough that the reference
/// tracks *current* conditions on a long, many-segment download rather than
/// staying anchored to however the first few segments happened to perform.
const SEGMENT_LOW_SPEED_REFERENCE_CAPACITY: usize = 64;

#[derive(Clone, Debug)]
pub(super) struct PullOptions {
    pub(super) available_space_override: Option<u64>,
    pub(super) low_speed_timeout: Duration,
    pub(super) low_speed_min_bytes: u64,
    /// Relative per-segment low-speed guard for the concurrent
    /// chunked-download path; see `SEGMENT_LOW_SPEED_TIMEOUT` and friends for
    /// the production defaults and the rationale for judging a segment
    /// against this download session's own throughput rather than a fixed
    /// floor. All overridable (like the whole-file pair above) so tests can
    /// force a deterministic trip without waiting out a real window.
    pub(super) segment_low_speed_timeout: Duration,
    pub(super) segment_low_speed_relative_ratio: f64,
    pub(super) segment_low_speed_absolute_floor_bytes: u64,
    pub(super) segment_low_speed_cooldown: Duration,
    /// Test-only override for `DOWNLOAD_SEGMENT_BYTES`, so unit tests can
    /// exercise multi-segment concurrent download logic (splitting, resume
    /// bitmap, ETag invalidation, ...) against small in-memory fixtures
    /// instead of needing real multi-hundred-MB bodies. `None` in
    /// production, always -- the real segment size is the fixed constant.
    pub(super) parallel_segment_bytes_override: Option<u64>,
    /// Clock and sleeper for retry backoff and low-speed windows.
    /// [`PullOptions::default`] is always the wall clock so a `cfg(test)`
    /// slip cannot silently busy-poll production retries.
    pub(super) time: Arc<dyn PullTime>,
}

impl PullOptions {
    pub(super) fn default() -> Self {
        Self {
            available_space_override: None,
            low_speed_timeout: DOWNLOAD_LOW_SPEED_TIMEOUT,
            low_speed_min_bytes: DOWNLOAD_LOW_SPEED_MIN_BYTES,
            segment_low_speed_timeout: SEGMENT_LOW_SPEED_TIMEOUT,
            segment_low_speed_relative_ratio: SEGMENT_LOW_SPEED_RELATIVE_RATIO,
            segment_low_speed_absolute_floor_bytes: SEGMENT_LOW_SPEED_ABSOLUTE_FLOOR_BYTES,
            segment_low_speed_cooldown: SEGMENT_LOW_SPEED_COOLDOWN,
            parallel_segment_bytes_override: None,
            time: Arc::new(WallClock),
        }
    }

    /// Test constructor: same knobs as production, but backoff/sleep is a
    /// no-op so retry loops finish without waiting on the wall clock.
    #[cfg(test)]
    pub(super) fn for_tests() -> Self {
        Self {
            time: Arc::new(ImmediateClock),
            ..Self::default()
        }
    }
}

/// Side effects the downloader needs for retry/backoff and low-speed windows.
///
/// No crate-level `Clock`/`Sleep` trait exists today (see the pull testability
/// audit); this is the single injection point so production keeps the wall
/// clock while tests can make backoff return immediately.
pub(super) trait PullTime: Send + Sync + std::fmt::Debug {
    fn now(&self) -> Instant;
    fn sleep(&self, duration: Duration);
}

#[derive(Debug)]
pub(super) struct WallClock;

impl PullTime for WallClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep(&self, duration: Duration) {
        if !duration.is_zero() {
            std::thread::sleep(duration);
        }
    }
}

/// Test clock: `sleep` is a no-op so retry/backoff cannot burn real time.
/// `now` still reads the wall clock, matching existing `Duration::ZERO`
/// low-speed tests that judge a window on the first `observe` call.
#[cfg(test)]
#[derive(Debug)]
pub(super) struct ImmediateClock;

#[cfg(test)]
impl PullTime for ImmediateClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep(&self, _duration: Duration) {}
}

/// Test clock whose `sleep` advances `now` without waiting. Use when a
/// test must cross a non-zero timeout/cooldown without `Duration::ZERO`.
#[cfg(test)]
#[derive(Debug)]
pub(super) struct VirtualClock {
    origin: Instant,
    offset_millis: AtomicUsize,
}

#[cfg(test)]
impl VirtualClock {
    pub(super) fn new() -> Self {
        Self {
            origin: Instant::now(),
            offset_millis: AtomicUsize::new(0),
        }
    }

    pub(super) fn advance(&self, duration: Duration) {
        let millis = usize::try_from(duration.as_millis()).unwrap_or(usize::MAX);
        self.offset_millis.fetch_add(millis, Ordering::SeqCst);
    }
}

#[cfg(test)]
impl PullTime for VirtualClock {
    fn now(&self) -> Instant {
        self.origin + Duration::from_millis(self.offset_millis.load(Ordering::SeqCst) as u64)
    }

    fn sleep(&self, duration: Duration) {
        self.advance(duration);
    }
}

/// Test clock that records each `sleep` duration without waiting, so a
/// retry test can assert the exact backoff sequence and kill a no-op
/// `sleep_backoff` mutant.
#[cfg(test)]
#[derive(Debug, Default)]
pub(super) struct RecordingClock {
    pub(super) sleeps: Mutex<Vec<Duration>>,
}

#[cfg(test)]
impl RecordingClock {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn sleeps(&self) -> Vec<Duration> {
        self.sleeps.lock().unwrap().clone()
    }
}

#[cfg(test)]
impl PullTime for RecordingClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep(&self, duration: Duration) {
        self.sleeps.lock().unwrap().push(duration);
    }
}

pub(super) fn sleep_backoff(time: &dyn PullTime, attempt: usize) {
    time.sleep(retry_backoff(attempt));
}

pub(super) struct LowSpeedWindow {
    started_at: Instant,
    bytes_read: u64,
    timeout: Duration,
    min_bytes: u64,
    time: Arc<dyn PullTime>,
}

impl LowSpeedWindow {
    pub(super) fn new(options: &PullOptions) -> Self {
        Self {
            started_at: options.time.now(),
            bytes_read: 0,
            timeout: options.low_speed_timeout,
            min_bytes: options.low_speed_min_bytes,
            time: options.time.clone(),
        }
    }

    /// Shared by the model-pack and backend-pack downloaders; only needs the
    /// URL (for the error message) and the expected total size, not a whole
    /// `&PullTarget`. Thresholds and the clock are captured at construction
    /// so `observe` cannot drift onto a different `options.time`.
    pub(super) fn observe(
        &mut self,
        url: &str,
        size_bytes: u64,
        bytes_done: u64,
        bytes_read: u64,
    ) -> Result<(), PullError> {
        if self.min_bytes == 0 || bytes_done >= size_bytes {
            return Ok(());
        }
        self.bytes_read = self.bytes_read.saturating_add(bytes_read);
        let now = self.time.now();
        let elapsed = now.saturating_duration_since(self.started_at);
        if elapsed < self.timeout {
            return Ok(());
        }
        if self.bytes_read < self.min_bytes {
            return Err(PullError::Http {
                url: url.to_string(),
                message: format!(
                    "download stalled: received {} bytes in {:.1}s, below the {} byte minimum",
                    self.bytes_read,
                    elapsed.as_secs_f64(),
                    self.min_bytes
                ),
            });
        }
        self.started_at = now;
        self.bytes_read = 0;
        Ok(())
    }
}

/// Per-segment counterpart to [`LowSpeedWindow`], used by the concurrent
/// chunked-download path (see `SEGMENT_LOW_SPEED_TIMEOUT`,
/// `SEGMENT_LOW_SPEED_RELATIVE_RATIO`, and
/// `SEGMENT_LOW_SPEED_ABSOLUTE_FLOOR_BYTES` for the relative-judgment
/// rationale). Deliberately a separate, smaller type rather than a
/// generalization of `LowSpeedWindow`:
/// the whole-file guard's job is "fail the pull with a typed error", while
/// this one's job is "tell the caller whether to give up on *this attempt*"
/// -- the caller (`write_segment_body`) then decides whether that means
/// requeuing the segment for a fresh connection. Unlike the whole-file guard,
/// abandoning a segment is never a hard failure: past `SEGMENT_MAX_RETRIES`,
/// further evaluation is simply disabled for that segment's final attempt
/// (see `disabled`), so the worst case is identical to not having this guard
/// at all -- the segment just finishes on whatever connection it's on.
///
/// Session-wide shared state, cloned/threaded into every worker and the
/// probe:
/// - [`SegmentThroughputReference`] -- the rolling median every segment is
///   judged against (see its doc comment for why this is relative, not an
///   absolute floor).
/// - `cooldown_slot` -- this specific segment index's last-trip timestamp,
///   damping requeue churn for a segment sitting right at the outlier
///   boundary (see `SEGMENT_LOW_SPEED_COOLDOWN`).
pub(super) struct SegmentLowSpeedWindow<'a> {
    started_at: Instant,
    bytes_read: u64,
    timeout: Duration,
    reference: &'a SegmentThroughputReference,
    cooldown_slot: &'a Mutex<Option<Instant>>,
    relative_ratio: f64,
    absolute_floor_bytes: u64,
    cooldown: Duration,
    time: Arc<dyn PullTime>,
    /// Set once this segment index has already been abandoned
    /// `SEGMENT_MAX_RETRIES` times: this attempt is its last chance, so
    /// evaluation is skipped entirely and it's simply allowed to finish
    /// (see `download_parallel_attempt`'s degrade-and-log handling).
    disabled: bool,
}

impl<'a> SegmentLowSpeedWindow<'a> {
    pub(super) fn new(
        options: &PullOptions,
        reference: &'a SegmentThroughputReference,
        cooldown_slot: &'a Mutex<Option<Instant>>,
        disabled: bool,
    ) -> Self {
        Self {
            started_at: options.time.now(),
            bytes_read: 0,
            timeout: options.segment_low_speed_timeout,
            reference,
            cooldown_slot,
            relative_ratio: options.segment_low_speed_relative_ratio,
            absolute_floor_bytes: options.segment_low_speed_absolute_floor_bytes,
            cooldown: options.segment_low_speed_cooldown,
            time: options.time.clone(),
            disabled,
        }
    }

    /// Rolling-window check: once a full `timeout` window elapses, records
    /// its byte count into the shared reference and decides whether this
    /// window was a low-speed outlier (see `SegmentThroughputReference` and
    /// the module-level constants for the two-part AND condition). Resets on
    /// every window regardless of the outcome, so a segment that starts fast
    /// and later degrades is still caught (or one that recovers stops being
    /// flagged). `disabled` skips everything -- this segment already used up
    /// its reconnect budget, so its last attempt is allowed to run to
    /// completion unconditionally.
    ///
    /// Note this compares raw per-window *byte counts*, never a computed
    /// bytes/sec rate: every window shares the same configured `timeout`, so
    /// byte counts are already directly comparable as a throughput proxy,
    /// without ever dividing by a measured elapsed time (which would be
    /// unstable for very short or test-forced windows).
    pub(super) fn observe(&mut self, bytes_read: u64) -> bool {
        if self.disabled {
            return false;
        }
        self.bytes_read = self.bytes_read.saturating_add(bytes_read);
        let now = self.time.now();
        if now.saturating_duration_since(self.started_at) < self.timeout {
            return false;
        }
        let window_bytes = self.bytes_read;
        self.started_at = now;
        self.bytes_read = 0;
        // Compare against the reference as it stood *before* this window is
        // folded in, so a slow window never gets to (even slightly) pull
        // down the baseline it is itself being judged against.
        let median = self.reference.median();
        self.reference.record(window_bytes);
        let Some(median) = median else {
            return false; // cold start: no reference yet, never judge
        };
        let relative_floor = (median as f64 * self.relative_ratio) as u64;
        let is_outlier = window_bytes < relative_floor && window_bytes < self.absolute_floor_bytes;
        if !is_outlier {
            return false;
        }
        let mut cooldown_slot = self.cooldown_slot.lock().unwrap();
        let now = self.time.now();
        if let Some(last_trip) = *cooldown_slot
            && now.saturating_duration_since(last_trip) < self.cooldown
        {
            return false; // still cooling down from the last trip
        }
        *cooldown_slot = Some(now);
        true
    }
}

/// Session-wide reference for the concurrent chunked-download path's
/// relative low-speed guard: a bounded rolling window of per-segment-window
/// byte counts (see [`SegmentLowSpeedWindow`]), shared across every worker
/// and the probe so a segment is judged against what *this* download
/// session is actually achieving right now -- never a fixed absolute number,
/// which would misjudge a uniformly slow-but-working network as broken (see
/// `SEGMENT_LOW_SPEED_RELATIVE_RATIO`'s doc comment for the full rationale).
pub(super) struct SegmentThroughputReference {
    samples: Mutex<VecDeque<u64>>,
}

impl SegmentThroughputReference {
    pub(super) fn new() -> Self {
        Self {
            samples: Mutex::new(VecDeque::new()),
        }
    }

    /// The median of every recorded window's byte count. Requires at least
    /// `SEGMENT_LOW_SPEED_MIN_REFERENCE_SAMPLES` samples; `None` (fewer than
    /// that) means "cold start: never judge a segment low-speed yet" -- see
    /// that constant's doc comment for why.
    pub(super) fn median(&self) -> Option<u64> {
        let samples = self.samples.lock().unwrap();
        if samples.len() < SEGMENT_LOW_SPEED_MIN_REFERENCE_SAMPLES {
            return None;
        }
        let mut sorted: Vec<u64> = samples.iter().copied().collect();
        sorted.sort_unstable();
        Some(sorted[sorted.len() / 2])
    }

    /// Records one window's byte count, bounding the reference to the most
    /// recent `SEGMENT_LOW_SPEED_REFERENCE_CAPACITY` samples (see that
    /// constant's doc comment).
    pub(super) fn record(&self, bytes_in_window: u64) {
        let mut samples = self.samples.lock().unwrap();
        samples.push_back(bytes_in_window);
        while samples.len() > SEGMENT_LOW_SPEED_REFERENCE_CAPACITY {
            samples.pop_front();
        }
    }
}

pub(super) fn is_retryable_download_error(error: &PullError) -> bool {
    match error {
        PullError::Http { .. }
        | PullError::Io { .. }
        | PullError::RestartedPartial { .. }
        | PullError::SizeMismatch { .. }
        | PullError::EtagChanged { .. }
        | PullError::SegmentSizeMismatch { .. }
        | PullError::SegmentRangeMismatch { .. } => true,
        // Only 5xx here: a 4xx from the currently open source is not a
        // transient fault of *this* request, so retrying the same source
        // again would just repeat it (see `is_source_fallback_error`, which
        // moves to the *next* source instead for the 403/404 case).
        PullError::UnexpectedStatus { status, .. } => *status >= 500,
        _ => false,
    }
}

pub(super) fn is_source_fallback_error(error: &PullError) -> bool {
    match error {
        // `ShaMismatch` stays source-fallback eligible: a mirror can serve
        // corrupted bytes for an object whose canonical sha256 is fine
        // elsewhere, so the next source is a genuine remedy. The attempt
        // count is bounded by the finite source chain itself -- one pass
        // through the chain per pull, no unbounded retry loop.
        PullError::Http { .. }
        | PullError::Io { .. }
        | PullError::RestartedPartial { .. }
        | PullError::SizeMismatch { .. }
        | PullError::ShaMismatch { .. }
        | PullError::EtagChanged { .. }
        | PullError::SegmentSizeMismatch { .. }
        | PullError::SegmentRangeMismatch { .. } => true,
        // 5xx: this source's own infra failed -- try the next one. 403/404:
        // this source does not have (or will not serve) the requested object,
        // which is a per-source availability gap, not a global failure -- e.g.
        // weights.openasr.org only proxies the `OpenASR/*` org and 404s for
        // anything outside it, so the chain must be able to fall through to
        // hf-mirror/hf instead of hard-failing the whole pull. 400/401 are
        // deliberately NOT included: 400 is a malformed request that would
        // recur identically against every source in the chain, and 401 means
        // the underlying (possibly gated) resource requires credentials this
        // pull does not have -- switching mirrors cannot supply the missing
        // bearer token, so falling through would just fail three times instead
        // of once.
        //
        // Content-deterministic failures are deliberately NOT included either:
        // `GgufPreflight`, `BackendFilePreflight`, and `RuntimeValidation`
        // only run AFTER the downloaded bytes matched the catalog's sha256,
        // so every source in the chain serves byte-identical content -- the
        // pack itself is broken (or incompatible with this build), and
        // re-downloading multi-GB files from the remaining mirrors just
        // repeats the same verdict. These must fail the whole pull on the
        // first occurrence as a permanent error.
        PullError::UnexpectedStatus { status, .. } => {
            *status >= 500 || *status == 403 || *status == 404 || *status == 429
        }
        _ => false,
    }
}

pub(super) fn retry_backoff(attempt: usize) -> Duration {
    let millis = 250_u64.saturating_mul(1_u64 << attempt.min(5));
    Duration::from_millis(millis.min(5_000))
}
