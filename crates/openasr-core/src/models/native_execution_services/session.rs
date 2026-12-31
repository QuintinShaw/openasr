//! Immutable model admission and mutable, thread-affine session leases.
//! The existing prepared cache owns the model; a failed checkout only retires
//! the session. Never put a request, KV state or a backend handle in the model.
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote, SystemMemoryOwner,
};
use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use super::super::graph_runtime_config::{
    RequestInferenceThreadsOverrideGuard, install_request_inference_threads_override,
    request_inference_threads_override,
};
use crate::ggml_runtime::{GgmlCpuGraphConfig, GgufRuntimeSourcePreflight};
use std::fmt;

#[cfg(all(test, unix))]
pub(crate) fn with_committed_cache_journal(job: impl FnOnce()) {
    let journal = super::ExecutionCacheJournalScope::begin();
    job();
    journal.finish(true);
}

/// A path digest alone cannot authorize caching a replaced mapping.
pub(crate) fn is_sealed_store_source(source: &crate::GgmlRuntimeSource) -> bool {
    let Some(id) = source.trusted_store_content_id() else {
        return false;
    };
    id == source.content_id()
        && crate::content_store::default_models_root()
            .is_some_and(|root| matches_sealed_generation(&root, source, &id))
}

/// Reject a replaced installed object without confusing it with an unchanged
/// object whose permissions required the unsealed, hash-verifying path.
pub(crate) fn installed_source_generation_matches(source: &crate::GgmlRuntimeSource) -> bool {
    if !crate::content_store::is_content_addressed_object_path(source.path()) {
        return true;
    }
    crate::content_store::open_pack_file(source.path(), true)
        .ok()
        .and_then(|file| crate::StrongFileIdentity::of_file(&file, &file.metadata().ok()?))
        == Some(source.strong_file_identity())
}

pub(crate) fn matches_sealed_generation(
    root: &std::path::Path,
    source: &crate::GgmlRuntimeSource,
    id: &str,
) -> bool {
    id.strip_prefix("sha256:").is_some_and(|digest| {
        crate::content_store::matches_sealed_object(root, digest, source.strong_file_identity())
    })
}

#[derive(Debug, Clone)]
pub(crate) struct LoadedModel<W> {
    pub(crate) preflight: GgufRuntimeSourcePreflight,
    pub(crate) weights: W,
    pub(crate) _local_residency:
        Option<crate::device::pack_weight_residency::PackWeightResidencyHandle>,
}

impl<W> LoadedModel<W> {
    /// Quote and reconcile the immutable proof retained beyond the caller.
    /// Mapped tensor payloads have separate pack-residency admission. Count
    /// even metadata unrelated to the family, including nested capacities.
    pub(crate) fn binding_bytes(
        metadata: &crate::GgufMetadata,
        index: &crate::GgufTensorIndex,
        content_id: &str,
    ) -> Result<u64, String> {
        use crate::GgufMetadataValue;
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add(index.retained_index_bytes()?, "model tensor index")?;
        bytes.add_usize(index.path().as_os_str().len(), "model source path")?;
        bytes.add_usize(content_id.len(), "model content ID")?;
        bytes.add_usize(size_of::<crate::GgufMetadata>(), "model metadata")?;
        for (key, value) in metadata.values() {
            bytes.add_usize(
                size_of::<(String, GgufMetadataValue)>(),
                "model metadata entry",
            )?;
            bytes.add_string(key, "model metadata key")?;
            match value {
                GgufMetadataValue::String(text) => bytes.add_string(text, "model string")?,
                GgufMetadataValue::StringArray(items) => {
                    bytes.add_vec(items, "model strings")?;
                    for text in items {
                        bytes.add_string(text, "model string element")?;
                    }
                }
                GgufMetadataValue::U32Array(items) => bytes.add_vec(items, "model integers")?,
                GgufMetadataValue::U32(_)
                | GgufMetadataValue::U64(_)
                | GgufMetadataValue::Bool(_)
                | GgufMetadataValue::F32(_) => {}
            }
        }
        Ok(bytes.finish())
    }
}

impl<W> std::ops::Deref for LoadedModel<W> {
    type Target = W;
    fn deref(&self) -> &W {
        &self.weights
    }
}

pub(crate) use cache::*;
pub(crate) use pool::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SessionError {
    CachePoisoned,
    PoolFailure { reason: String },
    WorkerSpawnFailed { reason: String },
    BuildPanicked { message: String },
    OperationPanicked { message: String },
    ReentrantCall,
    WorkerTerminated,
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CachePoisoned => write!(f, "pinned runtime actor cache lock poisoned"),
            Self::PoolFailure { reason } => {
                write!(f, "pinned runtime actor checkout pool failed: {reason}")
            }
            Self::WorkerSpawnFailed { reason } => {
                write!(f, "pinned runtime actor worker spawn failed: {reason}")
            }
            Self::BuildPanicked { message } => {
                write!(f, "pinned runtime actor build panicked: {message}")
            }
            Self::OperationPanicked { message } => {
                write!(f, "pinned runtime actor operation panicked: {message}")
            }
            Self::ReentrantCall => write!(
                f,
                "pinned runtime actor cannot synchronously call itself from its owner thread"
            ),
            Self::WorkerTerminated => write!(f, "pinned runtime actor worker terminated"),
        }
    }
}

impl std::error::Error for SessionError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SharedSessionPoolLimits {
    pub(crate) max_entries: usize,
    pub(crate) max_committed_requested_bytes: u64,
}

impl SharedSessionPoolLimits {
    pub(crate) const fn new(max_entries: usize, max_committed_requested_bytes: u64) -> Self {
        Self {
            max_entries,
            max_committed_requested_bytes,
        }
    }
}

/// Limits for families that need more than one mutable runtime for the same
/// content/lane key. Device and legacy checkouts share the instance cap.
/// CPU file and live checkouts have separate active limits, but share idle
/// actors and the same memory admission and retention budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SessionPoolLimits {
    pub(crate) max_idle_entries: usize,
    pub(crate) max_idle_committed_requested_bytes: u64,
    pub(crate) max_instances_per_key: usize,
}

impl SessionPoolLimits {
    pub(crate) const fn new(
        max_idle_entries: usize,
        max_idle_committed_requested_bytes: u64,
        max_instances_per_key: usize,
    ) -> Self {
        Self {
            max_idle_entries,
            max_idle_committed_requested_bytes,
            max_instances_per_key,
        }
    }
}

#[derive(Default)]
struct Usage {
    threads: usize,
    sessions: HashMap<String, usize>,
    queue: VecDeque<Waiter>,
}

struct Waiter {
    id: std::thread::ThreadId,
    model: String,
    max_sessions: usize,
    minimum: usize,
    limit: usize,
    bypassed: bool,
}

impl Waiter {
    fn has_slot(&self, sessions: &HashMap<String, usize>) -> bool {
        sessions.get(&self.model).copied().unwrap_or(0) < self.max_sessions
    }
}

impl Usage {
    // Skip saturated model slots, not just the head of the process queue.
    // A thread-limited waiter allows one smaller job to backfill the gap;
    // after that, drain enough capacity for it even under continuous arrivals.
    fn next(&self) -> Option<usize> {
        for (index, waiter) in self.queue.iter().enumerate() {
            if !waiter.has_slot(&self.sessions) {
                continue;
            }
            if waiter.limit.saturating_sub(self.threads) >= waiter.minimum {
                return Some(index);
            }
            if waiter.bypassed {
                break;
            }
        }
        None
    }
}

struct ProcessCpuThreadBudget {
    limit: usize,
    default_team: usize,
    preparing: AtomicUsize,
    usage: Mutex<Usage>,
    wake: Condvar,
}

#[cfg(test)]
pub(crate) fn test_cpu_preparing_count() -> usize {
    ProcessCpuThreadBudget::process()
        .preparing
        .load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn test_active_cpu_file_sessions() -> usize {
    ProcessCpuThreadBudget::process()
        .usage
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .sessions
        .values()
        .sum()
}

struct CpuSessionPermit<'a> {
    budget: &'a ProcessCpuThreadBudget,
    model: Option<String>,
    threads: Cell<usize>,
    requested: usize,
    limit: usize,
    configured_threads: bool,
}

impl ProcessCpuThreadBudget {
    fn process() -> &'static Self {
        static PROCESS: OnceLock<ProcessCpuThreadBudget> = OnceLock::new();
        PROCESS.get_or_init(|| {
            let logical = std::thread::available_parallelism().map_or(1, usize::from);
            let mut budget = Self::new(logical);
            budget.default_team = process_thread_limit(logical);
            budget
        })
    }

    fn new(limit: usize) -> Self {
        Self {
            limit,
            default_team: limit,
            preparing: AtomicUsize::new(0),
            usage: Mutex::default(),
            wake: Condvar::new(),
        }
    }

    #[cfg(test)]
    fn acquire<'a>(
        &'a self,
        model: &str,
        max_sessions: usize,
        requested: usize,
        canceled: impl Fn() -> bool,
    ) -> Result<CpuSessionPermit<'a>, SessionError> {
        self.acquire_bounded(model, max_sessions, requested, self.limit, canceled)
    }

    fn acquire_bounded<'a>(
        &'a self,
        model: &str,
        max_sessions: usize,
        requested: usize,
        limit: usize,
        canceled: impl Fn() -> bool,
    ) -> Result<CpuSessionPermit<'a>, SessionError> {
        let mut usage = self
            .usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = std::thread::current().id();
        // A graph cannot grow its team mid-flight. Give the first peer the
        // rounded-up share, but admit the next on the remainder (e.g. 4+3).
        let first_share = limit.div_ceil(max_sessions);
        let min_share = (limit / max_sessions).max(1);
        // No queue storage or wakeup is needed on the uncontended path.
        let uncontended = usage.threads == 0 && usage.queue.is_empty();
        if !uncontended {
            usage.queue.push_back(Waiter {
                id,
                model: model.to_owned(),
                max_sessions,
                minimum: requested.min(min_share),
                limit,
                bypassed: false,
            });
        }
        let key = loop {
            if canceled() {
                usage.queue.retain(|queued| queued.id != id);
                self.wake.notify_all();
                return Err(SessionError::PoolFailure {
                    reason: "transcription canceled waiting for CPU session".into(),
                });
            }
            if uncontended {
                break model.to_owned();
            }
            if let Some(index) = usage.next()
                && usage.queue[index].id == id
            {
                let Usage {
                    queue, sessions, ..
                } = &mut *usage;
                for skipped in queue.iter_mut().take(index) {
                    if skipped.has_slot(sessions) {
                        skipped.bypassed = true;
                    }
                }
                break usage.queue.remove(index).unwrap().model;
            }
            // Cancellation is a flag, not a notification on this condvar.
            usage = self
                .wake
                .wait_timeout(usage, Duration::from_millis(2))
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        };
        // Leave room for siblings still in their frontend. Otherwise give
        // the oldest eligible request as much capacity as it can use.
        let grant = if usage.threads == 0 && self.preparing.load(Ordering::Relaxed) > 1 {
            first_share
        } else {
            limit.saturating_sub(usage.threads)
        };
        let threads = requested.min(grant);
        usage.threads += threads;
        *usage.sessions.entry(key.clone()).or_default() += 1;
        if !usage.queue.is_empty() {
            self.wake.notify_all();
        }
        Ok(CpuSessionPermit {
            budget: self,
            model: Some(key),
            threads: Cell::new(threads),
            requested,
            limit,
            configured_threads: false,
        })
    }

    fn acquire_operation(&self, max_sessions: usize, requested: usize) -> CpuSessionPermit<'_> {
        let mut usage = self
            .usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // A real-time push cannot queue behind a file that owns the entire
        // budget. Charge the temporary overage so subsequent files wait.
        let threads = requested.min(
            self.default_team
                .saturating_sub(usage.threads)
                .max(self.default_team / max_sessions)
                .max(1),
        );
        usage.threads += threads;
        CpuSessionPermit {
            budget: self,
            model: None,
            threads: Cell::new(threads),
            requested,
            limit: self.default_team,
            configured_threads: false,
        }
    }
}

// Keep the established OpenMP team width on Linux x86; explicit file requests
// still share a hard admission limit of the available logical CPUs.
fn process_thread_limit(available: usize) -> usize {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
        let cores = info
            .split("\n\n")
            .filter_map(|cpu| {
                let field = |key| {
                    cpu.lines()
                        .filter_map(|s| s.split_once(':'))
                        .find_map(|(k, v)| (k.trim() == key).then(|| v.trim()))
                };
                Some((field("physical id")?, field("core id")?))
            })
            .collect::<std::collections::HashSet<_>>();
        if !cores.is_empty() {
            return available.min(cores.len());
        }
    }
    available
}

/// A demand hint, not a reservation. Frontend failures, cancellations and
/// unwinds remove the hint without occupying an actor or holding a lock.
pub(crate) struct CpuSessionDemand(&'static ProcessCpuThreadBudget);

impl CpuSessionDemand {
    pub(crate) fn preparing() -> Self {
        let budget = ProcessCpuThreadBudget::process();
        budget.preparing.fetch_add(1, Ordering::Relaxed);
        Self(budget)
    }
}

impl Drop for CpuSessionDemand {
    fn drop(&mut self) {
        self.0.preparing.fetch_sub(1, Ordering::Relaxed);
    }
}

impl CpuSessionPermit<'_> {
    // Grow only between actor calls. The session owns the additional threads
    // until drop, so the process total includes every published graph.
    fn expand(&self, stage_threads: usize) {
        let target = stage_threads.min(self.requested);
        let threads = self.threads.get();
        if threads >= target {
            return;
        }
        let mut usage = self
            .budget
            .usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Our own frontend hint was dropped before dispatch.
        if usage.queue.is_empty() && self.budget.preparing.load(Ordering::Relaxed) == 0 {
            let extra = (target - threads).min(self.limit.saturating_sub(usage.threads));
            usage.threads += extra;
            self.threads.set(threads + extra);
        }
    }
}

impl CpuSessionPermit<'static> {
    fn acquire(
        model: Option<&str>,
        max_sessions: usize,
        encoder: GgmlCpuGraphConfig,
        decoder: GgmlCpuGraphConfig,
        scope: CpuPermitScope,
        canceled: impl Fn() -> bool,
    ) -> Result<Self, SessionError> {
        let budget = ProcessCpuThreadBudget::process();
        let configured_threads = matches!(
            scope,
            CpuPermitScope::File {
                configured_threads: true,
                ..
            }
        );
        let request_threads = request_inference_threads_override();
        let default_team = !configured_threads
            && super::super::graph_runtime_config::linux_x86_openmp()
            && !super::super::graph_runtime_config::has_explicit_thread_override();
        let requested = request_threads.unwrap_or_else(|| {
            if default_team {
                budget
                    .default_team
                    .min(usize::from(crate::MAX_INFERENCE_THREADS))
            } else if configured_threads {
                encoder
                    .n_threads
                    .unwrap_or(4)
                    .max(decoder.n_threads.unwrap_or(4))
            } else {
                encoder.n_threads.max(decoder.n_threads).unwrap_or(4)
            }
        });
        if let Some(model) = model {
            // Default teams share physical cores; only explicit or graph-owned
            // widths may use the remaining logical CPUs.
            let limit = if matches!(scope, CpuPermitScope::File { .. })
                && (request_threads.is_some() || !default_team)
            {
                budget.limit
            } else {
                budget.default_team
            };
            let mut permit =
                budget.acquire_bounded(model, max_sessions, requested, limit, canceled)?;
            permit.configured_threads = configured_threads;
            Ok(permit)
        } else if canceled() {
            Err(SessionError::PoolFailure {
                reason: "transcription canceled before CPU operation".into(),
            })
        } else {
            Ok(budget.acquire_operation(max_sessions, requested))
        }
    }

    /// Install on the dispatching thread only while publishing an actor job.
    /// NativeExecutionContext propagates the grant, never the permit itself.
    fn stage(
        &self,
        stage: Stage,
        configs: &[GgmlCpuGraphConfig; 2],
    ) -> RequestInferenceThreadsOverrideGuard {
        // A narrower override installed after checkout still limits the job.
        // Never expand beyond the threads reserved by this lease.
        let ambient = request_inference_threads_override();
        let requested = ambient.unwrap_or_else(|| {
            if !self.configured_threads && super::super::graph_runtime_config::linux_x86_openmp() {
                self.requested
            } else {
                let config = match stage {
                    Stage::Encoder => configs[0],
                    Stage::Decoder => configs[1],
                };
                config.n_threads.unwrap_or(4)
            }
        });
        if matches!(stage, Stage::Decoder) {
            self.expand(requested);
        }
        let granted = self.threads.get();
        let threads = if self.configured_threads && ambient.is_none() && granted >= self.requested {
            // No throttling: each runner retains its configured baseline, including
            // auxiliary graphs with their own workload-specific thread defaults.
            None
        } else {
            Some(requested.min(granted))
        };
        install_request_inference_threads_override(threads)
    }
}

impl Drop for CpuSessionPermit<'_> {
    fn drop(&mut self) {
        let mut usage = self
            .budget
            .usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        usage.threads -= self.threads.get();
        if let Some(model) = &self.model {
            let count = usage.sessions.get_mut(model).expect("reserved model slot");
            *count -= 1;
            if *count == 0 {
                usage.sessions.remove(model);
            }
        }
        self.budget.wake.notify_all();
    }
}

pub(crate) struct SessionRequest<'a> {
    pub(crate) content_id: &'a str,
    pub(crate) control: &'a crate::TranscriptionControl,
    pub(crate) cpu: Option<[GgmlCpuGraphConfig; 2]>,
    pub(crate) max_sessions: usize,
}

impl SessionRequest<'_> {
    /// A CPU file with two CPU stages participates in process admission regardless of
    /// platform or operator thread/scheduler settings. Scheduled CPU runners
    /// also apply the request's thread grant before compute (CPU and BLAS).
    pub(crate) fn cpu_file_stages(
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
        stages: [GgmlCpuGraphConfig; 2],
    ) -> Option<[GgmlCpuGraphConfig; 2]> {
        (backend == crate::ggml_runtime::GgmlCpuGraphBackend::Cpu
            && stages.iter().all(|stage| stage.backend == backend))
        .then_some(stages)
    }

    /// Preserve the legacy shared team where the selected graph supports it.
    /// This controls threading/scheduling only, never file admission.
    pub(crate) fn default_cpu_team(
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
        stages: [GgmlCpuGraphConfig; 2],
        reuse: crate::ggml_runtime::GgmlDecodeReuseMode,
    ) -> bool {
        use crate::ggml_runtime::GgmlDecodeReuseMode;
        (reuse == GgmlDecodeReuseMode::FreshGraph || !stages[1].use_scheduler)
            && crate::models::graph_runtime_config::default_cpu_owners_enabled()
            && Self::cpu_file_stages(backend, stages).is_some()
    }

    pub(crate) fn cpu_live_stages(
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
        encoder: GgmlCpuGraphConfig,
        decoder: GgmlCpuGraphConfig,
        reuse: crate::ggml_runtime::GgmlDecodeReuseMode,
    ) -> Option<[GgmlCpuGraphConfig; 2]> {
        let stages = [encoder, decoder];
        Self::default_cpu_team(backend, stages, reuse).then_some(stages)
    }
}

pub(crate) enum Stage {
    Encoder,
    Decoder,
}

pub(crate) fn allocate_session<R, E>(
    quote: SystemMemoryAllocationQuote,
    build: impl FnOnce() -> Result<R, E>,
    measure: fn(&R) -> Result<u64, String>,
    map: fn(SessionError) -> E,
) -> Result<SystemMemoryOwner<R>, E> {
    let failure = |reason| map(SessionError::PoolFailure { reason });
    SystemMemoryOwner::try_allocate_transaction(quote, || {
        let state = build()?;
        let actual = measure(&state).map_err(failure)?;
        Ok(SystemMemoryAllocationOutcome::new(state, actual, actual))
    })
    .map_err(crate::models::runtime_memory::transaction_error(failure))
}

#[derive(Clone, Copy)]
pub(crate) enum CpuPermitScope {
    // Existing pools without a long-lived checkout keep their admission order.
    LegacySession,
    Session {
        cpu_lane: bool,
    },
    File {
        cpu_lane: bool,
        configured_threads: bool,
    },
    Operation {
        cpu_lane: bool,
    },
}

#[derive(Clone, Copy)]
pub(super) enum BorrowClass {
    Shared,
    CpuFile,
    CpuLive,
}

enum CpuAdmission {
    Reserved(CpuSessionPermit<'static>, [GgmlCpuGraphConfig; 2]),
    PerOperation {
        max_sessions: usize,
        configs: [GgmlCpuGraphConfig; 2],
    },
}

pub(crate) struct Session<K: Clone + Eq + Hash + Send + 'static, R: 'static> {
    // Return (or synchronously retire) the checkout before reopening the CPU slot.
    checkout: SessionCheckout<K, R>,
    cpu: Option<CpuAdmission>,
}

impl<K: Clone + Eq + Hash + Send + 'static, R: 'static> SessionPool<K, R> {
    pub(crate) fn checkout_session<E: Send + 'static>(
        &self,
        key: K,
        request: SessionRequest<'_>,
        quote: impl FnOnce() -> Result<SystemMemoryAllocationQuote, E>,
        build: impl FnOnce() -> Result<R, E> + Send + 'static,
        measure: fn(&R) -> Result<u64, String>,
        map: fn(SessionError) -> E,
    ) -> Result<Session<K, R>, E> {
        self.checkout_session_scoped(
            key,
            request,
            CpuPermitScope::LegacySession,
            || Ok(()),
            None,
            quote,
            build,
            measure,
            map,
        )
    }

    pub(crate) fn checkout_session_scoped<E: Send + 'static>(
        &self,
        key: K,
        request: SessionRequest<'_>,
        scope: CpuPermitScope,
        check: impl Fn() -> Result<(), E>,
        publish_if: Option<Box<dyn FnOnce() -> bool + Send + Sync>>,
        quote: impl FnOnce() -> Result<SystemMemoryAllocationQuote, E>,
        build: impl FnOnce() -> Result<R, E> + Send + 'static,
        measure: fn(&R) -> Result<u64, String>,
        map: fn(SessionError) -> E,
    ) -> Result<Session<K, R>, E> {
        let SessionRequest {
            content_id,
            control,
            cpu,
            max_sessions,
        } = request;
        let canceled =
            || control.is_canceled() || crate::ggml_runtime::thread_job_cancel_requested();
        let acquire = || {
            cpu.map(|[encoder, decoder]| {
                CpuSessionPermit::acquire(
                    (!matches!(scope, CpuPermitScope::Operation { .. })).then_some(content_id),
                    max_sessions,
                    encoder,
                    decoder,
                    scope,
                    canceled,
                )
                .map(|permit| (permit, [encoder, decoder]))
                .map_err(map)
            })
            .transpose()
        };
        let mut permit = if matches!(scope, CpuPermitScope::LegacySession) {
            acquire()?
        } else {
            None
        };
        let mut build_threads = None;
        // A direct executor caller can supply a control without an enclosing
        // backend job scope. Keep the pool wait and cold build cancelable too.
        let _cancel = crate::ggml_runtime::thread_job_cancel_flag()
            .is_none()
            .then(|| crate::ggml_runtime::InheritedJobCancelGuard::arm(&control.cancel_flag()));
        let mut checkout = self.checkout_bounded(
            key,
            None,
            max_sessions,
            match scope {
                CpuPermitScope::Session { cpu_lane: true }
                | CpuPermitScope::File { cpu_lane: true, .. } => BorrowClass::CpuFile,
                CpuPermitScope::Operation { cpu_lane: true } => BorrowClass::CpuLive,
                _ => BorrowClass::Shared,
            },
            check,
            || {
                // Reserve the owner slot before taking a CPU permit. Otherwise a
                // waiter can hold the threads that the checked-out stream needs
                // to make progress and eventually return the slot.
                let quote = quote()?;
                if !matches!(scope, CpuPermitScope::LegacySession) {
                    permit = acquire()?;
                }
                if matches!(scope, CpuPermitScope::Operation { .. }) {
                    build_threads = permit.as_ref().map(|(p, cfg)| p.stage(Stage::Encoder, cfg));
                }
                Ok((quote.retained_bytes, quote))
            },
            move |quote| allocate_session(quote, build, measure, map),
            map,
        )?;
        checkout.set_publish_check(publish_if);
        drop(build_threads);
        let cpu = match scope {
            CpuPermitScope::Session { .. }
            | CpuPermitScope::File { .. }
            | CpuPermitScope::LegacySession => {
                if permit.is_none() && !matches!(scope, CpuPermitScope::LegacySession) {
                    permit = acquire()?;
                }
                permit.map(|(p, cfg)| CpuAdmission::Reserved(p, cfg))
            }
            CpuPermitScope::Operation { .. } => {
                drop(permit);
                cpu.map(|configs| CpuAdmission::PerOperation {
                    max_sessions,
                    configs,
                })
            }
        };
        Ok(Session { checkout, cpu })
    }
}

impl<K: Clone + Eq + Hash + Send + 'static, R: 'static> Session<K, R> {
    pub(crate) fn run<O: Send + 'static, E: Send + 'static>(
        &self,
        stage: Stage,
        op: impl FnOnce(&mut R) -> Result<O, E> + Send + 'static,
    ) -> Result<Result<O, E>, SessionError> {
        let job_permit;
        let _threads = match &self.cpu {
            None => None,
            Some(CpuAdmission::Reserved(permit, configs)) => Some(permit.stage(stage, configs)),
            Some(CpuAdmission::PerOperation {
                max_sessions,
                configs,
            }) => {
                let [encoder, decoder] = *configs;
                job_permit = CpuSessionPermit::acquire(
                    None,
                    *max_sessions,
                    encoder,
                    decoder,
                    CpuPermitScope::Operation { cpu_lane: true },
                    crate::ggml_runtime::thread_job_cancel_requested,
                )?;
                Some(job_permit.stage(stage, configs))
            }
        };
        let result = self.checkout.call_mut_fallible(op);
        if !matches!(result, Ok(Ok(_))) {
            self.checkout.join_if_terminated();
        }
        result
    }

    pub(crate) fn discard_on_return(&mut self) {
        self.checkout.discard_on_return();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::native_execution_services::{
        install_native_execution_services, test_native_execution_services,
    };
    use std::sync::{Arc, mpsc};

    #[test]
    fn uncontended_checkout_needs_no_wait_queue_and_still_checks_cancellation() {
        let budget = ProcessCpuThreadBudget::new(8);
        assert!(budget.acquire("model", 2, 8, || true).is_err());
        let solo = budget.acquire("model", 2, 8, || false).unwrap();
        assert_eq!(solo.threads.get(), 8);
        assert_eq!(budget.usage.lock().unwrap().queue.capacity(), 0);
    }

    #[test]
    fn a_competing_frontend_leaves_room_for_a_second_owner() {
        let budget = ProcessCpuThreadBudget::new(8);
        budget.preparing.store(2, Ordering::Relaxed);
        let first = budget.acquire("model", 2, 8, || false).unwrap();
        assert_eq!(first.threads.get(), 4);
        let second = budget.acquire("model", 2, 8, || false).unwrap();
        assert_eq!(second.threads.get(), 4);
        drop((first, second));
        budget.preparing.store(1, Ordering::Relaxed);
        let solo = budget.acquire("model", 2, 8, || false).unwrap();
        assert_eq!(solo.threads.get(), 8);
    }

    #[test]
    fn default_file_teams_share_physical_cores_but_explicit_widths_use_logical_cpus() {
        use super::super::super::graph_runtime_config::{
            has_explicit_thread_override, linux_x86_openmp,
        };
        let budget = ProcessCpuThreadBudget::process();
        let limit = |model| {
            let config = GgmlCpuGraphConfig::default();
            let scope = CpuPermitScope::File {
                cpu_lane: true,
                configured_threads: false,
            };
            CpuSessionPermit::acquire(Some(model), 2, config, config, scope, || false)
                .unwrap()
                .limit
        };
        let expected = if linux_x86_openmp() && !has_explicit_thread_override() {
            budget.default_team
        } else {
            budget.limit
        };
        assert_eq!(limit("default-width"), expected);
        let _threads = install_request_inference_threads_override(Some(1));
        assert_eq!(limit("explicit-width"), budget.limit);
    }

    #[test]
    fn capacity_keys_share_slots_and_distinct_models_share_the_thread_limit() {
        let budget = ProcessCpuThreadBudget::new(8);
        let first = budget.acquire("model", 2, 2, || false).unwrap();
        let second = budget.acquire("model", 2, 4, || false).unwrap();
        assert_eq!((first.threads.get(), second.threads.get()), (2, 4));
        let control = crate::TranscriptionControl::new();
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                budget.acquire("model", 2, 8, || {
                    tx.send(()).unwrap();
                    control.is_canceled()
                })
            });
            rx.recv().unwrap();
            // A different output/capacity key cannot take the two spare threads.
            rx.recv_timeout(Duration::from_secs(3)).unwrap();
            control.request_cancel();
            assert!(waiter.join().unwrap().is_err());
        });
        let other = budget.acquire("other", 2, 2, || false).unwrap();
        assert_eq!(other.threads.get(), 2);
        // With the global budget exhausted, even a third model cannot
        // receive a zero-width permit. Cancel on the second poll.
        let polls = std::cell::Cell::new(0);
        assert!(
            budget
                .acquire("third", 2, 8, || {
                    polls.set(polls.get() + 1);
                    polls.get() > 1
                })
                .is_err()
        );
        assert!(budget.usage.lock().unwrap().queue.is_empty());
        drop((first, second, other));
        let usage = budget.usage.lock().unwrap();
        assert_eq!(usage.threads, 0);
        assert!(usage.sessions.is_empty() && usage.queue.is_empty());
    }

    #[test]
    fn mixed_budgets_do_not_strand_a_wide_graph_on_the_last_two_threads() {
        let budget = ProcessCpuThreadBudget::new(8);
        let small = budget.acquire("model", 2, 2, || false).unwrap();
        // The default (unset) request resolves to the process limit.
        let default = budget.acquire("model", 2, budget.limit, || false).unwrap();
        assert_eq!(default.threads.get(), 6);
        drop(small);

        let (tx, rx) = mpsc::channel();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        std::thread::scope(|scope| {
            let wide = scope.spawn(|| {
                budget.acquire("model", 2, 8, || {
                    tx.send(()).unwrap();
                    std::time::Instant::now() > deadline
                })
            });
            // The second poll proves that admission really blocked.
            for _ in 0..2 {
                rx.recv_timeout(Duration::from_secs(2)).unwrap();
            }
            let medium = scope
                .spawn(|| budget.acquire("model", 2, 4, || std::time::Instant::now() > deadline));
            drop(default);
            let permit = wide.join().unwrap().unwrap();
            assert!(permit.threads.get() >= 4);
            drop(permit);
            assert_eq!(medium.join().unwrap().unwrap().threads.get(), 4);
        });
        assert_eq!(budget.usage.lock().unwrap().threads, 0);
    }

    #[test]
    fn two_queued_wide_peers_can_still_start_together() {
        let budget = ProcessCpuThreadBudget::new(8);
        let owner = budget.acquire("model", 2, 8, || false).unwrap();
        budget.preparing.store(2, Ordering::Relaxed);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let enqueue = || {
                scope.spawn(|| {
                    let signaled = Cell::new(false);
                    budget.acquire("model", 2, 8, || {
                        if !signaled.replace(true) {
                            tx.send(()).unwrap();
                        }
                        std::time::Instant::now() > deadline
                    })
                })
            };
            let first = enqueue();
            let second = enqueue();
            for _ in 0..2 {
                rx.recv_timeout(Duration::from_secs(2)).unwrap();
            }
            drop(owner);
            let first = first.join().unwrap().unwrap();
            let second = second.join().unwrap().unwrap();
            assert_eq!((first.threads.get(), second.threads.get()), (4, 4));
        });
    }

    #[test]
    fn a_wide_tail_can_share_the_budget_with_a_capped_peer() {
        let budget = ProcessCpuThreadBudget::new(8);
        let small = budget.acquire("model", 2, 2, || false).unwrap();
        let default = budget.acquire("model", 2, budget.limit, || false).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let expired = || std::time::Instant::now() > deadline;
        let (first_tx, first_rx) = mpsc::channel();
        let (tail_tx, tail_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let capped = scope.spawn(|| {
                budget.acquire("model", 2, 4, || {
                    first_tx.send(()).unwrap();
                    expired()
                })
            });
            first_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let tail = scope.spawn(|| {
                budget.acquire("model", 2, 8, || {
                    tail_tx.send(()).unwrap();
                    expired()
                })
            });
            tail_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            drop(default);
            let capped = capped.join().unwrap().unwrap();
            drop(small);
            let tail = tail.join().unwrap().unwrap();
            assert_eq!((capped.threads.get(), tail.threads.get()), (4, 4));
        });
    }

    #[test]
    fn a_full_model_does_not_block_other_models_and_cancellation_unlinks_the_head() {
        let budget = ProcessCpuThreadBudget::new(8);
        let _owner = budget.acquire("full", 1, 2, || false).unwrap();
        let cancel = crate::TranscriptionControl::new();
        let (tx, rx) = mpsc::channel();
        let (done, exited) = mpsc::channel();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                let result = budget.acquire("full", 1, 8, || {
                    tx.send(()).unwrap();
                    cancel.is_canceled() || std::time::Instant::now() > deadline
                });
                assert!(result.is_err());
                done.send(()).unwrap();
            });
            rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let other = budget
                .acquire("other", 2, 8, || std::time::Instant::now() > deadline)
                .unwrap();
            assert_eq!(other.threads.get(), 6);
            assert!(!budget.usage.lock().unwrap().queue[0].bypassed);
            cancel.request_cancel();
            // Neither owner has released its permit or notified the condvar.
            exited.recv_timeout(Duration::from_millis(250)).unwrap();
            waiter.join().unwrap();
            assert!(budget.usage.lock().unwrap().queue.is_empty());
        });
    }

    #[test]
    fn backfill_is_bounded_and_does_not_steal_a_released_share() {
        let budget = ProcessCpuThreadBudget::new(8);
        let owner = budget.acquire("busy", 2, 6, || false).unwrap();
        let (tx, rx) = mpsc::channel();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        std::thread::scope(|scope| {
            let wide = scope.spawn(|| {
                budget.acquire("wide", 2, 8, || {
                    tx.send(()).unwrap();
                    std::time::Instant::now() > deadline
                })
            });
            rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let fill = budget
                .acquire("small", 2, 2, || std::time::Instant::now() > deadline)
                .unwrap();
            assert_eq!(budget.usage.lock().unwrap().threads, 8);
            drop(fill);
            let poll = std::cell::Cell::new(false);
            assert!(budget.acquire("late", 2, 1, || poll.replace(true)).is_err());
            drop(owner);
            assert_eq!(wide.join().unwrap().unwrap().threads.get(), 8);
        });
    }

    #[test]
    fn odd_budget_admits_both_peers_without_rounding_the_minimum_up() {
        let budget = ProcessCpuThreadBudget::new(7);
        budget.preparing.store(2, Ordering::Relaxed);
        let first = budget.acquire("model", 2, 7, || false).unwrap();
        budget.preparing.store(1, Ordering::Relaxed);
        let poll = Cell::new(false);
        let second = budget
            .acquire("model", 2, 7, || poll.replace(true))
            .unwrap();
        assert_eq!((first.threads.get(), second.threads.get()), (4, 3));
    }

    #[test]
    fn stage_growth_respects_preparing_peers_and_decoder_demand() {
        let budget = ProcessCpuThreadBudget::new(8);
        budget.preparing.store(2, Ordering::Relaxed);
        let permit = budget.acquire("model", 2, 7, || false).unwrap();
        budget.preparing.store(1, Ordering::Relaxed);
        permit.expand(7);
        assert_eq!(permit.threads.get(), 4);
        budget.preparing.store(0, Ordering::Relaxed);
        permit.expand(4);
        assert_eq!(budget.usage.lock().unwrap().threads, 4);
        permit.expand(5);
        assert_eq!(permit.threads.get(), 5);
    }

    #[test]
    fn stage_growth_obeys_request_and_process_limits_and_returns_every_thread() {
        let budget = ProcessCpuThreadBudget::new(8);
        let other = budget.acquire("other", 2, 4, || false).unwrap();
        let permit = budget.acquire("model", 2, 7, || false).unwrap();
        permit.expand(8);
        assert_eq!(permit.threads.get(), 4);
        drop(other);
        permit.expand(8);
        assert_eq!(permit.threads.get(), 7);
        assert_eq!(budget.usage.lock().unwrap().threads, 7);
        drop(permit);
        assert_eq!(budget.usage.lock().unwrap().threads, 0);
    }

    #[test]
    fn a_long_checkout_reserves_cpu_only_during_each_operation() {
        const MODEL: &str = "operation-cpu-scope-test";
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let pool = SessionPool::new(MODEL, SessionPoolLimits::new(1, 1024, 1));
        let control = crate::TranscriptionControl::new();
        let stream = pool
            .checkout_session_scoped(
                (),
                SessionRequest {
                    content_id: MODEL,
                    control: &control,
                    cpu: Some([GgmlCpuGraphConfig::conservative_default(); 2]),
                    max_sessions: 1,
                },
                CpuPermitScope::Operation { cpu_lane: true },
                || Ok(()),
                None,
                || Ok(SystemMemoryAllocationQuote::new(MODEL, 0, 0).unwrap()),
                || Ok(std::thread::current().id()),
                |_| Ok(0),
                |error| error,
            )
            .unwrap();
        let can_take_model_slot = || {
            let calls = Cell::new(0);
            ProcessCpuThreadBudget::process()
                .acquire(MODEL, 1, 1, || {
                    calls.set(calls.get() + 1);
                    calls.get() > 1
                })
                .is_ok()
        };
        assert!(can_take_model_slot(), "an idle stream owns no CPU permit");
        std::thread::scope(|scope| {
            let cancel = Arc::new(crate::TranscriptionControl::new());
            let file_control = Arc::clone(&cancel);
            let (entered, waiting) = mpsc::channel();
            let pool = &pool;
            let services = &services;
            let file = scope.spawn(move || {
                let _root = install_native_execution_services(services);
                NEXT_CHECKOUT_WAIT.set(Some(entered));
                pool.checkout_session_scoped(
                    (),
                    SessionRequest {
                        content_id: MODEL,
                        control: &file_control,
                        cpu: Some([GgmlCpuGraphConfig::conservative_default(); 2]),
                        max_sessions: 1,
                    },
                    // Shared/device admission still waits for the sole owner.
                    CpuPermitScope::Session { cpu_lane: false },
                    || Ok(()),
                    None,
                    || unreachable!("the file is waiting for the stream's owner"),
                    || unreachable!(),
                    |_| Ok(0),
                    |error| error,
                )
            });
            let available = waiting
                .recv_timeout(Duration::from_secs(5))
                .map(|()| can_take_model_slot());
            cancel.request_cancel();
            assert!(file.join().unwrap().is_err());
            assert!(
                available.unwrap(),
                "an owner waiter cannot hold the stream's CPU permit"
            );
        });
        let budget = ProcessCpuThreadBudget::process();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let file = budget
            .acquire(MODEL, 1, budget.limit, || {
                std::time::Instant::now() >= deadline
            })
            .unwrap();
        assert_eq!(file.threads.get(), budget.limit);
        let mut stream = stream;
        for _ in 0..2 {
            let (entered, waiting) = mpsc::channel();
            let (resume, barrier) = mpsc::channel();
            let services = Arc::clone(&services);
            let job = std::thread::spawn(move || {
                let _root = install_native_execution_services(&services);
                let _threads = install_request_inference_threads_override(Some(1));
                stream
                    .run(Stage::Encoder, move |owner| {
                        assert_eq!(*owner, std::thread::current().id());
                        assert_eq!(request_inference_threads_override(), Some(1));
                        entered.send(()).unwrap();
                        barrier.recv_timeout(Duration::from_secs(5))
                    })
                    .unwrap()
                    .unwrap();
                stream
            });
            waiting.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(budget.usage.lock().unwrap().threads > budget.limit);
            resume.send(()).unwrap();
            stream = job.join().unwrap();
            assert_eq!(budget.usage.lock().unwrap().threads, budget.limit);
        }
        drop(file);
        assert_eq!(budget.usage.lock().unwrap().threads, 0);
    }

    #[test]
    fn an_operation_overage_blocks_later_files_until_cpu_returns() {
        let budget = ProcessCpuThreadBudget::new(8);
        let file = budget.acquire("model", 1, 8, || false).unwrap();
        let push = budget.acquire_operation(2, 8);
        assert_eq!(push.threads.get(), 4);
        push.expand(8);
        assert_eq!(budget.usage.lock().unwrap().threads, 12);
        let (polling, queued) = mpsc::channel();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                budget.acquire("other", 1, 8, || {
                    let _ = polling.send(());
                    std::time::Instant::now() >= deadline
                })
            });
            for _ in 0..2 {
                queued.recv_timeout(Duration::from_secs(2)).unwrap();
            }
            drop((push, file));
            assert_eq!(waiter.join().unwrap().unwrap().threads.get(), 8);
        });
        assert_eq!(budget.usage.lock().unwrap().threads, 0);
    }

    #[test]
    fn a_journal_cannot_release_a_failed_session_before_owner_destruction() {
        struct BlockingOwner(mpsc::Sender<()>, mpsc::Receiver<()>);
        impl Drop for BlockingOwner {
            fn drop(&mut self) {
                self.0.send(()).unwrap();
                self.1.recv_timeout(Duration::from_secs(5)).unwrap();
            }
        }
        let (entered, dropping) = mpsc::channel();
        let (release, barrier) = mpsc::channel();
        let (returned, done) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let services = test_native_execution_services();
            let _root = install_native_execution_services(&services);
            let journal = super::super::ExecutionCacheJournalScope::begin();
            let pool = SessionPool::new("journal-session-test", SessionPoolLimits::new(2, 1024, 1));
            let session = pool
                .checkout_session(
                    32usize,
                    SessionRequest {
                        content_id: "blocked-drop",
                        control: &crate::TranscriptionControl::new(),
                        cpu: Some([GgmlCpuGraphConfig::conservative_default(); 2]),
                        max_sessions: 1,
                    },
                    || Ok(SystemMemoryAllocationQuote::new("journal-session", 0, 0).unwrap()),
                    move || Ok(BlockingOwner(entered, barrier)),
                    |_| Ok(0),
                    |e| e.to_string(),
                )
                .unwrap();
            assert_eq!(
                session
                    .run(Stage::Encoder, |_| Err::<(), _>("abort"))
                    .unwrap(),
                Err("abort")
            );
            drop(session);
            returned.send(()).unwrap();
            journal.finish(false);
        });
        dropping.recv_timeout(Duration::from_secs(5)).unwrap();
        let early = done.recv_timeout(Duration::from_millis(100));
        // The admission key excludes decoder capacity. Another shape cannot
        // take this pack's slot until the failed owner's Drop finishes.
        let calls = std::cell::Cell::new(0);
        let other = ProcessCpuThreadBudget::process().acquire("blocked-drop", 1, 1, || {
            calls.set(calls.get() + 1);
            calls.get() > 1
        });
        release.send(()).unwrap();
        worker.join().unwrap();
        assert_eq!(early, Err(mpsc::RecvTimeoutError::Timeout));
        assert!(other.is_err());
        assert!(
            ProcessCpuThreadBudget::process()
                .acquire("blocked-drop", 1, 1, || false)
                .is_ok()
        );
    }

    #[test]
    fn one_owner_runs_both_stages_and_rebuilds_only_the_poisoned_session() {
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let pool = SessionPool::new("session-test", SessionPoolLimits::new(2, 1024, 1));
        let control = crate::TranscriptionControl::new();
        let config = GgmlCpuGraphConfig::conservative_default();
        let model = Arc::new(AtomicUsize::new(0));
        let borrow = || {
            let weights = Arc::clone(&model);
            pool.checkout_session(
                1usize,
                SessionRequest {
                    content_id: "session-fixture",
                    control: &control,
                    cpu: Some([config; 2]),
                    max_sessions: 1,
                },
                || Ok(SystemMemoryAllocationQuote::new("session", 0, 0).unwrap()),
                move || {
                    weights.fetch_add(1, Ordering::SeqCst);
                    Ok((weights, std::thread::current().id()))
                },
                |_| Ok(0),
                |e| e.to_string(),
            )
            .unwrap()
        };
        let original = request_inference_threads_override();
        for _ in 0..2 {
            let session = borrow();
            for stage in [Stage::Encoder, Stage::Decoder] {
                let _request = install_request_inference_threads_override(Some(1));
                session
                    .run(stage, |(_, owner)| {
                        assert_eq!(*owner, std::thread::current().id());
                        assert_eq!(request_inference_threads_override(), Some(1));
                        Ok::<_, ()>(())
                    })
                    .unwrap()
                    .unwrap();
            }
        }
        assert_eq!(model.load(Ordering::SeqCst), 1);
        assert!(
            borrow()
                .run(Stage::Decoder, |_| Err::<(), _>("failed compute"))
                .unwrap()
                .is_err()
        );
        assert_eq!(Arc::strong_count(&model), 1);
        drop(borrow());
        assert_eq!(model.load(Ordering::SeqCst), 2);
        pool.clear();
        assert_eq!(Arc::strong_count(&model), 1);
        assert_eq!(request_inference_threads_override(), original);
    }
}

mod pool {
    use std::collections::{HashMap, VecDeque};
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use super::{
        BorrowClass, SessionError as Error, SessionPoolLimits as Limits,
        SharedSessionPoolLimits as SharedLimits,
    };
    use crate::ggml_runtime::{InheritedJobCancelGuard, thread_job_cancel_flag};
    use crate::models::admitted_host_object_cache::{
        AdmittedHostObjectCacheLimits, SingleFlightWeightedCache, SingleFlightWeightedLookup,
    };
    use crate::models::native_execution_services::{
        ExecutionCacheAttemptId, NativeExecutionContextGuard, current_execution_cache_attempt_id,
        current_execution_lane, current_native_execution_context, current_runtime_receipts,
        in_offline_batch, install_native_execution_context, stage_execution_cache_commit,
        stage_execution_cache_rollback,
    };
    use crate::models::runtime_receipts::RuntimeOwnerDescriptor;
    use crate::models::system_memory_owner::SystemMemoryOwner;

    fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
        match payload.downcast::<String>() {
            Ok(message) => *message,
            Err(other) => other
                .downcast_ref::<&str>()
                .copied()
                .unwrap_or("<non-string panic payload>")
                .to_owned(),
        }
    }

    fn descriptor(name: &str, key: &impl Hash) -> Option<RuntimeOwnerDescriptor> {
        let collector = current_runtime_receipts()?;
        // Never pass model paths, content IDs or arbitrary key Debug output to receipts.
        let [a, b] = [0_u8, 1].map(|tag| {
            let mut hasher = DefaultHasher::new();
            tag.hash(&mut hasher);
            key.hash(&mut hasher);
            hasher.finish()
        });
        let lane = current_execution_lane().and_then(|lane| lane.receipt_projection(&collector));
        collector.owner_descriptor(
            "pinned-runtime-actor",
            Some(&format!("{a:016x}{b:016x}")),
            Some(name),
            lane,
        )
    }

    // Capture at submission, not at worker creation: both the CPU grant and the
    // cancellation source can change between successive calls on the same owner.
    fn job_context() -> impl FnOnce() -> (
        Option<NativeExecutionContextGuard>,
        Option<InheritedJobCancelGuard>,
    ) {
        let context = current_native_execution_context();
        let cancel = thread_job_cancel_flag();
        move || {
            (
                context.map(install_native_execution_context),
                cancel.as_ref().map(InheritedJobCancelGuard::arm),
            )
        }
    }

    enum Startup<E> {
        Ready(u64),
        Failed(E),
        Panicked(String),
    }

    enum Command<R> {
        Run(Box<dyn FnOnce(&mut R) -> bool + Send>),
        Reuse(Option<ExecutionCacheAttemptId>),
        Stop,
    }

    struct Worker<R> {
        tx: mpsc::Sender<Command<R>>,
        id: thread::ThreadId,
        join: Mutex<Option<JoinHandle<()>>>,
        alive: Arc<AtomicBool>,
        bytes: u64,
    }

    impl<R> Worker<R> {
        fn join(&self) {
            if self.id != thread::current().id()
                && let Some(handle) = self.join.lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                let _ = handle.join();
            }
        }
    }

    impl<R> Drop for Worker<R> {
        fn drop(&mut self) {
            // An operation may itself drop the last shared handle. In that case
            // Stop still follows accepted work, but joining would deadlock.
            let _ = self.tx.send(Command::Stop);
            self.join();
        }
    }

    /// Only commands cross threads. R, its memory lease and the owner receipt
    /// are created and destroyed on the backend thread, in that destruction order.
    pub(crate) struct SessionWorker<R> {
        worker: Arc<Worker<R>>,
        rollback: Option<Arc<dyn Fn() + Send + Sync>>,
    }

    type Reply<O> = mpsc::Receiver<Result<O, Error>>;

    #[cfg(test)]
    thread_local! {
        pub(crate) static NEXT_CHECKOUT_WAIT: std::cell::Cell<Option<mpsc::Sender<()>>> = const { std::cell::Cell::new(None) };
        // Let a test cancel an in-flight command only after its peer is queued.
        pub(crate) static NEXT_SUBMISSION: std::cell::Cell<Option<mpsc::Sender<thread::ThreadId>>> = const { std::cell::Cell::new(None) };
    }

    impl<R> std::fmt::Debug for SessionWorker<R> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_tuple("SessionWorker")
                .field(&self.worker.id)
                .finish()
        }
    }

    impl<R: 'static> SessionWorker<R> {
        fn start<E: Send + 'static>(
            name: &'static str,
            owner: Option<RuntimeOwnerDescriptor>,
            build: impl FnOnce() -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
            map: &impl Fn(Error) -> E,
        ) -> Result<Self, E> {
            let (tx, rx) = mpsc::channel::<Command<R>>();
            let (ready, result) = mpsc::sync_channel(1);
            let enter = job_context();
            let handle = thread::Builder::new()
                .name(name.into())
                .spawn(move || {
                    let (receipt, mut runtime) = match panic::catch_unwind(AssertUnwindSafe(|| {
                        let _guards = enter();
                        let runtime = build()?;
                        let receipt = owner.and_then(|desc| {
                            current_runtime_receipts().map(|collector| {
                                collector.start_owner(desc, current_execution_cache_attempt_id())
                            })
                        });
                        Ok::<_, E>((receipt, runtime))
                    })) {
                        Ok(Ok(pair)) => pair,
                        Ok(Err(error)) => {
                            let _ = ready.send(Startup::Failed(error));
                            return;
                        }
                        Err(payload) => {
                            let _ = ready.send(Startup::Panicked(panic_message(payload)));
                            return;
                        }
                    };
                    if ready
                        .send(Startup::Ready(runtime.committed_requested_bytes()))
                        .is_err()
                    {
                        return;
                    }
                    drop(ready);
                    while let Ok(command) = rx.recv() {
                        match command {
                            Command::Run(run) => {
                                if !run(&mut runtime) {
                                    break;
                                }
                            }
                            Command::Reuse(id) => {
                                if let Some(owner) = &receipt {
                                    owner.record_reuse(id);
                                }
                            }
                            Command::Stop => break,
                        }
                    }
                    drop(runtime);
                    drop(receipt);
                })
                .map_err(|e| {
                    map(Error::WorkerSpawnFailed {
                        reason: e.to_string(),
                    })
                })?;
            let bytes = match result.recv() {
                Ok(Startup::Ready(bytes)) => bytes,
                failed => {
                    let _ = handle.join();
                    return Err(match failed {
                        Ok(Startup::Failed(error)) => error,
                        Ok(Startup::Panicked(message)) => map(Error::BuildPanicked { message }),
                        _ => map(Error::WorkerTerminated),
                    });
                }
            };
            Ok(Self {
                worker: Arc::new(Worker {
                    tx,
                    id: handle.thread().id(),
                    join: Mutex::new(Some(handle)),
                    alive: Arc::new(AtomicBool::new(true)),
                    bytes,
                }),
                rollback: None,
            })
        }

        fn alive(&self) -> bool {
            self.worker.alive.load(Ordering::Acquire)
        }

        pub(crate) fn join_if_terminated(&self) {
            if !self.alive() {
                self.worker.join();
            }
        }

        fn reuse(&self) {
            let _ = self
                .worker
                .tx
                .send(Command::Reuse(current_execution_cache_attempt_id()));
        }

        fn submit<O: Send + 'static>(
            &self,
            operation: impl FnOnce(&mut R) -> O + Send + 'static,
            reusable: fn(&O) -> bool,
        ) -> Result<Reply<O>, Error> {
            if self.worker.id == thread::current().id() {
                return Err(Error::ReentrantCall);
            }
            if !self.alive() {
                return Err(Error::WorkerTerminated);
            }
            if let Some(rollback) = &self.rollback
                && current_execution_cache_attempt_id().is_some()
            {
                let rollback = Arc::clone(rollback);
                stage_execution_cache_rollback(move || rollback());
            }
            let alive = Arc::clone(&self.worker.alive);
            let (send, reply) = mpsc::sync_channel(1);
            let enter = job_context();
            let run = move |runtime: &mut R| {
                let result = panic::catch_unwind(AssertUnwindSafe(|| {
                    let _guards = enter();
                    operation(runtime)
                }))
                .map_err(|payload| Error::OperationPanicked {
                    message: panic_message(payload),
                });
                let keep = result.as_ref().is_ok_and(reusable);
                if !keep {
                    alive.store(false, Ordering::Release);
                }
                let _ = send.send(result);
                keep
            };
            self.worker
                .tx
                .send(Command::Run(Box::new(run)))
                .map_err(|_| Error::WorkerTerminated)?;
            #[cfg(test)]
            if let Some(sender) = NEXT_SUBMISSION.take() {
                let _ = sender.send(self.worker.id);
            }
            Ok(reply)
        }

        pub(crate) fn call_mut<O: Send + 'static>(
            &self,
            operation: impl FnOnce(&mut R) -> O + Send + 'static,
        ) -> Result<O, Error> {
            receive(self.submit(operation, |_| true)?)
        }

        pub(crate) fn call_mut_fallible<O: Send + 'static, E: Send + 'static>(
            &self,
            operation: impl FnOnce(&mut R) -> Result<O, E> + Send + 'static,
        ) -> Result<Result<O, E>, Error> {
            receive(self.submit(operation, Result::is_ok)?)
        }

        #[cfg(test)]
        pub(crate) fn call_mut_then_terminate<O: Send + 'static>(
            &self,
            operation: impl FnOnce(&mut R) -> O + Send + 'static,
        ) -> Result<O, Error> {
            receive(self.submit(operation, |_| false)?)
        }
    }

    fn receive<O>(reply: Reply<O>) -> Result<O, Error> {
        reply.recv().map_err(|_| Error::WorkerTerminated)?
    }

    #[derive(Default)]
    struct Entry {
        generation: u64,
        building: bool,
        instances: usize,
        live_cpu: usize,
        file_cpu: usize,
        offline_claims: Vec<ExecutionCacheAttemptId>,
    }

    struct State<K, R> {
        entries: HashMap<K, Entry>,
        // One small, bounded queue is both the lookup index and the LRU.
        idle: VecDeque<(K, SessionWorker<R>)>,
        bytes: u64,
    }

    impl<K, R> State<K, R> {
        fn take(&mut self, index: usize) -> (K, SessionWorker<R>) {
            let item = self.idle.remove(index).expect("index in idle queue");
            self.bytes -= item.1.worker.bytes;
            item
        }

        fn make_room(&mut self, limits: Limits, bytes: u64) -> Vec<(K, SessionWorker<R>)> {
            let mut victims = Vec::new();
            // Only called for retainable quotes/owners, so subtraction is safe.
            while self.idle.len() >= limits.max_idle_entries
                || self.bytes > limits.max_idle_committed_requested_bytes - bytes
            {
                victims.push(self.take(0));
            }
            victims
        }
    }

    struct Pool<K, R> {
        state: Mutex<State<K, R>>,
        wake: Condvar,
        limits: Limits,
        name: &'static str,
    }

    impl<K: Eq + Hash, R> Pool<K, R> {
        fn fits(&self, bytes: u64) -> bool {
            self.limits.max_idle_entries != 0
                && bytes <= self.limits.max_idle_committed_requested_bytes
        }

        fn release(
            &self,
            key: &K,
            claim: Option<ExecutionCacheAttemptId>,
            building: bool,
            class: BorrowClass,
        ) {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = state
                .entries
                .get_mut(key)
                .expect("live instance owns its entry");
            if building {
                entry.building = false;
            }
            if let Some(id) = claim {
                entry.offline_claims.retain(|other| *other != id);
            }
            entry.instances -= 1;
            entry.live_cpu -= usize::from(matches!(class, BorrowClass::CpuLive));
            entry.file_cpu -= usize::from(matches!(class, BorrowClass::CpuFile));
            if entry.instances == 0 {
                state.entries.remove(key);
            }
            self.wake.notify_all();
        }

        fn retire(&self, victims: Vec<(K, SessionWorker<R>)>) {
            for (key, worker) in victims {
                // GPU teardown must finish without the lock, but inside the cap.
                drop(worker);
                self.release(&key, None, false, BorrowClass::Shared);
            }
        }
    }

    // The same permit spans checkout and journal staging. If the
    // callback is discarded (rollback or worker without a journal), Drop retires
    // the worker instead of publishing it. An idle entry keeps the instance count.
    struct Lease<K: Eq + Hash, R> {
        pool: Arc<Pool<K, R>>,
        key: K,
        claim: Option<ExecutionCacheAttemptId>,
        class: BorrowClass,
        generation: u64,
        retain: bool,
        publish_if: Option<Box<dyn FnOnce() -> bool + Send + Sync>>,
        worker: Option<SessionWorker<R>>,
    }

    impl<K: Eq + Hash, R> Drop for Lease<K, R> {
        fn drop(&mut self) {
            if let Some(worker) = self.worker.take() {
                drop(worker);
                self.pool.release(&self.key, self.claim, false, self.class);
            }
        }
    }

    impl<K: Eq + Hash + Clone, R: 'static> Lease<K, R> {
        fn publish(mut self) {
            let worker = self.worker.as_ref().expect("completed checkout");
            let bytes = worker.worker.bytes;
            if !self.retain || !self.pool.fits(bytes) || !worker.alive() {
                return;
            }
            // The journal may defer publication past the borrower's Drop.
            // Check the file generation here, without holding the pool lock.
            if self.publish_if.take().is_some_and(|check| !check()) {
                return;
            }
            let Ok(mut state) = self.pool.state.lock() else {
                return;
            };
            let entry = state.entries.get_mut(&self.key).expect("checked out key");
            if entry.generation != self.generation {
                return;
            }
            if let Some(id) = self.claim {
                entry.offline_claims.retain(|other| *other != id);
            }
            entry.live_cpu -= usize::from(matches!(self.class, BorrowClass::CpuLive));
            entry.file_cpu -= usize::from(matches!(self.class, BorrowClass::CpuFile));
            let victims = state.make_room(self.pool.limits, bytes);
            state.bytes += bytes;
            state
                .idle
                .push_back((self.key.clone(), self.worker.take().unwrap()));
            drop(state);
            self.pool.wake.notify_all();
            self.pool.retire(victims);
        }
    }

    pub(crate) struct SessionCheckout<K: Clone + Eq + Hash + Send + 'static, R: 'static> {
        lease: Option<Lease<K, R>>,
    }

    impl<K: Clone + Eq + Hash + Send + 'static, R: 'static> std::ops::Deref for SessionCheckout<K, R> {
        type Target = SessionWorker<R>;

        fn deref(&self) -> &Self::Target {
            self.lease
                .as_ref()
                .and_then(|lease| lease.worker.as_ref())
                .expect("live checkout")
        }
    }

    impl<K: Clone + Eq + Hash + Send + 'static, R: 'static> SessionCheckout<K, R> {
        pub(super) fn discard_on_return(&mut self) {
            self.lease.as_mut().expect("live checkout").retain = false;
        }

        pub(super) fn set_publish_check(
            &mut self,
            check: Option<Box<dyn FnOnce() -> bool + Send + Sync>>,
        ) {
            self.lease.as_mut().expect("live checkout").publish_if = check;
        }
    }

    impl<K: Clone + Eq + Hash + Send + 'static, R: 'static> Drop for SessionCheckout<K, R> {
        fn drop(&mut self) {
            if let Some(lease) = self.lease.take() {
                stage_execution_cache_commit(move || lease.publish());
            }
        }
    }

    pub(crate) struct SessionPool<K, R>(Arc<Pool<K, R>>);

    impl<K, R> Clone for SessionPool<K, R> {
        fn clone(&self) -> Self {
            Self(Arc::clone(&self.0))
        }
    }

    impl<K, R> std::fmt::Debug for SessionPool<K, R> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("SessionPool")
                .field("name", &self.0.name)
                .finish_non_exhaustive()
        }
    }

    impl<K: Clone + Eq + Hash + Send + 'static, R: 'static> SessionPool<K, R> {
        pub(crate) fn new(name: &'static str, limits: Limits) -> Self {
            assert!(limits.max_instances_per_key > 0);
            Self(Arc::new(Pool {
                state: Mutex::new(State {
                    entries: HashMap::new(),
                    idle: VecDeque::new(),
                    bytes: 0,
                }),
                wake: Condvar::new(),
                limits,
                name,
            }))
        }

        pub(crate) fn has_idle(&self, key: &K) -> bool {
            self.0.state.lock().is_ok_and(|state| {
                state
                    .idle
                    .iter()
                    .any(|(k, worker)| k == key && worker.alive())
            })
        }

        pub(crate) fn clear(&self) {
            self.evict_where(|_| true);
        }

        pub(crate) fn evict_where(&self, mut predicate: impl FnMut(&K) -> bool) {
            let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut victims = Vec::new();
            let mut keys = Vec::new();
            for (key, entry) in &mut state.entries {
                if predicate(key) {
                    entry.generation = entry.generation.wrapping_add(1);
                    keys.push(key.clone());
                }
            }
            for i in (0..state.idle.len()).rev() {
                if keys.contains(&state.idle[i].0) {
                    victims.push(state.take(i));
                }
            }
            drop(state);
            self.0.wake.notify_all();
            self.0.retire(victims);
        }

        #[cfg(test)]
        pub(crate) fn usage_for_test(&self) -> (usize, u64) {
            let state = self.0.state.lock().unwrap();
            (state.idle.len(), state.bytes)
        }

        pub(crate) fn checkout_or_try_build_with<E: Send + 'static, A: Send + 'static>(
            &self,
            key: K,
            quote: impl FnOnce() -> Result<(u64, A), E>,
            build: impl FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
            map: impl Fn(Error) -> E,
        ) -> Result<SessionCheckout<K, R>, E> {
            self.checkout_bounded(
                key,
                None,
                usize::MAX,
                BorrowClass::Shared,
                || Ok(()),
                quote,
                build,
                map,
            )
        }

        pub(crate) fn checkout_or_try_build_with_owner_receipt<
            E: Send + 'static,
            A: Send + 'static,
        >(
            &self,
            key: K,
            owner: Option<RuntimeOwnerDescriptor>,
            quote: impl FnOnce() -> Result<(u64, A), E>,
            build: impl FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
            map: impl Fn(Error) -> E,
        ) -> Result<SessionCheckout<K, R>, E> {
            self.checkout_bounded(
                key,
                owner,
                usize::MAX,
                BorrowClass::Shared,
                || Ok(()),
                quote,
                build,
                map,
            )
        }

        /// `max_instances` can narrow the pool limit for one placement, never widen it.
        pub(in super::super) fn checkout_bounded<E: Send + 'static, A: Send + 'static>(
            &self,
            key: K,
            owner: Option<RuntimeOwnerDescriptor>,
            max_instances: usize,
            class: BorrowClass,
            check: impl Fn() -> Result<(), E>,
            quote: impl FnOnce() -> Result<(u64, A), E>,
            build: impl FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
            map: impl Fn(Error) -> E,
        ) -> Result<SessionCheckout<K, R>, E> {
            let pool = &self.0;
            let cancel = thread_job_cancel_flag();
            let offline = in_offline_batch();
            let claim = offline.then(current_execution_cache_attempt_id).flatten();
            let limit = pool.limits.max_instances_per_key.min(max_instances);
            let poisoned = |_| map(Error::CachePoisoned);
            let (generation, idle) = loop {
                check()?;
                if cancel
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    return Err(map(Error::PoolFailure {
                        reason: "transcription canceled while waiting for a runtime owner".into(),
                    }));
                }
                let mut state = pool.state.lock().map_err(poisoned)?;
                let entry = state.entries.entry(key.clone()).or_default();
                if claim.is_some_and(|id| entry.offline_claims.contains(&id)) {
                    drop(state);
                    return Err(map(Error::PoolFailure {
                        reason: "offline candidate already holds this runtime owner until commit"
                            .into(),
                    }));
                }
                let generation = entry.generation;
                // CPU live and file borrows have independent active quotas;
                // idle actors can be reassigned to either class.
                let available = match class {
                    BorrowClass::CpuLive => entry.live_cpu < pool.limits.max_instances_per_key,
                    BorrowClass::CpuFile => entry.file_cpu < limit,
                    BorrowClass::Shared => true,
                };
                // Idle owners are common to both CPU borrowing classes.
                if available && let Some(index) = state.idle.iter().rposition(|(k, _)| k == &key) {
                    let item = state.take(index);
                    if !item.1.alive() {
                        drop(state);
                        pool.retire(vec![item]);
                        continue;
                    }
                    let entry = state.entries.get_mut(&key).unwrap();
                    entry.offline_claims.extend(claim);
                    entry.live_cpu += usize::from(matches!(class, BorrowClass::CpuLive));
                    entry.file_cpu += usize::from(matches!(class, BorrowClass::CpuFile));
                    break (generation, Some(item.1));
                }
                let entry = state.entries.get_mut(&key).unwrap();
                // CPU classes can each grow to their own quota. An offline batch
                // still adds at most one file owner, so its candidates do not
                // load duplicate weights; live owners never count against it.
                if available
                    && !entry.building
                    && match class {
                        BorrowClass::CpuLive => true,
                        BorrowClass::CpuFile => !offline || entry.file_cpu == 0,
                        BorrowClass::Shared => {
                            entry.instances < limit
                                && (!offline || entry.instances == entry.live_cpu)
                        }
                    }
                {
                    entry.offline_claims.extend(claim);
                    entry.instances += 1;
                    entry.live_cpu += usize::from(matches!(class, BorrowClass::CpuLive));
                    entry.file_cpu += usize::from(matches!(class, BorrowClass::CpuFile));
                    entry.building = true;
                    break (generation, None);
                }
                #[cfg(test)]
                if let Some(signal) = NEXT_CHECKOUT_WAIT.take() {
                    let _ = signal.send(());
                }
                // Flipping the cancellation atomic does not signal the condvar.
                if cancel.is_some() {
                    drop(
                        pool.wake
                            .wait_timeout(state, Duration::from_millis(25))
                            .map_err(|_| map(Error::CachePoisoned))?,
                    );
                } else {
                    drop(pool.wake.wait(state).map_err(poisoned)?);
                }
            };
            let (worker, retain) = if let Some(worker) = idle {
                worker.reuse();
                (worker, true)
            } else {
                let built = panic::catch_unwind(AssertUnwindSafe(|| {
                    let (bytes, allocation) = quote()?;
                    let retain = pool.fits(bytes);
                    if retain {
                        let victims = pool
                            .state
                            .lock()
                            .map_err(poisoned)?
                            .make_room(pool.limits, bytes);
                        pool.retire(victims);
                    }
                    let owner = owner.or_else(|| descriptor(pool.name, &key));
                    let worker =
                        SessionWorker::start(pool.name, owner, move || build(allocation), &map)?;
                    Ok::<_, E>((worker, retain))
                }));
                match built {
                    Ok(Ok(result)) => {
                        let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                        state.entries.get_mut(&key).unwrap().building = false;
                        pool.wake.notify_all();
                        result
                    }
                    Ok(Err(error)) => {
                        pool.release(&key, claim, true, class);
                        return Err(error);
                    }
                    Err(payload) => {
                        pool.release(&key, claim, true, class);
                        return Err(map(Error::PoolFailure {
                            reason: format!(
                                "exclusive owner build panicked: {}",
                                panic_message(payload)
                            ),
                        }));
                    }
                }
            };
            crate::stage_timing::log_detail_event(
                "native_runtime",
                format_args!(
                    "stage=actor_checkout worker={} thread={:?}",
                    pool.name, worker.worker.id
                ),
            );
            Ok(SessionCheckout {
                lease: Some(Lease {
                    pool: Arc::clone(pool),
                    key,
                    generation,
                    retain,
                    claim,
                    class,
                    publish_if: None,
                    worker: Some(worker),
                }),
            })
        }
    }

    pub(crate) struct SessionCall<K: Clone + Eq + Hash + Send + 'static, R: 'static, O> {
        reply: Reply<O>,
        checkout: SessionCheckout<K, R>,
    }

    impl<K: Clone + Eq + Hash + Send + 'static, R: 'static, O> SessionCall<K, R, O> {
        pub(crate) fn join(self) -> Result<O, Error> {
            let result = receive(self.reply);
            drop(self.checkout);
            result
        }
    }

    pub(crate) fn call_session_fallible_async<K, R, O, E>(
        checkout: SessionCheckout<K, R>,
        operation: impl FnOnce(&mut R) -> Result<O, E> + Send + 'static,
    ) -> Result<SessionCall<K, R, Result<O, E>>, Error>
    where
        K: Clone + Eq + Hash + Send + 'static,
        R: 'static,
        O: Send + 'static,
        E: Send + 'static,
    {
        let reply = checkout.submit(operation, Result::is_ok)?;
        Ok(SessionCall { reply, checkout })
    }

    /// Auxiliary policies share one FIFO worker per key. Only the command endpoint
    /// lives in the cache: the rollback binding belongs to each call site and must
    /// not create a reference cycle with its cache.
    pub(crate) struct SharedSessionPool<K, R> {
        name: &'static str,
        cache: SingleFlightWeightedCache<K, Arc<Worker<R>>>,
    }

    impl<K, R> std::fmt::Debug for SharedSessionPool<K, R> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_tuple("SharedSessionPool")
                .field(&self.name)
                .finish()
        }
    }

    impl<K: Clone + Eq + Hash + Send + Sync + 'static, R: 'static> SharedSessionPool<K, R> {
        pub(crate) fn new(name: &'static str, limits: SharedLimits) -> Self {
            Self {
                name,
                cache: SingleFlightWeightedCache::new(AdmittedHostObjectCacheLimits::new(
                    limits.max_entries,
                    limits.max_committed_requested_bytes,
                )),
            }
        }

        pub(crate) fn clear(&self) {
            self.cache.clear();
        }

        pub(crate) fn evict_where(&self, predicate: impl FnMut(&K) -> bool) {
            self.cache.evict_where(predicate);
        }

        #[cfg(test)]
        pub(crate) fn get_or_try_insert_with<E: Send + 'static, A: Send + 'static>(
            &self,
            key: K,
            quote: impl FnOnce() -> Result<(u64, A), E>,
            build: impl FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
            map: impl Fn(Error) -> E,
        ) -> Result<SessionWorker<R>, E> {
            self.get_or_try_insert_with_owner_receipt(key, None, quote, build, map)
        }

        pub(crate) fn get_or_try_insert_with_owner_receipt<E: Send + 'static, A: Send + 'static>(
            &self,
            key: K,
            owner: Option<RuntimeOwnerDescriptor>,
            quote: impl FnOnce() -> Result<(u64, A), E>,
            build: impl FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
            map: impl Fn(Error) -> E,
        ) -> Result<SessionWorker<R>, E> {
            let attempt = current_execution_cache_attempt_id();
            let poisoned = |_| map(Error::CachePoisoned);
            let mut session = loop {
                match self
                    .cache
                    .lookup_or_reserve(key.clone(), attempt)
                    .map_err(poisoned)?
                {
                    SingleFlightWeightedLookup::Ready(worker) => {
                        let session = SessionWorker {
                            worker,
                            rollback: None,
                        };
                        if session.alive() {
                            session.reuse();
                            break session;
                        }
                        // A staged value is visible only to its own attempt. The
                        // same attempt may retry a failed operation before commit.
                        self.cache.evict_visible_if(&key, attempt, |old| {
                            Arc::ptr_eq(old, &session.worker)
                        });
                    }
                    SingleFlightWeightedLookup::Build(permit) => {
                        let (quoted, allocation) = quote()?;
                        let retain = permit.make_room_for(quoted).map_err(poisoned)?;
                        let owner = owner.or_else(|| descriptor(self.name, &key));
                        let session = SessionWorker::start(
                            self.name,
                            owner,
                            move || build(allocation),
                            &map,
                        )?;
                        let worker = Arc::clone(&session.worker);
                        let bytes = worker.bytes;
                        if let Some(id) = attempt {
                            let publication =
                                permit.stage(worker, bytes, retain, id).map_err(poisoned)?;
                            stage_execution_cache_commit(move || {
                                let _ = publication.commit();
                            });
                        } else {
                            permit.publish(worker, bytes, retain).map_err(poisoned)?;
                        }
                        break session;
                    }
                }
            };
            let cache = self.cache.clone();
            let expected = Arc::downgrade(&session.worker);
            session.rollback = Some(Arc::new(move || {
                cache.evict_ready_if(&key, |cached| Arc::as_ptr(cached) == expected.as_ptr());
            }));
            Ok(session)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::device::execution_memory::MemoryDomainKey;
        use crate::device::execution_policy::{
            ExecutionCandidate, ExecutionDeviceSnapshot, ExecutionPlacement,
        };
        use crate::device::execution_route::ResolvedExecutionRoute;
        use crate::ggml_runtime::{GgmlBackendKind, thread_job_cancel_requested};
        use crate::models::native_execution_services::{
            ActivationReservationContext, CandidateActivationQuoteSource,
            install_activation_reservation_context, install_candidate_activation_quote,
            install_native_execution_services, run_execution_candidate_attempt,
            test_native_execution_services,
        };
        use crate::models::system_memory_owner::{
            SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
        };
        use std::rc::Rc;
        use std::sync::atomic::AtomicUsize;

        type TestPool = SessionPool<&'static str, Rc<usize>>;
        type Checkout = SessionCheckout<&'static str, Rc<usize>>;

        fn checkout(pool: &TestPool, key: &'static str, bytes: u64) -> Checkout {
            pool.checkout_or_try_build_with(
                key,
                || Ok((bytes, ())),
                move |()| {
                    Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                        Rc::new(1),
                        bytes,
                    ))
                },
                |error| error.to_string(),
            )
            .unwrap()
        }

        #[test]
        fn canceled_job_refunds_worker_permit_memory_and_receipts_before_retry() {
            struct Pinned(Rc<thread::ThreadId>, Arc<AtomicUsize>);
            impl Drop for Pinned {
                fn drop(&mut self) {
                    assert_eq!(self.0.as_ref(), &thread::current().id());
                    self.1.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let services = test_native_execution_services();
            let _root = install_native_execution_services(&services);
            let pool = SessionPool::new("cancel-owner", Limits::new(1, 4096, 1));
            let live = Arc::new(AtomicUsize::new(0));
            let usage = || {
                services
                    .memory_broker()
                    .usage(&MemoryDomainKey::SystemMemory)
            };
            let receipts = || {
                let summary = services.runtime_receipts().summary();
                (summary.live_owner_count, summary.live_resource_count)
            };
            let before = (usage(), receipts());
            for _ in 0..2 {
                let flag = Arc::new(AtomicBool::new(false));
                let _job = InheritedJobCancelGuard::arm(&flag);
                let expected = Arc::clone(&flag);
                let count = Arc::clone(&live);
                let worker = pool
                    .checkout_or_try_build_with(
                        "private-owner-key",
                        || Ok((4096, ())),
                        move |()| {
                            assert!(Arc::ptr_eq(&thread_job_cancel_flag().unwrap(), &expected));
                            let quote =
                                SystemMemoryAllocationQuote::new("session-test", 4096, 4096)
                                    .unwrap();
                            SystemMemoryOwner::try_allocate(quote, || {
                                count.fetch_add(1, Ordering::SeqCst);
                                let runtime = Pinned(Rc::new(thread::current().id()), count);
                                Ok(SystemMemoryAllocationOutcome::new(runtime, 4096, 4096))
                            })
                            .map_err(|e| e.to_string())
                        },
                        |error| error.to_string(),
                    )
                    .unwrap();
                assert_eq!(live.load(Ordering::SeqCst), 1);
                assert_eq!(usage().committed_bytes, before.0.committed_bytes + 4096);
                assert!(receipts().0 > before.1.0);
                assert!(
                    !format!("{:?}", services.runtime_receipts().snapshot())
                        .contains("private-owner-key")
                );
                let (release, wait) = mpsc::channel();
                let task = call_session_fallible_async(worker, move |runtime| {
                    assert_eq!(runtime.0.as_ref(), &thread::current().id());
                    wait.recv().unwrap();
                    if thread_job_cancel_requested() {
                        Err("canceled")
                    } else {
                        Ok(())
                    }
                })
                .unwrap();
                flag.store(true, Ordering::Release);
                release.send(()).unwrap();
                assert_eq!(task.join().unwrap(), Err("canceled"));
                assert_eq!(live.load(Ordering::SeqCst), 0);
                assert_eq!(pool.usage_for_test(), (0, 0));
                assert!(pool.0.state.lock().unwrap().entries.is_empty());
                assert_eq!((usage(), receipts()), before);
            }
        }

        #[test]
        fn a_placement_can_narrow_but_not_widen_the_instance_limit() {
            let pool = TestPool::new("bounded", Limits::new(2, 64, 2));
            // A checkout over the limit waits, so only the late cancel ends it.
            let bounded = |max| {
                let flag = Arc::new(AtomicBool::new(false));
                let _job = InheritedJobCancelGuard::arm(&flag);
                let cancel = thread::spawn(move || {
                    thread::sleep(Duration::from_millis(100));
                    flag.store(true, Ordering::Release);
                });
                let result = pool.checkout_bounded(
                    "k",
                    None,
                    max,
                    BorrowClass::Shared,
                    || Ok(()),
                    || Ok((8, ())),
                    |()| {
                        Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                            Rc::new(1),
                            8,
                        ))
                    },
                    |error| error.to_string(),
                );
                cancel.join().unwrap();
                result
            };
            let first = bounded(1).unwrap();
            assert!(bounded(1).is_err());
            let second = bounded(usize::MAX).unwrap();
            assert!(bounded(usize::MAX).is_err());
            drop((first, second));
        }

        #[test]
        fn weighted_eviction_clear_and_oversize_do_not_republish() {
            let pool = TestPool::new("lru", Limits::new(3, 64, 2));
            drop(checkout(&pool, "a", 32));
            drop(checkout(&pool, "b", 32));
            drop(checkout(&pool, "a", 32));
            drop(checkout(&pool, "c", 32));
            assert!(pool.has_idle(&"a"));
            assert!(!pool.has_idle(&"b"));
            let old = checkout(&pool, "a", 32);
            pool.evict_where(|key| *key == "a");
            drop(old);
            drop(checkout(&pool, "huge", u64::MAX));
            assert_eq!(pool.usage_for_test(), (1, 32));
            assert!(pool.has_idle(&"c"));
            let during_clear = pool
                .checkout_or_try_build_with(
                    "d",
                    || {
                        pool.clear();
                        Ok((1, ()))
                    },
                    |()| {
                        Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                            Rc::new(2),
                            1,
                        ))
                    },
                    |error| error.to_string(),
                )
                .unwrap();
            drop(during_clear);
            assert_eq!(pool.usage_for_test(), (0, 0));
        }

        #[test]
        fn same_key_teardown_holds_capacity_without_holding_the_pool_mutex() {
            struct BlockingDrop(mpsc::Sender<()>, mpsc::Receiver<()>);
            impl Drop for BlockingDrop {
                fn drop(&mut self) {
                    self.0.send(()).unwrap();
                    self.1.recv_timeout(Duration::from_secs(5)).unwrap();
                }
            }
            let pool = SessionPool::new("teardown", Limits::new(1, 64, 1));
            let (entered, dropping) = mpsc::channel();
            let (resume, wait) = mpsc::channel();
            let checkout = pool
                .checkout_or_try_build_with(
                    1,
                    || Ok((32, ())),
                    move |()| {
                        Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                            BlockingDrop(entered, wait),
                            32,
                        ))
                    },
                    |error| error.to_string(),
                )
                .unwrap();
            drop(checkout);
            let cancel = Arc::new(AtomicBool::new(false));
            thread::scope(|scope| {
                let clear = scope.spawn(|| pool.clear());
                dropping.recv_timeout(Duration::from_secs(5)).unwrap();
                assert_eq!(pool.0.state.try_lock().unwrap().entries[&1].instances, 1);
                let waiter = scope.spawn(|| {
                    let _guard = InheritedJobCancelGuard::arm(&cancel);
                    pool.checkout_or_try_build_with(
                        1,
                        || panic!("owner still retiring"),
                        |()| unreachable!(),
                        |error| error,
                    )
                    .err()
                });
                cancel.store(true, Ordering::Release);
                assert!(matches!(
                    waiter.join().unwrap(),
                    Some(Error::PoolFailure { .. })
                ));
                resume.send(()).unwrap();
                clear.join().unwrap();
            });
            assert!(pool.0.state.lock().unwrap().entries.is_empty());
        }

        #[test]
        fn failed_build_panic_and_final_call_are_retryable() {
            let pool = TestPool::new("retry", Limits::new(1, 64, 1));
            let failed = pool.checkout_or_try_build_with(
                "a",
                || Ok((1, ())),
                |()| panic!("build"),
                |error| error,
            );
            assert!(matches!(failed, Err(Error::BuildPanicked { .. })));
            let session = checkout(&pool, "a", 32);
            let result: Result<(), Error> = session.call_mut(|_| panic!("operation"));
            assert!(matches!(result, Err(Error::OperationPanicked { .. })));
            drop(session);
            let session = checkout(&pool, "a", 32);
            assert_eq!(session.call_mut_then_terminate(|value| **value).unwrap(), 1);
            drop(session);
            assert_eq!(pool.usage_for_test(), (0, 0));
        }

        #[test]
        fn cpu_file_and_live_borrows_have_independent_limits_and_share_idle() {
            let pool = TestPool::new("cpu-independent", Limits::new(6, 256, 4));
            let borrow = |class| {
                pool.checkout_bounded(
                    "key",
                    None,
                    2,
                    class,
                    || Ok(()),
                    || Ok((32, ())),
                    |()| {
                        Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                            Rc::new(1),
                            32,
                        ))
                    },
                    |error| error,
                )
            };
            let live: Vec<_> = (0..4)
                .map(|_| borrow(BorrowClass::CpuLive).unwrap())
                .collect();
            let files: Vec<_> = (0..2)
                .map(|_| borrow(BorrowClass::CpuFile).unwrap())
                .collect();
            assert_eq!(pool.0.state.lock().unwrap().entries[&"key"].instances, 6);
            for class in [BorrowClass::CpuFile, BorrowClass::CpuLive] {
                let (wait, waiting) = mpsc::channel();
                let flag = Arc::new(AtomicBool::new(false));
                let cancel = Arc::clone(&flag);
                thread::scope(|scope| {
                    let borrow = &borrow;
                    let result = scope.spawn(move || {
                        let _guard = InheritedJobCancelGuard::arm(&cancel);
                        NEXT_CHECKOUT_WAIT.set(Some(wait));
                        borrow(class)
                    });
                    let queued = waiting.recv_timeout(Duration::from_secs(5));
                    flag.store(true, Ordering::Release);
                    assert!(result.join().unwrap().is_err());
                    queued.unwrap();
                });
            }
            drop((files, live));
            let before = pool.0.state.lock().unwrap().entries[&"key"].instances;
            drop(borrow(BorrowClass::CpuFile).unwrap());
            drop(borrow(BorrowClass::CpuLive).unwrap());
            assert_eq!(
                pool.0.state.lock().unwrap().entries[&"key"].instances,
                before
            );

            // The reverse order proves files do not consume the live quota.
            let pool = TestPool::new("cpu-independent-reverse", Limits::new(6, 256, 4));
            let borrow = |class| {
                pool.checkout_bounded(
                    "key",
                    None,
                    2,
                    class,
                    || Ok(()),
                    || Ok((32, ())),
                    |()| {
                        Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                            Rc::new(1),
                            32,
                        ))
                    },
                    |error| error,
                )
            };
            let files: Vec<_> = (0..2)
                .map(|_| borrow(BorrowClass::CpuFile).unwrap())
                .collect();
            let live: Vec<_> = (0..4)
                .map(|_| borrow(BorrowClass::CpuLive).unwrap())
                .collect();
            assert_eq!(pool.0.state.lock().unwrap().entries[&"key"].instances, 6);
            drop((files, live));
        }

        #[test]
        fn offline_build_ignores_only_long_lived_cpu_owners() {
            // A silent live stream never blocks an offline file on CPU, a second
            // offline file still waits, and device lanes wait for the stream.
            for live_cpu in [true, false] {
                let (stream_class, file_class) = if live_cpu {
                    (BorrowClass::CpuLive, BorrowClass::CpuFile)
                } else {
                    (BorrowClass::Shared, BorrowClass::Shared)
                };
                let pool = TestPool::new("offline-with-stream", Limits::new(3, 128, 3));
                let borrow = |class| {
                    pool.checkout_bounded(
                        "key",
                        None,
                        3,
                        class,
                        || Ok(()),
                        || Ok((32, ())),
                        |()| {
                            Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                                Rc::new(1),
                                32,
                            ))
                        },
                        |error| error,
                    )
                };
                let stream = borrow(stream_class).unwrap();
                let _batch = install_activation_reservation_context(Some(
                    ActivationReservationContext::mint(),
                ));
                let file = live_cpu.then(|| borrow(file_class).unwrap());
                if let Some(file) = &file {
                    assert_eq!(file.call_mut(|value| **value).unwrap(), 1);
                }
                let (wait, waiting) = mpsc::channel();
                let flag = Arc::new(AtomicBool::new(false));
                let flag_for_job = Arc::clone(&flag);
                thread::scope(|scope| {
                    let second = scope.spawn(move || {
                        let _batch = install_activation_reservation_context(Some(
                            ActivationReservationContext::mint(),
                        ));
                        let _cancel = InheritedJobCancelGuard::arm(&flag_for_job);
                        NEXT_CHECKOUT_WAIT.set(Some(wait));
                        borrow(file_class)
                    });
                    let queued = waiting.recv_timeout(Duration::from_secs(5));
                    flag.store(true, Ordering::Release);
                    assert!(second.join().unwrap().is_err());
                    queued.unwrap();
                });
                drop((file, stream));
            }
        }

        #[test]
        fn offline_claim_survives_staging_but_not_rollback() {
            let services = test_native_execution_services();
            let _root = install_native_execution_services(&services);
            let _batch =
                install_activation_reservation_context(Some(ActivationReservationContext::mint()));
            let _quote =
                install_candidate_activation_quote(CandidateActivationQuoteSource::Declared(
                    SystemMemoryAllocationQuote::new("session-test", 4096, 4096).unwrap(),
                ));
            let candidate = ExecutionCandidate {
                device: ExecutionDeviceSnapshot {
                    route: ResolvedExecutionRoute::cpu(),
                    ggml_kind: GgmlBackendKind::Cpu,
                    memory: None,
                    buffer_alignment: None,
                },
                placement: ExecutionPlacement::CpuOnly,
            };
            let pool = TestPool::new("offline", Limits::new(2, 64, 2));
            let outcome = run_execution_candidate_attempt(&services, &candidate, || {
                drop(checkout(&pool, "key", 32));
                assert!(!pool.has_idle(&"key"));
                let duplicate = pool.checkout_or_try_build_with(
                    "key",
                    || panic!("duplicate quote"),
                    |()| unreachable!(),
                    |error| error,
                );
                assert!(matches!(duplicate, Err(Error::PoolFailure { .. })));
                Err::<(), _>("cancel")
            });
            assert_eq!(outcome.result, Err("cancel"));
            assert!(pool.0.state.lock().unwrap().entries.is_empty());
            drop(checkout(&pool, "key", 32));
            assert!(pool.has_idle(&"key"));
        }

        #[test]
        fn busy_same_key_can_grow_and_each_submission_gets_its_own_thread_grant() {
            use crate::models::graph_runtime_config::{
                install_request_inference_threads_override, request_inference_threads_override,
            };
            let services = test_native_execution_services();
            let _root = install_native_execution_services(&services);
            let pool = TestPool::new("parallel", Limits::new(2, 64, 2));
            let (release, wait) = mpsc::channel();
            let pending = {
                let _threads = install_request_inference_threads_override(Some(2));
                let first = pool
                    .checkout_or_try_build_with(
                        "key",
                        || Ok((32, ())),
                        |()| {
                            let grant = request_inference_threads_override().unwrap();
                            Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                                Rc::new(grant),
                                32,
                            ))
                        },
                        |error| error,
                    )
                    .unwrap();
                let _threads = install_request_inference_threads_override(Some(3));
                call_session_fallible_async(first, move |grant| {
                    wait.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok::<_, Error>((
                        **grant,
                        request_inference_threads_override(),
                        thread::current().id(),
                    ))
                })
                .unwrap()
            };
            let second = checkout(&pool, "key", 32);
            let id = second.call_mut(|_| thread::current().id()).unwrap();
            assert_eq!(pool.usage_for_test(), (0, 0));
            release.send(()).unwrap();
            let (built, submitted, first_id) = pending.join().unwrap().unwrap();
            assert_ne!(first_id, id);
            assert_eq!((built, submitted), (2, Some(3)));
            let warm = checkout(&pool, "key", 32);
            assert_eq!(
                warm.call_mut(|_| request_inference_threads_override())
                    .unwrap(),
                None
            );
            drop((second, warm));
            assert_eq!(pool.usage_for_test(), (2, 64));
        }

        #[test]
        fn shared_rollback_detaches_only_the_worker_used_by_this_attempt() {
            use crate::models::native_execution_services::ExecutionCacheJournalScope;
            let services = test_native_execution_services();
            let _root = install_native_execution_services(&services);
            let pool = SharedSessionPool::new("shared", SharedLimits::new(1, 32));
            let get = || {
                pool.get_or_try_insert_with(
                    "key",
                    || Ok((32, ())),
                    |()| {
                        Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                            thread::current().id(),
                            32,
                        ))
                    },
                    |error| error,
                )
                .unwrap()
            };
            let first = get();
            let id = first.call_mut(|id| *id).unwrap();
            let journal = ExecutionCacheJournalScope::begin();
            assert_eq!(get().call_mut(|id| *id).unwrap(), id);
            journal.finish(false);
            let second = get();
            assert!(!Arc::ptr_eq(&first.worker, &second.worker));
            assert_ne!(second.call_mut(|id| *id).unwrap(), id);
            let journal = ExecutionCacheJournalScope::begin();
            second.call_mut(|_| ()).unwrap();
            pool.evict_where(|key| *key == "key");
            std::thread::scope(|scope| {
                let replacement = scope
                    .spawn(|| get().call_mut(|id| *id).unwrap())
                    .join()
                    .unwrap();
                journal.finish(false);
                assert_eq!(get().call_mut(|id| *id).unwrap(), replacement);
            });
        }

        #[test]
        fn shared_worker_serializes_callers_and_does_not_retain_job_state() {
            let pool = SharedSessionPool::new("shared", SharedLimits::new(1, 32));
            let get = || {
                pool.get_or_try_insert_with(
                    "a",
                    || Ok((32, ())),
                    |()| {
                        Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                            Rc::new(thread::current().id()),
                            32,
                        ))
                    },
                    |error| error,
                )
                .unwrap()
            };
            let first = get();
            let peer = get();
            assert!(Arc::ptr_eq(&first.worker, &peer.worker));
            let original = first.call_mut(|id| **id).unwrap();
            let flag = Arc::new(AtomicBool::new(true));
            {
                let _job = InheritedJobCancelGuard::arm(&flag);
                assert!(first.call_mut(|_| thread_job_cancel_requested()).unwrap());
            }
            assert!(
                peer.call_mut(|_| thread_job_cancel_flag().is_none())
                    .unwrap()
            );
            assert_eq!(peer.call_mut(|id| **id).unwrap(), original);
            assert_eq!(
                first.call_mut(move |_| peer.call_mut(|_| ())).unwrap(),
                Err(Error::ReentrantCall)
            );
            assert_eq!(
                first.call_mut_fallible(|_| Err::<(), _>(7)).unwrap(),
                Err(7)
            );
            assert_ne!(get().call_mut(|id| **id).unwrap(), original);
            pool.clear();
        }
    }
}

mod cache {
    use std::collections::HashMap;
    use std::hash::Hash;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
    use std::time::Duration;

    use crate::device::execution_memory::{
        DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
    };
    use crate::device::pack_weight_residency::PackWeightResidencyHandle;
    use crate::models::admitted_host_object_cache::{
        AdmittedHostObjectCache, AdmittedHostObjectCacheLimits,
        DEFAULT_ADMITTED_HOST_OBJECT_CACHE_MAX_ENTRIES,
    };
    use crate::models::native_execution_services::{
        current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    };
    use crate::models::prepared_runtime_cache::{
        HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
        PreparedRuntimeQuoteContext,
    };
    use crate::models::runtime_cache_coordinator::is_cacheable_pack_content_id;
    use crate::models::system_memory_owner::{SystemMemoryOwnerError, reserve_host_activation};
    use crate::{GgmlRuntimeSource, StrongFileIdentity};

    type ModelKey<K> = (Arc<str>, StrongFileIdentity, K);

    #[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
    pub(crate) enum SealedModelCacheError {
        #[error("transcription canceled waiting for model")]
        Canceled,
        #[error("model evicted during checkout")]
        Evicted,
        #[error("sealed model cache unavailable")]
        Unavailable,
        #[error("sealed model requires a cacheable content identity")]
        UncacheableSource,
    }

    /// An eviction generation, captured before inspecting the store or queueing.
    /// It does not keep any model or mapping alive.
    pub(crate) struct SealedModelTicket<K = ()> {
        key: ModelKey<K>,
        revoked: Arc<AtomicBool>,
    }

    impl<K> SealedModelTicket<K> {
        /// Select the slot after classifying the source without losing the
        /// content-wide eviction fence captured before classification.
        pub(crate) fn with_extra_key(mut self, extra: K) -> Self {
            self.key.2 = extra;
            self
        }

        /// Check after qualification (even a miss), inside the session's cold
        /// quote, and after checkout (which can also return a queued hot hit).
        pub(crate) fn check(&self) -> Result<(), SealedModelCacheError> {
            if self.revoked.load(Ordering::Acquire) {
                return Err(SealedModelCacheError::Evicted);
            }
            Ok(())
        }
    }

    struct BuildRegistry<K> {
        // Content-wide generations fence every file identity and model variant.
        // Weak entries avoid retaining a generation history for inactive packs.
        generations: HashMap<Arc<str>, Weak<AtomicBool>>,
        active: HashMap<ModelKey<K>, Arc<Condvar>>,
    }

    impl<K> Default for BuildRegistry<K> {
        fn default() -> Self {
            Self {
                generations: HashMap::new(),
                active: HashMap::new(),
            }
        }
    }

    struct Building<'a, K: Eq + Hash> {
        registry: &'a Mutex<BuildRegistry<K>>,
        key: &'a ModelKey<K>,
    }

    impl<K: Eq + Hash> Drop for Building<'_, K> {
        fn drop(&mut self) {
            let mut registry = self
                .registry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(wake) = registry.active.remove(self.key) {
                wake.notify_all();
            }
        }
    }

    /// Keeps new tickets out until the caller also detaches any paired session
    /// cache. Do not reenter this model cache while holding the fence.
    #[must_use = "hold the fence until the paired session cache is detached"]
    pub(crate) struct SealedModelEviction<'a, K> {
        _registry: MutexGuard<'a, BuildRegistry<K>>,
    }

    /// Bounded immutable host-model ownership. The registry only makes cold
    /// lookups cancellable and fences eviction; the admitted cache owns values,
    /// retention accounting, and reuse receipts.
    pub(crate) struct SealedModelCache<M, K = ()> {
        owners: AdmittedHostObjectCache<ModelKey<K>, M>,
        registry: Mutex<BuildRegistry<K>>,
    }

    enum ModelLookup<'a, M, K: Eq + Hash> {
        Ready(PreparedRuntimeHandle<M>),
        Build(Building<'a, K>),
    }

    fn sealed_model_cache_limits() -> AdmittedHostObjectCacheLimits {
        AdmittedHostObjectCacheLimits::new(
            DEFAULT_ADMITTED_HOST_OBJECT_CACHE_MAX_ENTRIES,
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
        )
    }

    impl<M, K: Clone + Eq + Hash> Default for SealedModelCache<M, K> {
        fn default() -> Self {
            Self {
                owners: AdmittedHostObjectCache::new(sealed_model_cache_limits()),
                registry: Mutex::default(),
            }
        }
    }

    impl<M, K> std::fmt::Debug for SealedModelCache<M, K> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("SealedModelCache").finish_non_exhaustive()
        }
    }

    impl<M: HostNeutralPreparedRuntime, K: Clone + Eq + Hash> SealedModelCache<M, K> {
        pub(crate) fn with_lru_retirement(
            retire: impl Fn(&ModelKey<K>) + Send + Sync + 'static,
        ) -> Self {
            Self {
                owners: AdmittedHostObjectCache::with_lru_retirement(
                    sealed_model_cache_limits(),
                    retire,
                ),
                registry: Mutex::default(),
            }
        }

        /// Bridge model lookup to registration in the dependent session pool.
        /// After registration, the pool's own generation fences lease return.
        pub(crate) fn pin_current(
            &self,
            ticket: &SealedModelTicket<K>,
            model: &PreparedRuntimeHandle<M>,
        ) -> Option<impl Sized> {
            self.owners.pin_current(&ticket.key, model)
        }

        /// Planning may borrow immutable data but must never wait for a build.
        pub(crate) fn ready(
            &self,
            source: &GgmlRuntimeSource,
            extra_key: K,
        ) -> Option<PreparedRuntimeHandle<M>> {
            self.owners.ready(&(
                Arc::from(source.content_id()),
                source.strong_file_identity(),
                extra_key,
            ))
        }

        pub(crate) fn ticket(
            &self,
            source: &GgmlRuntimeSource,
            extra_key: K,
        ) -> Result<SealedModelTicket<K>, SealedModelCacheError> {
            self.ticket_for(
                source.content_id(),
                source.strong_file_identity(),
                extra_key,
            )
        }

        fn ticket_for(
            &self,
            content_id: &str,
            file: StrongFileIdentity,
            extra_key: K,
        ) -> Result<SealedModelTicket<K>, SealedModelCacheError> {
            let mut registry = self
                .registry
                .lock()
                .map_err(|_| SealedModelCacheError::Unavailable)?;
            let (content, revoked) = registry
                .generations
                .get_key_value(content_id)
                .and_then(|(content, flag)| flag.upgrade().map(|flag| (Arc::clone(content), flag)))
                .unwrap_or_else(|| {
                    registry
                        .generations
                        .retain(|_, flag| flag.strong_count() != 0);
                    let content: Arc<str> = Arc::from(content_id);
                    let flag = Arc::new(AtomicBool::new(false));
                    registry
                        .generations
                        .insert(Arc::clone(&content), Arc::downgrade(&flag));
                    (content, flag)
                });
            Ok(SealedModelTicket {
                key: (content, file, extra_key),
                revoked,
            })
        }

        fn lookup<'a>(
            &'a self,
            ticket: &'a SealedModelTicket<K>,
            canceled: &impl Fn() -> bool,
        ) -> Result<ModelLookup<'a, M, K>, SealedModelCacheError> {
            let mut registry = self
                .registry
                .lock()
                .map_err(|_| SealedModelCacheError::Unavailable)?;
            ticket.check()?;
            if !registry
                .generations
                .get(&ticket.key.0)
                .is_some_and(|current| std::ptr::eq(current.as_ptr(), Arc::as_ptr(&ticket.revoked)))
            {
                return Err(SealedModelCacheError::Unavailable);
            }
            loop {
                ticket.check()?;
                if canceled() {
                    return Err(SealedModelCacheError::Canceled);
                }
                if let Some(owner) = self.owners.ready(&ticket.key) {
                    return Ok(ModelLookup::Ready(owner));
                }
                let Some(wake) = registry.active.get(&ticket.key).cloned() else {
                    registry
                        .active
                        .insert(ticket.key.clone(), Arc::new(Condvar::new()));
                    return Ok(ModelLookup::Build(Building {
                        registry: &self.registry,
                        key: &ticket.key,
                    }));
                };
                // Only cancellation needs bounded polling. Publication, failed
                // builds and eviction notify waiters under the registry mutex.
                registry = wake
                    .wait_timeout(registry, Duration::from_millis(25))
                    .map_err(|_| SealedModelCacheError::Unavailable)?
                    .0;
            }
        }

        /// After obtaining a ticket, qualify the source before calling this.
        /// Quote and build must use the same held preflight as that ticket. The
        /// cancellation predicate must be nonblocking (normally a control flag).
        pub(crate) fn get_or_try_insert_with<E>(
            &self,
            ticket: &SealedModelTicket<K>,
            canceled: impl Fn() -> bool,
            quote_context: PreparedRuntimeQuoteContext<'_>,
            build: impl FnOnce() -> Result<M, E>,
            map_cache_error: impl Fn(SealedModelCacheError) -> E,
            map_capacity_error: impl Fn(SystemMemoryOwnerError) -> E,
        ) -> Result<PreparedRuntimeHandle<M>, E> {
            let id = &ticket.key.0;
            if !is_cacheable_pack_content_id(id) {
                return Err(map_cache_error(SealedModelCacheError::UncacheableSource));
            }
            let check = || {
                ticket.check().map_err(&map_cache_error)?;
                if canceled() {
                    return Err(map_cache_error(SealedModelCacheError::Canceled));
                }
                Ok(())
            };
            let unavailable = || map_cache_error(SealedModelCacheError::Unavailable);
            let owner = match self.lookup(ticket, &canceled).map_err(&map_cache_error)? {
                ModelLookup::Ready(owner) => owner,
                ModelLookup::Build(_building) => self.owners.get_or_try_insert_with(
                    ticket.key.clone(),
                    || {
                        // At this point the host slot is reserved. If eviction
                        // was earlier, stop; if later, it detaches this slot.
                        check()?;
                        let quote = M::system_memory_quote(quote_context, id)
                            .map_err(&map_capacity_error)?;
                        check()?;
                        Ok((quote.retained_bytes, quote))
                    },
                    |quote| {
                        check()?;
                        let owner = PreparedRuntimeCache::<M>::allocate_once(
                            id,
                            quote,
                            || {
                                check()?;
                                let model = build()?;
                                check()?;
                                Ok(model)
                            },
                            &unavailable,
                            &map_capacity_error,
                            "",
                        )?;
                        check()?;
                        // Immutable model publication is immediate, independent
                        // of the enclosing candidate's mutable session journal.
                        Ok(owner)
                    },
                    unavailable,
                )?,
            };
            ticket.check().map_err(map_cache_error)?;
            Ok(owner)
        }

        /// Detach superseded file keys; callers must also retire their sessions.
        /// Unlike explicit eviction this does not revoke other keys of a digest.
        pub(crate) fn retire_where(&self, stale: impl FnMut(&ModelKey<K>) -> bool) {
            self.owners.evict_where(stale);
        }

        pub(crate) fn evict(&self, content_id: &str) -> SealedModelEviction<'_, K> {
            self.invalidate(Some(content_id))
        }

        pub(crate) fn clear(&self) -> SealedModelEviction<'_, K> {
            self.invalidate(None)
        }

        fn invalidate(&self, id: Option<&str>) -> SealedModelEviction<'_, K> {
            let mut registry = self
                .registry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            registry.generations.retain(|content, flag| {
                if id.is_some_and(|id| id != content.as_ref()) {
                    return true;
                }
                if let Some(flag) = flag.upgrade() {
                    flag.store(true, Ordering::Release);
                }
                false
            });
            // Keep the running builder registered until it exits, even across
            // eviction. A replacement cannot start a duplicate same-key load.
            for ((content, ..), wake) in &registry.active {
                if id.is_none_or(|id| id == content.as_ref()) {
                    wake.notify_all();
                }
            }
            if let Some(id) = id {
                self.owners
                    .evict_where(|(content, ..)| content.as_ref() == id);
            } else {
                self.owners.clear();
            }
            SealedModelEviction {
                _registry: registry,
            }
        }
    }

    /// Admit residency for an already-open, qualified pack mapping. This
    /// does not reopen the pack or include its mapped bytes in the model's
    /// separate Rust-owned capacity quote.
    pub(crate) fn acquire_pack_weight_residency(
        source: &GgmlRuntimeSource,
        capacity_stage: &'static str,
    ) -> Result<PackWeightResidencyHandle, String> {
        let capacity =
            |reason| SystemMemoryOwnerError::capacity_failure(capacity_stage, reason).to_string();
        let broker = current_native_execution_memory_broker()
            .ok_or_else(|| capacity("no injected memory broker"))?;
        let snapshot = DeviceMemorySnapshot {
            free_bytes: crate::host::host_available_memory_bytes()
                .ok_or_else(|| capacity("host available memory unavailable"))?,
            total_bytes: crate::host::host_total_memory_bytes()
                .ok_or_else(|| capacity("host total memory unavailable"))?,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let mapping = source.backing_mmap();
        let cohort = current_memory_reservation_cohort_id();
        let (weights, _) = reserve_host_activation(snapshot, |snapshot| {
            broker.acquire_open_pack_weight_residency(
                MemoryDomainKey::SystemMemory,
                Arc::clone(&mapping),
                snapshot,
                cohort,
            )
        })?;
        Ok(weights)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::ggml_runtime::GgmlCpuGraphBackend;
        use crate::models::native_execution_services::{
            ExecutionCacheJournalScope, install_native_execution_services,
            test_native_execution_services,
        };
        use crate::models::prepared_runtime_cache::SystemMemoryMaterialization;
        use crate::models::system_memory_owner::SystemMemoryAllocationQuote;
        use std::sync::mpsc;

        const DEADLINE: Duration = Duration::from_secs(5);
        const PACK: &str = "test:model";

        struct Model(usize);

        impl SystemMemoryMaterialization for Model {
            fn retained_system_memory_bytes(&self) -> Result<u64, String> {
                Ok(0)
            }
        }

        impl HostNeutralPreparedRuntime for Model {
            const RETAINS_SOURCE_MAPPING: bool = true;

            fn system_memory_quote(
                _: PreparedRuntimeQuoteContext<'_>,
                content_id: &str,
            ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
                SystemMemoryAllocationQuote::new(content_id, 0, 0)
            }
        }

        #[derive(Debug, PartialEq, Eq)]
        enum Error {
            Cache(SealedModelCacheError),
            Build,
            Capacity(String),
        }

        fn fixture_context<'a>(
            metadata: &'a crate::GgufMetadata,
            index: &'a crate::GgufTensorIndex,
        ) -> PreparedRuntimeQuoteContext<'a> {
            PreparedRuntimeQuoteContext {
                metadata,
                tensor_index: index,
                backend: GgmlCpuGraphBackend::Cpu,
            }
        }

        fn load<K: Clone + Eq + Hash>(
            cache: &SealedModelCache<Model, K>,
            ticket: &SealedModelTicket<K>,
            context: PreparedRuntimeQuoteContext<'_>,
            canceled: impl Fn() -> bool,
            build: impl FnOnce() -> Result<Model, Error>,
        ) -> Result<PreparedRuntimeHandle<Model>, Error> {
            cache.get_or_try_insert_with(ticket, canceled, context, build, Error::Cache, |error| {
                Error::Capacity(error.to_string())
            })
        }

        #[test]
        fn sealed_model_cache_keys_by_file_and_extra_key_but_evicts_by_content() {
            let cache = SealedModelCache::default();
            let ticket = |id, file, extra| {
                cache
                    .ticket_for(id, StrongFileIdentity::test_fixture(file), extra)
                    .unwrap()
            };
            let metadata = crate::GgufMetadata::default();
            let index = crate::GgufTensorIndex::empty_for_test("fixture.oasr".into());
            let context = fixture_context(&metadata, &index);
            let load_value = |ticket: &SealedModelTicket<u8>, value| {
                load(&cache, ticket, context, || false, || Ok(Model(value)))
            };
            let first = ticket(PACK, 1, 0);
            let other_file = ticket(PACK, 2, 0);
            let other_extra = ticket(PACK, 1, 1);
            let unrelated = ticket("test:other", 1, 0);
            let retained = load_value(&first, 1).unwrap();
            assert!(Arc::ptr_eq(&retained, &load_value(&first, 2).unwrap()));
            assert_eq!(load_value(&other_file, 3).unwrap().0, 3);
            assert_eq!(load_value(&other_extra, 4).unwrap().0, 4);
            let other = load_value(&unrelated, 5).unwrap();

            drop(cache.evict(PACK));
            for stale in [&first, &other_file, &other_extra] {
                assert!(cache.owners.ready(&stale.key).is_none());
                assert_eq!(
                    load(&cache, stale, context, || false, || panic!("stale build")).err(),
                    Some(Error::Cache(SealedModelCacheError::Evicted)),
                );
            }
            assert_eq!(retained.0, 1, "eviction must not drop an outstanding owner");
            assert!(Arc::ptr_eq(&other, &load_value(&unrelated, 6).unwrap()));
            let replacement_ticket = ticket(PACK, 1, 0);
            let replacement = load_value(&replacement_ticket, 7).unwrap();
            assert_eq!(replacement.0, 7);
            drop(cache.clear());
            assert_eq!(
                replacement_ticket.check(),
                Err(SealedModelCacheError::Evicted)
            );
            assert_eq!(unrelated.check(), Err(SealedModelCacheError::Evicted));
            assert_eq!(cache.owners.usage_for_test(), (0, 0));
        }

        #[test]
        fn sealed_model_cache_cancels_a_waiter_and_publishes_before_candidate_finishes() {
            let cache = SealedModelCache::default();
            let metadata = crate::GgufMetadata::default();
            let index = crate::GgufTensorIndex::empty_for_test("fixture.oasr".into());
            let context = fixture_context(&metadata, &index);
            let ticket = cache
                .ticket_for(PACK, StrongFileIdentity::test_fixture(1), ())
                .unwrap();
            let control = crate::TranscriptionControl::new();
            let (building_tx, building_rx) = mpsc::channel();
            let (finish_tx, finish_rx) = mpsc::channel();
            let (rollback_tx, rollback_rx) = mpsc::channel();
            let (canceled_tx, canceled_rx) = mpsc::sync_channel(1);
            let (waiting_tx, waiting_rx) = mpsc::sync_channel(1);
            let (joined_tx, joined_rx) = mpsc::channel();
            std::thread::scope(|scope| {
                let (cache, ticket) = (&cache, &ticket);
                let builder = scope.spawn(move || {
                    let journal = ExecutionCacheJournalScope::begin();
                    let value = load(
                        cache,
                        ticket,
                        context,
                        || false,
                        || {
                            building_tx.send(()).unwrap();
                            finish_rx.recv_timeout(DEADLINE).unwrap();
                            Ok(Model(42))
                        },
                    )
                    .unwrap();
                    rollback_rx.recv_timeout(DEADLINE).unwrap();
                    journal.finish(false);
                    value
                });
                building_rx.recv_timeout(DEADLINE).unwrap();
                let waiter_control = &control;
                let canceled = scope.spawn(move || {
                    load(
                        cache,
                        ticket,
                        context,
                        || {
                            let canceled = waiter_control.is_canceled();
                            let _ = canceled_tx.try_send(());
                            canceled
                        },
                        || panic!("canceled waiter started a build"),
                    )
                });
                canceled_rx.recv_timeout(DEADLINE).unwrap();
                control.request_cancel();
                assert_eq!(
                    canceled.join().unwrap().err(),
                    Some(Error::Cache(SealedModelCacheError::Canceled)),
                );

                scope.spawn(move || {
                    let result = load(
                        cache,
                        ticket,
                        context,
                        || {
                            let _ = waiting_tx.try_send(());
                            false
                        },
                        || panic!("same-key waiter built another model"),
                    );
                    joined_tx.send(result).unwrap();
                });
                waiting_rx.recv_timeout(DEADLINE).unwrap();
                finish_tx.send(()).unwrap();
                let joined = joined_rx.recv_timeout(DEADLINE).unwrap().unwrap();
                rollback_tx.send(()).unwrap();
                assert!(Arc::ptr_eq(&joined, &builder.join().unwrap()));
                assert!(Arc::ptr_eq(
                    &joined,
                    &cache.owners.ready(&ticket.key).unwrap(),
                ));
            });
        }

        #[test]
        fn sealed_model_cache_rejects_inflight_and_waiting_tickets_after_clear() {
            let cache = SealedModelCache::default();
            let metadata = crate::GgufMetadata::default();
            let index = crate::GgufTensorIndex::empty_for_test("fixture.oasr".into());
            let context = fixture_context(&metadata, &index);
            let file = StrongFileIdentity::test_fixture(1);
            let ticket = cache.ticket_for(PACK, file, ()).unwrap();
            let (building_tx, building_rx) = mpsc::channel();
            let (finish_tx, finish_rx) = mpsc::channel();
            let (waiting_tx, waiting_rx) = mpsc::sync_channel(1);
            let (stale_tx, stale_rx) = mpsc::channel();
            std::thread::scope(|scope| {
                let (cache, ticket) = (&cache, &ticket);
                let builder = scope.spawn(move || {
                    load(
                        cache,
                        ticket,
                        context,
                        || false,
                        || {
                            building_tx.send(()).unwrap();
                            finish_rx.recv_timeout(DEADLINE).unwrap();
                            Ok(Model(1))
                        },
                    )
                });
                building_rx.recv_timeout(DEADLINE).unwrap();
                scope.spawn(move || {
                    let stale = load(
                        cache,
                        ticket,
                        context,
                        || {
                            let _ = waiting_tx.try_send(());
                            false
                        },
                        || panic!("revoked waiter started a build"),
                    );
                    stale_tx.send(stale.err()).unwrap();
                });
                waiting_rx.recv_timeout(DEADLINE).unwrap();
                drop(cache.clear());
                assert_eq!(
                    stale_rx.recv_timeout(DEADLINE).unwrap(),
                    Some(Error::Cache(SealedModelCacheError::Evicted)),
                );
                finish_tx.send(()).unwrap();
                assert_eq!(
                    builder.join().unwrap().err(),
                    Some(Error::Cache(SealedModelCacheError::Evicted)),
                );
            });
            assert!(cache.owners.ready(&ticket.key).is_none());
            let fresh = cache.ticket_for(PACK, file, ()).unwrap();
            let rebuilt = load(&cache, &fresh, context, || false, || Ok(Model(2))).unwrap();
            assert_eq!(rebuilt.0, 2);
        }

        #[test]
        fn sealed_model_cache_releases_failed_or_panicked_build_for_retry() {
            let cache = SealedModelCache::default();
            let metadata = crate::GgufMetadata::default();
            let index = crate::GgufTensorIndex::empty_for_test("fixture.oasr".into());
            let context = fixture_context(&metadata, &index);
            let ticket = cache
                .ticket_for(PACK, StrongFileIdentity::test_fixture(1), ())
                .unwrap();
            assert_eq!(
                load(&cache, &ticket, context, || false, || Err(Error::Build)).err(),
                Some(Error::Build),
            );
            assert_eq!(
                load(
                    &cache,
                    &ticket,
                    context,
                    || false,
                    || panic!("fixture panic")
                )
                .err(),
                Some(Error::Cache(SealedModelCacheError::Unavailable)),
            );
            assert!(cache.owners.ready(&ticket.key).is_none());
            let rebuilt = load(&cache, &ticket, context, || false, || Ok(Model(3))).unwrap();
            assert_eq!(rebuilt.0, 3);
        }

        #[test]
        fn sealed_pack_weight_residency_uses_the_injected_broker_and_held_mapping() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("fixture.oasr");
            std::fs::write(&path, b"GGUFfixture bytes").unwrap();
            let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
            let error = acquire_pack_weight_residency(&source, "fixture_residency")
                .expect_err("no scope has installed a broker");
            assert!(error.contains("no injected memory broker"));

            let services = test_native_execution_services();
            let _scope = install_native_execution_services(&services);
            let broker = current_native_execution_memory_broker().unwrap();
            let first = acquire_pack_weight_residency(&source, "fixture_residency").unwrap();
            let second = acquire_pack_weight_residency(&source, "fixture_residency").unwrap();
            assert_eq!(broker.pack_weight_residency_live_count(), 1);
            drop(first);
            assert_eq!(broker.pack_weight_residency_live_count(), 1);
            drop(second);
            assert_eq!(broker.pack_weight_residency_live_count(), 0);
        }
    }
}
