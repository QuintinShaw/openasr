//! Immutable model admission and mutable, thread-affine session leases.
//! The existing prepared cache owns the model; a failed checkout only retires
//! the session. Never put a request, KV state or a backend handle in the model.
use crate::models::admitted_pinned_runtime_actor_pool::PinnedRuntimeActorCheckout;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryOwner,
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
use crate::models::admitted_pinned_runtime_actor_pool::PinnedRuntimeActorError;

#[derive(Debug, Clone)]
pub(crate) struct LoadedModel<W> {
    pub(crate) preflight: GgufRuntimeSourcePreflight,
    pub(crate) weights: W,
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

// Reuse the admitted pool's single-flight, receipt journal, eviction epochs,
// poison handling and synchronous join. Backend objects never cross threads.
pub(crate) use crate::models::admitted_pinned_runtime_actor_pool::AdmittedPinnedRuntimeActorCheckoutPool as SessionPool;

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
    fn next(&self, available: usize) -> Option<usize> {
        for (index, waiter) in self.queue.iter().enumerate() {
            if !waiter.has_slot(&self.sessions) {
                continue;
            }
            if available >= waiter.minimum {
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
    preparing: AtomicUsize,
    usage: Mutex<Usage>,
    wake: Condvar,
}

struct CpuSessionPermit<'a> {
    budget: &'a ProcessCpuThreadBudget,
    model: String,
    threads: Cell<usize>,
    requested: usize,
}

impl ProcessCpuThreadBudget {
    fn process() -> &'static Self {
        static PROCESS: OnceLock<ProcessCpuThreadBudget> = OnceLock::new();
        PROCESS.get_or_init(|| Self::new(process_thread_limit()))
    }

    fn new(limit: usize) -> Self {
        Self {
            limit,
            preparing: AtomicUsize::new(0),
            usage: Mutex::default(),
            wake: Condvar::new(),
        }
    }

    fn acquire<'a>(
        &'a self,
        model: &str,
        max_sessions: usize,
        requested: usize,
        canceled: impl Fn() -> bool,
    ) -> Result<CpuSessionPermit<'a>, PinnedRuntimeActorError> {
        let mut usage = self
            .usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = std::thread::current().id();
        // A graph cannot grow its team mid-flight. Give the first peer the
        // rounded-up share, but admit the next on the remainder (e.g. 4+3).
        let first_share = self.limit.div_ceil(max_sessions);
        let min_share = (self.limit / max_sessions).max(1);
        // No queue storage or wakeup is needed on the uncontended path.
        let uncontended = usage.threads == 0 && usage.queue.is_empty();
        if !uncontended {
            usage.queue.push_back(Waiter {
                id,
                model: model.to_owned(),
                max_sessions,
                minimum: requested.min(min_share),
                bypassed: false,
            });
        }
        let key = loop {
            if canceled() {
                usage.queue.retain(|queued| queued.id != id);
                self.wake.notify_all();
                return Err(PinnedRuntimeActorError::PoolFailure {
                    reason: "transcription canceled waiting for CPU session".into(),
                });
            }
            if uncontended {
                break model.to_owned();
            }
            if let Some(index) = usage.next(self.limit - usage.threads)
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
            self.limit - usage.threads
        };
        let threads = requested.min(grant);
        usage.threads += threads;
        *usage.sessions.entry(key.clone()).or_default() += 1;
        if !usage.queue.is_empty() {
            self.wake.notify_all();
        }
        Ok(CpuSessionPermit {
            budget: self,
            model: key,
            threads: Cell::new(threads),
            requested,
        })
    }
}

// Respect affinity/cgroup limits. On Linux x86, avoid counting both SMT
// siblings as independent cores for the shared compute team.
fn process_thread_limit() -> usize {
    let available = std::thread::available_parallelism().map_or(1, usize::from);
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
            let extra = (target - threads).min(self.budget.limit - usage.threads);
            usage.threads += extra;
            self.threads.set(threads + extra);
        }
    }
}

impl CpuSessionPermit<'static> {
    fn acquire(
        model: &str,
        max_sessions: usize,
        encoder: GgmlCpuGraphConfig,
        decoder: GgmlCpuGraphConfig,
        control: &crate::TranscriptionControl,
    ) -> Result<Self, PinnedRuntimeActorError> {
        let budget = ProcessCpuThreadBudget::process();
        let requested = request_inference_threads_override().unwrap_or_else(|| {
            if super::super::graph_runtime_config::linux_x86_openmp()
                && !super::super::graph_runtime_config::has_explicit_thread_override()
            {
                budget.limit.min(usize::from(crate::MAX_INFERENCE_THREADS))
            } else {
                encoder.n_threads.max(decoder.n_threads).unwrap_or(4)
            }
        });
        budget.acquire(model, max_sessions, requested, || control.is_canceled())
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
        let requested = request_inference_threads_override().unwrap_or_else(|| {
            if super::super::graph_runtime_config::linux_x86_openmp() {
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
        install_request_inference_threads_override(Some(requested.min(self.threads.get())))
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
        if let Some(count) = usage.sessions.get_mut(&self.model) {
            *count -= 1;
            if *count == 0 {
                usage.sessions.remove(&self.model);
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

pub(crate) enum Stage {
    Encoder,
    Decoder,
}

pub(crate) struct Session<K: Clone + Eq + Hash + Send + 'static, R: 'static> {
    // Return (or synchronously retire) the checkout before reopening the slot.
    actor: PinnedRuntimeActorCheckout<K, R>,
    cpu: Option<(CpuSessionPermit<'static>, [GgmlCpuGraphConfig; 2])>,
}

fn failure(reason: String) -> PinnedRuntimeActorError {
    PinnedRuntimeActorError::PoolFailure { reason }
}

impl<K: Clone + Eq + Hash + Send + 'static, R: 'static> SessionPool<K, R> {
    pub(crate) fn checkout_session<E: Send + 'static>(
        &self,
        key: K,
        request: SessionRequest<'_>,
        quote: impl FnOnce() -> Result<SystemMemoryAllocationQuote, E>,
        build: impl FnOnce() -> Result<R, E> + Send + 'static,
        measure: fn(&R) -> Result<u64, String>,
        map: fn(PinnedRuntimeActorError) -> E,
    ) -> Result<Session<K, R>, E> {
        let SessionRequest {
            content_id,
            control,
            cpu,
            max_sessions,
        } = request;
        let cpu = cpu
            .map(|[encoder, decoder]| {
                CpuSessionPermit::acquire(content_id, max_sessions, encoder, decoder, control)
                    .map(|permit| (permit, [encoder, decoder]))
                    .map_err(map)
            })
            .transpose()?;
        let actor = self.checkout_or_try_build_with(
            key,
            || {
                // Only a cold owner needs a construction quote. The pool
                // limits retained state; the broker also admits build scratch.
                let quote = quote()?;
                Ok((quote.retained_bytes, quote))
            },
            move |quote| {
                SystemMemoryOwner::try_allocate_transaction(quote, || {
                    let state = build()?;
                    let actual = measure(&state).map_err(|reason| map(failure(reason)))?;
                    Ok(SystemMemoryAllocationOutcome::new(state, actual, actual))
                })
                .map_err(|error| match error {
                    SystemMemoryAllocationTransactionError::Allocation(e) => e,
                    SystemMemoryAllocationTransactionError::Capacity(e) => {
                        map(failure(e.to_string()))
                    }
                })
            },
            map,
        )?;
        Ok(Session { actor, cpu })
    }
}

impl<K: Clone + Eq + Hash + Send + 'static, R: 'static> Session<K, R> {
    pub(crate) fn run<O: Send + 'static, E: Send + 'static>(
        &self,
        stage: Stage,
        op: impl FnOnce(&mut R) -> Result<O, E> + Send + 'static,
    ) -> Result<Result<O, E>, PinnedRuntimeActorError> {
        let _threads = self
            .cpu
            .as_ref()
            .map(|(permit, configs)| permit.stage(stage, configs));
        let result = self.actor.call_mut_fallible(op);
        if !matches!(result, Ok(Ok(_))) {
            self.actor.join_if_terminated();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::admitted_pinned_runtime_actor_pool::AdmittedPinnedRuntimeActorCheckoutPoolLimits;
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
            let pool = SessionPool::new(
                "journal-session-test",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(2, 1024, 1),
            );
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
        let pool = SessionPool::new(
            "session-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(2, 1024, 1),
        );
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
