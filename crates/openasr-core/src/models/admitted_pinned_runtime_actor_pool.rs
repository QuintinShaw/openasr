//! Process-owned cache of runtimes pinned to dedicated owner threads.
//!
//! ggml backend contexts can contain `Rc` state and non-owning views into a
//! thread-local backend cache. Such a runtime is neither `Send` nor safely
//! destructible on an arbitrary request worker. This abstraction moves only a
//! build closure to a dedicated actor thread; the resulting
//! [`SystemMemoryOwner<R>`] is constructed, used, and deterministically dropped
//! on that same thread. Process callers cache and clone only a Send-safe command
//! handle.
//!
//! The cache delegates key single-flight, candidate-local staged visibility,
//! weighted LRU, and clear/evict no-resurrection semantics to the shared
//! [`SingleFlightWeightedCache`]. One actor serializes mutable calls for each
//! content/lane key, which is the deliberately finite per-key concurrency
//! bound. An evicted actor remains alive while an in-flight handle exists and
//! shuts down synchronously as soon as its last handle drops.
//!
//! Cancellation crosses the owner-thread boundary with the job: each build
//! and each enqueued operation captures the caller's compute-scoped cancel
//! flag (published at the shared native-core boundary by
//! `TranscriptionControl::arm_for_native_decode`) and republishes it on the
//! owner thread for exactly that job's duration, then restores the worker's
//! previous publication. Graph compute on the owner thread therefore observes
//! the request's flag under the shared L2 cancellation contract -- and a
//! cached runtime never retains a job's callback data across jobs.

use std::any::Any;
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    mpsc,
};
use std::thread::{self, JoinHandle};

use super::admitted_exclusive_object_pool::{
    AdmittedExclusiveObjectCheckout, AdmittedExclusiveObjectPool,
    AdmittedExclusiveObjectPoolLimits, AdmittedExclusivePoolOwner,
};
use super::admitted_host_object_cache::{
    AdmittedHostObjectCacheLimits, SingleFlightWeightedCache, SingleFlightWeightedLookup,
};
use super::native_execution_services::{
    ExecutionCacheAttemptId, current_execution_cache_attempt_id, current_execution_lane,
    current_native_execution_context, current_runtime_receipts, install_native_execution_context,
    stage_execution_cache_commit, stage_execution_cache_rollback,
};
use super::runtime_receipts::RuntimeOwnerDescriptor;
use super::system_memory_owner::SystemMemoryOwner;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PinnedRuntimeActorError {
    CachePoisoned,
    PoolFailure { reason: String },
    WorkerSpawnFailed { reason: String },
    BuildPanicked { message: String },
    OperationPanicked { message: String },
    CacheWeightUnavailable { reason: String },
    ReentrantCall,
    WorkerTerminated,
}

impl fmt::Display for PinnedRuntimeActorError {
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
            Self::CacheWeightUnavailable { reason } => {
                write!(f, "pinned runtime actor cache weight unavailable: {reason}")
            }
            Self::ReentrantCall => write!(
                f,
                "pinned runtime actor cannot synchronously call itself from its owner thread"
            ),
            Self::WorkerTerminated => write!(f, "pinned runtime actor worker terminated"),
        }
    }
}

impl std::error::Error for PinnedRuntimeActorError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AdmittedPinnedRuntimeActorPoolLimits {
    pub(crate) max_entries: usize,
    pub(crate) max_committed_requested_bytes: u64,
}

impl AdmittedPinnedRuntimeActorPoolLimits {
    pub(crate) const fn new(max_entries: usize, max_committed_requested_bytes: u64) -> Self {
        Self {
            max_entries,
            max_committed_requested_bytes,
        }
    }
}

type ActorJob<R> = Box<dyn FnOnce(&mut SystemMemoryOwner<R>) -> bool + Send + 'static>;

enum ActorCommand<R> {
    Run(ActorJob<R>),
    RecordReuse(Option<ExecutionCacheAttemptId>),
    Shutdown,
}

fn finish_actor_job<R: 'static>(
    inner: &Weak<PinnedRuntimeActorInner<R>>,
    weight: Option<u64>,
    alive: bool,
) {
    if let Some(inner) = inner.upgrade() {
        if let Some(weight) = weight {
            inner
                .committed_requested_bytes
                .store(weight, Ordering::Release);
        }
        if !alive {
            inner.alive.store(false, Ordering::Release);
        }
        if inner.dynamic_cache_weight {
            inner.in_flight.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

struct PinnedRuntimeActorInner<R: 'static> {
    sender: mpsc::Sender<ActorCommand<R>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    alive: Arc<AtomicBool>,
    worker_thread_id: thread::ThreadId,
    committed_requested_bytes: AtomicU64,
    dynamic_cache_weight: bool,
    in_flight: AtomicUsize,
    // Function-position phantom does not inherit R's Send/Sync auto traits.
    // The runtime itself never enters this process-side allocation.
    _runtime: PhantomData<fn() -> R>,
}

impl<R: 'static> fmt::Debug for PinnedRuntimeActorInner<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedRuntimeActorInner")
            .field("alive", &self.alive.load(Ordering::Acquire))
            .field(
                "committed_requested_bytes",
                &self.committed_requested_bytes.load(Ordering::Acquire),
            )
            .finish_non_exhaustive()
    }
}

impl<R: 'static> Drop for PinnedRuntimeActorInner<R> {
    fn drop(&mut self) {
        // Last-handle drop means no caller can enqueue another operation. The
        // shutdown message therefore follows every already-accepted job. Join
        // is load-bearing: it proves R and its memory lease were destroyed on
        // the owner thread before clear/evict returns.
        let _ = self.sender.send(ActorCommand::Shutdown);
        let worker = self
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(worker) = worker {
            if thread::current().id() == self.worker_thread_id {
                // A queued operation is allowed to own the final process-side
                // handle. Joining here would self-deadlock; dropping a
                // JoinHandle detaches, and the Shutdown queued above makes the
                // worker drop R immediately after the current job returns.
                drop(worker);
            } else {
                let _ = worker.join();
            }
        }
    }
}

/// Cloneable process-side command handle. `R` is intentionally allowed to be
/// `!Send` and `!Sync`; only operation closures and results cross the channel.
pub(crate) struct PinnedRuntimeActor<R: 'static> {
    inner: Arc<PinnedRuntimeActorInner<R>>,
    candidate_cache_rollback: Option<Arc<dyn Fn() + Send + Sync + 'static>>,
}

impl<R: 'static> Clone for PinnedRuntimeActor<R> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            candidate_cache_rollback: self.candidate_cache_rollback.clone(),
        }
    }
}

impl<R: 'static> fmt::Debug for PinnedRuntimeActor<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("PinnedRuntimeActor")
            .field(&self.inner)
            .finish()
    }
}

impl<R: 'static> PinnedRuntimeActor<R> {
    #[cfg(test)]
    fn spawn<E, F>(worker_name: &str, build: F) -> Result<Self, ActorBuildError<E>>
    where
        E: Send + 'static,
        F: FnOnce() -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
    {
        Self::spawn_with_receipt(worker_name, None, build)
    }

    fn spawn_with_receipt<E, F>(
        worker_name: &str,
        receipt: Option<(RuntimeOwnerDescriptor, Option<ExecutionCacheAttemptId>)>,
        build: F,
    ) -> Result<Self, ActorBuildError<E>>
    where
        E: Send + 'static,
        F: FnOnce() -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
    {
        let (command_tx, command_rx) = mpsc::channel::<ActorCommand<R>>();
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let alive = Arc::new(AtomicBool::new(true));
        let worker_alive = Arc::clone(&alive);
        let build_context = current_native_execution_context();
        let receipt_context = build_context.clone();
        // The request's compute-scoped cancel flag is thread-local; capture it
        // on the admitting caller and republish it on the owner thread for the
        // build's duration, so a canceled request also aborts the runtime
        // construction it triggered (graph-cancellation contract: arm once per
        // worker a decode fans out to, never retain it in the runtime).
        let build_job_cancel = crate::ggml_runtime::thread_job_cancel_flag();
        let worker = thread::Builder::new()
            .name(worker_name.to_string())
            .spawn(move || {
                let built = panic::catch_unwind(AssertUnwindSafe(|| {
                    let _context = build_context.map(install_native_execution_context);
                    let _job_cancel = build_job_cancel
                        .as_ref()
                        .map(crate::ggml_runtime::InheritedJobCancelGuard::arm);
                    build()
                }));
                let mut owner = match built {
                    Ok(Ok(owner)) => owner,
                    Ok(Err(error)) => {
                        let _ = ready_tx.send(Err(ActorBuildError::Build(error)));
                        worker_alive.store(false, Ordering::Release);
                        return;
                    }
                    Err(payload) => {
                        let _ = ready_tx.send(Err(ActorBuildError::Actor(
                            PinnedRuntimeActorError::BuildPanicked {
                                message: describe_panic_payload(payload.as_ref()),
                            },
                        )));
                        worker_alive.store(false, Ordering::Release);
                        return;
                    }
                };
                // Keep the diagnostic owner guard on this thread. It is dropped
                // only after `owner`, so a receipt never claims destruction
                // before the native runtime and its memory lease are gone.
                let receipt_owner = receipt.and_then(|(descriptor, attempt_id)| {
                    receipt_context.map(|context| {
                        let _context = install_native_execution_context(context);
                        current_runtime_receipts()
                            .map(|collector| collector.start_owner(descriptor, attempt_id))
                    })
                });
                let receipt_owner = receipt_owner.flatten();
                if ready_tx
                    .send(Ok((
                        owner.retained_cache_weight_bytes(),
                        owner.has_dynamic_cache_weight(),
                    )))
                    .is_err()
                {
                    drop(owner);
                    drop(receipt_owner);
                    worker_alive.store(false, Ordering::Release);
                    return;
                }

                while let Ok(command) = command_rx.recv() {
                    match command {
                        ActorCommand::Run(job) => {
                            if !job(&mut owner) {
                                break;
                            }
                        }
                        ActorCommand::RecordReuse(attempt_id) => {
                            if let Some(receipt_owner) = receipt_owner.as_ref() {
                                receipt_owner.record_reuse(attempt_id);
                            }
                        }
                        ActorCommand::Shutdown => break,
                    }
                }
                // `owner` (R first, lease second) is dropped right here, on
                // the same thread that constructed every backend context.
                drop(owner);
                // Release the owner receipt after native destruction completes.
                drop(receipt_owner);
                worker_alive.store(false, Ordering::Release);
            })
            .map_err(|error| {
                ActorBuildError::Actor(PinnedRuntimeActorError::WorkerSpawnFailed {
                    reason: error.to_string(),
                })
            })?;

        let (committed_requested_bytes, dynamic_cache_weight) = match ready_rx.recv() {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(error)) => {
                drop(command_tx);
                let _ = worker.join();
                return Err(error);
            }
            Err(_) => {
                drop(command_tx);
                let _ = worker.join();
                return Err(ActorBuildError::Actor(
                    PinnedRuntimeActorError::WorkerTerminated,
                ));
            }
        };
        let worker_thread_id = worker.thread().id();
        Ok(Self {
            inner: Arc::new(PinnedRuntimeActorInner {
                sender: command_tx,
                worker: Mutex::new(Some(worker)),
                alive,
                worker_thread_id,
                committed_requested_bytes: AtomicU64::new(committed_requested_bytes),
                dynamic_cache_weight,
                in_flight: AtomicUsize::new(0),
                _runtime: PhantomData,
            }),
            candidate_cache_rollback: None,
        })
    }

    pub(crate) fn committed_requested_bytes(&self) -> u64 {
        self.inner.committed_requested_bytes.load(Ordering::Acquire)
    }

    fn is_alive(&self) -> bool {
        self.inner.alive.load(Ordering::Acquire)
    }

    fn has_dynamic_cache_weight(&self) -> bool {
        self.inner.dynamic_cache_weight
    }

    fn begin_dynamic_job(&self) -> Result<(), PinnedRuntimeActorError> {
        if self.inner.dynamic_cache_weight {
            self.inner
                .in_flight
                .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
                .map_err(|_| PinnedRuntimeActorError::PoolFailure {
                    reason: "actor in-flight count overflow".into(),
                })?;
        }
        Ok(())
    }

    fn undo_dynamic_job(&self) {
        if self.inner.dynamic_cache_weight {
            self.inner.in_flight.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn record_receipt_reuse(&self) {
        let _ = self.inner.sender.send(ActorCommand::RecordReuse(
            current_execution_cache_attempt_id(),
        ));
    }

    fn cache_value_clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            candidate_cache_rollback: None,
        }
    }

    fn with_candidate_cache_binding<K>(
        &self,
        cache: SingleFlightWeightedCache<K, Self>,
        key: K,
    ) -> Self
    where
        K: Clone + Eq + Hash + Send + Sync + 'static,
    {
        let expected: Weak<PinnedRuntimeActorInner<R>> = Arc::downgrade(&self.inner);
        let rollback = Arc::new(move || {
            cache.evict_ready_if(&key, |cached| {
                std::ptr::eq(Arc::as_ptr(&cached.inner), expected.as_ptr())
            });
        });
        Self {
            inner: Arc::clone(&self.inner),
            candidate_cache_rollback: Some(rollback),
        }
    }

    fn stage_candidate_cache_rollback(&self) {
        if current_execution_cache_attempt_id().is_none() {
            return;
        }
        if let Some(rollback) = self.candidate_cache_rollback.as_ref() {
            let rollback = Arc::clone(rollback);
            stage_execution_cache_rollback(move || rollback());
        }
    }

    /// Runs one operation on the runtime's owner thread. A panicking operation
    /// terminates that actor rather than reusing potentially corrupted mutable
    /// state; callers receive a typed error and the cache can evict/rebuild it.
    pub(crate) fn call_mut<O, F>(&self, operation: F) -> Result<O, PinnedRuntimeActorError>
    where
        O: Send + 'static,
        F: FnOnce(&mut R) -> O + Send + 'static,
    {
        self.call_mut_async(operation)?.join()
    }

    /// Runs a fallible mutation and terminates the actor when the runtime
    /// reports an error. This is for backend owners whose failed operation may
    /// have poisoned native handles. The typed model error is preserved; the
    /// next cache lookup observes the dead actor and rebuilds it transactionally.
    pub(crate) fn call_mut_fallible<O, E, F>(
        &self,
        operation: F,
    ) -> Result<Result<O, E>, PinnedRuntimeActorError>
    where
        O: Send + 'static,
        E: Send + 'static,
        F: FnOnce(&mut R) -> Result<O, E> + Send + 'static,
    {
        self.call_mut_fallible_async(operation)?.join()
    }

    /// Runs one final operation and then terminates the owner thread even when
    /// the operation succeeds. This is for native runtimes whose backend pool
    /// intentionally retains address-stable private high-water that must not
    /// cross an invocation boundary. The operation result is preserved while
    /// the dead actor is excluded from subsequent cache reuse.
    pub(crate) fn call_mut_then_terminate<O, F>(
        &self,
        operation: F,
    ) -> Result<O, PinnedRuntimeActorError>
    where
        O: Send + 'static,
        F: FnOnce(&mut R) -> O + Send + 'static,
    {
        let outcome = self.call_mut_fallible(move |runtime| {
            Err::<std::convert::Infallible, O>(operation(runtime))
        })?;
        match outcome {
            Err(output) => Ok(output),
            Ok(never) => match never {},
        }
    }

    fn call_mut_fallible_async<O, E, F>(
        &self,
        operation: F,
    ) -> Result<PinnedRuntimeActorCall<Result<O, E>>, PinnedRuntimeActorError>
    where
        O: Send + 'static,
        E: Send + 'static,
        F: FnOnce(&mut R) -> Result<O, E> + Send + 'static,
    {
        if thread::current().id() == self.inner.worker_thread_id {
            return Err(PinnedRuntimeActorError::ReentrantCall);
        }
        if !self.inner.alive.load(Ordering::Acquire) {
            return Err(PinnedRuntimeActorError::WorkerTerminated);
        }
        self.stage_candidate_cache_rollback();
        let context = current_native_execution_context();
        let job_cancel = crate::ggml_runtime::thread_job_cancel_flag();
        self.begin_dynamic_job()?;
        let inner = Arc::downgrade(&self.inner);
        let (response_tx, response_rx) = mpsc::sync_channel(1);
        let job = Box::new(move |runtime: &mut SystemMemoryOwner<R>| {
            let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
                let _context = context.map(install_native_execution_context);
                let _job_cancel = job_cancel
                    .as_ref()
                    .map(crate::ggml_runtime::InheritedJobCancelGuard::arm);
                let result = operation(runtime);
                let weight = if result.is_ok() {
                    runtime.refresh_retained_cache_weight()
                } else {
                    Ok(runtime.retained_cache_weight_bytes())
                };
                (result, weight)
            }));
            match outcome {
                Ok((result, Ok(weight))) => {
                    let keep_alive = result.is_ok();
                    finish_actor_job(&inner, Some(weight), keep_alive);
                    let _ = response_tx.send(ActorCallResponse::Completed(result));
                    keep_alive
                }
                Ok((_, Err(reason))) => {
                    finish_actor_job(&inner, None, false);
                    let _ = response_tx.send(ActorCallResponse::CacheWeightUnavailable(reason));
                    false
                }
                Err(payload) => {
                    finish_actor_job(&inner, None, false);
                    let _ = response_tx.send(ActorCallResponse::Panicked(describe_panic_payload(
                        payload.as_ref(),
                    )));
                    false
                }
            }
        });
        if self.inner.sender.send(ActorCommand::Run(job)).is_err() {
            self.undo_dynamic_job();
            return Err(PinnedRuntimeActorError::WorkerTerminated);
        }
        Ok(PinnedRuntimeActorCall {
            response: response_rx,
        })
    }

    /// Enqueues one owner-thread mutation and returns before it completes.
    /// This is intentionally narrower than a general task executor: FIFO actor
    /// ordering, panic poisoning, native execution-context propagation, and
    /// owner-thread destruction are identical to [`Self::call_mut`].
    fn call_mut_async<O, F>(
        &self,
        operation: F,
    ) -> Result<PinnedRuntimeActorCall<O>, PinnedRuntimeActorError>
    where
        O: Send + 'static,
        F: FnOnce(&mut R) -> O + Send + 'static,
    {
        // A synchronous channel round-trip to this same owner thread can never
        // make progress, and allowing self-enqueue would make completion depend
        // on the operation never joining its own queued child. Reject both forms
        // uniformly instead of admitting a latent owner-thread deadlock.
        if thread::current().id() == self.inner.worker_thread_id {
            return Err(PinnedRuntimeActorError::ReentrantCall);
        }
        if !self.inner.alive.load(Ordering::Acquire) {
            return Err(PinnedRuntimeActorError::WorkerTerminated);
        }
        self.stage_candidate_cache_rollback();
        let context = current_native_execution_context();
        let job_cancel = crate::ggml_runtime::thread_job_cancel_flag();
        self.begin_dynamic_job()?;
        let inner = Arc::downgrade(&self.inner);
        let (response_tx, response_rx) = mpsc::sync_channel(1);
        let job = Box::new(move |runtime: &mut SystemMemoryOwner<R>| {
            let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
                let _context = context.map(install_native_execution_context);
                let _job_cancel = job_cancel
                    .as_ref()
                    .map(crate::ggml_runtime::InheritedJobCancelGuard::arm);
                let output = operation(runtime);
                (output, runtime.refresh_retained_cache_weight())
            }));
            match outcome {
                Ok((output, Ok(weight))) => {
                    // Publish the post-mutation weight before waking the caller:
                    // the caller can immediately return its checkout to idle.
                    finish_actor_job(&inner, Some(weight), true);
                    let _ = response_tx.send(ActorCallResponse::Completed(output));
                    true
                }
                Ok((_, Err(reason))) => {
                    finish_actor_job(&inner, None, false);
                    let _ = response_tx.send(ActorCallResponse::CacheWeightUnavailable(reason));
                    false
                }
                Err(payload) => {
                    finish_actor_job(&inner, None, false);
                    let _ = response_tx.send(ActorCallResponse::Panicked(describe_panic_payload(
                        payload.as_ref(),
                    )));
                    false
                }
            }
        });
        if self.inner.sender.send(ActorCommand::Run(job)).is_err() {
            self.undo_dynamic_job();
            return Err(PinnedRuntimeActorError::WorkerTerminated);
        }
        Ok(PinnedRuntimeActorCall {
            response: response_rx,
        })
    }
}

impl<R: 'static> AdmittedExclusivePoolOwner for PinnedRuntimeActor<R> {
    fn committed_requested_bytes(&self) -> u64 {
        self.committed_requested_bytes()
    }

    fn is_reusable(&self) -> bool {
        self.inner.alive.load(Ordering::Acquire)
            && (!self.inner.dynamic_cache_weight
                || (self.inner.in_flight.load(Ordering::Acquire) == 0
                    && Arc::strong_count(&self.inner) == 1))
    }

    fn record_receipt_reuse(&self) {
        PinnedRuntimeActor::record_receipt_reuse(self);
    }
}

#[derive(Debug)]
enum ActorBuildError<E> {
    Build(E),
    Actor(PinnedRuntimeActorError),
}

/// Limits for families that need more than one mutable runtime for the same
/// content/lane key. `max_instances_per_key` bounds active plus idle actors;
/// callers beyond that bound wait for an exclusive checkout rather than
/// serializing all inference calls through one actor or starting an unbounded
/// build storm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AdmittedPinnedRuntimeActorCheckoutPoolLimits {
    pub(crate) max_idle_entries: usize,
    pub(crate) max_idle_committed_requested_bytes: u64,
    pub(crate) max_instances_per_key: usize,
}

impl AdmittedPinnedRuntimeActorCheckoutPoolLimits {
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

pub(crate) type PinnedRuntimeActorCheckout<K, R> =
    AdmittedExclusiveObjectCheckout<K, PinnedRuntimeActor<R>>;

/// Dynamic-weight actors expose only synchronous calls, never a cloneable
/// actor handle or detachable job. Thus no operation can grow an idle owner.
#[allow(dead_code)] // GigaAM remains behind its integration sentinel.
pub(crate) struct DynamicPinnedRuntimeActorCheckout<K, R: 'static>
where
    K: Clone + Eq + Hash + Send + 'static,
{
    checkout: PinnedRuntimeActorCheckout<K, R>,
}

#[allow(dead_code)] // GigaAM remains behind its integration sentinel.
impl<K, R> DynamicPinnedRuntimeActorCheckout<K, R>
where
    K: Clone + Eq + Hash + Send + 'static,
    R: 'static,
{
    pub(crate) fn call_mut<O, F>(&self, operation: F) -> Result<O, PinnedRuntimeActorError>
    where
        O: Send + 'static,
        F: FnOnce(&mut R) -> O + Send + 'static,
    {
        self.checkout.call_mut(operation)
    }

    pub(crate) fn call_mut_fallible<O, E, F>(
        &self,
        operation: F,
    ) -> Result<Result<O, E>, PinnedRuntimeActorError>
    where
        O: Send + 'static,
        E: Send + 'static,
        F: FnOnce(&mut R) -> Result<O, E> + Send + 'static,
    {
        self.checkout.call_mut_fallible(operation)
    }

    #[cfg(test)]
    fn committed_requested_bytes(&self) -> u64 {
        self.checkout.committed_requested_bytes()
    }
}

fn safe_pool_key_token<K: Hash>(key: &K) -> String {
    // Hash the generic key before it reaches the receipt collector. The
    // collector applies its service-root keyed digest to this token, while no
    // Debug representation or caller-owned identifier enters receipt state.
    let mut first = DefaultHasher::new();
    0_u8.hash(&mut first);
    key.hash(&mut first);
    let mut second = DefaultHasher::new();
    1_u8.hash(&mut second);
    key.hash(&mut second);
    format!("{:016x}{:016x}", first.finish(), second.finish())
}

fn actor_receipt_descriptor<K: Hash>(worker_name: &str, key: &K) -> Option<RuntimeOwnerDescriptor> {
    let collector = current_runtime_receipts()?;
    let key_token = safe_pool_key_token(key);
    let lane = current_execution_lane().and_then(|lane| lane.receipt_projection(&collector));
    collector.owner_descriptor(
        "pinned-runtime-actor",
        Some(&key_token),
        Some(worker_name),
        lane,
    )
}

/// Pending operation that retains the exclusive checkout until completion, so
/// the pool cannot hand the same actor to another caller while work is queued.
pub(crate) struct CheckedOutPinnedRuntimeActorCall<K, R: 'static, O>
where
    K: Clone + Eq + Hash + Send + 'static,
{
    call: PinnedRuntimeActorCall<O>,
    checkout: PinnedRuntimeActorCheckout<K, R>,
}

impl<K, R, O> CheckedOutPinnedRuntimeActorCall<K, R, O>
where
    K: Clone + Eq + Hash + Send + 'static,
    R: 'static,
{
    pub(crate) fn join(self) -> Result<O, PinnedRuntimeActorError> {
        let Self { call, checkout } = self;
        let result = call.join();
        drop(checkout);
        result
    }
}

pub(crate) fn call_checked_out_actor_mut_async<K, R, O, F>(
    checkout: PinnedRuntimeActorCheckout<K, R>,
    operation: F,
) -> Result<CheckedOutPinnedRuntimeActorCall<K, R, O>, PinnedRuntimeActorError>
where
    K: Clone + Eq + Hash + Send + 'static,
    R: 'static,
    O: Send + 'static,
    F: FnOnce(&mut R) -> O + Send + 'static,
{
    let call = checkout.call_mut_async(operation)?;
    Ok(CheckedOutPinnedRuntimeActorCall { call, checkout })
}

/// Fallible counterpart to [`call_checked_out_actor_mut_async`]. A model
/// failure terminates the checked-out actor before the checkout returns to the
/// pool, so a potentially poisoned native runtime can never be reused. The
/// operation is still queued from the candidate-owning caller thread, which
/// preserves the exact native execution context while allowing several
/// independent actors to run concurrently.
pub(crate) fn call_checked_out_actor_mut_fallible_async<K, R, O, E, F>(
    checkout: PinnedRuntimeActorCheckout<K, R>,
    operation: F,
) -> Result<CheckedOutPinnedRuntimeActorCall<K, R, Result<O, E>>, PinnedRuntimeActorError>
where
    K: Clone + Eq + Hash + Send + 'static,
    R: 'static,
    O: Send + 'static,
    E: Send + 'static,
    F: FnOnce(&mut R) -> Result<O, E> + Send + 'static,
{
    let call = checkout.call_mut_fallible_async(operation)?;
    Ok(CheckedOutPinnedRuntimeActorCall { call, checkout })
}

/// Per-service-root pool of exclusively checked-out owner-thread runtimes.
///
/// This is the parallel-session counterpart to [`AdmittedPinnedRuntimeActorPool`].
/// The latter deliberately shares one actor per key and is appropriate for a
/// component whose own scheduling already guarantees one worker. This pool
/// retains a bounded idle LRU while allowing a configured finite number of
/// actors for the same key to execute concurrently.
#[derive(Debug)]
pub(crate) struct AdmittedPinnedRuntimeActorCheckoutPool<K, R: 'static> {
    pool: AdmittedExclusiveObjectPool<K, PinnedRuntimeActor<R>>,
    worker_name: &'static str,
}

impl<K, R> AdmittedPinnedRuntimeActorCheckoutPool<K, R>
where
    K: Clone + Eq + Hash + Send + 'static,
    R: 'static,
{
    pub(crate) fn new(
        worker_name: &'static str,
        limits: AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    ) -> Self {
        Self {
            pool: AdmittedExclusiveObjectPool::new(AdmittedExclusiveObjectPoolLimits::new(
                limits.max_idle_entries,
                limits.max_idle_committed_requested_bytes,
                limits.max_instances_per_key,
            )),
            worker_name,
        }
    }

    pub(crate) fn checkout_or_try_build_with<E, A, Q, F, M>(
        &self,
        key: K,
        quote: Q,
        build: F,
        map_actor_error: M,
    ) -> Result<PinnedRuntimeActorCheckout<K, R>, E>
    where
        E: Send + 'static,
        A: Send + 'static,
        Q: FnOnce() -> Result<(u64, A), E>,
        F: FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
        M: Fn(PinnedRuntimeActorError) -> E,
    {
        self.checkout_or_try_build_with_owner_receipt(key, None, quote, build, map_actor_error)
    }

    /// Checkout a dynamically weighted actor without exposing a cloneable
    /// handle or allowing a mutation to outlive its exclusive checkout.
    #[allow(dead_code)] // The GigaAM consumer remains behind its sentinel.
    pub(crate) fn checkout_dynamic_or_try_build_with<E, A, Q, F, M>(
        &self,
        key: K,
        quote: Q,
        build: F,
        map_actor_error: M,
    ) -> Result<DynamicPinnedRuntimeActorCheckout<K, R>, E>
    where
        E: Send + 'static,
        A: Send + 'static,
        Q: FnOnce() -> Result<(u64, A), E>,
        F: FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
        M: Fn(PinnedRuntimeActorError) -> E,
    {
        let checkout = self.checkout_internal(key, None, quote, build, &map_actor_error)?;
        if !checkout.has_dynamic_cache_weight() {
            return Err(map_actor_error(PinnedRuntimeActorError::PoolFailure {
                reason: "dynamic checkout requires a dynamic cache-weight probe".into(),
            }));
        }
        Ok(DynamicPinnedRuntimeActorCheckout { checkout })
    }

    /// Builds a pinned actor with a caller-provided family owner receipt.
    ///
    /// Auxiliary policy runtimes know the semantic component, content, and
    /// execution lane that the generic actor pool cannot infer. Supplying that
    /// descriptor replaces the pool's generic `pinned-runtime-actor` owner;
    /// the nested SystemMemory/native receipts remain unchanged.
    pub(crate) fn checkout_or_try_build_with_owner_receipt<E, A, Q, F, M>(
        &self,
        key: K,
        owner_descriptor: Option<RuntimeOwnerDescriptor>,
        quote: Q,
        build: F,
        map_actor_error: M,
    ) -> Result<PinnedRuntimeActorCheckout<K, R>, E>
    where
        E: Send + 'static,
        A: Send + 'static,
        Q: FnOnce() -> Result<(u64, A), E>,
        F: FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
        M: Fn(PinnedRuntimeActorError) -> E,
    {
        let checkout =
            self.checkout_internal(key, owner_descriptor, quote, build, &map_actor_error)?;
        if checkout.has_dynamic_cache_weight() {
            return Err(map_actor_error(PinnedRuntimeActorError::PoolFailure {
                reason: "dynamic cache weight requires an uncloneable dynamic checkout".into(),
            }));
        }
        Ok(checkout)
    }

    fn checkout_internal<E, A, Q, F, M>(
        &self,
        key: K,
        owner_descriptor: Option<RuntimeOwnerDescriptor>,
        quote: Q,
        build: F,
        map_actor_error: M,
    ) -> Result<PinnedRuntimeActorCheckout<K, R>, E>
    where
        E: Send + 'static,
        A: Send + 'static,
        Q: FnOnce() -> Result<(u64, A), E>,
        F: FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
        M: Fn(PinnedRuntimeActorError) -> E,
    {
        let worker_name = self.worker_name;
        let receipt = owner_descriptor
            .map(|descriptor| (descriptor, current_execution_cache_attempt_id()))
            .or_else(|| {
                actor_receipt_descriptor(worker_name, &key)
                    .map(|descriptor| (descriptor, current_execution_cache_attempt_id()))
            });
        let mapper = &map_actor_error;
        let checkout = self.pool.checkout_or_try_build(
            key,
            crate::ggml_runtime::thread_job_cancel_flag().as_deref(),
            quote,
            move |allocation_quote| {
                PinnedRuntimeActor::spawn_with_receipt(worker_name, receipt, move || {
                    build(allocation_quote)
                })
                .map_err(|error| match error {
                    ActorBuildError::Build(error) => error,
                    ActorBuildError::Actor(error) => mapper(error),
                })
            },
            |reason| mapper(PinnedRuntimeActorError::PoolFailure { reason }),
        )?;
        // The dedicated worker lives exactly as long as its actor. This
        // covers runtimes that manage weights outside the ggml pack loader.
        crate::stage_timing::log_detail_event(
            "native_runtime",
            format_args!(
                "stage=actor_checkout worker={worker_name} thread={:?}",
                checkout.inner.worker_thread_id
            ),
        );
        Ok(checkout)
    }

    pub(crate) fn has_idle(&self, key: &K) -> bool {
        self.pool.has_idle(key)
    }

    pub(crate) fn clear(&self) {
        self.pool.clear();
    }

    pub(crate) fn evict_where(&self, predicate: impl FnMut(&K) -> bool) {
        self.pool.evict_where(predicate);
    }

    #[cfg(test)]
    pub(crate) fn usage_for_test(&self) -> (usize, u64) {
        self.pool.usage_for_test()
    }
}

enum ActorCallResponse<O> {
    Completed(O),
    Panicked(String),
    CacheWeightUnavailable(String),
}

/// A queued actor operation whose caller may perform independent work before
/// joining. Dropping the handle does not cancel an accepted mutation; the
/// owner thread still runs it in FIFO order and preserves runtime invariants.
struct PinnedRuntimeActorCall<O> {
    response: mpsc::Receiver<ActorCallResponse<O>>,
}

impl<O> PinnedRuntimeActorCall<O> {
    pub(crate) fn join(self) -> Result<O, PinnedRuntimeActorError> {
        match self.response.recv() {
            Ok(ActorCallResponse::Completed(output)) => Ok(output),
            Ok(ActorCallResponse::Panicked(message)) => {
                Err(PinnedRuntimeActorError::OperationPanicked { message })
            }
            Ok(ActorCallResponse::CacheWeightUnavailable(reason)) => {
                Err(PinnedRuntimeActorError::CacheWeightUnavailable { reason })
            }
            Err(_) => Err(PinnedRuntimeActorError::WorkerTerminated),
        }
    }
}

/// Owned per-service-root cache. Scope identity is implicit in ownership; keys
/// need only contain pack content identity and the exact execution lane.
#[derive(Debug)]
pub(crate) struct AdmittedPinnedRuntimeActorPool<K, R: 'static> {
    cache: SingleFlightWeightedCache<K, PinnedRuntimeActor<R>>,
    worker_name: &'static str,
}

impl<K, R> AdmittedPinnedRuntimeActorPool<K, R>
where
    K: Clone + Eq + Hash + Send + Sync + 'static,
    R: 'static,
{
    pub(crate) fn new(
        worker_name: &'static str,
        limits: AdmittedPinnedRuntimeActorPoolLimits,
    ) -> Self {
        Self {
            cache: SingleFlightWeightedCache::new(AdmittedHostObjectCacheLimits::new(
                limits.max_entries,
                limits.max_committed_requested_bytes,
            )),
            worker_name,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn get_or_try_insert_with<E, A, Q, F, M>(
        &self,
        key: K,
        quote: Q,
        build: F,
        map_actor_error: M,
    ) -> Result<PinnedRuntimeActor<R>, E>
    where
        E: Send + 'static,
        A: Send + 'static,
        Q: FnOnce() -> Result<(u64, A), E>,
        F: FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
        M: Fn(PinnedRuntimeActorError) -> E,
    {
        self.get_or_try_insert_with_owner_receipt(key, None, quote, build, map_actor_error)
    }

    /// Shared-actor counterpart to the checkout pool's caller-provided family
    /// owner descriptor capability.
    pub(crate) fn get_or_try_insert_with_owner_receipt<E, A, Q, F, M>(
        &self,
        key: K,
        owner_descriptor: Option<RuntimeOwnerDescriptor>,
        quote: Q,
        build: F,
        map_actor_error: M,
    ) -> Result<PinnedRuntimeActor<R>, E>
    where
        E: Send + 'static,
        A: Send + 'static,
        Q: FnOnce() -> Result<(u64, A), E>,
        F: FnOnce(A) -> Result<SystemMemoryOwner<R>, E> + Send + 'static,
        M: Fn(PinnedRuntimeActorError) -> E,
    {
        let attempt_id = current_execution_cache_attempt_id();
        let receipt = owner_descriptor
            .map(|descriptor| (descriptor, attempt_id))
            .or_else(|| {
                actor_receipt_descriptor(self.worker_name, &key)
                    .map(|descriptor| (descriptor, attempt_id))
            });
        let mut quote = Some(quote);
        let mut build = Some(build);
        loop {
            match self
                .cache
                .lookup_or_reserve(key.clone(), attempt_id)
                .map_err(|_| map_actor_error(PinnedRuntimeActorError::CachePoisoned))?
            {
                SingleFlightWeightedLookup::Ready(actor) if actor.is_alive() => {
                    actor.record_receipt_reuse();
                    return Ok(actor.with_candidate_cache_binding(self.cache.clone(), key));
                }
                SingleFlightWeightedLookup::Ready(_) => {
                    // A panicking operation terminates the owner thread. Do
                    // not hand that poisoned handle to every later caller.
                    self.cache.evict(&key);
                }
                SingleFlightWeightedLookup::Build(permit) => {
                    let (quoted_weight, allocation_quote) = quote
                        .take()
                        .expect("actor quote is consumed by one acquired build slot")(
                    )?;
                    let retain = permit
                        .make_room_for(quoted_weight)
                        .map_err(|_| map_actor_error(PinnedRuntimeActorError::CachePoisoned))?;
                    let actor = PinnedRuntimeActor::spawn_with_receipt(
                        self.worker_name,
                        receipt,
                        move || {
                            build
                                .take()
                                .expect("actor build is consumed by one acquired build slot")(
                                allocation_quote,
                            )
                        },
                    )
                    .map_err(|error| match error {
                        ActorBuildError::Build(error) => error,
                        ActorBuildError::Actor(error) => map_actor_error(error),
                    })?;
                    if actor.inner.dynamic_cache_weight {
                        return Err(map_actor_error(PinnedRuntimeActorError::PoolFailure {
                            reason:
                                "dynamic cache weight requires an exclusive actor checkout pool"
                                    .into(),
                        }));
                    }
                    let actual_weight = actor.committed_requested_bytes();
                    let cached_actor = actor.cache_value_clone();
                    if let Some(attempt_id) = attempt_id {
                        let publication = permit
                            .stage(cached_actor, actual_weight, retain, attempt_id)
                            .map_err(|_| map_actor_error(PinnedRuntimeActorError::CachePoisoned))?;
                        stage_execution_cache_commit(move || {
                            let _ = publication.commit();
                        });
                    } else {
                        permit
                            .publish(cached_actor, actual_weight, retain)
                            .map_err(|_| map_actor_error(PinnedRuntimeActorError::CachePoisoned))?;
                    }
                    return Ok(actor.with_candidate_cache_binding(self.cache.clone(), key));
                }
            }
        }
    }

    pub(crate) fn clear(&self) {
        self.cache.clear();
    }

    pub(crate) fn evict_where(&self, predicate: impl FnMut(&K) -> bool) {
        self.cache.evict_where(predicate);
    }
}

fn describe_panic_payload(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "<non-string panic payload>".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::execution_policy::{
        ExecutionCandidate, ExecutionCandidateFailure, ExecutionDeviceSnapshot, ExecutionPlacement,
    };
    use crate::device::execution_route::ResolvedExecutionRoute;
    use crate::ggml_runtime::GgmlBackendKind;
    use crate::models::native_execution_services::{
        install_native_execution_services, record_current_execution_candidate_failure,
        run_execution_candidate_attempt, test_native_execution_services,
    };
    use std::cell::Cell;
    use std::rc::Rc;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    struct ThreadPinnedRuntime {
        value: Rc<Cell<usize>>,
        drops: Arc<AtomicUsize>,
        notify_drop: Option<mpsc::SyncSender<()>>,
    }

    impl Drop for ThreadPinnedRuntime {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = self.notify_drop.take() {
                let _ = tx.send(());
            }
        }
    }

    fn owner(
        value: usize,
        bytes: u64,
        drops: Arc<AtomicUsize>,
    ) -> SystemMemoryOwner<ThreadPinnedRuntime> {
        SystemMemoryOwner::with_committed_requested_bytes_for_test(
            ThreadPinnedRuntime {
                value: Rc::new(Cell::new(value)),
                drops,
                notify_drop: None,
            },
            bytes,
        )
    }

    fn checkout_actor(
        pool: &AdmittedPinnedRuntimeActorCheckoutPool<&'static str, ThreadPinnedRuntime>,
        key: &'static str,
        builds: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
    ) -> Result<PinnedRuntimeActorCheckout<&'static str, ThreadPinnedRuntime>, String> {
        pool.checkout_or_try_build_with(
            key,
            || Ok((32, ())),
            move |()| {
                let value = builds.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(owner(value, 32, drops))
            },
            |error| error.to_string(),
        )
    }

    fn shared_actor(
        pool: &AdmittedPinnedRuntimeActorPool<&'static str, ThreadPinnedRuntime>,
        key: &'static str,
        builds: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
    ) -> Result<PinnedRuntimeActor<ThreadPinnedRuntime>, String> {
        pool.get_or_try_insert_with(
            key,
            || Ok((32, ())),
            move |()| {
                let value = builds.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(owner(value, 32, drops))
            },
            |error| error.to_string(),
        )
    }

    #[test]
    fn dynamic_nested_weight_updates_before_idle_and_evicts_grown_owner() {
        struct Runtime {
            nested: SystemMemoryOwner<()>,
            thread: std::thread::ThreadId,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for Runtime {
            fn drop(&mut self) {
                assert_eq!(std::thread::current().id(), self.thread);
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }
        fn measure(
            runtime: &Runtime,
        ) -> Result<crate::models::system_memory_owner::NestedHostCacheWeight, String> {
            let mut weight = crate::models::system_memory_owner::NestedHostCacheWeight::default();
            weight.add_owner(&runtime.nested)?;
            Ok(weight)
        }
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "dynamic-weight-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(2, 64, 1),
        );
        let drops = Arc::new(AtomicUsize::new(0));
        let build = |drops: Arc<AtomicUsize>| {
            move |()| {
                let runtime = Runtime {
                    nested: SystemMemoryOwner::with_committed_requested_bytes_for_test((), 0),
                    thread: std::thread::current().id(),
                    drops,
                };
                SystemMemoryOwner::with_committed_requested_bytes_for_test(runtime, 8)
                    .with_dynamic_nested_host_cache_weight(measure)
            }
        };
        let first = pool
            .checkout_dynamic_or_try_build_with(
                "first",
                || Ok::<_, String>((8, ())),
                build(Arc::clone(&drops)),
                |e| e.to_string(),
            )
            .unwrap();
        first
            .call_mut(|runtime| {
                runtime.nested = SystemMemoryOwner::with_committed_requested_bytes_for_test((), 32);
            })
            .unwrap();
        assert_eq!(first.committed_requested_bytes(), 40);
        first
            .call_mut(|runtime| {
                runtime.nested = SystemMemoryOwner::with_committed_requested_bytes_for_test((), 16);
            })
            .unwrap();
        assert_eq!(first.committed_requested_bytes(), 24);
        first
            .call_mut(|runtime| {
                runtime.nested = SystemMemoryOwner::with_committed_requested_bytes_for_test((), 32);
            })
            .unwrap();
        assert_eq!(first.committed_requested_bytes(), 40);
        drop(first);
        assert_eq!(pool.usage_for_test(), (1, 40));
        let second = pool
            .checkout_dynamic_or_try_build_with(
                "second",
                || Ok::<_, String>((8, ())),
                build(Arc::clone(&drops)),
                |e| e.to_string(),
            )
            .unwrap();
        second
            .call_mut(|runtime| {
                runtime.nested = SystemMemoryOwner::with_committed_requested_bytes_for_test((), 24);
            })
            .unwrap();
        drop(second);
        assert_eq!(pool.usage_for_test(), (1, 32));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        pool.clear();
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn dynamic_actor_is_not_exposed_by_cloneable_checkout() {
        fn measure(
            _: &(),
        ) -> Result<crate::models::system_memory_owner::NestedHostCacheWeight, String> {
            Ok(Default::default())
        }
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "dynamic-handle-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, 32, 1),
        );
        let result = pool.checkout_or_try_build_with(
            "key",
            || Ok::<_, String>((0, ())),
            |()| {
                SystemMemoryOwner::without_allocation(())
                    .with_dynamic_nested_host_cache_weight(measure)
            },
            |e| e.to_string(),
        );
        assert!(result.is_err());
        let dynamic = pool
            .checkout_dynamic_or_try_build_with(
                "key",
                || Ok::<_, String>((0, ())),
                |()| {
                    SystemMemoryOwner::without_allocation(())
                        .with_dynamic_nested_host_cache_weight(measure)
                },
                |e| e.to_string(),
            )
            .unwrap();
        dynamic.call_mut(|_| ()).unwrap();
        drop(dynamic);
        pool.clear();
    }

    #[test]
    fn dynamic_weight_refresh_failure_poisoned_before_checkout_return() {
        fn measure(
            owner: &SystemMemoryOwner<()>,
        ) -> Result<crate::models::system_memory_owner::NestedHostCacheWeight, String> {
            let mut weight = crate::models::system_memory_owner::NestedHostCacheWeight::default();
            weight.add_owner(owner)?;
            Ok(weight)
        }
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "dynamic-overflow-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, u64::MAX, 1),
        );
        let actor = pool
            .checkout_dynamic_or_try_build_with(
                "key",
                || Ok::<_, String>((1, ())),
                |()| {
                    let nested = SystemMemoryOwner::with_committed_requested_bytes_for_test((), 0);
                    SystemMemoryOwner::with_committed_requested_bytes_for_test(nested, 1)
                        .with_dynamic_nested_host_cache_weight(measure)
                },
                |e| e.to_string(),
            )
            .unwrap();
        let result = actor.call_mut(|nested| {
            *nested = SystemMemoryOwner::with_committed_requested_bytes_for_test((), u64::MAX);
        });
        assert!(matches!(
            result,
            Err(PinnedRuntimeActorError::CacheWeightUnavailable { .. })
        ));
        drop(actor);
        assert_eq!(pool.usage_for_test(), (0, 0));
    }

    #[test]
    fn dynamic_cpu_graph_weight_tracks_broker_growth_and_idle_drop() {
        use crate::device::execution_memory::{
            DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
        };
        use crate::device::execution_policy::DefaultExecutionPolicyResolver;
        use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
        use crate::models::native_execution_services::{
            NativeExecutionServices, install_native_execution_services,
        };
        use crate::models::system_memory_owner::NestedHostCacheWeight;
        fn measure(runner: &GgmlCpuGraphRunner) -> Result<NestedHostCacheWeight, String> {
            let mut weight = NestedHostCacheWeight::default();
            runner.add_cpu_graph_cache_weight(&mut weight)?;
            Ok(weight)
        }
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let services = NativeExecutionServices::new_with_broker(
            Arc::new(DefaultExecutionPolicyResolver),
            Arc::clone(&broker),
        )
        .unwrap();
        let _guard = install_native_execution_services(&services);
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "dynamic-cpu-graph-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, u64::MAX, 1),
        );
        let actor = pool
            .checkout_dynamic_or_try_build_with(
                "cpu",
                || Ok::<_, String>((0, ())),
                |()| {
                    let runner = GgmlCpuGraphRunner::new_bounded_cpu(
                        GgmlCpuGraphConfig::conservative_default(),
                    )
                    .map_err(|e| e.to_string())?;
                    // The inline runner owns separately admitted native and metadata leases.
                    SystemMemoryOwner::without_allocation(runner)
                        .with_dynamic_nested_host_cache_weight(measure)
                },
                |e| e.to_string(),
            )
            .unwrap();
        let mut previous = 0;
        for len in [1024, 131072] {
            actor
                .call_mut(move |runner| {
                    let mut graph = runner.start_graph();
                    let input = graph.new_tensor_1d_f32(len, "test input").unwrap();
                    let output = graph.scale(input, 2.0).unwrap();
                    graph.set_input(input).unwrap();
                    graph.set_output(output).unwrap();
                    graph
                        .set_f32_slice(input, &vec![1.0; len], "test input")
                        .unwrap();
                    let output = graph.compute_output_f32(output, len).unwrap();
                    assert_eq!(output[0], 2.0);
                })
                .unwrap();
            let current = actor.committed_requested_bytes();
            assert_eq!(
                current,
                broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes
            );
            assert!(current > previous, "native graph high-water must grow");
            previous = current;
        }
        let retained = actor.committed_requested_bytes();
        assert!(retained > 0);
        drop(actor);
        assert_eq!(pool.usage_for_test(), (1, retained));
        pool.clear();
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }

    #[test]
    fn dynamic_cpu_graph_low_budget_fails_without_panic_or_idle_reuse() {
        use crate::device::execution_memory::{
            DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
        };
        use crate::device::execution_policy::DefaultExecutionPolicyResolver;
        use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
        use crate::models::native_execution_services::{
            NativeExecutionServices, install_native_execution_services,
        };
        use crate::models::system_memory_owner::NestedHostCacheWeight;
        fn measure(runner: &GgmlCpuGraphRunner) -> Result<NestedHostCacheWeight, String> {
            let mut weight = NestedHostCacheWeight::default();
            runner.add_cpu_graph_cache_weight(&mut weight)?;
            Ok(weight)
        }
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: u64::MAX,
        }));
        let services = NativeExecutionServices::new_with_broker(
            Arc::new(DefaultExecutionPolicyResolver),
            Arc::clone(&broker),
        )
        .unwrap();
        let _guard = install_native_execution_services(&services);
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "dynamic-low-budget-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, u64::MAX, 1),
        );
        let actor = pool
            .checkout_dynamic_or_try_build_with(
                "cpu",
                || Ok::<_, String>((0, ())),
                |()| {
                    let runner =
                        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
                            .map_err(|e| e.to_string())?;
                    SystemMemoryOwner::without_allocation(runner)
                        .with_dynamic_nested_host_cache_weight(measure)
                },
                |e| e.to_string(),
            )
            .unwrap();
        let result = actor
            .call_mut_fallible(|runner| {
                runner
                    .try_start_graph()
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            })
            .unwrap();
        assert!(result.is_err());
        drop(actor);
        assert_eq!(pool.usage_for_test(), (0, 0));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }

    #[test]
    fn nested_fixed_host_weight_prevents_oversized_actor_reuse() {
        struct NestedRuntime {
            _nested: SystemMemoryOwner<()>,
            owner_thread: std::thread::ThreadId,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for NestedRuntime {
            fn drop(&mut self) {
                assert_eq!(std::thread::current().id(), self.owner_thread);
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "nested-weight-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(2, 32, 1),
        );
        let drops = Arc::new(AtomicUsize::new(0));
        for expected_drops in 1..=2 {
            let drops_for_owner = Arc::clone(&drops);
            let checkout = pool.checkout_or_try_build_with(
                "key",
                || Ok::<_, String>((8, ())),
                move |()| {
                    let nested = SystemMemoryOwner::with_committed_requested_bytes_for_test((), 40);
                    let runtime = NestedRuntime {
                        _nested: nested,
                        owner_thread: std::thread::current().id(),
                        drops: drops_for_owner,
                    };
                    SystemMemoryOwner::with_committed_requested_bytes_for_test(runtime, 8)
                        .with_fixed_nested_host_cache_weight(|runtime| {
                            let mut weight = crate::models::system_memory_owner::NestedHostCacheWeight::default();
                            weight.add_owner(&runtime._nested)?;
                            Ok(weight)
                        })
                },
                |error| error.to_string(),
            ).unwrap();
            assert_eq!(checkout.committed_requested_bytes(), 48);
            drop(checkout);
            assert_eq!(drops.load(Ordering::SeqCst), expected_drops);
        }
    }

    #[test]
    fn exclusive_actor_pool_allows_finite_parallel_instances_and_reuses_them() {
        let pool = Arc::new(AdmittedPinnedRuntimeActorCheckoutPool::new(
            "pinned-checkout-parallel-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(2, 64, 2),
        ));
        let builds = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let first = checkout_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("first checkout");
        let second = checkout_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("second checkout");
        assert_eq!(builds.load(Ordering::SeqCst), 2);

        let barrier = Arc::new(Barrier::new(3));
        let active = Arc::new(AtomicUsize::new(0));
        let maximum = Arc::new(AtomicUsize::new(0));
        let run = |checkout: PinnedRuntimeActorCheckout<_, _>| {
            let barrier = Arc::clone(&barrier);
            let active = Arc::clone(&active);
            let maximum = Arc::clone(&maximum);
            thread::spawn(move || {
                checkout
                    .call_mut(move |_| {
                        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                        maximum.fetch_max(now, Ordering::SeqCst);
                        barrier.wait();
                        active.fetch_sub(1, Ordering::SeqCst);
                    })
                    .expect("parallel actor call");
                checkout
            })
        };
        let first_worker = run(first);
        let second_worker = run(second);
        barrier.wait();
        let first = first_worker.join().expect("first caller");
        let second = second_worker.join().expect("second caller");
        assert_eq!(maximum.load(Ordering::SeqCst), 2);

        let waiting_pool = Arc::clone(&pool);
        let waiting_builds = Arc::clone(&builds);
        let waiting_drops = Arc::clone(&drops);
        let (acquired_tx, acquired_rx) = mpsc::sync_channel(1);
        let waiter = thread::spawn(move || {
            let checkout = checkout_actor(&waiting_pool, "same", waiting_builds, waiting_drops)
                .expect("waiting checkout");
            acquired_tx.send(()).expect("report checkout");
            checkout
        });
        assert!(matches!(
            acquired_rx.recv_timeout(Duration::from_millis(30)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        drop(first);
        acquired_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("returned actor wakes waiter");
        let third = waiter.join().expect("waiting caller");
        assert_eq!(builds.load(Ordering::SeqCst), 2);
        drop(second);
        drop(third);
        assert_eq!(pool.usage_for_test(), (2, 64));
        pool.clear();
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn panicked_checked_out_actor_is_destroyed_instead_of_returned_idle() {
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "pinned-checkout-panic-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, 32, 1),
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let actor = checkout_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("first checkout");
        assert!(matches!(
            actor.call_mut::<(), _>(|_| panic!("poison")),
            Err(PinnedRuntimeActorError::OperationPanicked { .. })
        ));
        drop(actor);
        assert_eq!(pool.usage_for_test(), (0, 0));

        let rebuilt = checkout_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("poisoned actor must release its permit");
        assert_eq!(builds.load(Ordering::SeqCst), 2);
        assert_eq!(rebuilt.call_mut(|runtime| runtime.value.get()).unwrap(), 2);
    }

    #[test]
    fn asynchronous_call_allows_independent_work_before_join() {
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "pinned-checkout-async-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, 32, 1),
        );
        let actor = checkout_actor(
            &pool,
            "same",
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        )
        .expect("actor checkout");
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let pending = call_checked_out_actor_mut_async(actor, move |runtime| {
            started_tx.send(()).expect("report start");
            release_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("caller releases async operation");
            runtime.value.set(9);
            runtime.value.get()
        })
        .expect("enqueue async operation");
        started_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("operation starts");
        release_tx.send(()).expect("release operation");
        assert_eq!(pending.join().expect("join async operation"), 9);
    }

    #[test]
    fn asynchronous_call_reports_panic_at_join_and_poisons_actor() {
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "pinned-checkout-async-panic-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, 32, 1),
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let actor = checkout_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("actor checkout");
        let pending =
            call_checked_out_actor_mut_async::<_, _, (), _>(actor, |_| panic!("async poison"))
                .expect("enqueue panicking operation");
        assert!(matches!(
            pending.join(),
            Err(PinnedRuntimeActorError::OperationPanicked { .. })
        ));
        let rebuilt = checkout_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("poisoned async actor must be rebuilt");
        assert_eq!(builds.load(Ordering::SeqCst), 2);
        assert_eq!(rebuilt.call_mut(|runtime| runtime.value.get()).unwrap(), 2);
    }

    #[test]
    fn asynchronous_fallible_call_preserves_error_and_rebuilds_actor() {
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "pinned-checkout-async-fallible-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, 32, 1),
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let actor = checkout_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("actor checkout");

        let pending =
            call_checked_out_actor_mut_fallible_async(actor, |_| Err::<usize, _>("device lost"))
                .expect("enqueue fallible operation");
        assert_eq!(pending.join().expect("actor transport"), Err("device lost"));

        let rebuilt = checkout_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("failed actor must be rebuilt");
        assert_eq!(builds.load(Ordering::SeqCst), 2);
        assert_eq!(rebuilt.call_mut(|runtime| runtime.value.get()).unwrap(), 2);
    }

    #[test]
    fn same_key_build_is_single_flight_and_runtime_never_crosses_threads() {
        let pool = Arc::new(AdmittedPinnedRuntimeActorPool::new(
            "pinned-singleflight-test",
            AdmittedPinnedRuntimeActorPoolLimits::new(2, 128),
        ));
        let builds = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        let maximum = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let mut workers = Vec::new();
        for _ in 0..2 {
            let pool = Arc::clone(&pool);
            let builds = Arc::clone(&builds);
            let active = Arc::clone(&active);
            let maximum = Arc::clone(&maximum);
            let drops = Arc::clone(&drops);
            workers.push(thread::spawn(move || {
                let actor = pool
                    .get_or_try_insert_with(
                        "same",
                        || Ok::<_, String>((32, ())),
                        move |()| {
                            builds.fetch_add(1, Ordering::SeqCst);
                            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                            maximum.fetch_max(now, Ordering::SeqCst);
                            thread::sleep(Duration::from_millis(20));
                            active.fetch_sub(1, Ordering::SeqCst);
                            Ok(owner(7, 32, drops))
                        },
                        |error| error.to_string(),
                    )
                    .unwrap();
                actor
                    .call_mut(|runtime| runtime.value.get())
                    .expect("actor call")
            }));
        }
        for worker in workers {
            assert_eq!(worker.join().unwrap(), 7);
        }
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        assert_eq!(maximum.load(Ordering::SeqCst), 1);
        pool.clear();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn later_candidate_failure_evicts_a_previously_committed_shared_actor() {
        let pool = AdmittedPinnedRuntimeActorPool::new(
            "pinned-candidate-rollback-test",
            AdmittedPinnedRuntimeActorPoolLimits::new(1, 32),
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));

        let first = shared_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("initial actor build");
        assert_eq!(first.call_mut(|runtime| runtime.value.get()).unwrap(), 1);
        drop(first);

        let candidate = ExecutionCandidate {
            device: ExecutionDeviceSnapshot {
                route: ResolvedExecutionRoute::cpu(),
                ggml_kind: GgmlBackendKind::Cpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: ExecutionPlacement::CpuOnly,
        };
        let services = test_native_execution_services();
        let outcome = run_execution_candidate_attempt(services.as_ref(), &candidate, || {
            let cached = shared_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))?;
            assert_eq!(cached.call_mut(|runtime| runtime.value.get()).unwrap(), 1);
            record_current_execution_candidate_failure(ExecutionCandidateFailure::capacity(
                "actor-invoke",
                "synthetic candidate rejection",
            ));
            Ok::<_, String>(())
        });
        assert!(outcome.result.is_ok());
        assert!(outcome.candidate_failure.is_some());
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        let rebuilt = shared_actor(&pool, "same", Arc::clone(&builds), Arc::clone(&drops))
            .expect("failed candidate must evict the committed actor");
        assert_eq!(rebuilt.call_mut(|runtime| runtime.value.get()).unwrap(), 2);
        assert_eq!(builds.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn weighted_lru_and_clear_drop_idle_runtime_before_returning() {
        let pool = AdmittedPinnedRuntimeActorPool::new(
            "pinned-eviction-test",
            AdmittedPinnedRuntimeActorPoolLimits::new(1, 64),
        );
        let drops = Arc::new(AtomicUsize::new(0));
        let first = pool
            .get_or_try_insert_with(
                "a",
                || Ok::<_, String>((64, ())),
                {
                    let drops = Arc::clone(&drops);
                    move |()| Ok(owner(1, 64, drops))
                },
                |error| error.to_string(),
            )
            .unwrap();
        drop(first);
        let second = pool
            .get_or_try_insert_with(
                "b",
                || Ok::<_, String>((64, ())),
                {
                    let drops = Arc::clone(&drops);
                    move |()| Ok(owner(2, 64, drops))
                },
                |error| error.to_string(),
            )
            .unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 1, "LRU drop is joined");
        drop(second);
        pool.clear();
        assert_eq!(drops.load(Ordering::SeqCst), 2, "clear drop is joined");
    }

    #[test]
    fn failed_and_panicking_builds_leave_key_retryable() {
        let pool = AdmittedPinnedRuntimeActorPool::new(
            "pinned-build-failure-test",
            AdmittedPinnedRuntimeActorPoolLimits::new(1, 64),
        );
        let failed = pool.get_or_try_insert_with(
            "retry",
            || Ok::<_, String>((16, ())),
            |()| Err::<SystemMemoryOwner<ThreadPinnedRuntime>, _>("failed".to_string()),
            |error| error.to_string(),
        );
        assert!(matches!(failed, Err(ref reason) if reason == "failed"));
        let panicked = pool.get_or_try_insert_with(
            "retry",
            || Ok::<_, String>((16, ())),
            |()| -> Result<SystemMemoryOwner<ThreadPinnedRuntime>, String> { panic!("boom") },
            |error| error.to_string(),
        );
        assert!(matches!(panicked, Err(ref reason) if reason.contains("boom")));

        let drops = Arc::new(AtomicUsize::new(0));
        let actor = pool
            .get_or_try_insert_with(
                "retry",
                || Ok::<_, String>((16, ())),
                {
                    let drops = Arc::clone(&drops);
                    move |()| Ok(owner(3, 16, drops))
                },
                |error| error.to_string(),
            )
            .expect("retry must rebuild");
        assert_eq!(actor.call_mut(|runtime| runtime.value.get()).unwrap(), 3);
    }

    #[test]
    fn operation_panic_is_typed_and_kills_corrupted_actor() {
        let pool = AdmittedPinnedRuntimeActorPool::new(
            "pinned-operation-panic-test",
            AdmittedPinnedRuntimeActorPoolLimits::new(1, 64),
        );
        let drops = Arc::new(AtomicUsize::new(0));
        let actor = pool
            .get_or_try_insert_with(
                "panic",
                || Ok::<_, String>((16, ())),
                {
                    let drops = Arc::clone(&drops);
                    move |()| Ok(owner(1, 16, drops))
                },
                |error| error.to_string(),
            )
            .unwrap();
        let (dropped_tx, dropped_rx) = mpsc::sync_channel(1);
        let error = actor
            .call_mut::<(), _>(move |runtime| {
                runtime.notify_drop = Some(dropped_tx);
                panic!("operation boom")
            })
            .expect_err("panic is converted to a typed actor failure");
        assert!(matches!(
            error,
            PinnedRuntimeActorError::OperationPanicked { ref message }
                if message.contains("operation boom")
        ));
        // Poisoning precedes the reply, but the worker drops the owner
        // only after the failed job returns to its command loop.
        assert!(!actor.is_alive());
        dropped_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("the poisoned runtime must be dropped without another command");
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(matches!(
            actor.call_mut(|_| ()),
            Err(PinnedRuntimeActorError::WorkerTerminated)
        ));
        let rebuilt = pool
            .get_or_try_insert_with(
                "panic",
                || Ok::<_, String>((16, ())),
                {
                    let drops = Arc::clone(&drops);
                    move |()| Ok(owner(2, 16, drops))
                },
                |error| error.to_string(),
            )
            .expect("a terminated cached actor must be evicted and rebuilt");
        assert_eq!(rebuilt.call_mut(|runtime| runtime.value.get()).unwrap(), 2);
    }

    #[test]
    fn final_operation_returns_output_and_excludes_actor_from_reuse() {
        let pool = AdmittedPinnedRuntimeActorPool::new(
            "pinned-final-operation-test",
            AdmittedPinnedRuntimeActorPoolLimits::new(1, 64),
        );
        let drops = Arc::new(AtomicUsize::new(0));
        let actor = pool
            .get_or_try_insert_with(
                "final",
                || Ok::<_, String>((16, ())),
                {
                    let drops = Arc::clone(&drops);
                    move |()| Ok(owner(7, 16, drops))
                },
                |error| error.to_string(),
            )
            .expect("actor");
        assert_eq!(
            actor
                .call_mut_then_terminate(|runtime| runtime.value.get())
                .expect("final operation result"),
            7
        );
        assert!(matches!(
            actor.call_mut(|_| ()),
            Err(PinnedRuntimeActorError::WorkerTerminated)
        ));

        let rebuilt = pool
            .get_or_try_insert_with(
                "final",
                || Ok::<_, String>((16, ())),
                {
                    let drops = Arc::clone(&drops);
                    move |()| Ok(owner(8, 16, drops))
                },
                |error| error.to_string(),
            )
            .expect("terminated actor must rebuild");
        assert_eq!(rebuilt.call_mut(|runtime| runtime.value.get()).unwrap(), 8);
    }

    #[test]
    fn reentrant_call_is_rejected_instead_of_deadlocking_owner_thread() {
        let pool = AdmittedPinnedRuntimeActorPool::new(
            "pinned-reentrant-test",
            AdmittedPinnedRuntimeActorPoolLimits::new(1, 64),
        );
        let drops = Arc::new(AtomicUsize::new(0));
        let actor = pool
            .get_or_try_insert_with(
                "reentrant",
                || Ok::<_, String>((16, ())),
                {
                    let drops = Arc::clone(&drops);
                    move |()| Ok(owner(1, 16, drops))
                },
                |error| error.to_string(),
            )
            .expect("actor");
        let recursive = actor.clone();
        let result = actor
            .call_mut(move |_| recursive.call_mut(|runtime| runtime.value.get()))
            .expect("outer actor call must complete");
        assert_eq!(result, Err(PinnedRuntimeActorError::ReentrantCall));
        assert_eq!(actor.call_mut(|runtime| runtime.value.get()).unwrap(), 1);
    }

    #[test]
    fn clear_cannot_resurrect_an_in_flight_actor() {
        let pool = AdmittedPinnedRuntimeActorPool::new(
            "pinned-no-resurrection-test",
            AdmittedPinnedRuntimeActorPoolLimits::new(1, 64),
        );
        let drops = Arc::new(AtomicUsize::new(0));
        let builds = Arc::new(AtomicUsize::new(0));
        let build = |drops: Arc<AtomicUsize>, builds: Arc<AtomicUsize>| {
            move |()| {
                let value = builds.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(owner(value, 16, drops))
            }
        };
        let first = pool
            .get_or_try_insert_with(
                "key",
                || Ok::<_, String>((16, ())),
                build(Arc::clone(&drops), Arc::clone(&builds)),
                |error| error.to_string(),
            )
            .unwrap();
        pool.clear();
        assert_eq!(first.call_mut(|runtime| runtime.value.get()).unwrap(), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(first);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        let second = pool
            .get_or_try_insert_with(
                "key",
                || Ok::<_, String>((16, ())),
                build(Arc::clone(&drops), Arc::clone(&builds)),
                |error| error.to_string(),
            )
            .unwrap();
        assert_eq!(second.call_mut(|runtime| runtime.value.get()).unwrap(), 2);
        assert_eq!(builds.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn final_handle_dropped_by_owner_thread_detaches_instead_of_self_joining() {
        struct DropNotifyingRuntime {
            _thread_pinned: Rc<()>,
            dropped: Option<mpsc::SyncSender<()>>,
        }

        impl Drop for DropNotifyingRuntime {
            fn drop(&mut self) {
                if let Some(dropped) = self.dropped.take() {
                    let _ = dropped.send(());
                }
            }
        }

        let (dropped_tx, dropped_rx) = mpsc::sync_channel(1);
        let actor = PinnedRuntimeActor::spawn("pinned-self-drop-test", {
            move || {
                Ok::<_, String>(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                    DropNotifyingRuntime {
                        _thread_pinned: Rc::new(()),
                        dropped: Some(dropped_tx),
                    },
                    16,
                ))
            }
        })
        .expect("actor builds");
        let captured_final_handle = actor.clone();
        let (completed_tx, completed_rx) = mpsc::sync_channel(1);
        actor
            .inner
            .sender
            .send(ActorCommand::Run(Box::new(move |_| {
                drop(captured_final_handle);
                let _ = completed_tx.send(());
                true
            })))
            .unwrap();
        drop(actor);
        completed_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("owner-thread final drop must not self-join");
        dropped_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("queued shutdown must drop the runtime on its owner thread");
    }

    #[test]
    fn inference_threads_reuse_one_cached_runner_and_restore_environment() {
        use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig};
        use crate::models::graph_runtime_config::install_request_inference_threads_override;
        use crate::models::native_execution_services::current_execution_lane_key;
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "thread-budget-cache",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(3, 96, 1),
        );
        let builds = Arc::new(AtomicUsize::new(0));
        crate::test_process_env::with_test_process_env(
            [(GgmlCpuGraphConfig::THREADS_ENV, Some("8".into()))],
            || {
                for (budget, expected) in [
                    (Some(3), 3),
                    (Some(2), 2),
                    (None, 8),
                    (Some(3), 3),
                    (None, 8),
                ] {
                    let _threads = install_request_inference_threads_override(budget);
                    let backend = GgmlCpuGraphBackend::Cpu;
                    let count = Arc::clone(&builds);
                    let actor = pool
                        .checkout_or_try_build_with(
                            current_execution_lane_key(backend),
                            || Ok::<_, String>((32, ())),
                            move |()| {
                                count.fetch_add(1, Ordering::SeqCst);
                                let config =
                                    crate::models::qwen::qwen_decoder_graph_config(backend);
                                assert_eq!(config.n_threads, Some(8));
                                let runner =
                                    crate::ggml_runtime::GgmlCpuGraphRunner::new(config).unwrap();
                                Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                                    runner, 32,
                                ))
                            },
                            |error| error.to_string(),
                        )
                        .unwrap();
                    assert_eq!(
                        actor
                            .call_mut(|runner| {
                                assert_eq!(runner.compute_add_f32(&[1.0], &[2.0]).unwrap(), [3.0]);
                                runner.applied_cpu_threads_for_test()
                            })
                            .unwrap(),
                        expected
                    );
                }
            },
        );
        assert_eq!(builds.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn actor_inference_threads_follow_build_and_each_concurrent_caller() {
        use crate::models::graph_runtime_config::{
            install_request_inference_threads_override, request_inference_threads_override,
        };
        let services = test_native_execution_services();
        let actor = {
            let _root = install_native_execution_services(&services);
            let _threads = install_request_inference_threads_override(Some(3));
            PinnedRuntimeActor::spawn("thread-budget", || {
                Ok::<_, String>(owner(
                    request_inference_threads_override().unwrap_or_default(),
                    16,
                    Arc::new(AtomicUsize::new(0)),
                ))
            })
            .unwrap()
        };
        assert_eq!(
            actor
                .call_mut(|runtime| (runtime.value.get(), request_inference_threads_override()))
                .unwrap(),
            (3, None)
        );
        let barrier = Arc::new(Barrier::new(3));
        thread::scope(|scope| {
            for budget in [Some(2), Some(5), None] {
                let actor = actor.clone();
                let services = services.clone();
                let barrier = barrier.clone();
                scope.spawn(move || {
                    let _root = install_native_execution_services(&services);
                    let _threads = install_request_inference_threads_override(budget);
                    barrier.wait();
                    assert_eq!(
                        actor
                            .call_mut(|_| request_inference_threads_override())
                            .unwrap(),
                        budget
                    );
                    assert_eq!(
                        actor
                            .call_mut_fallible(|_| Ok::<_, String>(
                                request_inference_threads_override()
                            ))
                            .unwrap()
                            .unwrap(),
                        budget
                    );
                });
            }
        });
        assert_eq!(
            actor
                .call_mut(|_| request_inference_threads_override())
                .unwrap(),
            None
        );
    }

    /// The owner thread runs graph compute for whichever request currently
    /// owns the actor call, but TLS does not cross the actor boundary. The
    /// pool must republish the caller's compute-scoped cancel flag on the
    /// owner thread for exactly one job -- the exact atomic, cleared again
    /// before the next job -- or mid-graph cancellation silently disappears
    /// at the thread boundary (graph-cancellation contract).
    #[test]
    fn actor_operations_republish_the_callers_job_cancel_flag_on_the_owner_thread() {
        let drops = Arc::new(AtomicUsize::new(0));
        let actor = PinnedRuntimeActor::spawn("pinned-cancel-flag-test", {
            let drops = Arc::clone(&drops);
            move || Ok::<_, String>(owner(1, 16, drops))
        })
        .expect("actor builds");

        // No armed flag on the caller: the owner thread stays callback-free.
        // Raw pointers are not `Send`, so the observation crosses the actor
        // boundary as a plain address.
        let observed_unarmed = actor
            .call_mut(|_| crate::ggml_runtime::thread_job_cancel_flag_data() as usize)
            .expect("unarmed call");
        assert_eq!(
            observed_unarmed, 0,
            "owner thread must not inherit a cancel flag no caller armed"
        );

        let flag = Arc::new(AtomicBool::new(false));
        let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&flag)));
        let (observed_data, observed_flag) = actor
            .call_mut(|_| {
                (
                    crate::ggml_runtime::thread_job_cancel_flag_data() as usize,
                    crate::ggml_runtime::thread_job_cancel_flag(),
                )
            })
            .expect("armed call");
        assert_eq!(
            observed_data,
            Arc::as_ptr(&flag) as usize,
            "owner thread must publish the caller's exact cancel atomic"
        );
        assert!(
            observed_flag.is_some_and(|published| Arc::ptr_eq(&published, &flag)),
            "owner thread must see the caller's flag, not a copy"
        );

        // A canceled request flips the shared atomic; the owner thread's next
        // observation of the same job sees it without any extra wiring.
        flag.store(true, Ordering::SeqCst);
        let observed_canceled = actor
            .call_mut(|_| crate::ggml_runtime::thread_job_cancel_requested())
            .expect("canceled call");
        assert!(
            observed_canceled,
            "owner thread must observe a cancel flipped after the job started"
        );
        let _ = crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&flag, previous);

        // The next job, armed by no caller, must not see the previous job's
        // publication: a cached runtime never retains a job's callback data.
        let observed_after = actor
            .call_mut(|_| crate::ggml_runtime::thread_job_cancel_flag_data() as usize)
            .expect("post-cancel call");
        assert_eq!(
            observed_after, 0,
            "the previous job's cancel flag must not leak into the next job"
        );
    }

    #[test]
    fn actor_build_inherits_the_callers_job_cancel_flag() {
        let drops = Arc::new(AtomicUsize::new(0));
        let flag = Arc::new(AtomicBool::new(false));
        let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&flag)));
        let observed_in_build = Arc::new(AtomicBool::new(false));
        let build_observed = Arc::clone(&observed_in_build);
        let build_flag = Arc::clone(&flag);
        let actor = PinnedRuntimeActor::spawn("pinned-cancel-flag-build-test", move || {
            build_observed.store(
                crate::ggml_runtime::thread_job_cancel_flag()
                    .is_some_and(|published| Arc::ptr_eq(&published, &build_flag)),
                Ordering::SeqCst,
            );
            Ok::<_, String>(owner(1, 16, drops))
        })
        .expect("actor builds");
        let _ = crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&flag, previous);
        assert!(
            observed_in_build.load(Ordering::SeqCst),
            "the owner thread must arm the caller's cancel flag for the build itself"
        );
        // The build's publication must not outlive the build into later jobs.
        let observed_in_operation = actor
            .call_mut(|_| crate::ggml_runtime::thread_job_cancel_flag_data() as usize)
            .expect("post-build call");
        assert_eq!(
            observed_in_operation, 0,
            "the build's cancel publication must not leak into subsequent jobs"
        );
    }

    #[test]
    #[should_panic(expected = "second transcription must reuse the original rebuilt-owner")]
    fn fixture_reuse_rejects_rebuilt_actor_with_same_slot_count() {
        let backend = crate::NativeBackend::for_pack_test();
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "rebuilt-owner",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, 32, 1),
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let run = || {
            let _context = backend.begin_executor_fixture_request();
            let actor = checkout_actor(&pool, "same-key", builds.clone(), drops.clone()).unwrap();
            actor.call_mut(|_| ()).unwrap();
            drop(actor);
            assert_eq!(pool.usage_for_test(), (1, 32));
        };
        run();
        let first = backend.execution_services().runtime_receipts().snapshot();
        pool.clear();
        run();
        assert_eq!(builds.load(Ordering::SeqCst), 2);
        backend.assert_fixture_actor_reused("rebuilt-owner", &first);
    }

    #[test]
    fn pool_receipts_are_opaque_and_release_after_owner_thread_destruction() {
        let services = test_native_execution_services();
        let _context = install_native_execution_services(services.as_ref());
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "receipt-owner-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(2, 64, 2),
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let first = checkout_actor(
            &pool,
            "secret-model-path-that-must-not-escape",
            Arc::clone(&builds),
            Arc::clone(&drops),
        )
        .expect("first actor");
        let second = checkout_actor(
            &pool,
            "secret-model-path-that-must-not-escape",
            Arc::clone(&builds),
            Arc::clone(&drops),
        )
        .expect("second actor");
        assert_eq!(
            first
                .call_mut(
                    |_| current_runtime_receipts().map(|collector| collector.snapshot().scope_id)
                )
                .unwrap(),
            Some(services.scope_id())
        );
        assert_eq!(services.runtime_receipts().summary().live_owner_count, 2);
        assert!(
            !format!("{:?}", services.runtime_receipts().snapshot())
                .contains("secret-model-path-that-must-not-escape")
        );

        drop(first);
        let reused = checkout_actor(
            &pool,
            "secret-model-path-that-must-not-escape",
            Arc::clone(&builds),
            Arc::clone(&drops),
        )
        .expect("idle actor reuse");
        reused
            .call_mut(|_| ())
            .expect("reuse marker must precede the next operation");
        drop(reused);
        drop(second);
        assert_eq!(
            services.runtime_receipts().summary().live_owner_count,
            2,
            "idle actors remain live until eviction"
        );
        assert!(
            services
                .runtime_receipts()
                .snapshot()
                .events
                .iter()
                .any(|event| matches!(
                    event,
                    super::super::runtime_receipts::RuntimeReceiptEvent::OwnerReused { .. }
                ))
        );

        pool.clear();
        assert_eq!(drops.load(Ordering::SeqCst), 2);
        assert_eq!(services.runtime_receipts().summary().live_owner_count, 0);
    }

    #[test]
    fn family_owner_descriptor_replaces_generic_actor_label_and_releases_on_clear() {
        let services = test_native_execution_services();
        let _context = install_native_execution_services(services.as_ref());
        let collector = services.runtime_receipts();
        let descriptor = collector
            .owner_descriptor(
                "redimnet2.resident-runtime",
                Some("redimnet-content"),
                Some("redimnet2.ggml-resident.v1"),
                None,
            )
            .expect("family receipt descriptor");
        let pool = AdmittedPinnedRuntimeActorPool::new(
            "redimnet-runtime-actors",
            AdmittedPinnedRuntimeActorPoolLimits::new(1, 32),
        );
        let actor = pool
            .get_or_try_insert_with_owner_receipt(
                "redimnet-key",
                Some(descriptor),
                || Ok::<_, String>((16, ())),
                move |()| Ok(owner(1, 16, Arc::new(AtomicUsize::new(0)))),
                |error| error.to_string(),
            )
            .expect("family actor");
        let snapshot = collector.snapshot();
        assert_eq!(snapshot.live_owners.len(), 1);
        assert_eq!(
            snapshot.live_owners[0].descriptor.component,
            descriptor.component
        );
        drop(actor);
        pool.clear();
        assert_eq!(collector.summary().live_owner_count, 0);
    }
    #[test]
    fn candidate_failure_drops_checkout_without_repopulating_idle_pool() {
        let services = test_native_execution_services();
        let _context = install_native_execution_services(services.as_ref());
        let pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "receipt-candidate-failure-test",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, 32, 1),
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let candidate = ExecutionCandidate {
            device: ExecutionDeviceSnapshot {
                route: ResolvedExecutionRoute::cpu(),
                ggml_kind: GgmlBackendKind::Cpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: ExecutionPlacement::CpuOnly,
        };
        let outcome = run_execution_candidate_attempt(services.as_ref(), &candidate, || {
            let actor = checkout_actor(
                &pool,
                "candidate-secret",
                Arc::clone(&builds),
                Arc::clone(&drops),
            )?;
            drop(actor);
            record_current_execution_candidate_failure(ExecutionCandidateFailure::capacity(
                "receipt-candidate",
                "synthetic rejection",
            ));
            Ok::<_, String>(())
        });
        assert!(outcome.candidate_failure.is_some());
        assert_eq!(pool.usage_for_test(), (0, 0));
        assert_eq!(services.runtime_receipts().summary().live_owner_count, 0);

        let rebuilt = checkout_actor(
            &pool,
            "candidate-secret",
            Arc::clone(&builds),
            Arc::clone(&drops),
        )
        .expect("candidate failure must leave the key retryable");
        assert_eq!(builds.load(Ordering::SeqCst), 2);
        drop(rebuilt);
        pool.clear();
    }

    #[test]
    fn receipt_scope_stays_root_local_across_worker_context_propagation() {
        let first_services = test_native_execution_services();
        let second_services = test_native_execution_services();
        let first_pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "receipt-root-one",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, 32, 1),
        );
        let second_pool = AdmittedPinnedRuntimeActorCheckoutPool::new(
            "receipt-root-two",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(1, 32, 1),
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let first = {
            let _context = install_native_execution_services(first_services.as_ref());
            checkout_actor(
                &first_pool,
                "same-key",
                Arc::clone(&builds),
                Arc::clone(&drops),
            )
            .expect("first root actor")
        };
        let second = {
            let _context = install_native_execution_services(second_services.as_ref());
            checkout_actor(
                &second_pool,
                "same-key",
                Arc::clone(&builds),
                Arc::clone(&drops),
            )
            .expect("second root actor")
        };
        {
            let _context = install_native_execution_services(first_services.as_ref());
            assert_eq!(
                first
                    .call_mut(|_| current_runtime_receipts()
                        .map(|collector| collector.snapshot().scope_id))
                    .unwrap(),
                Some(first_services.scope_id())
            );
        }
        {
            let _context = install_native_execution_services(second_services.as_ref());
            assert_eq!(
                second
                    .call_mut(|_| current_runtime_receipts()
                        .map(|collector| collector.snapshot().scope_id))
                    .unwrap(),
                Some(second_services.scope_id())
            );
        }
        drop(first);
        drop(second);
        first_pool.clear();
        second_pool.clear();
        assert_eq!(
            first_services.runtime_receipts().summary().live_owner_count,
            0
        );
        assert_eq!(
            second_services
                .runtime_receipts()
                .summary()
                .live_owner_count,
            0
        );
    }
}
