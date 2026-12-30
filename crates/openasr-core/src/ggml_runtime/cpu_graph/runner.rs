use super::backend::{GgmlBackendGuard, backend_actual_device_facts, validate_cpu_thread_count};
use super::capabilities::{
    backend_satisfies_execution_placement, native_argmax_first_op_supported_by_guard,
    scheduler_allows_cpu_participants,
};
use super::config::{CpuThreadBudget, GGML_DEFAULT_N_THREADS, GgmlCpuGraphCpuAcceleratorPolicy};
use super::lifecycle::{GgmlGraphLifecycleState, GgmlRunnerExecutionIdentity};
#[cfg(test)]
use super::memory::GgmlGraphAllocatorGuard;
use super::memory::{
    GgmlBackendBufferGuard, GgmlContextGuard, memory_admission_error, memory_admission_failure,
};
use super::scheduler::{GgmlSchedulerMemoryOwner, build_graph_scheduler};
use super::{
    Arc, BackendMemoryAbi, BackendReleaseProof, Cell, GgmlBackendCapabilities, GgmlCpuBinaryOp,
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder, GgmlCpuGraphConfig, GgmlCpuGraphError,
    GgmlCpuGraphRunner, GgmlPersistentGraphSession, GgmlStaticTensorArena,
    GgmlStaticTensorArenaUsage, HashSet, NEXT_EXECUTION_GRAPH_ID, NonNull, Ordering, PhantomData,
    Rc, RequestBackendPreference, c_void, ffi, request_backend_override,
};

/// Session-scoped grow-to-fit backend buffer for the CPU per-token decode
/// step graph (`GgmlCpuGraphRunner::start_graph`, no scheduler).
///
/// Before this pool, every token allocated a brand-new `ggml_backend_buffer`
/// sized to that step's (KV-history-dependent, monotonically growing) tensor
/// footprint and freed it right after compute -- O(tokens) variable-size
/// malloc/free churn that fragments the allocator and drives up process
/// footprint over a long decode (measured +3.47GiB over a 5-minute firered2
/// CPU decode). This pool instead keeps one buffer for the whole session and
/// only grows it (by doubling) when a step needs more than it currently
/// holds, cutting allocation count to O(log steps). Growing never needs to
/// preserve old contents: this buffer only ever holds the *current* step's
/// graph tensors (inputs/intermediates/outputs), which are fully consumed
/// (uploaded from / read out to the caller) before the next step's
/// `ggml_reset` wipes the context and rebuilds fresh tensors -- unlike a KV
/// cache buffer, nothing here needs to survive a grow.
///
/// transcribe.cpp's `causal_lm.cpp` (`kv_init`/`kv_init_batched`, checked
/// against transcribe.cpp@b6a6aca) reserves its KV-cache buffer ONCE, sized
/// to the session's known max context, and never reallocates it -- a stronger
/// guarantee than doubling growth, but one that only works there because a KV
/// tensor's size is a closed-form function of known dims. This per-token
/// COMPUTE buffer's size instead depends on the whole per-token graph's
/// tensor layout, which is not knowable without either measuring it per step
/// (what this pool does, via `ggml_backend_alloc_ctx_tensors_from_buft_size`)
/// or building a synthetic worst-case-position probe graph purely to
/// pre-reserve it -- judged too invasive to replicate safely across three
/// families' graph-building code for this fix. Doubling growth is the
/// general "shrink an unbounded per-step allocation count" shape transcribe.cpp's
/// convention inspired here, adapted to a buffer that cannot be sized by a
/// simple formula the way a KV cache can.
///
/// Must be released (`GgmlCpuGraphRunner::release_cpu_step_buffer_pool`) at
/// session end -- the runner itself may be cached and reused across decode
/// sessions/idle-unload, but this buffer must not become process-resident.
pub(super) struct GgmlCpuStepBufferPool {
    pub(super) buffer: Option<GgmlBackendBufferGuard>,
    pub(super) capacity_bytes: usize,
}

impl GgmlCpuStepBufferPool {
    const fn new() -> Self {
        Self {
            buffer: None,
            capacity_bytes: 0,
        }
    }
}

impl GgmlPersistentGraphSession {
    pub(crate) fn builder(&mut self) -> &mut GgmlCpuGraphBuilder<'static> {
        &mut self.builder
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.builder.is_poisoned()
    }

    pub(crate) fn mark_poisoned_after_failed_compute(&mut self) {
        self.builder.mark_poisoned_after_failed_compute();
    }

    #[cfg(test)]
    pub(crate) fn prepared_native_node_count_for_test(&self) -> Option<usize> {
        let graph = self.builder.prepared_graph?;
        let count = unsafe { ffi::ggml_graph_n_nodes(graph.as_ptr()) };
        usize::try_from(count).ok()
    }

    #[cfg(test)]
    pub(crate) fn prepared_graph_capture_allowed_for_test(&self) -> Option<bool> {
        self.builder.prepared_graph_capture_allowed_for_test()
    }

    #[cfg(test)]
    pub(crate) fn prepared_allocation_bytes(&self) -> Option<u64> {
        self.builder
            .graph_allocator
            .as_ref()
            .map(GgmlGraphAllocatorGuard::requested_bytes)
    }
}

/// Identity of a reusable ggml graph's input shape. Families compare this key
/// and rebuild the persistent session only when it changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct GgmlGraphShapeKey {
    pub dims: [u64; 4],
}

impl GgmlGraphShapeKey {
    pub(crate) fn new(d0: usize, d1: usize, d2: usize, d3: usize) -> Self {
        Self {
            dims: [d0 as u64, d1 as u64, d2 as u64, d3 as u64],
        }
    }
}

/// Build-once / re-run helper for graphs whose topology is fixed but whose
/// tensor extents depend on the request (audio frames, prompt length). A
/// warmup and the measured run with the same shape skip `start_graph`.
/// This is graph-object reuse, not decode-lane capture evidence; encoder
/// families must not gate it on `GgmlDecodeReuseMode::ReusableGraph`.
#[derive(Default)]
pub(crate) struct GgmlSameShapePersistentGraph {
    session: Option<GgmlPersistentGraphSession>,
    shape: Option<GgmlGraphShapeKey>,
}

/// Encoder same-shape reuse is available on every backend that can keep a
/// ggml graph. Decode `ReusableGraph` remains the capture-evidence gate.
pub(crate) const fn encoder_same_shape_reuse_is_enabled() -> bool {
    true
}

impl GgmlSameShapePersistentGraph {
    /// Returns the persistent builder and whether it was reused for `shape`.
    pub(crate) fn builder_for_shape(
        &mut self,
        runner: &mut GgmlCpuGraphRunner,
        shape: GgmlGraphShapeKey,
    ) -> Result<(&mut GgmlCpuGraphBuilder<'static>, bool), GgmlCpuGraphError> {
        let reused = self.shape == Some(shape)
            && self
                .session
                .as_ref()
                .is_some_and(|session| !session.is_poisoned());
        if !reused {
            self.session = None;
            self.session = Some(runner.start_capacity_sized_persistent_graph_session()?);
            self.shape = Some(shape);
        }
        let session = self
            .session
            .as_mut()
            .expect("same-shape session is installed above");
        Ok((session.builder(), reused))
    }

    #[allow(dead_code)]
    pub(crate) fn drop_session(&mut self) {
        self.session = None;
        self.shape = None;
    }

    pub(crate) fn has_session(&self) -> bool {
        self.session.is_some()
    }
}

pub(super) struct GgmlSchedulerGraphLifetime {
    scheduler: NonNull<c_void>,
    memory_owner: GgmlSchedulerMemoryOwner,
    pub(super) graph: Option<NonNull<c_void>>,
}

impl Drop for GgmlSchedulerGraphLifetime {
    fn drop(&mut self) {
        let Some(graph) = self.graph else {
            return;
        };
        if self.memory_owner.active_graph_address.get() == Some(graph.as_ptr() as usize) {
            // Detach while both the graph context and the scheduler buffers are
            // alive. The native reset also restores scheduler-inserted source
            // copies before its scratch context can be reused.
            unsafe { ffi::ggml_backend_sched_reset(self.scheduler.as_ptr()) };
            self.memory_owner.active_graph_address.set(None);
        }
    }
}

impl GgmlCpuGraphRunner {
    pub fn new(config: GgmlCpuGraphConfig) -> Result<Self, GgmlCpuGraphError> {
        if config.context_bytes == 0 {
            return Err(GgmlCpuGraphError::InvalidContextBytes);
        }
        if config.graph_size == 0 {
            return Err(GgmlCpuGraphError::InvalidGraphSize);
        }

        let execution_placement =
            crate::models::native_execution_services::current_execution_placement();
        if !backend_satisfies_execution_placement(config.backend, execution_placement) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "FullDevice execution requires a GPU-class graph backend",
            });
        }
        let scheduler_allows_cpu =
            scheduler_allows_cpu_participants(config.backend, execution_placement);
        // Some family-local configs are also constructed outside the shared
        // graph-runtime helper. Enforce FullDevice again at the runner boundary
        // so none of those call sites can hand ggml a scheduler without its
        // mandatory CPU fallback (which would either abort during construction
        // or execute CPU work before telemetry can reject the attempt).
        let use_scheduler = config.use_scheduler && scheduler_allows_cpu;

        let backend = match config.backend {
            GgmlCpuGraphBackend::Cpu => GgmlBackendGuard::cpu()?,
            GgmlCpuGraphBackend::Metal => GgmlBackendGuard::metal()?,
            GgmlCpuGraphBackend::Gpu => GgmlBackendGuard::gpu()?,
        };
        let cpu_accelerator_policy = if scheduler_allows_cpu {
            GgmlCpuGraphConfig::resolve_runtime_cpu_accelerator_policy(config.backend)
        } else {
            GgmlCpuGraphCpuAcceleratorPolicy::Disabled
        };
        let scheduler_accel_backends = if use_scheduler {
            GgmlBackendGuard::accelerators(cpu_accelerator_policy)
        } else {
            Vec::new()
        };

        let mut scheduler_cpu_fallback = None;
        if use_scheduler
            && scheduler_allows_cpu
            && matches!(
                config.backend,
                GgmlCpuGraphBackend::Metal | GgmlCpuGraphBackend::Gpu
            )
        {
            scheduler_cpu_fallback = Some(GgmlBackendGuard::cpu()?);
        }
        let cpu_threads = if let Some(cpu) = scheduler_cpu_fallback
            .as_ref()
            .or_else(|| (config.backend == GgmlCpuGraphBackend::Cpu).then_some(&backend))
        {
            let baseline = config.n_threads.unwrap_or(GGML_DEFAULT_N_THREADS);
            validate_cpu_thread_count(baseline)?;
            let budget = Rc::new(CpuThreadBudget {
                cpu: cpu.clone(),
                #[cfg(target_os = "macos")]
                accelerators: scheduler_accel_backends.clone(),
                baseline: Cell::new(baseline),
                applied: Cell::new(GGML_DEFAULT_N_THREADS),
                #[cfg(test)]
                setter_calls: Cell::new(0),
            });
            budget.apply_for_compute()?;
            Some(budget)
        } else {
            None
        };
        let scheduler = if use_scheduler {
            Some(build_graph_scheduler(
                config.backend,
                &backend,
                &scheduler_accel_backends,
                scheduler_cpu_fallback.as_ref(),
                config.graph_size,
            )?)
        } else {
            None
        };

        let backend_name = backend.name();
        let exact_request = matches!(
            request_backend_override(),
            Some(RequestBackendPreference::Exact(_))
        );
        let (actual_provider, actual_stable_id, actual_device) =
            backend_actual_device_facts(backend.raw)?;
        let execution_identity = GgmlRunnerExecutionIdentity {
            actual_provider,
            actual_stable_device_id: actual_stable_id,
            actual_device: Arc::new(actual_device),
            backend_name: backend_name.clone(),
            scheduler_enabled: scheduler.is_some(),
            placement: execution_placement,
        };
        crate::models::native_execution_services::attest_current_exact_accelerated_backend(
            config.backend,
            execution_identity.actual_provider,
            &execution_identity.actual_stable_device_id,
            execution_identity.scheduler_enabled,
        )?;
        if exact_request
            || crate::models::native_execution_services::current_execution_observation_sink()
                .is_some()
            || crate::models::native_execution_services::current_execution_receipt_collector()
                .is_some()
        {
            crate::models::native_execution_services::record_current_execution_backend_observation(
                backend.raw.as_ptr() as usize,
                config.backend,
                &backend_name,
                execution_identity.actual_provider,
                &execution_identity.actual_stable_device_id,
                execution_identity.actual_device.as_ref(),
                execution_identity.scheduler_enabled,
            );
            if crate::models::native_execution_services::current_execution_observation_sink()
                .is_some()
            {
                crate::ggml_runtime::backend_memory::record_backend_memory_probe(
                    backend.raw.as_ptr(),
                    crate::ggml_runtime::backend_memory::BackendMemoryLifecyclePoint::BackendInitialized,
                );
            }
        }
        let backend_capabilities = GgmlBackendCapabilities::resolve(config.backend, &backend_name)
            .with_native_argmax_first_op(native_argmax_first_op_supported_by_guard(&backend));
        // SAFETY: the binding contains only a static backend-registry function
        // pointer and every builder that receives it is lifetime-bound to this
        // live backend guard.
        let backend_graph_lifecycle = unsafe {
            crate::ggml_runtime::backend_graph_lifecycle::BackendGraphLifecycleBinding::resolve(
                backend.raw,
            )
        };
        Ok(Self {
            context: None,
            context_bytes: config.context_bytes,
            cpu_threads,
            backend,
            backend_kind: config.backend,
            backend_name,
            backend_capabilities,
            backend_graph_lifecycle,
            execution_identity,
            graph_size: config.graph_size,
            _scheduler_accel_backends: scheduler_accel_backends,
            _scheduler_cpu_fallback: scheduler_cpu_fallback,
            scheduler,
            cpu_step_buffer_pool: GgmlCpuStepBufferPool::new(),
            last_transient_graph_generation: None,
            last_persistent_graph_generation: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn applied_cpu_threads_for_test(&self) -> usize {
        self.cpu_threads.as_ref().unwrap().applied.get()
    }

    /// Changes the CPU thread budget of an already-resident runner without
    /// rebuilding its graph or re-uploading static weights. Scheduler CPU
    /// fallbacks and tunable BLAS backends receive the same value. Some system
    /// accelerators (notably Apple Accelerate) expose no thread-count control;
    /// those backends intentionally remain best-effort and must be benchmarked
    /// when choosing a caller's outer parallelism.
    pub(crate) fn reconfigure_cpu_thread_count(
        &mut self,
        n_threads: usize,
    ) -> Result<(), GgmlCpuGraphError> {
        if let Some(budget) = &self.cpu_threads {
            budget.apply(n_threads)?;
            budget.baseline.set(n_threads);
        }
        Ok(())
    }

    /// Starts a reusable graph with metadata sized from this runner's cgraph
    /// node capacity. Keeping the two capacities coupled prevents a reusable
    /// graph from reserving an unrelated hand-tuned byte budget.
    pub(crate) fn start_capacity_sized_persistent_graph_session(
        &mut self,
    ) -> Result<GgmlPersistentGraphSession, GgmlCpuGraphError> {
        self.start_persistent_graph_session_with_node_capacity(self.graph_size)
    }

    /// Starts a reusable graph whose cgraph and metadata context are both
    /// right-sized for a known subgraph capacity. Small persistent decoder
    /// heads often share a runner with a much larger encoder; inheriting the
    /// encoder's node budget would otherwise multiply unrelated resident
    /// metadata for every coexisting session.
    pub(crate) fn start_persistent_graph_session_with_node_capacity(
        &mut self,
        graph_size: usize,
    ) -> Result<GgmlPersistentGraphSession, GgmlCpuGraphError> {
        if graph_size == 0 {
            return Err(GgmlCpuGraphError::InvalidGraphSize);
        }
        if graph_size > self.graph_size {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "persistent graph node capacity exceeds its runner capacity",
            });
        }
        self.start_persistent_graph_session_with_capacities(
            GgmlCpuGraphConfig::metadata_context_bytes(graph_size),
            graph_size,
            None,
        )
    }

    pub(crate) fn backend_kind(&self) -> GgmlCpuGraphBackend {
        self.backend_kind
    }

    pub(crate) fn backend_capabilities(&self) -> GgmlBackendCapabilities {
        self.backend_capabilities
    }

    /// Human-readable backend identity for diagnostics only. Family code gets
    /// no raw provider-name accessor; executable decisions must use typed
    /// capabilities so platform spelling cannot leak back into graph policy.
    pub(crate) fn backend_label(&self) -> String {
        format!("{:?}:{}", self.backend_kind, self.backend_name)
    }

    pub(crate) fn uses_scheduler(&self) -> bool {
        self.scheduler.is_some()
    }

    fn park_idle_runner_graph_context(&mut self) {
        // Same contract as `start_graph`: detach scheduler bindings while the
        // idle cgraph and its tensors are still alive, then drop the context.
        // Persistent sessions allocate a replacement metadata arena immediately
        // after this park; leaving `allocated_graph` aimed at the freed context
        // makes the later session Drop's `ggml_backend_sched_reset` UAF.
        if let Some(scheduler) = self.scheduler.as_ref() {
            unsafe { ffi::ggml_backend_sched_reset(scheduler.raw.as_ptr()) };
            scheduler.memory_owner.active_graph_address.set(None);
        }
        self.context = None;
    }

    fn ensure_runner_graph_context(&mut self) {
        if self.context.is_none() {
            self.context = Some(
                GgmlContextGuard::new(self.context_bytes, "ggml.runner-context").unwrap_or_else(
                    |error| {
                        panic!(
                            "failed to restore parked runner graph context ({} bytes): {error}",
                            self.context_bytes
                        )
                    },
                ),
            );
        }
    }

    #[cfg(test)]
    pub(super) fn runner_graph_context_bytes_for_test(&self) -> usize {
        self.context
            .as_ref()
            .map(GgmlContextGuard::mem_size)
            .unwrap_or(0)
    }

    pub(crate) fn start_graph(&mut self) -> GgmlCpuGraphBuilder<'_> {
        if let Some(scheduler) = self.scheduler.as_ref() {
            // `ggml_reset` discards the old graph metadata. Detach any
            // scheduler-owned tensor bindings first, while that graph and the
            // scheduler's buffer objects are still alive.
            unsafe { ffi::ggml_backend_sched_reset(scheduler.raw.as_ptr()) };
            scheduler.memory_owner.active_graph_address.set(None);
        }
        self.ensure_runner_graph_context();
        let context_raw = self
            .context
            .as_ref()
            .expect("runner graph context installed for start_graph")
            .raw;
        unsafe { ffi::ggml_reset(context_raw.as_ptr()) };
        let scheduler = self.scheduler.as_ref().map(|scheduler| scheduler.raw);
        let scheduler_memory_owner = self
            .scheduler
            .as_ref()
            .map(|scheduler| scheduler.memory_owner.clone());
        let scheduler_graph_lifetime =
            scheduler
                .zip(scheduler_memory_owner.clone())
                .map(|(scheduler, memory_owner)| GgmlSchedulerGraphLifetime {
                    scheduler,
                    memory_owner,
                    graph: None,
                });
        // Scheduler-owned buffers must never be rebound here.
        let step_buffer_pool = (scheduler.is_none()
            && self.backend_kind == GgmlCpuGraphBackend::Cpu)
            .then_some(&mut self.cpu_step_buffer_pool);
        let lifecycle = crate::ggml_runtime::current_graph_lifecycle_collector()
            .map(|collector| GgmlGraphLifecycleState::created(&self.execution_identity, collector));
        if let Some(lifecycle) = lifecycle.as_ref() {
            if let Some(previous) = self
                .last_transient_graph_generation
                .as_ref()
                .and_then(|previous| previous.generation_for(&lifecycle.collector))
            {
                lifecycle.rebuilt_from(
                    previous,
                    crate::ggml_runtime::GgmlGraphRebuildReason::FreshStep,
                );
            }
            self.last_transient_graph_generation = Some(lifecycle.observed_generation());
        }
        GgmlCpuGraphBuilder {
            scheduler_planned_threads: 0,
            cpu_threads: self.cpu_threads.clone(),
            context: context_raw,
            backend: self.backend.raw,
            backend_kind: self.backend_kind,
            backend_capabilities: self.backend_capabilities,
            runner_identity: self.execution_identity.clone(),
            backend_graph_lifecycle: self.backend_graph_lifecycle,
            scheduler,
            scheduler_memory_owner,
            scheduler_graph_lifetime,
            backend_private_memory_owner: Rc::clone(&self.backend.private_memory_leases),
            graph_size: self.graph_size,
            buffer: None,
            graph_allocator: None,
            step_buffer_pool,
            native_capture_allowed: false,
            frozen: false,
            prepared_graph: None,
            side_effect_roots: Vec::new(),
            declared_output_tensors: HashSet::new(),
            poisoned_after_failed_compute: false,
            direct_graph_private_prepared: false,
            direct_graph_private_pending: Vec::new(),
            execution_graph_id: NEXT_EXECUTION_GRAPH_ID.fetch_add(1, Ordering::Relaxed),
            observed_placement: None,
            identity_attested: false,
            observation_receipt_key: None,
            after_compute_memory_probed: false,
            lifecycle,
            _runner_borrow: PhantomData,
        }
    }

    /// Releases the CPU per-token grow-to-fit step buffer at decode-session
    /// end. Safe to call even when nothing was ever allocated (e.g. a Metal
    /// or scheduler-backed runner, or a session that made no CPU `start_graph`
    /// calls). Callers that cache/reuse this runner across sessions (e.g. the
    /// qwen/mimo/firered2 whole-decoder caches keyed in their `ggml_executor`
    /// modules) MUST call this once their step loop for a session/slice is
    /// done, before the runner goes back into the cache -- otherwise the
    /// grown buffer would outlive the session it grew for and become a
    /// process-resident allocation instead.
    pub(crate) fn release_cpu_step_buffer_pool(&mut self) {
        self.cpu_step_buffer_pool = GgmlCpuStepBufferPool::new();
    }

    /// After any persistent graph session has been dropped, release scheduler
    /// gallocr buffers and the CPU step pool so a cached runner does not keep
    /// request-scoped compute residency. Uploaded weights and backend handles
    /// stay. Callers must drop `GgmlPersistentGraphSession` first or this
    /// returns [`GgmlCpuGraphError::PersistentGraphSessionActive`].
    pub(crate) fn release_request_compute_residency(&mut self) -> Result<(), GgmlCpuGraphError> {
        self.release_cpu_step_buffer_pool();
        self.release_transient_scheduler_working_set()
    }

    /// Releases a completed transient stage's scheduler-owned graph buffers
    /// while keeping its backend handles, loaded weight buffers, and runner
    /// metadata resident.
    ///
    /// This is deliberately stronger than `ggml_backend_sched_reset`, which
    /// only clears graph bookkeeping and retains the gallocr high-water
    /// buffers. Phase-separated cached runtimes (for example an audio encoder
    /// followed by a large decoder) use this after terminal output readback so
    /// the next phase is quoted against physical memory that the prior phase
    /// no longer needs. Callers MUST NOT invoke it while a persistent graph
    /// session built from this runner is alive: rebuilding the scheduler would
    /// invalidate that session's native scheduler pointer. If native trim
    /// fails, the replacement scheduler retains the retired private leases so
    /// accounting stays conservative and a later release can retry safely.
    pub(crate) fn release_transient_scheduler_working_set(
        &mut self,
    ) -> Result<(), GgmlCpuGraphError> {
        self.release_transient_scheduler_working_set_with(|backend| {
            let abi = unsafe { BackendMemoryAbi::from_backend(backend) }
                .map_err(|source| memory_admission_error("scheduler-release/abi", source.into()))?;
            abi.trim(0)
                .map_err(|source| memory_admission_error("scheduler-release/trim", source.into()))
        })
    }

    pub(super) fn release_transient_scheduler_working_set_with(
        &mut self,
        mut trim_backend: impl FnMut(ffi::GgmlBackendRaw) -> Result<(), GgmlCpuGraphError>,
    ) -> Result<(), GgmlCpuGraphError> {
        let Some(current) = self.scheduler.as_ref() else {
            // Direct GPU (Vulkan/HIP without a scheduler) still keeps
            // backend-private cached buffers after `start_graph` drops.
            // Trim those here so a cached runner does not hold request
            // scratch. CPU has no trim ABI and is a no-op.
            if !self.backend_kind.is_gpu_class() {
                return Ok(());
            }
            return trim_backend(self.backend.raw.as_ptr());
        };
        if current.has_dependent_handles() {
            return Err(GgmlCpuGraphError::PersistentGraphSessionActive);
        }
        if current
            .memory_owner
            .poisoned
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Err(GgmlCpuGraphError::BackendSchedulerPoisoned);
        }

        // Construct the empty replacement first. If native scheduler creation
        // fails, the current runtime remains intact and reusable.
        let replacement = build_graph_scheduler(
            self.backend_kind,
            &self.backend,
            &self._scheduler_accel_backends,
            self._scheduler_cpu_fallback.as_ref(),
            self.graph_size,
        )?;
        let released_owner = current.memory_owner.clone();
        let released_private_leases = released_owner.private_leases();
        let mut previous = self
            .scheduler
            .replace(replacement)
            .expect("scheduler presence was checked above");

        // Native buffers disappear before their owner-attached broker leases.
        // CUDA may return freed buffers to its backend pool, so trim each
        // participating backend only after gallocr destruction. The trim ABI
        // synchronizes first and releases only reclaimable backend cache.
        let scheduler_release = previous.release_native();
        drop(previous);
        if scheduler_release != BackendReleaseProof::Proven {
            return Err(memory_admission_failure(
                "scheduler-release/native",
                "scheduler native release did not complete; its broker lease was quarantined",
            ));
        }
        for raw in released_owner.backend_private_leases.keys().copied() {
            let backend = raw as ffi::GgmlBackendRaw;
            if let Err(source) = trim_backend(backend) {
                // A failed trim does not prove that backend-private cached
                // bytes disappeared, so refunding here would under-account
                // physical memory. Transfer the retired scheduler's lease
                // tracking to the empty replacement instead: the next stage
                // release retries trim and can then detach both generations.
                self.scheduler
                    .as_ref()
                    .expect("replacement scheduler was installed above")
                    .memory_owner
                    .retain_private_leases_for_retry(&released_private_leases);
                return Err(source);
            }
        }

        // Only leases created by the retired scheduler are detached. Other
        // live runners sharing a cached backend keep their own conservative
        // high-water accounting.
        released_owner.detach_private_leases(&released_private_leases);
        Ok(())
    }

    pub(crate) fn start_static_tensor_arena(
        &self,
        context_bytes: usize,
    ) -> Result<GgmlStaticTensorArena, GgmlCpuGraphError> {
        self.start_static_tensor_arena_with_usage(
            context_bytes,
            GgmlStaticTensorArenaUsage::Weights,
        )
    }

    /// Starts a persistent mutable-state arena. Unlike the legacy static arena
    /// wrapper above, its backend buffer is classified as COMPUTE memory while
    /// retaining the same session-resident admission lifetime.
    pub(crate) fn start_state_tensor_arena(
        &self,
        context_bytes: usize,
    ) -> Result<GgmlStaticTensorArena, GgmlCpuGraphError> {
        self.start_static_tensor_arena_with_usage(context_bytes, GgmlStaticTensorArenaUsage::State)
    }

    fn start_static_tensor_arena_with_usage(
        &self,
        context_bytes: usize,
        usage: GgmlStaticTensorArenaUsage,
    ) -> Result<GgmlStaticTensorArena, GgmlCpuGraphError> {
        GgmlStaticTensorArena::new(
            context_bytes,
            self.backend.raw,
            self.backend_kind.is_gpu_class() && self.scheduler.is_none(),
            usage,
        )
    }

    /// Open a graph builder whose ggml context is dedicated and SURVIVES across
    /// tokens (unlike `start_graph`, which `ggml_reset`s the runner's shared
    /// context every call and drops the builder). This is the foundation for
    /// "build once, re-run with new inputs" (the llama.cpp decode pattern):
    /// build the graph + `prepare_outputs_for_upload` once, then on later steps
    /// only refresh inputs via `set_*_slice` and call `compute_outputs_f32`
    /// again — the prepared cgraph is reused (no rebuild, no `sched_reset`).
    ///
    /// Native backend and scheduler handles are retained by shared lifetime
    /// guards in the returned session. The runner may therefore be dropped
    /// first without invalidating the persistent builder's raw handles.
    pub(crate) fn start_persistent_graph_session(
        &mut self,
        context_bytes: usize,
    ) -> Result<GgmlPersistentGraphSession, GgmlCpuGraphError> {
        self.start_persistent_graph_session_with_capacities(context_bytes, self.graph_size, None)
    }

    pub(crate) fn rebuild_persistent_graph_session(
        &mut self,
        context_bytes: usize,
        reason: crate::ggml_runtime::GgmlGraphRebuildReason,
    ) -> Result<GgmlPersistentGraphSession, GgmlCpuGraphError> {
        self.start_persistent_graph_session_with_capacities(
            context_bytes,
            self.graph_size,
            Some(reason),
        )
    }

    fn start_persistent_graph_session_with_capacities(
        &mut self,
        context_bytes: usize,
        graph_size: usize,
        rebuild_reason: Option<crate::ggml_runtime::GgmlGraphRebuildReason>,
    ) -> Result<GgmlPersistentGraphSession, GgmlCpuGraphError> {
        if context_bytes == 0 {
            return Err(GgmlCpuGraphError::InvalidContextBytes);
        }
        if graph_size == 0 {
            return Err(GgmlCpuGraphError::InvalidGraphSize);
        }
        // Persistent sessions allocate their own metadata arena. Drop the idle
        // start_graph buffer first so PeakWorkingSet never holds both.
        self.park_idle_runner_graph_context();
        let context = GgmlContextGuard::new(context_bytes, "ggml.persistent-graph-context")?;
        let lifecycle = crate::ggml_runtime::current_graph_lifecycle_collector()
            .map(|collector| GgmlGraphLifecycleState::created(&self.execution_identity, collector));
        if let Some(lifecycle) = lifecycle.as_ref() {
            if let (Some(previous), Some(reason)) = (
                self.last_persistent_graph_generation
                    .as_ref()
                    .and_then(|previous| previous.generation_for(&lifecycle.collector)),
                rebuild_reason,
            ) {
                lifecycle.rebuilt_from(previous, reason);
            }
            self.last_persistent_graph_generation = Some(lifecycle.observed_generation());
        }
        let builder = GgmlCpuGraphBuilder {
            scheduler_planned_threads: 0,
            cpu_threads: self.cpu_threads.clone(),
            context: context.raw,
            backend: self.backend.raw,
            backend_kind: self.backend_kind,
            backend_capabilities: self.backend_capabilities,
            runner_identity: self.execution_identity.clone(),
            backend_graph_lifecycle: self.backend_graph_lifecycle,
            scheduler: self.scheduler.as_ref().map(|scheduler| scheduler.raw),
            scheduler_memory_owner: self
                .scheduler
                .as_ref()
                .map(|scheduler| scheduler.memory_owner.clone()),
            scheduler_graph_lifetime: self.scheduler.as_ref().map(|scheduler| {
                GgmlSchedulerGraphLifetime {
                    scheduler: scheduler.raw,
                    memory_owner: scheduler.memory_owner.clone(),
                    graph: None,
                }
            }),
            backend_private_memory_owner: Rc::clone(&self.backend.private_memory_leases),
            graph_size,
            buffer: None,
            graph_allocator: None,
            // A persistent session allocates its graph once and keeps that
            // allocation for the session's whole lifetime, so it does not
            // need the step pool's grow-to-fit reuse.
            step_buffer_pool: None,
            native_capture_allowed: true,
            frozen: false,
            prepared_graph: None,
            side_effect_roots: Vec::new(),
            declared_output_tensors: HashSet::new(),
            poisoned_after_failed_compute: false,
            direct_graph_private_prepared: false,
            direct_graph_private_pending: Vec::new(),
            execution_graph_id: NEXT_EXECUTION_GRAPH_ID.fetch_add(1, Ordering::Relaxed),
            observed_placement: None,
            identity_attested: false,
            observation_receipt_key: None,
            after_compute_memory_probed: false,
            lifecycle,
            _runner_borrow: PhantomData,
        };
        Ok(GgmlPersistentGraphSession {
            builder,
            _context: context,
            _scheduler: self.scheduler.clone(),
            _backend: self.backend.clone(),
            _scheduler_accel_backends: self._scheduler_accel_backends.clone(),
            _scheduler_cpu_fallback: self._scheduler_cpu_fallback.clone(),
        })
    }

    pub fn compute_add_f32(
        &mut self,
        lhs: &[f32],
        rhs: &[f32],
    ) -> Result<Vec<f32>, GgmlCpuGraphError> {
        self.compute_binary_f32(lhs, rhs, GgmlCpuBinaryOp::Add)
    }

    pub fn compute_binary_f32(
        &mut self,
        lhs: &[f32],
        rhs: &[f32],
        operation: GgmlCpuBinaryOp,
    ) -> Result<Vec<f32>, GgmlCpuGraphError> {
        if operation != GgmlCpuBinaryOp::Add {
            return Err(GgmlCpuGraphError::UnsupportedOperation { operation });
        }
        if lhs.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "empty tensors are not supported",
            });
        }
        if lhs.len() != rhs.len() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "lhs and rhs length mismatch",
            });
        }

        let mut graph = self.start_graph();
        let lhs_tensor = graph.new_tensor_1d_f32(lhs.len(), "lhs")?;
        let rhs_tensor = graph.new_tensor_1d_f32(rhs.len(), "rhs")?;

        graph.set_input(lhs_tensor)?;
        graph.set_input(rhs_tensor)?;

        let output_tensor = graph.add(lhs_tensor, rhs_tensor)?;
        graph.set_output(output_tensor)?;

        graph.set_f32_slice(lhs_tensor, lhs, "lhs")?;
        graph.set_f32_slice(rhs_tensor, rhs, "rhs")?;
        graph.compute_output_f32(output_tensor, lhs.len())
    }
}

impl Drop for GgmlCpuGraphRunner {
    fn drop(&mut self) {
        // Engine-owned buffers retain release callbacks into the concrete
        // backend. Release them while that backend and its memory-evidence ABI
        // are still live; declaration-order field drop would otherwise free
        // the backend before the step pool.
        self.release_cpu_step_buffer_pool();
        // The scheduler references every backend passed to its constructor and
        // owns its gallocr buffers. Drop the runner's handle before Rust drops
        // its backend handles. A persistent session retains shared scheduler
        // and backend guards, so native destruction is deferred until that
        // session has first released its graph allocation and context.
        drop(self.scheduler.take());
    }
}
