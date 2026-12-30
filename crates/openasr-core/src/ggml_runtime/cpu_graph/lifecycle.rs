use super::backend::{
    THREAD_CAPTURE_UNSUPPORTED_BACKEND_ADDRS, backend_name, cstr_lossy, ggml_op_is_metadata_only,
};
use super::{
    Arc, BTreeMap, ExecutionPlacement, ExecutionProvider, GgmlCpuGraphBuilder, GgmlCpuGraphError,
    HashSet, NonNull, c_void, ffi, ggml_graph_capture_allowed,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct GgmlRunnerExecutionIdentity {
    pub(super) actual_provider: ExecutionProvider,
    pub(super) actual_stable_device_id: String,
    pub(super) actual_device: Arc<crate::ggml_runtime::GgmlActualDeviceFacts>,
    pub(super) backend_name: String,
    pub(super) scheduler_enabled: bool,
    pub(super) placement: Option<ExecutionPlacement>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GgmlNativeCaptureState {
    capture_supported: bool,
    graph_tracked: bool,
    capture_enabled: Option<bool>,
    executable_present: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GgmlNativeGraphObservationPhase {
    BeforeCompute,
    AfterCompute,
}

pub(super) struct GgmlGraphLifecycleState {
    pub(super) collector: crate::ggml_runtime::GgmlGraphLifecycleCollector,
    collector_scope: Option<u64>,
    recording_enabled: bool,
    scheduler_enabled: bool,
    provider: String,
    device: String,
    graph_instance: u64,
    graph_generation: u64,
    prepare_generation: Option<u64>,
    latest_input_generation: Option<u64>,
    latest_output_generation: Option<u64>,
    compute_sequence: u64,
    last_completed_compute: Option<u64>,
    capture_state: Option<GgmlNativeCaptureState>,
    capture_executable_generation: Option<u64>,
    capture_executable_observed_in_scope: bool,
    /// After the first AfterCompute native observe on this graph generation,
    /// further FFI probes cannot change planner reuse and only inflate HIP
    /// RTF (X-ASR longform was 5k+ capture observes per request).
    skip_further_native_capture: bool,
    pub(super) kv_write_tensors: HashSet<usize>,
    pub(super) kv_write_graph_addr: Option<usize>,
    pub(super) kv_write_graph_reached: bool,
    poisoned_recorded: bool,
}

impl GgmlGraphLifecycleState {
    pub(super) fn created(
        identity: &GgmlRunnerExecutionIdentity,
        collector: crate::ggml_runtime::GgmlGraphLifecycleCollector,
    ) -> Self {
        let collector_scope = collector.observation_scope();
        let state = Self {
            collector,
            collector_scope,
            recording_enabled: collector_scope.is_some(),
            scheduler_enabled: identity.scheduler_enabled,
            provider: identity.actual_provider.as_str().to_string(),
            device: identity.actual_stable_device_id.clone(),
            graph_instance: crate::ggml_runtime::mint_opaque_graph_id(),
            graph_generation: crate::ggml_runtime::mint_opaque_graph_id(),
            prepare_generation: None,
            latest_input_generation: None,
            latest_output_generation: None,
            compute_sequence: 0,
            last_completed_compute: None,
            capture_state: None,
            capture_executable_generation: None,
            capture_executable_observed_in_scope: false,
            skip_further_native_capture: false,
            kv_write_tensors: HashSet::new(),
            kv_write_graph_addr: None,
            kv_write_graph_reached: false,
            poisoned_recorded: false,
        };
        state.record(crate::ggml_runtime::GgmlGraphLifecycleEventKind::Created {
            scheduler_enabled: identity.scheduler_enabled,
        });
        state
    }

    fn record(&self, kind: crate::ggml_runtime::GgmlGraphLifecycleEventKind) {
        if !self.recording_enabled {
            return;
        }
        self.collector.record_for_scope(
            self.collector_scope,
            &self.provider,
            &self.device,
            self.graph_instance,
            self.graph_generation,
            kind,
        );
    }

    /// Move per-compute evidence to the explicitly installed request
    /// collector while preserving the process-local graph identity. Reusable
    /// graphs otherwise keep writing into the cold request that created them,
    /// making a later warm request impossible to attest independently.
    pub(super) fn refresh_request_collector(&mut self) {
        let Some(current) = crate::ggml_runtime::current_graph_lifecycle_collector() else {
            self.recording_enabled = false;
            return;
        };
        let Some(current_scope) = current.observation_scope() else {
            self.recording_enabled = false;
            return;
        };
        if self.collector.ptr_eq(&current) && self.collector_scope == Some(current_scope) {
            self.recording_enabled = true;
            return;
        }
        self.collector = current;
        self.collector_scope = Some(current_scope);
        self.recording_enabled = true;
        self.capture_executable_observed_in_scope = false;
        self.skip_further_native_capture = false;
        self.record(
            crate::ggml_runtime::GgmlGraphLifecycleEventKind::ExistingGraphObserved {
                scheduler_enabled: self.scheduler_enabled,
                prepare_generation: self.prepare_generation,
            },
        );
    }

    fn record_drop_for_current_request(&mut self) {
        let current_matches =
            crate::ggml_runtime::current_graph_lifecycle_collector().is_some_and(|current| {
                self.collector.ptr_eq(&current)
                    && self.collector_scope.is_some()
                    && current.observation_scope() == self.collector_scope
            });
        if self.recording_enabled && current_matches {
            self.record(crate::ggml_runtime::GgmlGraphLifecycleEventKind::Dropped);
        }
    }

    pub(super) fn observed_generation(&self) -> crate::ggml_runtime::GgmlGraphLifecycleGeneration {
        self.collector.observed_generation(self.graph_generation)
    }

    pub(super) fn rebuilt_from(
        &self,
        previous_graph_generation: u64,
        reason: crate::ggml_runtime::GgmlGraphRebuildReason,
    ) {
        self.record(crate::ggml_runtime::GgmlGraphLifecycleEventKind::Rebuilt {
            previous_graph_generation,
            reason,
        });
    }

    pub(super) fn prepared(&mut self) {
        let prepare_generation = crate::ggml_runtime::mint_opaque_graph_id();
        self.prepare_generation = Some(prepare_generation);
        self.record(crate::ggml_runtime::GgmlGraphLifecycleEventKind::Prepared {
            prepare_generation,
        });
    }

    pub(super) fn ensure_prepared(&mut self) {
        if self.prepare_generation.is_none() {
            self.prepared();
        }
    }

    pub(super) fn input_written(&mut self, bytes: usize) {
        let input_generation = crate::ggml_runtime::mint_opaque_graph_id();
        self.latest_input_generation = Some(input_generation);
        // Ordinary graph-reuse receipts omit these high-volume events.
        // Strict diagnostics need the actual completed upload, never a
        // reconstructed write inferred from the next compute generation.
        if self.collector.full_compute_trace_enabled() {
            self.record(
                crate::ggml_runtime::GgmlGraphLifecycleEventKind::InputWrite {
                    input_generation,
                    bytes: u64::try_from(bytes).unwrap_or(u64::MAX),
                },
            );
        }
    }

    pub(super) fn compute_started(&mut self) -> u64 {
        self.compute_sequence = self.compute_sequence.saturating_add(1);
        let compute_sequence = self.compute_sequence;
        // After the first AfterCompute observation, capture support is a
        // backend-handle constant. Further ComputeStarted events are not
        // consulted by graph_rebuilt binding and dominated Zipformer/HIP
        // receipts (hundreds per request). Keep sequencing and evidence
        // identities; stop appending to the receipt.
        if self.should_record_hot_path_compute(compute_sequence) {
            self.record(
                crate::ggml_runtime::GgmlGraphLifecycleEventKind::ComputeStarted {
                    compute_sequence,
                    prepare_generation: self.prepare_generation,
                    input_generation_consumed: self.latest_input_generation,
                    capture_executable_generation: self.capture_executable_generation,
                },
            );
        }
        compute_sequence
    }

    fn should_record_hot_path_compute(&self, compute_sequence: u64) -> bool {
        // Keep the first few computes so decode-conformance (2-step Layer-2,
        // 4-step reusable quadrant) still sees a complete event chain. Zipformer
        // decode then stops appending (hundreds of steps per request).
        self.collector.full_compute_trace_enabled()
            || compute_sequence <= 4
            || !self.skip_further_native_capture_observe()
    }

    fn capture_is_settled_unsupported(&self) -> bool {
        self.capture_state
            .is_some_and(|state| !state.capture_supported)
    }

    fn skip_further_native_capture_observe(&self) -> bool {
        !self.collector.full_compute_trace_enabled()
            && (self.skip_further_native_capture || self.capture_is_settled_unsupported())
    }

    pub(super) fn observe_one_shot_capture(
        &mut self,
        observation: crate::ggml_runtime::backend_graph_lifecycle::NativeGraphLifecycleObservation,
        phase: GgmlNativeGraphObservationPhase,
        capture_allowed: bool,
    ) -> Result<(), crate::ggml_runtime::backend_graph_lifecycle::BackendGraphLifecycleError> {
        use crate::ggml_runtime::backend_graph_lifecycle::BackendGraphLifecycleError;

        // A paired untracked observation is positive evidence only when the
        // native graph itself opted out. Persistent graphs must still become
        // tracked after compute, even if they are invoked only once.
        if capture_allowed
            || observation.graph_tracked
            || observation.capture_enabled
            || observation.executable_generation.is_some()
            || self.compute_sequence
                != u64::from(phase == GgmlNativeGraphObservationPhase::AfterCompute)
        {
            return Err(BackendGraphLifecycleError::CapturePolicyDrift);
        }
        self.record_capture_state(
            phase,
            GgmlNativeCaptureState {
                capture_supported: observation.capture_supported,
                graph_tracked: observation.graph_tracked,
                capture_enabled: None,
                executable_present: false,
            },
        );
        Ok(())
    }

    fn record_capture_state(
        &self,
        phase: GgmlNativeGraphObservationPhase,
        state: GgmlNativeCaptureState,
    ) {
        self.record(
            crate::ggml_runtime::GgmlGraphLifecycleEventKind::CaptureStateObserved {
                phase: match phase {
                    GgmlNativeGraphObservationPhase::BeforeCompute => {
                        crate::ggml_runtime::GgmlCaptureObservationPhase::BeforeCompute
                    }
                    GgmlNativeGraphObservationPhase::AfterCompute => {
                        crate::ggml_runtime::GgmlCaptureObservationPhase::AfterCompute
                    }
                },
                capture_supported: state.capture_supported,
                graph_tracked: state.graph_tracked,
                capture_enabled: state.capture_enabled,
                executable_present: state.executable_present,
            },
        );
    }

    pub(super) fn observe_native_capture(
        &mut self,
        observation: crate::ggml_runtime::backend_graph_lifecycle::NativeGraphLifecycleObservation,
        phase: GgmlNativeGraphObservationPhase,
    ) -> Result<(), crate::ggml_runtime::backend_graph_lifecycle::BackendGraphLifecycleError> {
        use crate::ggml_runtime::backend_graph_lifecycle::{
            BackendGraphLifecycleError, NativeGraphExecutableChange,
        };

        // Capture support is a backend-handle constant. Once a graph has
        // observed unsupported, further FFI probes and CaptureStateObserved
        // events cannot change the plan and only inflate RTF/RSS on
        // capture-unsupported Vulkan (and any future same-shaped backend).
        if self.skip_further_native_capture_observe() {
            return Ok(());
        }

        let next_state = GgmlNativeCaptureState {
            capture_supported: observation.capture_supported,
            graph_tracked: observation.graph_tracked,
            capture_enabled: observation
                .graph_tracked
                .then_some(observation.capture_enabled),
            executable_present: observation.executable_generation.is_some(),
        };
        if phase == GgmlNativeGraphObservationPhase::AfterCompute
            && next_state.capture_supported
            && !next_state.graph_tracked
        {
            return Err(BackendGraphLifecycleError::GraphNotTrackedAfterCompute);
        }
        if let Some(previous) = self.capture_state {
            if previous.capture_supported != next_state.capture_supported
                || (previous.graph_tracked
                    && next_state.graph_tracked
                    && previous.capture_enabled != next_state.capture_enabled)
            {
                return Err(BackendGraphLifecycleError::CapturePolicyDrift);
            }
            if previous.graph_tracked && !next_state.graph_tracked {
                return Err(BackendGraphLifecycleError::GraphTrackingDisappeared);
            }
            if previous.executable_present && !next_state.executable_present {
                return Err(BackendGraphLifecycleError::CaptureExecutableDisappeared);
            }
        }

        let executable_event = match (
            self.capture_executable_generation,
            observation.executable_generation,
        ) {
            (Some(previous), Some(actual)) if actual < previous => {
                return Err(BackendGraphLifecycleError::CaptureGenerationRegressed {
                    previous,
                    actual,
                });
            }
            (Some(previous), Some(actual)) if actual == previous => {
                if !self.capture_executable_observed_in_scope
                    && phase == GgmlNativeGraphObservationPhase::BeforeCompute
                {
                    let change = observation
                        .last_executable_change
                        .ok_or(BackendGraphLifecycleError::CaptureGenerationChangedWithoutReason)?;
                    Some((actual, change, true))
                } else {
                    None
                }
            }
            (Some(_), Some(_)) if phase == GgmlNativeGraphObservationPhase::BeforeCompute => {
                return Err(BackendGraphLifecycleError::CaptureGenerationChangedOutsideCompute);
            }
            (Some(_), Some(actual)) | (None, Some(actual)) => {
                let change = observation
                    .last_executable_change
                    .ok_or(BackendGraphLifecycleError::CaptureGenerationChangedWithoutReason)?;
                Some((
                    actual,
                    change,
                    phase == GgmlNativeGraphObservationPhase::BeforeCompute,
                ))
            }
            (Some(_), None) => {
                return Err(BackendGraphLifecycleError::CaptureExecutableDisappeared);
            }
            (None, None) => None,
        };

        self.record_capture_state(phase, next_state);
        self.capture_state = Some(next_state);
        if let Some((capture_executable_generation, change, existed_before_compute)) =
            executable_event
        {
            let change = match change {
                NativeGraphExecutableChange::Instantiated => {
                    crate::ggml_runtime::GgmlCaptureExecutableChange::Instantiated
                }
                NativeGraphExecutableChange::Updated => {
                    crate::ggml_runtime::GgmlCaptureExecutableChange::Updated
                }
                NativeGraphExecutableChange::Replaced => {
                    crate::ggml_runtime::GgmlCaptureExecutableChange::Replaced
                }
            };
            if existed_before_compute {
                self.record(
                    crate::ggml_runtime::GgmlGraphLifecycleEventKind::CaptureExecutableObserved {
                        capture_executable_generation,
                        last_change: change,
                    },
                );
            } else {
                self.record(
                    crate::ggml_runtime::GgmlGraphLifecycleEventKind::CaptureExecutableCreated {
                        capture_executable_generation,
                        change,
                    },
                );
            }
            self.capture_executable_generation = Some(capture_executable_generation);
            self.capture_executable_observed_in_scope = true;
        }
        if phase == GgmlNativeGraphObservationPhase::AfterCompute {
            self.skip_further_native_capture = true;
        }
        Ok(())
    }

    pub(super) fn compute_completed(
        &mut self,
        compute_sequence: u64,
        kv_writes_reached_compute: bool,
    ) {
        self.last_completed_compute = Some(compute_sequence);
        if self.should_record_hot_path_compute(compute_sequence) {
            let output_generation = crate::ggml_runtime::mint_opaque_graph_id();
            self.latest_output_generation = Some(output_generation);
            self.record(
                crate::ggml_runtime::GgmlGraphLifecycleEventKind::ComputeCompleted {
                    compute_sequence,
                    output_generation,
                },
            );
            if kv_writes_reached_compute {
                self.record(
                    crate::ggml_runtime::GgmlGraphLifecycleEventKind::KvWriteCommitted {
                        compute_sequence,
                        kv_write_generation: crate::ggml_runtime::mint_opaque_graph_id(),
                    },
                );
            }
        } else if self.latest_output_generation.is_none() {
            self.latest_output_generation = Some(crate::ggml_runtime::mint_opaque_graph_id());
        }
    }

    pub(super) fn output_read(
        &self,
        bytes: usize,
    ) -> Option<crate::ggml_runtime::GgmlComputeEvidenceRef> {
        let (Some(compute_sequence), Some(output_generation_consumed)) =
            (self.last_completed_compute, self.latest_output_generation)
        else {
            return None;
        };
        if self.should_record_hot_path_compute(compute_sequence) {
            self.record(
                crate::ggml_runtime::GgmlGraphLifecycleEventKind::OutputRead {
                    compute_sequence,
                    output_generation_consumed,
                    bytes: u64::try_from(bytes).unwrap_or(u64::MAX),
                },
            );
        }
        Some(crate::ggml_runtime::GgmlComputeEvidenceRef::new(
            self.graph_instance,
            self.graph_generation,
            compute_sequence,
            output_generation_consumed,
        ))
    }

    pub(super) fn poisoned(&mut self, reason: crate::ggml_runtime::GgmlGraphPoisonReason) {
        if self.poisoned_recorded {
            return;
        }
        self.poisoned_recorded = true;
        self.record(crate::ggml_runtime::GgmlGraphLifecycleEventKind::Poisoned { reason });
    }
}

impl Drop for GgmlGraphLifecycleState {
    fn drop(&mut self) {
        self.record_drop_for_current_request();
    }
}

#[derive(Default)]
pub(super) struct GgmlObservedGraphPlacement {
    by_backend: BTreeMap<String, (u64, u64)>,
    compute_nodes_by_backend: BTreeMap<String, u64>,
    fallback_samples: BTreeMap<String, Vec<crate::ggml_runtime::GgmlExecutionNodeSample>>,
}

impl<'a> GgmlCpuGraphBuilder<'a> {
    pub(super) fn observe_native_graph_lifecycle(
        &mut self,
        graph: NonNull<c_void>,
        phase: GgmlNativeGraphObservationPhase,
    ) -> Result<(), crate::ggml_runtime::backend_graph_lifecycle::BackendGraphLifecycleError> {
        if self.lifecycle.is_none() || self.scheduler.is_some() {
            return Ok(());
        }
        // Probe one-shot graphs only for full diagnostic traces. Never add a
        // capture or FFI round trip to ordinary encoder/prefill computation.
        if !self.native_capture_allowed
            && !self
                .lifecycle
                .as_ref()
                .is_some_and(|state| state.collector.full_compute_trace_enabled())
        {
            return Ok(());
        }
        if self
            .lifecycle
            .as_ref()
            .is_some_and(GgmlGraphLifecycleState::skip_further_native_capture_observe)
        {
            return Ok(());
        }
        let backend_addr = self.backend.as_ptr() as usize;
        let capture_unsupported = THREAD_CAPTURE_UNSUPPORTED_BACKEND_ADDRS
            .try_with(|addrs| addrs.borrow().contains(&backend_addr))
            .unwrap_or(false);
        if capture_unsupported
            && !self
                .lifecycle
                .as_ref()
                .is_some_and(|lifecycle| lifecycle.collector.full_compute_trace_enabled())
        {
            return Ok(());
        }
        let Some(observation) = self.backend_graph_lifecycle.observe(self.backend, graph)? else {
            return Ok(());
        };
        if !observation.capture_supported {
            let _ = THREAD_CAPTURE_UNSUPPORTED_BACKEND_ADDRS.try_with(|addrs| {
                addrs.borrow_mut().insert(backend_addr);
            });
        }
        let lifecycle = self
            .lifecycle
            .as_mut()
            .expect("lifecycle presence checked before native observation");
        if !self.native_capture_allowed {
            // SAFETY: this is the same live graph passed to the backend
            // observer above, before or immediately after synchronous compute.
            let allowed = unsafe { ggml_graph_capture_allowed(graph.as_ptr()) };
            return lifecycle.observe_one_shot_capture(observation, phase, allowed);
        }
        lifecycle.observe_native_capture(observation, phase)
    }

    pub(super) fn fail_native_graph_lifecycle(
        &mut self,
        source: crate::ggml_runtime::backend_graph_lifecycle::BackendGraphLifecycleError,
    ) -> GgmlCpuGraphError {
        self.poisoned_after_failed_compute = true;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle
                .poisoned(crate::ggml_runtime::GgmlGraphPoisonReason::CaptureObservationFailed);
        }
        GgmlCpuGraphError::GraphLifecycleEvidenceFailed {
            reason: source.to_string(),
        }
    }

    pub(super) fn registered_kv_writes_reached_by(
        graph: NonNull<c_void>,
        lifecycle: &mut GgmlGraphLifecycleState,
    ) -> bool {
        if lifecycle.kv_write_tensors.is_empty() {
            return false;
        }
        let graph_addr = graph.as_ptr() as usize;
        if lifecycle.kv_write_graph_addr == Some(graph_addr) {
            return lifecycle.kv_write_graph_reached;
        }
        let mut observed = 0usize;
        let node_count = unsafe { ffi::ggml_graph_n_nodes(graph.as_ptr()) };
        for index in 0..node_count.max(0) {
            let node = unsafe { ffi::ggml_graph_node(graph.as_ptr(), index) };
            if lifecycle.kv_write_tensors.contains(&(node as usize)) {
                observed = observed.saturating_add(1);
            }
        }
        let reached = observed == lifecycle.kv_write_tensors.len();
        lifecycle.kv_write_graph_addr = Some(graph_addr);
        lifecycle.kv_write_graph_reached = reached;
        reached
    }

    pub(super) fn record_execution_placement(&mut self, graph: NonNull<c_void>) {
        let Some(collector) = crate::ggml_runtime::current_execution_telemetry_collector() else {
            return;
        };
        collector.record_graph_compute(self.scheduler.is_some());
        if self.observed_placement.is_none() {
            let mut observed = GgmlObservedGraphPlacement::default();
            let node_count = unsafe { ffi::ggml_graph_n_nodes(graph.as_ptr()) };
            for index in 0..node_count.max(0) {
                let node = unsafe { ffi::ggml_graph_node(graph.as_ptr(), index) };
                let Some(node) = NonNull::new(node) else {
                    continue;
                };
                let assigned = self.scheduler.and_then(|scheduler| {
                    NonNull::new(unsafe {
                        ffi::ggml_backend_sched_get_tensor_backend(
                            scheduler.as_ptr(),
                            node.as_ptr(),
                        )
                    })
                });
                let (name, is_fallback) = if self.scheduler.is_some() {
                    match assigned {
                        Some(backend) => (backend_name(backend), backend != self.backend),
                        None => ("<unassigned>".to_string(), true),
                    }
                } else {
                    (backend_name(self.backend), false)
                };
                let bytes = unsafe { ffi::ggml_nbytes(node.as_ptr()) } as u64;
                let op = cstr_lossy(unsafe { ffi::ggml_op_desc(node.as_ptr()) });
                let metadata_only = ggml_op_is_metadata_only(&op);
                if !metadata_only {
                    let count = observed
                        .compute_nodes_by_backend
                        .entry(name.clone())
                        .or_default();
                    *count = count.saturating_add(1);
                }
                if is_fallback && !metadata_only {
                    let samples = observed.fallback_samples.entry(name.clone()).or_default();
                    if samples.len() < 16 {
                        let sample = crate::ggml_runtime::GgmlExecutionNodeSample {
                            name: cstr_lossy(unsafe { ffi::ggml_get_name(node.as_ptr()) }),
                            op,
                            output_bytes: bytes,
                        };
                        if !samples.contains(&sample) {
                            samples.push(sample);
                        }
                    }
                }
                let totals = observed.by_backend.entry(name).or_default();
                totals.0 = totals.0.saturating_add(1);
                totals.1 = totals.1.saturating_add(bytes);
            }
            self.observed_placement = Some(observed);
        }
        let observed = self
            .observed_placement
            .as_ref()
            .expect("placement cache initialized");
        collector.record_observed_graph(
            self.execution_graph_id,
            &observed.by_backend,
            &observed.compute_nodes_by_backend,
            &observed.fallback_samples,
        );
    }
}
