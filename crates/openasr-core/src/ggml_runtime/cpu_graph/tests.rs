use crate::ggml_runtime::{
    GgmlActualDeviceFacts, GgmlCaptureExecutableChange, GgmlCaptureObservationPhase,
    GgmlGraphLifecycleCollector, GgmlGraphLifecycleEventKind, GgmlGraphPoisonReason,
    GgmlSelectionEvidenceRef, GgufTensorMetadata, GgufWeightTensorElementType,
    GgufWeightTensorPayload, ffi, test_opaque_graph_id_mint_count,
};
use crate::nn::half::f32_to_f16_bits as f32_to_f16_bits_for_test;

use super::{
    AutoGpuPolicy, GPU_PROBE_NEGATIVE_TTL, GgmlBackendCapabilities, GgmlContextGuard,
    GgmlCpuBinaryOp, GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphCpuAcceleratorPolicy,
    GgmlCpuGraphError, GgmlCpuGraphOutputSpec, GgmlCpuGraphOutputValue, GgmlCpuGraphRunner,
    GgmlCpuGraphThreadingWorkload, GgmlCpuTensor, GgmlGraphLifecycleState, GgmlLstmGateOrder,
    GgmlMatmulPrecision, GgmlNativeGraphObservationPhase, GgmlPersistentGraphSession,
    GgmlRopeExtParams, GgmlRunnerExecutionIdentity, GgmlStaticTensor, GgmlWeightMaterialization,
    GgmlWeightMaterializationKind, GpuProbeCache, GpuProbeOutcome, GpuProbeState,
    METAL_FLASH_ATTN_EXT_SUPPORTED_HEAD_DIMS, backend_satisfies_execution_placement,
    flash_attn_ext_head_dim_supported_on_backend, ggml_gallocr_commit_evidence,
    gpu_probe_failed_log_message, gpu_probe_log_message,
    install_test_graph_compute_status_override, install_test_tensor_readback_status_override,
    memory_admission_failure, mul_mat_requires_f32_precision_to_preserve_range,
    reset_test_compute_gate_attempt_count, reset_test_native_graph_submission_count,
    reset_test_tensor_readback_count, runtime_gpu_is_available, scheduler_allows_cpu_participants,
    test_compute_gate_attempt_count, test_native_graph_submission_count,
    test_tensor_readback_count, validate_graph_cancel_capability,
};

use super::super::backend_graph_lifecycle::{
    BackendGraphLifecycleError, NativeGraphExecutableChange, NativeGraphLifecycleObservation,
};

fn native_capture_observation(
    capture_supported: bool,
    graph_tracked: bool,
    capture_enabled: bool,
    executable_generation: Option<u64>,
    last_executable_change: Option<NativeGraphExecutableChange>,
) -> NativeGraphLifecycleObservation {
    NativeGraphLifecycleObservation {
        capture_supported,
        graph_tracked,
        capture_enabled,
        executable_generation,
        last_executable_change,
    }
}

fn test_graph_lifecycle_state(collector: GgmlGraphLifecycleCollector) -> GgmlGraphLifecycleState {
    GgmlGraphLifecycleState::created(
        &GgmlRunnerExecutionIdentity {
            actual_provider: crate::ExecutionProvider::Hip,
            actual_stable_device_id: "ROCm0".to_string(),
            actual_device: std::sync::Arc::new(GgmlActualDeviceFacts {
                device_type: "gpu".to_string(),
                name: "ROCm0".to_string(),
                description: "test HIP device".to_string(),
                provider_device_id: None,
                pci_vendor_id: Some(0x1002),
            }),
            backend_name: "ROCm0".to_string(),
            scheduler_enabled: false,
            placement: None,
        },
        collector,
    )
}

#[test]
fn native_capture_generation_events_are_real_monotonic_and_deduplicated() {
    let collector = GgmlGraphLifecycleCollector::new();
    let mut lifecycle = test_graph_lifecycle_state(collector.clone());
    let existing = native_capture_observation(
        true,
        true,
        true,
        Some(7),
        Some(NativeGraphExecutableChange::Instantiated),
    );
    lifecycle
        .observe_native_capture(existing, GgmlNativeGraphObservationPhase::BeforeCompute)
        .expect("pre-existing native capture");
    let compute_sequence = lifecycle.compute_started();
    let updated = native_capture_observation(
        true,
        true,
        true,
        Some(8),
        Some(NativeGraphExecutableChange::Updated),
    );
    lifecycle
        .observe_native_capture(updated, GgmlNativeGraphObservationPhase::AfterCompute)
        .expect("updated native capture");
    lifecycle.compute_completed(compute_sequence, false);
    lifecycle
        .observe_native_capture(updated, GgmlNativeGraphObservationPhase::BeforeCompute)
        .expect("further observes on a settled graph are skipped");
    lifecycle
        .observe_native_capture(
            native_capture_observation(
                true,
                true,
                true,
                Some(9),
                Some(NativeGraphExecutableChange::Replaced),
            ),
            GgmlNativeGraphObservationPhase::BeforeCompute,
        )
        .expect("settled capture does not keep probing for later generation changes");

    let snapshot = collector.snapshot();
    let capture_phases = snapshot
        .events
        .iter()
        .filter_map(|event| match event.kind {
            GgmlGraphLifecycleEventKind::CaptureStateObserved { phase, .. } => Some(phase),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        capture_phases,
        vec![
            GgmlCaptureObservationPhase::BeforeCompute,
            GgmlCaptureObservationPhase::AfterCompute,
        ]
    );
    let observed = snapshot
        .events
        .iter()
        .filter_map(|event| match event.kind {
            GgmlGraphLifecycleEventKind::CaptureExecutableObserved {
                capture_executable_generation,
                last_change,
            } => Some((capture_executable_generation, last_change)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        observed,
        vec![(7, GgmlCaptureExecutableChange::Instantiated)]
    );
    let created = snapshot
        .events
        .iter()
        .filter_map(|event| match event.kind {
            GgmlGraphLifecycleEventKind::CaptureExecutableCreated {
                capture_executable_generation,
                change,
            } => Some((capture_executable_generation, change)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(created, vec![(8, GgmlCaptureExecutableChange::Updated)]);
    assert!(snapshot.events.iter().any(|event| matches!(
        event.kind,
        GgmlGraphLifecycleEventKind::ComputeStarted {
            capture_executable_generation: Some(7),
            ..
        }
    )));
}

#[test]
fn warm_request_reobserves_unchanged_native_capture_in_each_transaction_scope() {
    let cold_collector = GgmlGraphLifecycleCollector::new();
    let cold_guard = cold_collector.install();
    let mut lifecycle = test_graph_lifecycle_state(cold_collector);
    let existing = native_capture_observation(
        true,
        true,
        true,
        Some(7),
        Some(NativeGraphExecutableChange::Instantiated),
    );
    lifecycle
        .observe_native_capture(existing, GgmlNativeGraphObservationPhase::BeforeCompute)
        .expect("cold native capture observation");
    drop(cold_guard);

    let warm_collector = GgmlGraphLifecycleCollector::new();
    warm_collector.begin_observation_scope();
    let _warm_guard = warm_collector.install();
    lifecycle.refresh_request_collector();
    lifecycle
        .observe_native_capture(existing, GgmlNativeGraphObservationPhase::BeforeCompute)
        .expect("warm request must re-observe unchanged native capture");
    lifecycle.compute_started();

    warm_collector.end_observation_scope();
    warm_collector.begin_observation_scope();
    lifecycle.refresh_request_collector();
    lifecycle
        .observe_native_capture(existing, GgmlNativeGraphObservationPhase::BeforeCompute)
        .expect("new candidate scope must re-observe unchanged native capture");
    lifecycle.compute_started();

    let events = warm_collector.snapshot().events;
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(
                event.kind,
                GgmlGraphLifecycleEventKind::ExistingGraphObserved { .. }
            ))
            .count(),
        2
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(
                event.kind,
                GgmlGraphLifecycleEventKind::CaptureStateObserved { .. }
            ))
            .count(),
        2
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(
                event.kind,
                GgmlGraphLifecycleEventKind::CaptureExecutableObserved {
                    capture_executable_generation: 7,
                    ..
                }
            ))
            .count(),
        2
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(
                event.kind,
                GgmlGraphLifecycleEventKind::ComputeStarted {
                    capture_executable_generation: Some(7),
                    ..
                }
            ))
            .count(),
        2
    );
}

#[test]
fn graph_drop_does_not_leak_into_a_later_observation_scope() {
    let collector = GgmlGraphLifecycleCollector::new();
    let _guard = collector.install();
    let lifecycle = test_graph_lifecycle_state(collector.clone());
    collector.begin_observation_scope();
    drop(lifecycle);

    let events = collector.snapshot().events;
    assert!(
        events
            .iter()
            .any(|event| matches!(event.kind, GgmlGraphLifecycleEventKind::Created { .. }))
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event.kind, GgmlGraphLifecycleEventKind::Dropped))
    );
}

#[test]
fn old_graph_poison_does_not_leak_into_a_later_observation_scope() {
    let collector = GgmlGraphLifecycleCollector::new();
    let mut lifecycle = test_graph_lifecycle_state(collector.clone());
    collector.begin_observation_scope();
    lifecycle.poisoned(GgmlGraphPoisonReason::Explicit);

    let events = collector.snapshot().events;
    assert!(
        events
            .iter()
            .any(|event| matches!(event.kind, GgmlGraphLifecycleEventKind::Created { .. }))
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event.kind, GgmlGraphLifecycleEventKind::Poisoned { .. }))
    );
}

#[test]
fn sibling_observation_scope_keeps_attached_graph_compute_completed() {
    let collector = GgmlGraphLifecycleCollector::new();
    collector.begin_observation_scope();
    let mut lifecycle = test_graph_lifecycle_state(collector.clone());
    let seq = lifecycle.compute_started();
    collector.begin_observation_scope();
    lifecycle.compute_completed(seq, false);
    let events = collector.snapshot().events;
    assert!(
        events.iter().any(|event| matches!(
            event.kind,
            GgmlGraphLifecycleEventKind::ComputeStarted {
                compute_sequence,
                ..
            } if compute_sequence == seq
        )),
        "compute_started must survive a sibling observation-scope begin"
    );
    assert!(
        events.iter().any(|event| matches!(
            event.kind,
            GgmlGraphLifecycleEventKind::ComputeCompleted {
                compute_sequence,
                ..
            } if compute_sequence == seq
        )),
        "compute_completed must still record on the graph attached before the sibling begin"
    );
}

#[test]
fn native_capture_supported_skips_ffi_after_first_after_compute() {
    let collector = GgmlGraphLifecycleCollector::new();
    let mut lifecycle = test_graph_lifecycle_state(collector.clone());
    let instantiated = native_capture_observation(
        true,
        true,
        true,
        Some(1),
        Some(NativeGraphExecutableChange::Instantiated),
    );
    lifecycle
        .observe_native_capture(instantiated, GgmlNativeGraphObservationPhase::BeforeCompute)
        .expect("first before-compute");
    lifecycle
        .observe_native_capture(instantiated, GgmlNativeGraphObservationPhase::AfterCompute)
        .expect("first after-compute settles capture");
    let before = collector.snapshot().events.len();
    lifecycle
        .observe_native_capture(instantiated, GgmlNativeGraphObservationPhase::BeforeCompute)
        .expect("settled supported capture skips later observes");
    lifecycle
        .observe_native_capture(instantiated, GgmlNativeGraphObservationPhase::AfterCompute)
        .expect("settled supported capture skips later after-compute");
    assert_eq!(
        collector.snapshot().events.len(),
        before,
        "HIP-class capture must not emit a CaptureStateObserved event per decode step"
    );
}

#[test]
fn native_capture_unsupported_is_observed_once() {
    let collector = GgmlGraphLifecycleCollector::new();
    let mut lifecycle = test_graph_lifecycle_state(collector.clone());
    let unsupported = native_capture_observation(false, false, false, None, None);
    lifecycle
        .observe_native_capture(unsupported, GgmlNativeGraphObservationPhase::BeforeCompute)
        .expect("first unsupported observation");
    lifecycle
        .observe_native_capture(unsupported, GgmlNativeGraphObservationPhase::AfterCompute)
        .expect("settled unsupported skips later FFI-equivalent observes");
    lifecycle
        .observe_native_capture(
            native_capture_observation(true, true, false, None, None),
            GgmlNativeGraphObservationPhase::AfterCompute,
        )
        .expect("capture support is a backend constant; later probes are no-ops");
    let capture_events = collector
        .snapshot()
        .events
        .into_iter()
        .filter(|event| {
            matches!(
                event.kind,
                GgmlGraphLifecycleEventKind::CaptureStateObserved { .. }
            )
        })
        .count();
    assert_eq!(
        capture_events, 1,
        "unsupported capture must not emit a CaptureStateObserved event per compute"
    );
}

#[test]
fn native_capture_state_fails_closed_on_drift_disappearance_and_regression() {
    let mut policy = test_graph_lifecycle_state(GgmlGraphLifecycleCollector::new());
    policy
        .observe_native_capture(
            native_capture_observation(
                true,
                true,
                true,
                Some(1),
                Some(NativeGraphExecutableChange::Instantiated),
            ),
            GgmlNativeGraphObservationPhase::BeforeCompute,
        )
        .expect("supported capture");
    assert_eq!(
        policy.observe_native_capture(
            native_capture_observation(false, false, false, None, None),
            GgmlNativeGraphObservationPhase::AfterCompute,
        ),
        Err(BackendGraphLifecycleError::CapturePolicyDrift)
    );

    let mut disappeared = test_graph_lifecycle_state(GgmlGraphLifecycleCollector::new());
    disappeared
        .observe_native_capture(
            native_capture_observation(
                true,
                true,
                true,
                Some(9),
                Some(NativeGraphExecutableChange::Instantiated),
            ),
            GgmlNativeGraphObservationPhase::BeforeCompute,
        )
        .expect("capture instance");
    assert_eq!(
        disappeared.observe_native_capture(
            native_capture_observation(true, true, true, None, None),
            GgmlNativeGraphObservationPhase::AfterCompute,
        ),
        Err(BackendGraphLifecycleError::CaptureExecutableDisappeared)
    );
    assert_eq!(
        disappeared.observe_native_capture(
            native_capture_observation(
                true,
                true,
                true,
                Some(8),
                Some(NativeGraphExecutableChange::Updated),
            ),
            GgmlNativeGraphObservationPhase::AfterCompute
        ),
        Err(BackendGraphLifecycleError::CaptureGenerationRegressed {
            previous: 9,
            actual: 8,
        })
    );

    let mut tracking = test_graph_lifecycle_state(GgmlGraphLifecycleCollector::new());
    tracking
        .observe_native_capture(
            native_capture_observation(true, false, false, None, None),
            GgmlNativeGraphObservationPhase::BeforeCompute,
        )
        .expect("untracked pre-compute state");
    assert_eq!(
        tracking.observe_native_capture(
            native_capture_observation(true, false, false, None, None),
            GgmlNativeGraphObservationPhase::AfterCompute,
        ),
        Err(BackendGraphLifecycleError::GraphNotTrackedAfterCompute)
    );
}

#[test]
fn native_one_shot_capture_requires_a_single_untracked_opted_out_compute() {
    use GgmlNativeGraphObservationPhase::{AfterCompute, BeforeCompute};
    let collector = GgmlGraphLifecycleCollector::new();
    let mut state = test_graph_lifecycle_state(collector.clone());
    let untracked = || native_capture_observation(true, false, false, None, None);
    assert!(
        state
            .observe_one_shot_capture(untracked(), BeforeCompute, true)
            .is_err()
    );
    assert!(
        state
            .observe_one_shot_capture(
                native_capture_observation(true, true, false, None, None),
                BeforeCompute,
                false
            )
            .is_err()
    );
    state
        .observe_one_shot_capture(untracked(), BeforeCompute, false)
        .unwrap();
    let sequence = state.compute_started();
    state
        .observe_one_shot_capture(untracked(), AfterCompute, false)
        .unwrap();
    state.compute_completed(sequence, false);
    assert!(
        state
            .observe_one_shot_capture(untracked(), BeforeCompute, false)
            .is_err()
    );
}

#[test]
fn full_trace_retains_an_explicit_unsupported_capture_pair() {
    use GgmlNativeGraphObservationPhase::{AfterCompute, BeforeCompute};
    let collector = GgmlGraphLifecycleCollector::new();
    collector.enable_full_compute_trace();
    let mut state = test_graph_lifecycle_state(collector.clone());
    let unsupported = || native_capture_observation(false, false, false, None, None);
    state
        .observe_one_shot_capture(unsupported(), BeforeCompute, false)
        .unwrap();
    let sequence = state.compute_started();
    state
        .observe_one_shot_capture(unsupported(), AfterCompute, false)
        .unwrap();
    state.compute_completed(sequence, false);
    let phases = collector
        .snapshot()
        .events
        .into_iter()
        .filter_map(|event| match event.kind {
            crate::GgmlGraphLifecycleEventKind::CaptureStateObserved {
                phase,
                capture_supported: false,
                graph_tracked: false,
                capture_enabled: None,
                executable_present: false,
            } => Some(phase),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        phases,
        [
            crate::GgmlCaptureObservationPhase::BeforeCompute,
            crate::GgmlCaptureObservationPhase::AfterCompute
        ]
    );
}

#[test]
fn gallocr_release_unproven_and_unknown_flags_cannot_be_cleared_by_owner_free() {
    let unchanged = ggml_gallocr_commit_evidence(0);
    assert!(!unchanged.may_have_mutated);
    assert!(!unchanged.release_must_remain_unproven);

    let mutated = ggml_gallocr_commit_evidence(ffi::GGML_GALLOCR_MEASURE_COMMIT_MAY_HAVE_MUTATED);
    assert!(mutated.may_have_mutated);
    assert!(!mutated.release_must_remain_unproven);

    let orphaned = ggml_gallocr_commit_evidence(
        ffi::GGML_GALLOCR_MEASURE_COMMIT_MAY_HAVE_MUTATED
            | ffi::GGML_GALLOCR_MEASURE_COMMIT_RELEASE_UNPROVEN,
    );
    assert!(orphaned.may_have_mutated);
    assert!(orphaned.release_must_remain_unproven);

    let future_unknown = ggml_gallocr_commit_evidence(1 << 31);
    assert!(future_unknown.may_have_mutated);
    assert!(future_unknown.release_must_remain_unproven);
}

#[test]
fn graph_lifecycle_is_zero_state_without_a_collector() {
    let opaque_ids_before = test_opaque_graph_id_mint_count();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");

    assert_eq!(
        runner
            .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
            .expect("uninstrumented graph compute"),
        vec![4.0, 6.0]
    );
    assert!(runner.last_transient_graph_generation.is_none());

    let persistent = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("uninstrumented persistent graph");
    drop(persistent);
    assert!(runner.last_persistent_graph_generation.is_none());
    assert_eq!(
        test_opaque_graph_id_mint_count(),
        opaque_ids_before,
        "graph creation, input, compute, output, and drop must not mint lifecycle ids without a collector"
    );
}

#[test]
fn graph_lifecycle_rebinds_existing_graph_to_the_current_request_collector() {
    let creation_collector = GgmlGraphLifecycleCollector::new();
    let replacement_collector = GgmlGraphLifecycleCollector::new();
    let creation_guard = creation_collector.install();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    let mut graph = runner.start_graph();
    let lhs = graph.new_tensor_1d_f32(2, "lhs").expect("lhs");
    let rhs = graph.new_tensor_1d_f32(2, "rhs").expect("rhs");
    graph.set_input(lhs).expect("lhs input");
    graph.set_input(rhs).expect("rhs input");
    let output = graph.add(lhs, rhs).expect("output");
    graph.set_output(output).expect("declared output");

    graph
        .set_f32_slice(lhs, &[1.0, 2.0], "lhs")
        .expect("cold lhs upload");
    graph
        .set_f32_slice(rhs, &[3.0, 4.0], "rhs")
        .expect("cold rhs upload");
    assert_eq!(
        graph
            .compute_output_f32(output, 2)
            .expect("cold graph compute"),
        vec![4.0, 6.0]
    );

    drop(creation_guard);
    let replacement_guard = replacement_collector.install();
    graph
        .set_f32_slice(lhs, &[5.0, 6.0], "lhs")
        .expect("lhs upload");
    graph
        .set_f32_slice(rhs, &[7.0, 8.0], "rhs")
        .expect("rhs upload");
    let computed = graph
        .compute_output_f32_rows_with_evidence(output, 1, 2)
        .expect("instrumented graph compute");
    let (values, evidence) = computed.into_parts();
    assert_eq!(values, vec![12.0, 14.0]);
    let evidence = evidence.expect("successful observed readback mints row evidence");
    assert_eq!(evidence.len(), 2);
    drop(graph);
    drop(replacement_guard);

    let creation_events = creation_collector.snapshot().events;
    assert!(matches!(
        creation_events.first().map(|event| &event.kind),
        Some(GgmlGraphLifecycleEventKind::Created { .. })
    ));
    let events = replacement_collector.snapshot().events;
    assert!(matches!(
        events.first().map(|event| &event.kind),
        Some(GgmlGraphLifecycleEventKind::ExistingGraphObserved {
            prepare_generation: Some(_),
            ..
        })
    ));
    assert_eq!(
        (
            creation_events[0].graph_instance,
            creation_events[0].graph_generation,
        ),
        (events[0].graph_instance, events[0].graph_generation),
        "a request attachment must preserve the real graph identity"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| {
                matches!(&event.kind, GgmlGraphLifecycleEventKind::InputWrite { .. })
            })
            .count(),
        0,
        "input_write events are not recorded; graph_rebuilt binds compute start/complete/read"
    );
    assert!(
        creation_events
            .iter()
            .any(|event| matches!(&event.kind, GgmlGraphLifecycleEventKind::Prepared { .. }))
    );
    assert!(events.iter().any(|event| matches!(
        &event.kind,
        GgmlGraphLifecycleEventKind::ComputeStarted { .. }
    )));
    assert!(events.iter().any(|event| matches!(
        &event.kind,
        GgmlGraphLifecycleEventKind::ComputeCompleted { .. }
    )));
    assert!(
        events
            .iter()
            .any(|event| matches!(&event.kind, GgmlGraphLifecycleEventKind::OutputRead { .. }))
    );
    let output_read = events
        .iter()
        .find_map(|event| match event.kind {
            GgmlGraphLifecycleEventKind::OutputRead {
                compute_sequence,
                output_generation_consumed,
                ..
            } => Some((
                event.graph_instance,
                event.graph_generation,
                compute_sequence,
                output_generation_consumed,
            )),
            _ => None,
        })
        .expect("output read event");
    assert_eq!(
        evidence
            .iter()
            .map(GgmlSelectionEvidenceRef::identity_tuple)
            .collect::<Vec<_>>(),
        vec![
            (
                output_read.0,
                output_read.1,
                output_read.2,
                output_read.3,
                0,
                2,
            ),
            (
                output_read.0,
                output_read.1,
                output_read.2,
                output_read.3,
                1,
                2,
            ),
        ]
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(&event.kind, GgmlGraphLifecycleEventKind::Dropped))
    );
}

#[test]
fn compute_rejects_live_route_drift_from_cached_runner_identity() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    let live_stable_id = runner.execution_identity.actual_stable_device_id.clone();
    runner.execution_identity.actual_stable_device_id = format!("{live_stable_id}-drift");

    let error = runner
        .compute_add_f32(&[1.0], &[2.0])
        .expect_err("live backend identity must be re-attested at compute");
    match error {
        GgmlCpuGraphError::RunnerIdentityChanged {
            expected_stable_id,
            actual_stable_id,
            ..
        } => {
            assert_eq!(expected_stable_id, format!("{live_stable_id}-drift"));
            assert_eq!(actual_stable_id, live_stable_id);
        }
        other => panic!("expected runner identity drift, got {other:?}"),
    }
}

#[test]
fn reused_persistent_session_keeps_attesting_without_rebuilding() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.set_graph_node_capacity(64);
    let mut runner = GgmlCpuGraphRunner::new(config).expect("cpu graph runner");
    let mut session = runner
        .start_persistent_graph_session_with_node_capacity(64)
        .expect("persistent session");
    let graph = session.builder();
    let input = graph.new_tensor_1d_f32(2, "input").expect("input");
    graph.set_input(input).expect("set_input");
    let out = graph.add(input, input).expect("add");
    graph.set_output(out).expect("set_output");
    graph.prepare_outputs_for_upload(&[out]).expect("prepare");
    graph
        .set_f32_slice(input, &[1.0, 2.0], "input")
        .expect("upload");
    assert_eq!(
        graph.compute_output_f32(out, 2).expect("first compute"),
        vec![2.0, 4.0]
    );
    graph
        .set_f32_slice(input, &[3.0, 4.0], "input")
        .expect("refresh");
    assert_eq!(
        graph
            .compute_output_f32(out, 2)
            .expect("cached-identity compute"),
        vec![6.0, 8.0]
    );
}

#[test]
fn borrowed_backend_provider_parser_matches_canonical_route_parser() {
    use crate::device::execution_route::ExecutionProvider;

    for name in [
        "",
        " CPU0 ",
        "cpu-metal",
        "Apple METAL GPU",
        "mtl0",
        "CUDA0",
        "HiP0",
        "ROCm1",
        "Vulkan0",
        "VK2",
        "OpenBLAS",
        "custom-ACCEL",
        "unknown",
    ] {
        assert_eq!(
            super::execution_provider_from_borrowed_backend_name(name),
            ExecutionProvider::from_backend_name(name),
            "backend name {name:?}"
        );
    }
}

#[test]
fn full_device_runner_rejects_cpu_backend_and_excludes_cpu_scheduler_participants() {
    use crate::device::execution_policy::ExecutionPlacement;

    for backend in [GgmlCpuGraphBackend::Metal, GgmlCpuGraphBackend::Gpu] {
        assert!(backend_satisfies_execution_placement(
            backend,
            Some(ExecutionPlacement::FullDevice),
        ));
        assert!(!scheduler_allows_cpu_participants(
            backend,
            Some(ExecutionPlacement::FullDevice),
        ));
        assert!(scheduler_allows_cpu_participants(
            backend,
            Some(ExecutionPlacement::Hybrid),
        ));
    }
    assert!(!backend_satisfies_execution_placement(
        GgmlCpuGraphBackend::Cpu,
        Some(ExecutionPlacement::FullDevice),
    ));
    assert!(scheduler_allows_cpu_participants(
        GgmlCpuGraphBackend::Cpu,
        Some(ExecutionPlacement::CpuOnly),
    ));
}

#[test]
fn graph_node_capacity_keeps_metadata_backing_in_lockstep() {
    let mut config = GgmlCpuGraphConfig::conservative_default();

    config.set_graph_node_capacity(16_384);
    assert_eq!(config.graph_size, 16_384);
    assert_eq!(
        config.context_bytes,
        GgmlCpuGraphConfig::metadata_context_bytes(16_384)
    );

    config.set_graph_node_capacity(0);
    assert_eq!(config.graph_size, 1);
    assert_eq!(
        config.context_bytes,
        GgmlCpuGraphConfig::metadata_context_bytes(1)
    );
}

#[test]
fn persistent_subgraph_capacity_is_independent_but_bounded_by_runner() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.set_graph_node_capacity(128);
    let mut runner = GgmlCpuGraphRunner::new(config).expect("cpu graph runner");

    let session = runner
        .start_persistent_graph_session_with_node_capacity(37)
        .expect("right-sized persistent subgraph");
    assert_eq!(session.builder.graph_size, 37);
    drop(session);

    assert!(matches!(
        runner.start_persistent_graph_session_with_node_capacity(0),
        Err(GgmlCpuGraphError::InvalidGraphSize)
    ));
    assert!(matches!(
        runner.start_persistent_graph_session_with_node_capacity(129),
        Err(GgmlCpuGraphError::UnsupportedInputs { .. })
    ));
}

#[test]
fn backend_capabilities_resolve_provider_names_once_and_fail_conservatively() {
    for name in ["HIP0", "ROCm0"] {
        let capabilities =
            GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Gpu, name);
        assert!(capabilities.is_known_discrete_gpu());
        assert!(capabilities.f16_lhs_f32_rhs_mul_mat_requires_f32_precision());
        assert_eq!(capabilities.multi_query_prefill_width_multiple(), 2);
        assert!(!capabilities.supports_native_argmax_first_op());
    }
    for name in ["CUDA0", "NVIDIA"] {
        let capabilities =
            GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Gpu, name);
        assert!(capabilities.is_known_discrete_gpu());
        assert!(capabilities.f16_lhs_f32_rhs_mul_mat_requires_f32_precision());
        assert_eq!(capabilities.multi_query_prefill_width_multiple(), 1);
        assert!(!capabilities.supports_native_argmax_first_op());
    }
    let vulkan =
        GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Gpu, "Vulkan0");
    assert!(vulkan.is_known_discrete_gpu());
    assert!(!vulkan.f16_lhs_f32_rhs_mul_mat_requires_f32_precision());
    assert_eq!(vulkan.multi_query_prefill_width_multiple(), 1);
    assert!(!vulkan.supports_native_argmax_first_op());
    let unknown =
        GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Gpu, "future-provider");
    assert!(!unknown.is_known_discrete_gpu());
    assert!(unknown.f16_lhs_f32_rhs_mul_mat_requires_f32_precision());
    assert_eq!(unknown.multi_query_prefill_width_multiple(), 1);
    assert!(!unknown.supports_native_argmax_first_op());
    for backend in [GgmlCpuGraphBackend::Cpu, GgmlCpuGraphBackend::Metal] {
        let capabilities = GgmlBackendCapabilities::from_backend_for_test(backend, "HIP0");
        assert!(!capabilities.is_known_discrete_gpu());
        assert!(!capabilities.f16_lhs_f32_rhs_mul_mat_requires_f32_precision());
        assert_eq!(capabilities.multi_query_prefill_width_multiple(), 1);
        assert!(!capabilities.supports_native_argmax_first_op());
    }
}

fn softplus_reference(value: f32) -> f32 {
    value.max(0.0) + (-(value.abs())).exp().ln_1p()
}

#[test]
fn backend_device_present_holds_for_a_live_backend() {
    // A live ggml backend always resolves to a device, so the fail-closed
    // buffer-allocation guard must accept it. The null case it defends
    // against -- a cached GPU-class backend whose owning thread exited,
    // leaving a dangling non-owning guard -- is a use-after-free that cannot
    // be forged safely here; this pins the positive path so the guard stays a
    // safety net and never rejects a valid backend.
    let backend = super::GgmlBackendGuard::cpu().expect("cpu backend");
    assert!(super::backend_device_present(backend.raw));
    assert!(super::ensure_backend_device_present(backend.raw).is_ok());
}

#[test]
fn context_buffer_measurement_preserves_native_multibuffer_boundaries() {
    let chunks = super::pack_context_buffer_chunks(256, 1024, [700, 700, 100])
        .expect("valid buffer geometry");
    assert_eq!(
        chunks,
        vec![
            super::ContextBufferChunk {
                requested_bytes: 768,
                max_tensor_bytes: 700,
            },
            super::ContextBufferChunk {
                requested_bytes: 1024,
                max_tensor_bytes: 700,
            },
        ]
    );
    assert_eq!(
        chunks
            .iter()
            .map(|chunk| chunk.requested_bytes)
            .sum::<usize>(),
        1792
    );
}

#[test]
fn map_compute_status_success_aborted_and_other() {
    assert!(super::map_compute_status(ffi::GGML_STATUS_SUCCESS).is_ok());
    assert!(matches!(
        super::map_compute_status(ffi::GGML_STATUS_ABORTED),
        Err(GgmlCpuGraphError::Aborted)
    ));
    // Explicit status=1 must never collapse into a bare ComputeFailed after
    // the L2 wiring -- ABORTED is the only code-1 mapping.
    assert!(matches!(
        super::map_compute_status(1),
        Err(GgmlCpuGraphError::Aborted)
    ));
    assert!(matches!(
        super::map_compute_status(ffi::GGML_STATUS_ALLOC_FAILED),
        Err(GgmlCpuGraphError::AllocationFailed)
    ));
    assert!(matches!(
        super::map_compute_status(ffi::GGML_STATUS_EXECUTION_FAILED),
        Err(GgmlCpuGraphError::ExecutionFailed)
    ));
    assert!(matches!(
        super::map_compute_status(ffi::GGML_STATUS_DEVICE_LOST),
        Err(GgmlCpuGraphError::DeviceLost)
    ));
    assert!(matches!(
        super::map_compute_status(ffi::GGML_STATUS_BACKEND_POISONED),
        Err(GgmlCpuGraphError::BackendPoisoned)
    ));
    assert!(matches!(
        super::map_compute_status(99),
        Err(GgmlCpuGraphError::UnknownComputeStatus { status: 99 })
    ));
    assert!(matches!(
        super::map_compute_status(ffi::GGML_STATUS_FAILED),
        Err(GgmlCpuGraphError::ComputeFailed { status: -1 })
    ));
    // Display carries the stable cancel marker used by dispatch rewrite.
    let msg = GgmlCpuGraphError::Aborted.to_string();
    assert!(
        msg.contains("aborted by cancel request"),
        "Aborted display must stay recognizable to is_cooperative_cancel_reason: {msg}"
    );
}

/// The regression this task exists for: with the new vendored ggml
/// contract, `ggml_backend_*graph_compute` already reports the merged
/// submit+completion status in its own return value -- there is no
/// separate later "completion" call whose failure could be missed. This
/// injects that terminal status via the test-only override seam (no real
/// faulty device needed) and proves two things about the *same* compute
/// call that observed it:
///   1. it returns the typed terminal error itself, not a delayed error on
///      some later call (the override is consumed exactly once);
///   2. no tensor readback happens afterward -- `finish_compute_result`'s
///      `?` must short-circuit before any `read_tensor_bytes` call.
#[test]
fn terminal_compute_status_fails_the_originating_call_with_zero_readback() {
    super::reset_test_tensor_readback_count();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");

    super::install_test_graph_compute_status_override(ffi::GGML_STATUS_EXECUTION_FAILED);
    let err = runner
        .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
        .expect_err("submit-ok/completion-failed status must fail this call");
    assert!(
        matches!(err, GgmlCpuGraphError::ExecutionFailed),
        "got {err:?}"
    );
    assert_eq!(
        super::test_tensor_readback_count(),
        0,
        "a terminal compute status must never reach tensor readback"
    );

    // The override is one-shot: a fresh call on a fresh runner (this
    // session is now poisoned, see below) with no override installed
    // must compute normally, proving the failure was tied to that one
    // call and not some sticky per-process state.
    let mut clean_runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    assert_eq!(
        clean_runner
            .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
            .expect("no override installed -> real compute succeeds"),
        vec![4.0, 6.0]
    );
}

#[test]
fn output_views_do_not_mutate_external_weight_metadata() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
    let mut arena = runner.start_static_tensor_arena(1024 * 1024).unwrap();
    let weight = arena.new_tensor_1d_f32(2, "shared_weight").unwrap();
    arena
        .set_f32_slice(weight, &[2.0, 3.0], "shared_weight")
        .unwrap();
    let external = arena.graph_tensor(weight);
    let flags = || unsafe { (*external.raw.as_ptr().cast::<ffi::GgmlTensorAllocPrefix>()).flags };
    let before = flags();
    let mut graph = runner.start_graph();
    let view = graph.reshape_3d(external, 1, 2, 1).unwrap();
    let output = graph.scale(view, 3.0).unwrap();
    graph.set_output(view).unwrap();
    assert_eq!(
        flags(),
        before,
        "declaring a graph view changed its shared weight owner"
    );
    graph
        .prepare_one_shot_outputs_for_upload(&[output, view, external])
        .unwrap();
    let mut result = [0.0; 2];
    let mut view_result = [0.0; 2];
    let mut external_result = [0.0; 2];
    graph
        .compute_outputs_into_f32(&mut [
            (output, result.as_mut_slice()),
            (view, view_result.as_mut_slice()),
            (external, external_result.as_mut_slice()),
        ])
        .unwrap();
    assert_eq!(result, [6.0, 9.0]);
    assert_eq!(view_result, [2.0, 3.0]);
    assert_eq!(external_result, [2.0, 3.0]);
    assert_eq!(
        flags(),
        before,
        "compatibility readback changed shared metadata"
    );
}

#[test]
fn output_views_keep_their_storage_alive_after_consumption() {
    for explicitly_declared in [false, true] {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("CPU runner");
        let mut graph = runner.start_graph();
        let input = graph.new_tensor_2d_f32(512, 1, "input").unwrap();
        let matrix = graph.new_tensor_2d_f32(512, 512, "matrix").unwrap();
        graph.set_input(input).unwrap();
        graph.set_input(matrix).unwrap();
        let owner = graph.scale(input, 2.0).unwrap();
        let view = graph.reshape_3d(owner, 128, 1, 4).unwrap();
        let consumed = graph.scale(view, 3.0).unwrap();
        let consumed_flat = graph.reshape_2d(consumed, 512, 1).unwrap();
        let final_output = graph.mul_mat(matrix, consumed_flat).unwrap();
        if explicitly_declared {
            graph.set_output(view).unwrap();
            graph.set_output(final_output).unwrap();
        }
        graph
            .prepare_one_shot_outputs_for_upload(&[final_output, view])
            .unwrap();
        assert!(
            graph.graph_allocator.is_some(),
            "exercise liveness reuse, not the CPU step pool"
        );
        graph.set_f32_slice(input, &[1.0; 512], "input").unwrap();
        let matrix_values = vec![1.0; 512 * 512];
        graph
            .set_f32_slice(matrix, &matrix_values, "matrix")
            .unwrap();
        let mut final_values = [0.0; 512];
        let mut view_values = [0.0; 512];
        graph
            .compute_outputs_into_f32(&mut [
                (final_output, final_values.as_mut_slice()),
                (view, view_values.as_mut_slice()),
            ])
            .unwrap();
        assert_eq!(final_values, [3072.0; 512]);
        assert_eq!(
            view_values, [2.0; 512],
            "consumed output storage was recycled before readback"
        );
    }
}

#[test]
fn compute_outputs_into_f32_uses_caller_storage_without_payload_vecs() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    let mut graph = runner.start_graph();
    let lhs = graph.new_tensor_1d_f32(3, "lhs").expect("lhs");
    let rhs = graph.new_tensor_1d_f32(3, "rhs").expect("rhs");
    graph.set_input(lhs).expect("lhs input");
    graph.set_input(rhs).expect("rhs input");
    let sum = graph.add(lhs, rhs).expect("sum");
    let product = graph.mul(lhs, rhs).expect("product");
    graph
        .set_f32_slice(lhs, &[1.0, 2.0, 3.0], "lhs")
        .expect("lhs upload");
    graph
        .set_f32_slice(rhs, &[4.0, 5.0, 6.0], "rhs")
        .expect("rhs upload");

    let mut sum_target = [-1.0_f32; 3];
    let mut product_target = [-1.0_f32; 3];
    let mut outputs = [
        (sum, sum_target.as_mut_slice()),
        (product, product_target.as_mut_slice()),
    ];
    graph
        .compute_outputs_into_f32(&mut outputs)
        .expect("direct readback into caller storage");
    assert_eq!(sum_target, [5.0, 7.0, 9.0]);
    assert_eq!(product_target, [4.0, 10.0, 18.0]);
}

#[test]
fn compute_outputs_into_f32_with_evidence_mints_when_collector_is_installed() {
    let collector = GgmlGraphLifecycleCollector::new();
    let _guard = collector.install();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    let mut graph = runner.start_graph();
    let lhs = graph.new_tensor_1d_f32(3, "lhs").expect("lhs");
    let rhs = graph.new_tensor_1d_f32(3, "rhs").expect("rhs");
    graph.set_input(lhs).expect("lhs input");
    graph.set_input(rhs).expect("rhs input");
    let sum = graph.add(lhs, rhs).expect("sum");
    graph
        .set_f32_slice(lhs, &[1.0, 2.0, 3.0], "lhs")
        .expect("lhs upload");
    graph
        .set_f32_slice(rhs, &[4.0, 5.0, 6.0], "rhs")
        .expect("rhs upload");
    let mut sum_target = [-1.0_f32; 3];
    let mut outputs = [(sum, sum_target.as_mut_slice())];
    let evidence = graph
        .compute_outputs_into_f32_with_evidence(&mut outputs)
        .expect("instrumented direct readback");
    assert_eq!(sum_target, [5.0, 7.0, 9.0]);
    assert!(
        evidence.is_some(),
        "growing-KV seq2seq logits must keep a compute witness"
    );
}

#[test]
fn logits_matrices_seal_one_partition_only_after_every_read() {
    for fail_last in [false, true] {
        reset_test_compute_gate_attempt_count();
        let collector = GgmlGraphLifecycleCollector::new();
        let _guard = collector.install();
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let a = graph.new_tensor_2d_f32(3, 2, "two rows").unwrap();
        let b = graph.new_tensor_2d_f32(3, 1, "one row").unwrap();
        graph.set_input(a).unwrap();
        graph.set_input(b).unwrap();
        let left = graph.add(a, a).unwrap();
        let right = graph.add(b, b).unwrap();
        graph.set_f32_slice(a, &[1.; 6], "a").unwrap();
        graph.set_f32_slice(b, &[2.; 3], "b").unwrap();
        let outputs = [(left, 6), (right, 3)];
        assert!(
            graph
                .compute_logits_matrices_with_evidence(&[(left, 6); 2], 3)
                .is_err()
        );
        assert!(
            graph
                .compute_logits_matrices_with_evidence(&outputs, 1)
                .is_err()
        );
        assert!(
            graph
                .compute_logits_matrices_with_evidence(&outputs, 0)
                .is_err()
        );
        assert_eq!(test_compute_gate_attempt_count(), 0);
        if fail_last {
            install_test_tensor_readback_status_override(ffi::GGML_STATUS_EXECUTION_FAILED);
            super::TEST_TENSOR_READBACK_STATUS_DELAY.with(|delay| delay.set(1));
        }
        let result = graph.compute_logits_matrices_with_evidence(&outputs, 3);
        let reads: Vec<_> = collector
            .snapshot()
            .events
            .iter()
            .filter_map(|event| match event.kind {
                GgmlGraphLifecycleEventKind::OutputRead { bytes, .. } => Some(bytes),
                _ => None,
            })
            .collect();
        if fail_last {
            assert!(matches!(result, Err(GgmlCpuGraphError::ExecutionFailed)));
            assert!(reads.is_empty());
            assert!(matches!(
                graph.compute_logits_matrices_with_evidence(&outputs, 3),
                Err(GgmlCpuGraphError::GraphSessionPoisoned)
            ));
        } else {
            let (values, rows) = result.unwrap().into_parts();
            assert_eq!(values, [vec![2.; 6], vec![4.; 3]]);
            assert_eq!(reads, [36]);
            let rows = rows.unwrap();
            assert_eq!(rows.len(), 3);
            for (index, row) in rows.iter().enumerate() {
                assert_eq!(row.compute_identity(), rows[0].compute_identity());
                let evidence = serde_json::to_value(row).unwrap();
                assert_eq!(evidence["output_index"], index);
                assert_eq!(evidence["output_count"], 3);
            }
        }
        assert_eq!(test_compute_gate_attempt_count(), 1);
    }
}

fn multi_output_primary_evidence_case(in_place: bool, fail_auxiliary: bool) {
    reset_test_tensor_readback_count();
    reset_test_compute_gate_attempt_count();
    let collector = GgmlGraphLifecycleCollector::new();
    let _guard = collector.install();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    let mut graph = runner.start_graph();
    let input = graph.new_tensor_1d_f32(3, "primary input").unwrap();
    let state = graph.new_tensor_1d_f32(2, "auxiliary input").unwrap();
    graph.set_input(input).unwrap();
    graph.set_input(state).unwrap();
    let primary = graph.add(input, input).unwrap();
    let auxiliary = graph.add(state, state).unwrap();
    graph
        .set_f32_slice(input, &[1.0, 2.0, 3.0], "primary")
        .unwrap();
    graph
        .set_f32_slice(state, &[4.0, 5.0], "auxiliary")
        .unwrap();
    if fail_auxiliary {
        install_test_tensor_readback_status_override(ffi::GGML_STATUS_EXECUTION_FAILED);
        super::TEST_TENSOR_READBACK_STATUS_DELAY.with(|delay| delay.set(1));
    }
    let result = if in_place {
        let mut primary_target = [-1.0; 3];
        let mut auxiliary_target = [-1.0; 2];
        let result = graph.compute_outputs_into_f32_with_evidence(&mut [
            (primary, primary_target.as_mut_slice()),
            (auxiliary, auxiliary_target.as_mut_slice()),
        ]);
        if result.is_ok() {
            assert_eq!(primary_target, [2.0, 4.0, 6.0]);
            assert_eq!(auxiliary_target, [8.0, 10.0]);
        }
        result
    } else {
        graph
            .compute_outputs_f32_with_evidence(&[(primary, 3), (auxiliary, 2)])
            .map(|output| {
                let (values, evidence) = output.into_parts();
                assert_eq!(values, vec![vec![2.0, 4.0, 6.0], vec![8.0, 10.0]]);
                evidence
            })
    };
    assert_eq!(
        test_tensor_readback_count(),
        2,
        "both readbacks were attempted"
    );
    let snapshot = collector.snapshot();
    let reads = snapshot
        .events
        .iter()
        .filter_map(|event| match event.kind {
            GgmlGraphLifecycleEventKind::OutputRead {
                bytes,
                compute_sequence,
                output_generation_consumed,
            } => Some((
                bytes,
                (
                    event.graph_instance,
                    event.graph_generation,
                    compute_sequence,
                    output_generation_consumed,
                ),
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        reads.len(),
        1,
        "auxiliary state must not mint a selection read"
    );
    assert_eq!(
        reads[0].0, 12,
        "read size must describe only the primary logits"
    );
    if fail_auxiliary {
        assert!(matches!(result, Err(GgmlCpuGraphError::ExecutionFailed)));
        assert!(snapshot.events.iter().any(|event| matches!(
            event.kind,
            GgmlGraphLifecycleEventKind::Poisoned {
                reason: super::super::GgmlGraphPoisonReason::ReadbackFailed
            }
        )));
        assert!(matches!(
            graph.compute_output_f32_with_evidence(primary, 3),
            Err(GgmlCpuGraphError::GraphSessionPoisoned)
        ));
        assert_eq!(test_tensor_readback_count(), 2);
        assert_eq!(test_compute_gate_attempt_count(), 1);
    } else {
        assert_eq!(result.unwrap().unwrap().compute_identity(), reads[0].1);
    }
}

#[test]
fn allocated_multi_output_witness_binds_only_primary_logits() {
    multi_output_primary_evidence_case(false, false);
}

#[test]
fn caller_storage_multi_output_witness_binds_only_primary_logits() {
    multi_output_primary_evidence_case(true, false);
}

#[test]
fn allocated_auxiliary_read_failure_poisons_after_primary_read() {
    multi_output_primary_evidence_case(false, true);
}

#[test]
fn caller_storage_auxiliary_read_failure_poisons_after_primary_read() {
    multi_output_primary_evidence_case(true, true);
}

#[test]
fn compute_outputs_into_f32_terminal_compute_has_zero_readback_and_preserves_targets() {
    super::reset_test_tensor_readback_count();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    let mut graph = runner.start_graph();
    let input = graph.new_tensor_1d_f32(2, "input").expect("input");
    graph.set_input(input).expect("input flag");
    let output = graph.sqr(input).expect("square");
    graph
        .set_f32_slice(input, &[2.0, 3.0], "input")
        .expect("input upload");

    let mut target = [123.0_f32, 456.0];
    let mut outputs = [(output, target.as_mut_slice())];
    super::install_test_graph_compute_status_override(ffi::GGML_STATUS_EXECUTION_FAILED);
    let error = graph
        .compute_outputs_into_f32(&mut outputs)
        .expect_err("terminal compute must stop before direct readback");
    assert!(matches!(error, GgmlCpuGraphError::ExecutionFailed));
    assert_eq!(super::test_tensor_readback_count(), 0);
    assert_eq!(target, [123.0, 456.0]);
    assert!(graph.is_poisoned());
}

#[test]
fn execution_failed_and_alloc_failed_poison_session_but_not_backend() {
    // ExecutionFailed/AllocFailed are graph/session-scoped: the current
    // builder must refuse further use, but the backend handle itself
    // (which owns no model-tensor state) must stay usable for a fresh
    // session -- unlike DeviceLost/BackendPoisoned below.
    for status in [
        ffi::GGML_STATUS_EXECUTION_FAILED,
        ffi::GGML_STATUS_ALLOC_FAILED,
    ] {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu graph runner");
        let backend_raw = runner.start_graph().backend;

        super::install_test_graph_compute_status_override(status);
        runner
            .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
            .expect_err("injected terminal status must fail the call");

        assert!(
            !super::is_backend_poisoned(backend_raw),
            "status={status} must not sticky-poison the backend"
        );
        // A second call against the same runner without a fresh session
        // (start_graph rebuilds a new builder each time, so this proves
        // the backend itself, not just one builder instance, stayed
        // usable) succeeds normally.
        assert_eq!(
            runner
                .compute_add_f32(&[5.0, 6.0], &[1.0, 1.0])
                .expect("backend must remain usable after a session-scoped failure"),
            vec![6.0, 7.0]
        );
    }
}

#[test]
fn device_lost_and_backend_poisoned_sticky_poison_the_backend() {
    // Runners are kept alive for the whole test (not dropped between
    // iterations): a dropped CPU backend is freed, and a freed address
    // could in principle be reused by the allocator for the next
    // iteration's fresh backend, which would make that new, healthy
    // backend spuriously look "poisoned" via stale address reuse.
    let mut runners = Vec::new();
    for status in [
        ffi::GGML_STATUS_DEVICE_LOST,
        ffi::GGML_STATUS_BACKEND_POISONED,
    ] {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu graph runner");
        let backend_raw = runner.start_graph().backend;
        assert!(!super::is_backend_poisoned(backend_raw));

        super::install_test_graph_compute_status_override(status);
        runner
            .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
            .expect_err("injected terminal status must fail the call");

        assert!(
            super::is_backend_poisoned(backend_raw),
            "status={status} must sticky-poison the backend"
        );
        runners.push(runner);
    }
}

#[test]
fn aborted_status_does_not_sticky_poison_the_backend() {
    // Aborted keeps its existing cooperative-cancellation contract (the
    // caller's session is still poisoned via `poisoned_after_failed_compute`,
    // covered by `aborted_persistent_graph_is_poisoned_until_owner_rebuilds_it`
    // below) but must never be conflated with a device-fatal status at the
    // backend level.
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    let backend_raw = runner.start_graph().backend;

    super::install_test_graph_compute_status_override(ffi::GGML_STATUS_ABORTED);
    let err = runner
        .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
        .expect_err("aborted status must still fail the call");
    assert!(matches!(err, GgmlCpuGraphError::Aborted), "got {err:?}");
    assert!(!super::is_backend_poisoned(backend_raw));
}

#[test]
fn validation_errors_never_poison_the_session() {
    // Output byte-size mismatch is a caller-programming-error path that
    // never reaches `compute_graph_with_current_job_cancel` at all, so it
    // must never flip `poisoned_after_failed_compute`.
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    let mut graph = runner.start_graph();
    let lhs = graph.new_tensor_1d_f32(2, "lhs").expect("lhs tensor");
    graph.set_input(lhs).expect("lhs input");
    graph
        .set_f32_slice(lhs, &[1.0, 2.0], "lhs")
        .expect("lhs upload");
    let err = graph
        .compute_output_f32(lhs, 999)
        .expect_err("expected_len mismatch must fail validation, not compute");
    assert!(
        matches!(err, GgmlCpuGraphError::OutputByteSizeMismatch { .. }),
        "got {err:?}"
    );
    assert!(
        !graph.is_poisoned(),
        "a validation-shaped error must never poison the session"
    );
}

/// Pure unit test of the sticky-poison bookkeeping itself, independent of
/// any real backend or compute call: `mark_backend_poisoned_sticky` must
/// (a) evict a matching cache entry and (b) remember the address so a
/// later lookup can never hand it out again. The address is a synthetic
/// non-null sentinel that is never dereferenced -- `CachedBackendKey`/
/// `GgmlCachedBackendGuard` bookkeeping only ever compares pointer
/// identity via `as usize`, so this is safe without a live backend.
#[test]
fn sticky_backend_poison_evicts_cached_entry_and_blocks_future_lookup() {
    let sentinel =
        std::ptr::NonNull::new(0x10 as *mut std::ffi::c_void).expect("non-null sentinel address");
    let key = super::CachedBackendKey {
        device: super::CachedBackendDeviceKey::Metal,
    };
    let (_, inserted_lifetime) =
        super::GgmlBackendGuard::cached_backend_insert(key.clone(), sentinel);
    let (_, _, looked_up_lifetime) = super::GgmlBackendGuard::cached_backend_lookup(&key)
        .expect("precondition: cache must contain the seeded entry before poisoning");
    assert!(
        std::rc::Rc::ptr_eq(&inserted_lifetime, &looked_up_lifetime),
        "cache lookups must retain the cache entry's native lifetime owner"
    );

    super::mark_backend_poisoned_sticky(sentinel);

    assert!(super::is_backend_poisoned(sentinel));
    assert!(
        super::GgmlBackendGuard::cached_backend_lookup(&key).is_none(),
        "a poisoned address must never be handed out again"
    );
}

#[test]
fn backend_cache_key_is_device_only_across_scopes() {
    let unscoped = super::CachedBackendKey::for_current_scope(super::CachedBackendDeviceKey::Metal);
    let first =
        crate::models::native_execution_services::NativeExecutionServices::for_local_process()
            .unwrap();
    let second =
        crate::models::native_execution_services::NativeExecutionServices::for_local_process()
            .unwrap();
    let first_key = {
        let _scope =
            crate::models::native_execution_services::install_native_execution_services(&first);
        super::CachedBackendKey::for_current_scope(super::CachedBackendDeviceKey::Metal)
    };
    let second_key = {
        let _scope =
            crate::models::native_execution_services::install_native_execution_services(&second);
        super::CachedBackendKey::for_current_scope(super::CachedBackendDeviceKey::Metal)
    };
    assert_eq!(unscoped, first_key);
    assert_eq!(first_key, second_key);
}

#[test]
fn cpu_backend_no_control_path_uses_original_compute() {
    // No control installed => production calls the original graph-compute
    // API and never publishes callback data.
    assert!(
        crate::ggml_runtime::thread_job_cancel_flag_data().is_null(),
        "no-control path must keep abort data null"
    );
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner");
    assert_eq!(
        runner
            .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
            .expect("callback-free compute"),
        vec![4.0, 6.0]
    );
    assert!(
        !crate::ggml_runtime::cancel_flag_requested_from_data(std::ptr::null_mut()),
        "null abort data must never request cancel"
    );
}

#[test]
fn abort_trampoline_reads_data_pointer_not_process_slot() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let flag_a = Arc::new(AtomicBool::new(false));
    let flag_b = Arc::new(AtomicBool::new(true));
    let data_a = Arc::as_ptr(&flag_a) as *mut std::ffi::c_void;
    let data_b = Arc::as_ptr(&flag_b) as *mut std::ffi::c_void;

    // SAFETY: trampoline only null-checks and loads the AtomicBool.
    let abort_a = unsafe { super::openasr_ggml_abort_trampoline(data_a) };
    let abort_b = unsafe { super::openasr_ggml_abort_trampoline(data_b) };
    let abort_null = unsafe { super::openasr_ggml_abort_trampoline(std::ptr::null_mut()) };
    assert!(!abort_a, "false flag must not abort");
    assert!(abort_b, "true flag must abort");
    assert!(!abort_null, "null data must not abort");

    flag_a.store(true, Ordering::SeqCst);
    let abort_a_after = unsafe { super::openasr_ggml_abort_trampoline(data_a) };
    assert!(abort_a_after, "updated flag must be visible wait-free");
    // B's pointer is independent -- already true; A becoming true does not
    // change how B is read (distinct heap atomics, no global slot).
    assert!(unsafe { super::openasr_ggml_abort_trampoline(data_b) });
}

struct AbortAfterPolls {
    polls: std::sync::atomic::AtomicUsize,
    abort_after: usize,
}

unsafe extern "C" fn abort_after_polls(data: *mut std::ffi::c_void) -> bool {
    // SAFETY: tests keep the probe alive for the synchronous FFI call.
    let probe = unsafe { &*(data as *const AbortAfterPolls) };
    probe
        .polls
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        + 1
        >= probe.abort_after
}

fn compute_add_chain_with_callback(
    config: GgmlCpuGraphConfig,
    node_count: usize,
    callback: ffi::GgmlAbortCallback,
    data: *mut std::ffi::c_void,
) -> (ffi::GgmlBackendGraphCancelCapability, i32, Option<f32>) {
    let mut runner = GgmlCpuGraphRunner::new(config).expect("graph runner");
    let mut builder = runner.start_graph();
    let input = builder.new_tensor_1d_f32(1, "input").expect("input");
    let increment = builder
        .new_tensor_1d_f32(1, "increment")
        .expect("increment");
    builder.set_input(input).expect("input flag");
    builder.set_input(increment).expect("increment flag");
    let mut output = input;
    for _ in 0..node_count {
        output = builder.add(output, increment).expect("add node");
    }
    builder.set_output(output).expect("output flag");
    builder
        .set_f32_slice(input, &[0.0], "input")
        .expect("input upload");
    builder
        .set_f32_slice(increment, &[1.0], "increment")
        .expect("increment upload");
    builder.ensure_backend_buffer().expect("backend allocation");
    let graph = builder
        .build_forward_graph(&[output])
        .expect("forward graph");
    let mut capability = ffi::GgmlBackendGraphCancelCapability::default();
    let status = unsafe {
        if let Some(scheduler) = builder.scheduler {
            ffi::ggml_backend_sched_graph_compute_with_abort(
                scheduler.as_ptr(),
                graph.as_ptr(),
                callback,
                data,
                &mut capability,
            )
        } else {
            ffi::ggml_backend_graph_compute_with_abort(
                builder.backend.as_ptr(),
                graph.as_ptr(),
                callback,
                data,
                &mut capability,
            )
        }
    };
    let output = if status == ffi::GGML_STATUS_SUCCESS {
        let mut value = 0.0_f32;
        unsafe {
            ffi::ggml_backend_tensor_get(
                output.raw.as_ptr(),
                (&mut value as *mut f32).cast(),
                0,
                std::mem::size_of::<f32>(),
            );
        }
        Some(value)
    } else {
        None
    };
    (capability, status, output)
}

#[test]
fn graph_compute_with_cancel_flag_false_stays_finite() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    // Armed cancel=false must still produce correct finite graph outputs.
    // This is the production server path under an installed control that has
    // not been canceled; regressions here surface as non-finite logits.
    let flag = Arc::new(AtomicBool::new(false));
    let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&flag)));
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let output = runner
        .compute_add_f32(&[1.0, 2.5, -3.0, 8.0], &[4.0, -0.5, 7.0, 1.25])
        .expect("cancel=false graph must compute successfully");
    assert_eq!(output, vec![5.0, 2.0, 4.0, 9.25]);
    assert!(
        output.iter().all(|v| v.is_finite()),
        "cancel=false must keep outputs finite"
    );
    assert!(
        !flag.load(Ordering::SeqCst),
        "compute must not flip the cancel flag"
    );
    assert!(crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&flag, previous));
}

#[test]
fn cpu_compute_scoped_cancel_reports_native_mode() {
    let probe = AbortAfterPolls {
        polls: std::sync::atomic::AtomicUsize::new(0),
        abort_after: usize::MAX,
    };
    let (capability, status, output) = compute_add_chain_with_callback(
        GgmlCpuGraphConfig::conservative_default(),
        4,
        Some(abort_after_polls),
        (&probe as *const AbortAfterPolls).cast_mut().cast(),
    );
    assert_eq!(capability.mechanism, ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE);
    assert_eq!(
        capability.observation_granularity,
        ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
    );
    assert_eq!(status, ffi::GGML_STATUS_SUCCESS);
    assert_eq!(output, Some(4.0));
}

#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan"))]
#[test]
fn gpu_compute_scoped_cancel_reports_native_mode_and_reuses_backend() {
    use std::sync::atomic::Ordering;

    let config = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Gpu,
        use_scheduler: false,
        ..GgmlCpuGraphConfig::default()
    };
    let cancel_probe = AbortAfterPolls {
        polls: std::sync::atomic::AtomicUsize::new(0),
        // The shared precheck owns poll 1. Poll 2 must happen inside the
        // native backend adapter after its compute-scoped callback has
        // been installed.
        abort_after: 2,
    };
    let (capability, status, output) = compute_add_chain_with_callback(
        config,
        96,
        Some(abort_after_polls),
        (&cancel_probe as *const AbortAfterPolls).cast_mut().cast(),
    );
    assert_eq!(capability.mechanism, ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE);
    assert_eq!(
        capability.observation_granularity,
        ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
    );
    assert_eq!(status, ffi::GGML_STATUS_ABORTED);
    assert_eq!(output, None);
    assert_eq!(cancel_probe.polls.load(Ordering::SeqCst), 2);

    let reuse_probe = AbortAfterPolls {
        polls: std::sync::atomic::AtomicUsize::new(0),
        abort_after: usize::MAX,
    };
    let (capability, status, output) = compute_add_chain_with_callback(
        config,
        96,
        Some(abort_after_polls),
        (&reuse_probe as *const AbortAfterPolls).cast_mut().cast(),
    );
    assert_eq!(capability.mechanism, ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE);
    assert_eq!(
        capability.observation_granularity,
        ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
    );
    assert_eq!(status, ffi::GGML_STATUS_SUCCESS);
    assert_eq!(output, Some(96.0));
}

#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan"))]
#[test]
fn gpu_native_cancel_stops_during_graph_submission_and_reuses_backend() {
    use std::sync::atomic::Ordering;

    let config = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Gpu,
        use_scheduler: false,
        ..GgmlCpuGraphConfig::default()
    };
    let cancel_probe = AbortAfterPolls {
        polls: std::sync::atomic::AtomicUsize::new(0),
        // The public precheck and backend-entry checks consume fewer than
        // eight polls. CUDA/HIP and Vulkan must therefore keep polling at
        // safe per-node submission boundaries to observe this request.
        abort_after: 8,
    };
    let (capability, status, output) = compute_add_chain_with_callback(
        config,
        96,
        Some(abort_after_polls),
        (&cancel_probe as *const AbortAfterPolls).cast_mut().cast(),
    );
    assert_eq!(capability.mechanism, ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE);
    assert_eq!(
        capability.observation_granularity,
        ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
    );
    assert_eq!(status, ffi::GGML_STATUS_ABORTED);
    assert_eq!(output, None);
    assert_eq!(cancel_probe.polls.load(Ordering::SeqCst), 8);

    let reuse_probe = AbortAfterPolls {
        polls: std::sync::atomic::AtomicUsize::new(0),
        abort_after: usize::MAX,
    };
    let (capability, status, output) = compute_add_chain_with_callback(
        config,
        96,
        Some(abort_after_polls),
        (&reuse_probe as *const AbortAfterPolls).cast_mut().cast(),
    );
    assert_eq!(capability.mechanism, ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE);
    assert_eq!(
        capability.observation_granularity,
        ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
    );
    assert_eq!(status, ffi::GGML_STATUS_SUCCESS);
    assert_eq!(output, Some(96.0));
}

#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan"))]
#[test]
fn gpu_native_cancel_false_preserves_direct_and_scheduler_graphs() {
    for use_scheduler in [false, true] {
        let probe = AbortAfterPolls {
            polls: std::sync::atomic::AtomicUsize::new(0),
            abort_after: usize::MAX,
        };
        let (capability, status, output) = compute_add_chain_with_callback(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Gpu,
                use_scheduler,
                ..GgmlCpuGraphConfig::default()
            },
            96,
            Some(abort_after_polls),
            (&probe as *const AbortAfterPolls).cast_mut().cast(),
        );
        assert_eq!(capability.mechanism, ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE);
        assert_eq!(
            capability.observation_granularity,
            ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
        );
        assert_eq!(status, ffi::GGML_STATUS_SUCCESS);
        assert_eq!(output, Some(96.0));
    }
}

#[test]
fn native_abort_can_commit_a_side_effect_before_poisoning_the_session() {
    use std::sync::atomic::Ordering;

    let config = GgmlCpuGraphConfig::conservative_default();
    let mut runner = GgmlCpuGraphRunner::new(config).expect("cpu graph runner");
    let mut session = runner
        .start_persistent_graph_session(config.context_bytes)
        .expect("persistent session");
    let (target, graph_ptr, backend) = {
        let graph = session.builder();
        let source = graph.new_tensor_1d_f32(1, "source").expect("source");
        let target = graph.new_tensor_1d_f32(1, "target").expect("target");
        let increment = graph.new_tensor_1d_f32(1, "increment").expect("increment");
        graph.set_input(source).expect("source input");
        graph.set_input(increment).expect("increment input");
        let write = graph.cpy(source, target).expect("side-effect copy");
        graph.add_side_effect_root(write).expect("side-effect root");
        let mut output = increment;
        for _ in 0..8 {
            output = graph.add(output, increment).expect("add node");
        }
        graph.set_output(output).expect("output root");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("prepare graph");
        graph
            .set_f32_slice(source, &[7.0], "source")
            .expect("source upload");
        graph
            .set_f32_slice(target, &[0.0], "target")
            .expect("target upload");
        graph
            .set_f32_slice(increment, &[1.0], "increment")
            .expect("increment upload");
        (
            target,
            graph.prepared_graph.expect("prepared graph"),
            graph.backend,
        )
    };

    // Shared precheck is poll 1. CPU executes the first graph node (the
    // side-effect copy), then its native per-node callback observes poll 2
    // and aborts before the remaining independent add chain completes.
    let probe = AbortAfterPolls {
        polls: std::sync::atomic::AtomicUsize::new(0),
        abort_after: 2,
    };
    let mut capability = ffi::GgmlBackendGraphCancelCapability::default();
    let status = unsafe {
        ffi::ggml_backend_graph_compute_with_abort(
            backend.as_ptr(),
            graph_ptr.as_ptr(),
            Some(abort_after_polls),
            (&probe as *const AbortAfterPolls).cast_mut().cast(),
            &mut capability,
        )
    };
    assert_eq!(capability.mechanism, ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE);
    assert_eq!(
        capability.observation_granularity,
        ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
    );
    assert_eq!(status, ffi::GGML_STATUS_ABORTED);
    assert_eq!(probe.polls.load(Ordering::SeqCst), 2);
    assert!(matches!(
        session.builder().finish_compute_result(Ok(status)),
        Err(GgmlCpuGraphError::Aborted)
    ));
    assert!(session.is_poisoned());

    let mut committed = 0.0_f32;
    unsafe {
        ffi::ggml_backend_tensor_get(
            target.raw.as_ptr(),
            (&mut committed as *mut f32).cast(),
            0,
            std::mem::size_of::<f32>(),
        );
    }
    assert_eq!(
        committed, 7.0,
        "the first side effect committed before abort"
    );
}

#[test]
fn graph_compute_with_cancel_flag_true_returns_aborted() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    // Sticky cancel=true must surface as typed Aborted, not a silent
    // SUCCESS with garbage tensors and not a bare ComputeFailed.
    let flag = Arc::new(AtomicBool::new(true));
    let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&flag)));
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let err = runner
        .compute_add_f32(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
        .expect_err("cancel=true must fail closed");
    assert!(
        matches!(err, GgmlCpuGraphError::Aborted),
        "cancel=true must map to Aborted, got {err:?}"
    );
    assert!(crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&flag, previous));
}

#[test]
fn scheduler_graph_compute_with_cancel_flag_true_returns_aborted() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let flag = Arc::new(AtomicBool::new(true));
    let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&flag)));
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
        use_scheduler: true,
        ..GgmlCpuGraphConfig::conservative_default()
    })
    .expect("scheduler graph runner should initialize");
    let err = runner
        .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
        .expect_err("scheduler cancel=true must fail closed");
    assert!(matches!(err, GgmlCpuGraphError::Aborted), "got {err:?}");
    assert!(crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&flag, previous));
}

#[test]
fn aborted_persistent_graph_is_poisoned_until_owner_rebuilds_it() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let config = GgmlCpuGraphConfig::conservative_default();
    let mut runner = GgmlCpuGraphRunner::new(config).expect("cpu graph runner");
    let mut session = runner
        .start_persistent_graph_session(config.context_bytes)
        .expect("persistent session");
    let (input, output) = {
        let graph = session.builder();
        let input = graph
            .new_tensor_1d_f32(1, "persistent_input")
            .expect("input");
        let one = graph.new_tensor_1d_f32(1, "persistent_one").expect("one");
        graph.set_input(input).expect("input flag");
        graph.set_input(one).expect("one flag");
        let output = graph.add(input, one).expect("add");
        graph.set_output(output).expect("output flag");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("prepare graph");
        graph
            .set_f32_slice(input, &[2.0], "persistent_input")
            .expect("input upload");
        graph
            .set_f32_slice(one, &[1.0], "persistent_one")
            .expect("one upload");
        (input, output)
    };

    let canceled = Arc::new(AtomicBool::new(true));
    let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&canceled)));
    let error = session
        .builder()
        .compute_output_f32(output, 1)
        .expect_err("cancel must abort persistent compute");
    assert!(matches!(error, GgmlCpuGraphError::Aborted));
    assert!(session.is_poisoned());
    assert!(crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&canceled, previous));

    // The old graph cannot accept another input or silently execute with
    // potentially partial resident state after cancellation.
    assert!(matches!(
        session
            .builder()
            .set_f32_slice(input, &[3.0], "persistent_input"),
        Err(GgmlCpuGraphError::GraphSessionPoisoned)
    ));
    assert!(matches!(
        session.builder().compute_output_f32(output, 1),
        Err(GgmlCpuGraphError::GraphSessionPoisoned)
    ));

    // Dropping the poisoned session and rebuilding is the reset contract;
    // the backend handle itself remains reusable and computes normally.
    drop(session);
    let mut rebuilt = runner
        .start_persistent_graph_session(config.context_bytes)
        .expect("rebuilt persistent session");
    let rebuilt_output = {
        let graph = rebuilt.builder();
        let lhs = graph.new_tensor_1d_f32(1, "rebuilt_lhs").expect("lhs");
        let rhs = graph.new_tensor_1d_f32(1, "rebuilt_rhs").expect("rhs");
        graph.set_input(lhs).expect("lhs flag");
        graph.set_input(rhs).expect("rhs flag");
        let output = graph.add(lhs, rhs).expect("add");
        graph.set_output(output).expect("output flag");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("prepare rebuilt graph");
        graph
            .set_f32_slice(lhs, &[2.0], "rebuilt_lhs")
            .expect("lhs upload");
        graph
            .set_f32_slice(rhs, &[3.0], "rebuilt_rhs")
            .expect("rhs upload");
        graph
            .compute_output_f32(output, 1)
            .expect("rebuilt compute")
    };
    assert_eq!(rebuilt_output, vec![5.0]);
}

#[test]
fn cancellation_contract_error_also_poisons_persistent_graph() {
    let config = GgmlCpuGraphConfig::conservative_default();
    let mut runner = GgmlCpuGraphRunner::new(config).expect("cpu graph runner");
    let mut session = runner
        .start_persistent_graph_session(config.context_bytes)
        .expect("persistent session");
    let error = session
        .builder()
        .finish_compute_result(Err(GgmlCpuGraphError::GraphCancellationContractFailed {
            mechanism: 99,
            observation_granularity: 98,
        }))
        .expect_err("compute helper errors must poison persistent state");
    assert!(matches!(
        error,
        GgmlCpuGraphError::GraphCancellationContractFailed {
            mechanism: 99,
            observation_granularity: 98
        }
    ));
    assert!(session.is_poisoned());
}

#[test]
fn cancellation_capability_validation_is_orthogonal_and_path_sensitive() {
    for capability in [
        ffi::GgmlBackendGraphCancelCapability {
            mechanism: ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE,
            observation_granularity:
                ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT,
        },
        ffi::GgmlBackendGraphCancelCapability {
            mechanism: ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE,
            observation_granularity: ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_GRAPH_COMPLETION,
        },
        ffi::GgmlBackendGraphCancelCapability {
            mechanism: ffi::GGML_BACKEND_GRAPH_CANCEL_SEGMENTED,
            observation_granularity: ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_GRAPH_COMPLETION,
        },
    ] {
        validate_graph_cancel_capability(ffi::GGML_STATUS_SUCCESS, capability)
            .expect("valid executed path capability");
    }

    validate_graph_cancel_capability(
        ffi::GGML_STATUS_ABORTED,
        ffi::GgmlBackendGraphCancelCapability::default(),
    )
    .expect("pre-submission cancellation runs no backend mechanism");

    for capability in [
        ffi::GgmlBackendGraphCancelCapability::default(),
        ffi::GgmlBackendGraphCancelCapability {
            mechanism: ffi::GGML_BACKEND_GRAPH_CANCEL_DISABLED,
            observation_granularity: ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_GRAPH_COMPLETION,
        },
        ffi::GgmlBackendGraphCancelCapability {
            mechanism: ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE,
            observation_granularity: ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_NONE,
        },
    ] {
        assert!(validate_graph_cancel_capability(ffi::GGML_STATUS_SUCCESS, capability).is_err());
    }
}

#[test]
fn parallel_graph_jobs_keep_cancel_isolated() {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Barrier};

    let barrier = Arc::new(Barrier::new(3));
    let run = |canceled: bool, barrier: Arc<Barrier>| {
        std::thread::spawn(move || {
            let flag = Arc::new(AtomicBool::new(canceled));
            let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&flag)));
            // Release every participant even when backend initialization fails.
            // Otherwise a useful initialization error leaves the test hung.
            let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default());
            barrier.wait();
            let mut runner = runner.expect("cpu graph runner");
            let result = runner.compute_add_f32(&[1.0, 2.0], &[3.0, 4.0]);
            assert!(crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&flag, previous));
            result
        })
    };
    let job_a = run(false, Arc::clone(&barrier));
    let job_b = run(true, Arc::clone(&barrier));
    barrier.wait();
    assert_eq!(
        job_a.join().expect("job A").expect("job A success"),
        vec![4.0, 6.0]
    );
    assert!(matches!(
        job_b.join().expect("job B"),
        Err(GgmlCpuGraphError::Aborted)
    ));
}

#[cfg(target_os = "macos")]
#[test]
fn metal_graph_compute_with_cancel_flag_true_returns_aborted() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let flag = Arc::new(AtomicBool::new(true));
    let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&flag)));
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Metal,
        use_scheduler: false,
        ..GgmlCpuGraphConfig::default()
    })
    .expect("metal graph runner should initialize");
    let err = runner
        .compute_add_f32(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
        .expect_err("cancel=true must abort Metal graph compute");
    assert!(
        matches!(err, GgmlCpuGraphError::Aborted),
        "Metal cancel=true must map to Aborted, got {err:?}"
    );
    assert!(crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&flag, previous));
}

#[cfg(target_os = "macos")]
#[test]
fn metal_cancel_flips_at_a_mid_graph_checkpoint() {
    use std::sync::atomic::Ordering;

    let probe = AbortAfterPolls {
        polls: std::sync::atomic::AtomicUsize::new(0),
        abort_after: 2,
    };
    let (capability, status, output) = compute_add_chain_with_callback(
        GgmlCpuGraphConfig {
            backend: GgmlCpuGraphBackend::Metal,
            use_scheduler: false,
            ..GgmlCpuGraphConfig::default()
        },
        96,
        Some(abort_after_polls),
        (&probe as *const AbortAfterPolls).cast_mut().cast(),
    );
    assert_eq!(capability.mechanism, ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE);
    assert_eq!(
        capability.observation_granularity,
        ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
    );
    assert_eq!(status, ffi::GGML_STATUS_ABORTED);
    assert_eq!(output, None);
    assert_eq!(probe.polls.load(Ordering::SeqCst), 2);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_scheduler_cancel_before_backend_entry_reports_no_backend_mechanism() {
    use std::sync::atomic::Ordering;

    let probe = AbortAfterPolls {
        polls: std::sync::atomic::AtomicUsize::new(0),
        // The public precheck, post-allocation check, split-entry check,
        // and pre-submit check own the first four polls for this one-split
        // graph. Abort on that last scheduler-owned boundary so the Metal
        // backend is never entered and the actual path is DISABLED/NONE.
        abort_after: 4,
    };
    let (capability, status, output) = compute_add_chain_with_callback(
        GgmlCpuGraphConfig {
            backend: GgmlCpuGraphBackend::Metal,
            use_scheduler: true,
            ..GgmlCpuGraphConfig::default()
        },
        96,
        Some(abort_after_polls),
        (&probe as *const AbortAfterPolls).cast_mut().cast(),
    );
    assert_eq!(
        capability.mechanism,
        ffi::GGML_BACKEND_GRAPH_CANCEL_DISABLED
    );
    assert_eq!(
        capability.observation_granularity,
        ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_NONE
    );
    assert_eq!(status, ffi::GGML_STATUS_ABORTED);
    assert_eq!(output, None);
    assert_eq!(probe.polls.load(Ordering::SeqCst), 4);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_native_cancel_false_completes_the_graph() {
    let probe = AbortAfterPolls {
        polls: std::sync::atomic::AtomicUsize::new(0),
        abort_after: usize::MAX,
    };
    for use_scheduler in [false, true] {
        let (capability, status, output) = compute_add_chain_with_callback(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Metal,
                use_scheduler,
                ..GgmlCpuGraphConfig::default()
            },
            96,
            Some(abort_after_polls),
            (&probe as *const AbortAfterPolls).cast_mut().cast(),
        );
        assert_eq!(capability.mechanism, ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE);
        assert_eq!(
            capability.observation_granularity,
            ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
        );
        assert_eq!(status, ffi::GGML_STATUS_SUCCESS);
        assert_eq!(output, Some(96.0));
    }
}

#[cfg(target_os = "macos")]
#[test]
fn cached_metal_backend_clears_cancel_between_jobs() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let services = crate::models::native_execution_services::test_native_execution_services();
    let _scope = crate::models::native_execution_services::install_native_execution_services(
        services.as_ref(),
    );
    let config = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Metal,
        use_scheduler: false,
        ..GgmlCpuGraphConfig::default()
    };
    let canceled = Arc::new(AtomicBool::new(true));
    let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&canceled)));
    let mut first = GgmlCpuGraphRunner::new(config).expect("first Metal runner");
    let cached_backend = first.backend.raw;
    assert!(matches!(
        first.compute_add_f32(&[1.0], &[2.0]),
        Err(GgmlCpuGraphError::Aborted)
    ));
    assert!(crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&canceled, previous));

    let mut second = GgmlCpuGraphRunner::new(config).expect("second Metal runner");
    assert_eq!(
        second.backend.raw, cached_backend,
        "Metal backend must be reused"
    );
    assert_eq!(
        second
            .compute_add_f32(&[3.0], &[4.0])
            .expect("next job must not inherit sticky cancel"),
        vec![7.0]
    );
}

#[test]
#[ignore = "manual probe: prints runtime backend resolution pieces on this host"]
fn probe_runtime_backend_resolution() {
    let best = std::ptr::NonNull::new(unsafe { ffi::ggml_backend_init_best() });
    let best_name = best.map(|raw| {
        let name = super::backend_name(raw);
        unsafe { ffi::ggml_backend_free(raw.as_ptr()) };
        name
    });
    eprintln!("probe: ggml_backend_init_best name={best_name:?}");
    let devices = crate::ggml_runtime::ggml_available_devices()
        .into_iter()
        .map(|device| (device.name.clone(), device.kind))
        .collect::<Vec<_>>();
    eprintln!("probe: ggml_available_devices={devices:?}");
    eprintln!(
        "probe: runtime_gpu_is_available={}",
        runtime_gpu_is_available()
    );
    eprintln!(
        "probe: request_backend_override={:?}",
        super::request_backend_override()
    );
    eprintln!(
        "probe: OPENASR_GGML_BACKEND={:?}",
        std::env::var(GgmlCpuGraphConfig::BACKEND_ENV).ok()
    );
    eprintln!(
        "probe: resolve_runtime_backend={:?}",
        GgmlCpuGraphConfig::resolve_runtime_backend()
    );
}

// Regression coverage for the GPU-probe caching bug: a transient probe
// failure under host load must never calcify into a permanent "no GPU"
// verdict, and a confirmed negative must not be re-probed on every call.
// These construct a fresh `GpuProbeCache` per test (rather than driving
// the real process-global `GPU_PROBE_CACHE` through `runtime_gpu_is_available`)
// so they never touch live ggml FFI/hardware state and stay deterministic
// regardless of the host's actual GPU.
mod gpu_probe_cache {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    #[test]
    fn a_panicking_probe_is_not_cached_and_the_next_call_reprobes_cleanly() {
        let cache = GpuProbeCache::new();
        let call_count = AtomicUsize::new(0);

        // First attempt: the probe panics (simulating whatever transient
        // failure mode a real overloaded host hits -- a dlopen failing, a
        // GPU device momentarily refusing to initialize, etc). This must
        // not be cached as "no GPU".
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {})); // silence expected panic noise
        let first = cache.get_or_probe(|| {
            call_count.fetch_add(1, Ordering::SeqCst);
            panic!("simulated transient probe failure");
        });
        std::panic::set_hook(previous_hook);
        assert!(
            !first,
            "a failed probe must report unavailable, not crash the caller"
        );
        assert_eq!(call_count.load(Ordering::SeqCst), 1);

        // Second attempt: the probe now succeeds and finds a GPU. Because
        // the first (failed) attempt must not have been cached, this call
        // has to actually invoke the probe again rather than reusing a
        // stale cached `false`.
        let second = cache.get_or_probe(|| {
            call_count.fetch_add(1, Ordering::SeqCst);
            true
        });
        assert!(
            second,
            "a GPU must become visible on the very next call after a failed probe, \
             proving the failure was not cached"
        );
        assert_eq!(
            call_count.load(Ordering::SeqCst),
            2,
            "the second call must have re-run the probe, not reused a cached failure"
        );
    }

    #[test]
    fn a_confirmed_negative_is_cached_and_not_reprobed_within_the_ttl() {
        let cache = GpuProbeCache::new();
        let call_count = AtomicUsize::new(0);
        let probe = || {
            call_count.fetch_add(1, Ordering::SeqCst);
            false
        };

        assert!(!cache.get_or_probe(probe));
        assert!(!cache.get_or_probe(probe));
        assert!(!cache.get_or_probe(probe));

        assert_eq!(
            call_count.load(Ordering::SeqCst),
            1,
            "a confirmed 'no GPU' must be cached and not re-probed on every call"
        );
    }

    #[test]
    fn a_confirmed_negative_is_reprobed_once_the_ttl_has_elapsed() {
        let cache = GpuProbeCache::new();
        // Seed the cache directly with a `NotDetected` result whose
        // `checked_at` is already older than the negative TTL, rather
        // than sleeping in the test -- exercises the exact same
        // "stale negative" branch `get_or_probe` checks without making
        // this test slow or flaky.
        *cache.state.lock().unwrap() = Some(GpuProbeState {
            outcome: GpuProbeOutcome::NotDetected,
            checked_at: Instant::now() - GPU_PROBE_NEGATIVE_TTL - Duration::from_secs(1),
        });

        let call_count = AtomicUsize::new(0);
        let detected = cache.get_or_probe(|| {
            call_count.fetch_add(1, Ordering::SeqCst);
            true
        });

        assert!(
            detected,
            "an expired negative result must trigger a fresh probe"
        );
        assert_eq!(call_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_confirmed_positive_is_never_reprobed() {
        let cache = GpuProbeCache::new();
        let call_count = AtomicUsize::new(0);
        let probe = || {
            call_count.fetch_add(1, Ordering::SeqCst);
            true
        };

        assert!(cache.get_or_probe(probe));
        // Even artificially aging the cached entry well past the negative
        // TTL must not trigger a re-probe: a confirmed `Detected` result
        // has no expiry (see `GPU_PROBE_NEGATIVE_TTL`'s doc comment).
        {
            let mut guard = cache.state.lock().unwrap();
            if let Some(state) = guard.as_mut() {
                state.checked_at = Instant::now() - GPU_PROBE_NEGATIVE_TTL * 100;
            }
        }
        assert!(cache.get_or_probe(probe));

        assert_eq!(
            call_count.load(Ordering::SeqCst),
            1,
            "a confirmed GPU detection must never be re-probed, regardless of age"
        );
    }

    #[test]
    fn every_completed_probe_outcome_produces_a_non_empty_log_line() {
        // These are the exact message-building helpers `get_or_probe` feeds
        // to `stage_timing::log_event` -- asserting on their content is
        // this crate's established way of testing a log line's existence
        // (see `stage_timing::tests::log_event_and_log_stage_do_not_panic`)
        // without capturing process stderr.
        let detected_message = gpu_probe_log_message(GpuProbeOutcome::Detected);
        assert!(detected_message.contains("result=detected"));
        assert!(detected_message.contains("permanent"));

        let not_detected_message = gpu_probe_log_message(GpuProbeOutcome::NotDetected);
        assert!(not_detected_message.contains("result=not_detected"));
        assert!(not_detected_message.contains("ttl_30s"));

        let failed_message = gpu_probe_failed_log_message();
        assert!(failed_message.contains("result=probe_failed"));
    }
}

#[test]
fn resolve_family_runtime_backend_gates_auto_but_never_explicit() {
    use super::{RequestBackendPreference, install_request_backend_override};

    // No per-request preference installed (Auto): a family that declares
    // `AutoGpuPolicy::Never` must stay pinned to CPU...
    assert_eq!(
        GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::Never),
        GgmlCpuGraphBackend::Cpu
    );
    // ...while a family that allows Auto to pick any GPU backend just
    // gets whatever the generic resolver would have picked anyway.
    assert_eq!(
        GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::AllBackends),
        GgmlCpuGraphConfig::resolve_runtime_backend()
    );

    // An explicit CpuOnly preference is honored regardless of the gate.
    {
        let _guard = install_request_backend_override(Some(RequestBackendPreference::CpuOnly));
        assert_eq!(
            GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::Never),
            GgmlCpuGraphBackend::Cpu
        );
        assert_eq!(
            GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::AllBackends),
            GgmlCpuGraphBackend::Cpu
        );
    }

    // An explicit Accelerated preference always wins, even for a family
    // whose Auto default is gated to CPU -- the gate can only ever pin
    // Auto, never override an explicit per-request choice.
    {
        let _guard = install_request_backend_override(Some(RequestBackendPreference::Accelerated));
        let expected = GgmlCpuGraphConfig::resolve_runtime_backend();
        assert!(expected.is_gpu_class());
        assert_eq!(
            GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::Never),
            expected
        );
        assert_eq!(
            GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::AllBackends),
            expected
        );
    }
}

#[test]
fn serial_cpu_seq2seq_preserves_selection_and_requires_every_reuse_proof() {
    use super::{
        GgmlDecodeLogitsConsumers, GgmlDecodeReuseMode, GgmlLaneEvidence::Unknown,
        GgmlLaneReuseEvidence, RequestBackendPreference, ResolvedFamilyRuntimeInput,
    };
    let cpu = ResolvedFamilyRuntimeInput::resolve(
        Some(RequestBackendPreference::CpuOnly),
        AutoGpuPolicy::AllBackends,
    );
    for plan in [
        cpu,
        cpu.with_logits_consumers(GgmlDecodeLogitsConsumers::none().with_suppression(true)),
    ] {
        let serial = plan.for_serial_cpu_seq2seq();
        assert_eq!(plan.reuse_mode(), GgmlDecodeReuseMode::FreshGraph);
        assert_eq!(serial.reuse_mode(), GgmlDecodeReuseMode::ReusableGraph);
        assert_eq!(serial.output_plan(), plan.output_plan());
        assert_eq!(serial.output_contract(), plan.output_contract());
    }
    let proof = cpu.for_serial_cpu_seq2seq().decode_evidence.reuse;
    for incomplete in [
        GgmlLaneReuseEvidence {
            persistent_input_refresh: Unknown,
            ..proof
        },
        GgmlLaneReuseEvidence {
            persistent_output_refresh: Unknown,
            ..proof
        },
        GgmlLaneReuseEvidence {
            reusable_kv_graph: Unknown,
            ..proof
        },
        GgmlLaneReuseEvidence {
            scheduler_compatibility: Unknown,
            ..proof
        },
        GgmlLaneReuseEvidence {
            capture_compatibility: Unknown,
            ..proof
        },
    ] {
        assert_eq!(incomplete.mode(), GgmlDecodeReuseMode::FreshGraph);
    }
}

#[test]
fn decode_output_planner_is_explicit_and_fail_closed() {
    use super::{
        GgmlDecodeOutputContract, GgmlDecodeOutputPlan, GgmlLaneDecodeEvidence, plan_decode_output,
    };

    let native = GgmlLaneDecodeEvidence::validated_native_first_max_token();
    let unknown = GgmlLaneDecodeEvidence::unknown();
    let first_oracle_only = GgmlLaneDecodeEvidence::validated_generic_first_max_only();
    let last_oracle_only = GgmlLaneDecodeEvidence::validated_generic_last_max_only();
    let cases = [
        (
            "full logits stays full logits",
            GgmlDecodeOutputContract::FullLogits,
            native,
            GgmlDecodeOutputPlan::FullLogits,
        ),
        (
            "score-vector host oracle stays complete scores",
            GgmlDecodeOutputContract::CompleteScores,
            native,
            GgmlDecodeOutputPlan::CompleteScores,
        ),
        (
            "native first max uses its named capability",
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
            native,
            GgmlDecodeOutputPlan::NativeFirstMaxToken,
        ),
        (
            "first-max token falls back to full logits",
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
            first_oracle_only,
            GgmlDecodeOutputPlan::FullLogits,
        ),
        (
            "last-max oracle alone falls back to full logits",
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
            last_oracle_only,
            GgmlDecodeOutputPlan::FullLogits,
        ),
        (
            "unknown evidence falls back to full logits",
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
            unknown,
            GgmlDecodeOutputPlan::FullLogits,
        ),
    ];

    for (name, requirement, evidence, expected) in cases {
        assert_eq!(
            plan_decode_output(
                requirement,
                evidence,
                super::GgmlDecodeLogitsConsumers::none()
            ),
            expected,
            "planner case: {name}"
        );
    }
    assert_eq!(
        native.reuse,
        super::GgmlLaneReuseEvidence {
            persistent_input_refresh: super::GgmlLaneEvidence::Validated,
            persistent_output_refresh: super::GgmlLaneEvidence::Validated,
            reusable_kv_graph: super::GgmlLaneEvidence::Validated,
            scheduler_compatibility: super::GgmlLaneEvidence::Validated,
            capture_compatibility: super::GgmlLaneEvidence::Validated,
        }
    );

    let phrase_bias = super::GgmlDecodeLogitsConsumers::none().with_phrase_bias(true);
    assert_eq!(
        plan_decode_output(
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
            native,
            phrase_bias,
        ),
        GgmlDecodeOutputPlan::FullLogits
    );
    assert_eq!(
        plan_decode_output(
            GgmlDecodeOutputContract::CompleteScores,
            native,
            super::GgmlDecodeLogitsConsumers::none().with_timestamps(true),
        ),
        GgmlDecodeOutputPlan::CompleteScores
    );
    for consumers in [
        super::GgmlDecodeLogitsConsumers::none().with_suppression(true),
        super::GgmlDecodeLogitsConsumers::none().with_debug_logits(true),
        super::GgmlDecodeLogitsConsumers::none().with_host_visible(true),
    ] {
        assert_eq!(
            plan_decode_output(
                GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
                native,
                consumers,
            ),
            GgmlDecodeOutputPlan::FullLogits
        );
    }
}

#[test]
fn resolved_family_runtime_output_plan_never_uses_provider_name_as_capability() {
    use super::{
        GgmlDecodeOutputContract, GgmlDecodeOutputPlan, RequestBackendPreference,
        ResolvedFamilyRuntimeInput,
    };
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, ResolvedExecutionRoute, RouteDeviceKind,
    };

    let exact = |provider| {
        RequestBackendPreference::Exact(ResolvedExecutionRoute {
            provider,
            stable_id: format!("{}0", provider.as_str()),
            registry_ordinal: 0,
            kind: RouteDeviceKind::Accelerated,
            addressability: DeviceAddressability::NotExactlyAddressable {
                reason: "provider-name capability fixture",
            },
        })
    };

    for provider in [
        ExecutionProvider::Cuda,
        ExecutionProvider::Hip,
        ExecutionProvider::Vulkan,
        ExecutionProvider::Metal,
        ExecutionProvider::Unknown,
    ] {
        let resolved = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
            Some(exact(provider)),
            super::AutoGpuPolicy::AllBackends,
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
        );
        assert_eq!(
            resolved.output_plan(),
            GgmlDecodeOutputPlan::FullLogits,
            "provider name must not authorize native compact output: {provider:?}"
        );
    }

    assert_eq!(
        ResolvedFamilyRuntimeInput::resolve(
            Some(exact(ExecutionProvider::Cuda)),
            super::AutoGpuPolicy::AllBackends,
        )
        .output_plan(),
        GgmlDecodeOutputPlan::FullLogits
    );

    let score_vector = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
        Some(exact(ExecutionProvider::Cuda)),
        super::AutoGpuPolicy::AllBackends,
        GgmlDecodeOutputContract::CompleteScores,
    );
    assert_eq!(
        score_vector.output_plan(),
        GgmlDecodeOutputPlan::CompleteScores
    );

    let cpu = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
        Some(RequestBackendPreference::CpuOnly),
        super::AutoGpuPolicy::AllBackends,
        GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
    );
    assert_eq!(cpu.backend(), super::GgmlCpuGraphBackend::Cpu);
    assert_eq!(cpu.output_plan(), GgmlDecodeOutputPlan::NativeFirstMaxToken);
    assert_eq!(cpu.reuse_mode(), super::GgmlDecodeReuseMode::FreshGraph);
}

#[test]
fn shipped_planner_cpu_supports_op_selects_native_first_max() {
    use super::{
        GgmlDecodeOutputContract, GgmlDecodeOutputPlan, RequestBackendPreference,
        ResolvedFamilyRuntimeInput, native_argmax_first_op_supported_for_name,
        native_first_max_compact_is_proven,
    };
    use crate::ggml_runtime::{GgmlBackendKind, ggml_available_devices};

    let cpu_device = ggml_available_devices()
        .into_iter()
        .find(|device| device.kind == GgmlBackendKind::Cpu)
        .expect("CPU device");
    assert!(
        cpu_device.supports_argmax_first(),
        "CPU must declare GGML_OP_ARGMAX_FIRST"
    );
    assert!(native_argmax_first_op_supported_for_name(
        GgmlCpuGraphBackend::Cpu,
        &cpu_device.name,
    ));
    assert!(native_first_max_compact_is_proven(
        GgmlCpuGraphBackend::Cpu,
        crate::device::execution_route::ExecutionProvider::Cpu,
        false,
    ));

    let cpu = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
        Some(RequestBackendPreference::CpuOnly),
        super::AutoGpuPolicy::AllBackends,
        GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
    );
    assert_eq!(cpu.backend(), GgmlCpuGraphBackend::Cpu);
    assert_eq!(cpu.output_plan(), GgmlDecodeOutputPlan::NativeFirstMaxToken);
}

#[test]
fn shipped_planner_metal_requires_live_argmax_first_and_serial_opt_in() {
    use super::{
        GgmlDecodeLogitsConsumers, GgmlDecodeOutputContract, GgmlDecodeOutputPlan,
        RequestBackendPreference, ResolvedFamilyRuntimeInput,
    };
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, ResolvedExecutionRoute, RouteDeviceKind,
    };
    use crate::ggml_runtime::ggml_available_devices;

    let resolve = |stable_id: String, allow, consumers| {
        ResolvedFamilyRuntimeInput::resolve_decode(
            Some(RequestBackendPreference::Exact(ResolvedExecutionRoute {
                provider: ExecutionProvider::Metal,
                stable_id,
                registry_ordinal: 0,
                kind: RouteDeviceKind::Accelerated,
                addressability: DeviceAddressability::NotExactlyAddressable {
                    reason: "shipped Metal first-max fixture",
                },
            })),
            super::AutoGpuPolicy::AllBackends,
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
            consumers,
            allow,
        )
    };
    let none = GgmlDecodeLogitsConsumers::none();
    let missing = resolve("missing-metal-device".into(), true, none);
    assert_eq!(missing.output_plan(), GgmlDecodeOutputPlan::FullLogits);
    assert_eq!(missing.reuse_mode(), super::GgmlDecodeReuseMode::FreshGraph);
    for device in ggml_available_devices().into_iter().filter(|device| {
        ExecutionProvider::from_backend_name(&device.name) == ExecutionProvider::Metal
    }) {
        let metal = resolve(device.name.clone(), true, none);
        assert_eq!(metal.backend(), GgmlCpuGraphBackend::Metal);
        assert_eq!(
            metal.output_plan(),
            GgmlDecodeOutputPlan::NativeFirstMaxToken
        );
        assert_eq!(
            metal.reuse_mode(),
            super::GgmlDecodeReuseMode::ReusableGraph
        );
        assert_eq!(
            resolve(device.name.clone(), false, none).output_plan(),
            GgmlDecodeOutputPlan::FullLogits
        );
        for consumers in [
            none.with_timestamps(true),
            none.with_phrase_bias(true),
            none.with_debug_logits(true),
            none.with_host_visible(true),
            none.with_suppression(true),
        ] {
            let full = resolve(device.name.clone(), true, consumers);
            assert_eq!(full.output_plan(), GgmlDecodeOutputPlan::FullLogits);
            assert_eq!(full.reuse_mode(), metal.reuse_mode());
        }
    }
}

#[test]
fn reusable_first_max_requires_qualified_cuda_or_metal_and_a_live_op_without_row_consumers() {
    use super::{
        GgmlBackendCapabilities, GgmlDecodeLogitsConsumers, GgmlDecodeOutputContract,
        GgmlDecodeOutputPlan, lane_decode_evidence_for_backend_capabilities, plan_decode_output,
    };
    use crate::device::execution_route::ExecutionProvider;

    for (name, backend, provider) in [
        ("CUDA0", GgmlCpuGraphBackend::Gpu, ExecutionProvider::Cuda),
        ("MTL0", GgmlCpuGraphBackend::Metal, ExecutionProvider::Metal),
        (
            "Vulkan0",
            GgmlCpuGraphBackend::Gpu,
            ExecutionProvider::Vulkan,
        ),
        ("HIP0", GgmlCpuGraphBackend::Gpu, ExecutionProvider::Hip),
    ] {
        let capabilities = GgmlBackendCapabilities::from_backend_for_test(backend, name)
            .with_native_argmax_first_op(true);
        assert!(
            capabilities.supports_native_argmax_first_op(),
            "{name} fixture must inject a fake supports_op declaration"
        );
        let evidence =
            lane_decode_evidence_for_backend_capabilities(backend, capabilities, provider, true);
        assert_eq!(
            plan_decode_output(
                GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
                evidence,
                GgmlDecodeLogitsConsumers::none(),
            ),
            if matches!(provider, ExecutionProvider::Cuda | ExecutionProvider::Metal) {
                GgmlDecodeOutputPlan::NativeFirstMaxToken
            } else {
                GgmlDecodeOutputPlan::FullLogits
            }
        );
        assert_eq!(
            evidence.reuse.mode(),
            super::GgmlDecodeReuseMode::ReusableGraph
        );
        let contract = GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits;
        let none = GgmlDecodeLogitsConsumers::none();
        let default =
            lane_decode_evidence_for_backend_capabilities(backend, capabilities, provider, false);
        assert_eq!(
            plan_decode_output(contract, default, none),
            GgmlDecodeOutputPlan::FullLogits
        );
        assert_eq!(default.reuse.mode(), evidence.reuse.mode());
        let missing = lane_decode_evidence_for_backend_capabilities(
            backend,
            capabilities.with_native_argmax_first_op(false),
            provider,
            true,
        );
        assert_eq!(
            plan_decode_output(contract, missing, none),
            GgmlDecodeOutputPlan::FullLogits
        );
        for consumers in [
            none.with_timestamps(true),
            none.with_phrase_bias(true),
            none.with_debug_logits(true),
            none.with_suppression(true),
            none.with_host_visible(true),
        ] {
            assert_eq!(
                plan_decode_output(contract, evidence, consumers),
                GgmlDecodeOutputPlan::FullLogits
            );
        }
    }
}

#[test]
fn unproven_reuse_gpu_full_device_stays_full_logits_and_fresh_graph() {
    use super::{
        GgmlDecodeLogitsConsumers, GgmlDecodeOutputContract, GgmlDecodeOutputPlan,
        GgmlDecodeReuseMode, RequestBackendPreference, ResolvedFamilyRuntimeInput,
        backend_satisfies_execution_placement, plan_decode_output,
    };
    use crate::device::execution_policy::ExecutionPlacement;
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, ResolvedExecutionRoute, RouteDeviceKind,
    };

    let exact = |provider| {
        RequestBackendPreference::Exact(ResolvedExecutionRoute {
            provider,
            stable_id: format!("{}0", provider.as_str()),
            registry_ordinal: 0,
            kind: RouteDeviceKind::Accelerated,
            addressability: DeviceAddressability::NotExactlyAddressable {
                reason: "unproven reuse FullDevice fixture",
            },
        })
    };

    for provider in [
        ExecutionProvider::Cuda,
        ExecutionProvider::Vulkan,
        ExecutionProvider::Hip,
        ExecutionProvider::Metal,
    ] {
        let resolved = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
            Some(exact(provider)),
            super::AutoGpuPolicy::AllBackends,
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
        );
        assert!(
            resolved.backend().is_gpu_class(),
            "unproven {provider:?} must keep the selected GPU lane"
        );
        assert!(backend_satisfies_execution_placement(
            resolved.backend(),
            Some(ExecutionPlacement::FullDevice),
        ));
        assert_eq!(resolved.output_plan(), GgmlDecodeOutputPlan::FullLogits);
        // Fake Exact ids such as "Hip0" do not match a live ROCm/Vulkan
        // device, so this fixture still sees Unknown reuse. Live routes are
        // covered by live_qualified_gpu_authorizes_reusable_full_logits.
        assert_eq!(resolved.reuse_mode(), GgmlDecodeReuseMode::FreshGraph);
        assert!(!resolved.decode_evidence.reuse.is_validated());
        assert_eq!(
            plan_decode_output(
                GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
                resolved.decode_evidence,
                GgmlDecodeLogitsConsumers::none().with_phrase_bias(true),
            ),
            GgmlDecodeOutputPlan::FullLogits,
            "complete-logits consumers must not compact on unproven {provider:?}"
        );
    }
}

#[test]
fn exported_reuse_policy_matches_planner_for_all_provider_capabilities() {
    use crate::device::execution_route::ExecutionProvider;
    for provider in [
        ExecutionProvider::Cpu,
        ExecutionProvider::Cuda,
        ExecutionProvider::Hip,
        ExecutionProvider::Vulkan,
        ExecutionProvider::Metal,
        ExecutionProvider::Accelerator,
        ExecutionProvider::Unknown,
    ] {
        let backend = match provider {
            ExecutionProvider::Cpu => super::GgmlCpuGraphBackend::Cpu,
            ExecutionProvider::Metal => super::GgmlCpuGraphBackend::Metal,
            _ => super::GgmlCpuGraphBackend::Gpu,
        };
        for native_argmax in [false, true] {
            let capabilities = super::GgmlBackendCapabilities::resolve(backend, provider.as_str())
                .with_native_argmax_first_op(native_argmax);
            let evidence = super::lane_decode_evidence_for_backend_capabilities(
                backend,
                capabilities,
                provider,
                true,
            );
            let (exported, revision) = super::provider_decode_reuse_policy(provider);
            assert_eq!(
                exported,
                evidence.reuse.mode(),
                "{provider:?} argmax={native_argmax}"
            );
            assert_eq!(
                revision,
                if backend == GgmlCpuGraphBackend::Metal {
                    4
                } else {
                    2
                }
            );
            if matches!(
                provider,
                ExecutionProvider::Unknown | ExecutionProvider::Accelerator
            ) {
                assert_eq!(exported, super::GgmlDecodeReuseMode::FreshGraph);
            }
        }
    }
}

#[test]
fn live_qualified_gpu_authorizes_reusable_full_logits() {
    use super::{
        GgmlDecodeOutputContract, GgmlDecodeOutputPlan, GgmlDecodeReuseMode,
        RequestBackendPreference, ResolvedFamilyRuntimeInput,
    };
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, ResolvedExecutionRoute, RouteDeviceKind,
    };
    use crate::ggml_runtime::ggml_available_devices;

    let live = ggml_available_devices()
        .into_iter()
        .filter(|device| {
            matches!(
                ExecutionProvider::from_backend_name(&device.name),
                ExecutionProvider::Hip
                    | ExecutionProvider::Vulkan
                    | ExecutionProvider::Cuda
                    | ExecutionProvider::Metal
            )
        })
        .collect::<Vec<_>>();
    for device in live {
        let provider = ExecutionProvider::from_backend_name(&device.name);
        let resolved = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
            Some(RequestBackendPreference::Exact(ResolvedExecutionRoute {
                provider,
                stable_id: device.name.clone(),
                registry_ordinal: 0,
                kind: RouteDeviceKind::Accelerated,
                addressability: DeviceAddressability::NotExactlyAddressable {
                    reason: "live reuse planner uses the device name, not Exact pin",
                },
            })),
            super::AutoGpuPolicy::AllBackends,
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
        );
        assert!(
            resolved.backend().is_gpu_class(),
            "{provider:?} {} must stay on a GPU-class runner",
            device.name
        );
        assert_eq!(resolved.output_plan(), GgmlDecodeOutputPlan::FullLogits);
        assert_eq!(
            resolved.reuse_mode(),
            GgmlDecodeReuseMode::ReusableGraph,
            "{provider:?} {} must keep a reusable full-logits graph",
            device.name
        );
        assert!(
            resolved.decode_evidence.reuse.is_validated(),
            "{provider:?} {} reuse evidence must be validated",
            device.name
        );
    }
}

#[test]
fn resolved_family_runtime_native_gqa_capability_is_typed_and_fail_closed() {
    use super::{
        GgmlNativeGqaCapability, RequestBackendPreference, ResolvedFamilyRuntimeInput,
        resolve_native_gqa_capability,
    };
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, ResolvedExecutionRoute, RouteDeviceKind,
    };

    let exact = |provider| {
        RequestBackendPreference::Exact(ResolvedExecutionRoute {
            provider,
            stable_id: format!("{}0", provider.as_str()),
            registry_ordinal: 0,
            kind: RouteDeviceKind::Accelerated,
            addressability: DeviceAddressability::NotExactlyAddressable {
                reason: "typed capability fixture",
            },
        })
    };
    for provider in [ExecutionProvider::Cuda, ExecutionProvider::Vulkan] {
        let resolved =
            ResolvedFamilyRuntimeInput::resolve(Some(exact(provider)), AutoGpuPolicy::AllBackends);
        assert_eq!(resolved.backend(), GgmlCpuGraphBackend::Gpu);
        assert_eq!(
            resolved.native_gqa_capability(),
            GgmlNativeGqaCapability::Validated
        );
    }
    for provider in [
        ExecutionProvider::Hip,
        ExecutionProvider::Accelerator,
        ExecutionProvider::Unknown,
    ] {
        let resolved =
            ResolvedFamilyRuntimeInput::resolve(Some(exact(provider)), AutoGpuPolicy::AllBackends);
        assert_eq!(resolved.backend(), GgmlCpuGraphBackend::Gpu);
        assert_eq!(
            resolved.native_gqa_capability(),
            GgmlNativeGqaCapability::Unsupported
        );
    }
    assert_eq!(
        resolve_native_gqa_capability(
            Some(&RequestBackendPreference::Accelerated),
            GgmlCpuGraphBackend::Gpu,
        ),
        GgmlNativeGqaCapability::Unsupported
    );
    assert_eq!(
        resolve_native_gqa_capability(None, GgmlCpuGraphBackend::Gpu),
        GgmlNativeGqaCapability::Unsupported
    );
    for backend in [GgmlCpuGraphBackend::Cpu, GgmlCpuGraphBackend::Metal] {
        assert_eq!(
            resolve_native_gqa_capability(None, backend),
            GgmlNativeGqaCapability::Validated
        );
    }
}

#[test]
fn exact_discrete_gpu_unified_owner_covers_cuda_hip_and_vulkan() {
    use super::{RequestBackendPreference, exact_discrete_gpu_unified_owner_is_proven};
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, PhysicalResourceKey, ResolvedExecutionRoute,
        RouteDeviceKind,
    };

    let exact = |provider, addressable| {
        RequestBackendPreference::Exact(ResolvedExecutionRoute {
            provider,
            stable_id: format!("{}0", provider.as_str()),
            registry_ordinal: 0,
            kind: RouteDeviceKind::Accelerated,
            addressability: if addressable {
                DeviceAddressability::ExactlyAddressable {
                    physical_key: PhysicalResourceKey::new("0000:01:00.0").expect("physical key"),
                }
            } else {
                DeviceAddressability::NotExactlyAddressable {
                    reason: "unified owner requires Exact addressability",
                }
            },
        })
    };
    for provider in [
        ExecutionProvider::Cuda,
        ExecutionProvider::Hip,
        ExecutionProvider::Vulkan,
    ] {
        assert!(exact_discrete_gpu_unified_owner_is_proven(Some(&exact(
            provider, true
        ))));
        assert!(
            exact_discrete_gpu_unified_owner_is_proven(Some(&exact(provider, false))),
            "Exact {provider:?} by ggml stable_id must unify even without a PCI physical key"
        );
    }
    for provider in [
        ExecutionProvider::Cpu,
        ExecutionProvider::Metal,
        ExecutionProvider::Accelerator,
        ExecutionProvider::Unknown,
    ] {
        assert!(!exact_discrete_gpu_unified_owner_is_proven(Some(&exact(
            provider, true
        ))));
    }
    assert!(!exact_discrete_gpu_unified_owner_is_proven(None));
    assert!(!exact_discrete_gpu_unified_owner_is_proven(Some(
        &RequestBackendPreference::Accelerated
    )));
    let empty_stable = RequestBackendPreference::Exact(ResolvedExecutionRoute {
        provider: ExecutionProvider::Vulkan,
        stable_id: String::new(),
        registry_ordinal: 0,
        kind: RouteDeviceKind::Accelerated,
        addressability: DeviceAddressability::NotExactlyAddressable {
            reason: "empty stable_id cannot identify a unified owner",
        },
    });
    assert!(!exact_discrete_gpu_unified_owner_is_proven(Some(
        &empty_stable
    )));
}

#[test]
fn resolve_family_runtime_backend_except_metal_gates_only_metal() {
    use super::{RequestBackendPreference, install_request_backend_override};

    // Auto (no explicit preference): ExceptMetal only pins Metal to CPU;
    // it must never touch a resolved CPU or the generic Gpu (CUDA/HIP/
    // Vulkan) lane, since only Metal has been measured to regress.
    match GgmlCpuGraphConfig::resolve_runtime_backend() {
        GgmlCpuGraphBackend::Metal => assert_eq!(
            GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::ExceptMetal),
            GgmlCpuGraphBackend::Cpu
        ),
        other => assert_eq!(
            GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::ExceptMetal),
            other
        ),
    }

    // An explicit Accelerated preference always wins over ExceptMetal too
    // -- the gate can only ever pin Auto, never an explicit request.
    {
        let _guard = install_request_backend_override(Some(RequestBackendPreference::Accelerated));
        let expected = GgmlCpuGraphConfig::resolve_runtime_backend();
        assert!(expected.is_gpu_class());
        assert_eq!(
            GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::ExceptMetal),
            expected
        );
    }

    // An explicit CpuOnly preference is honored regardless of the gate.
    {
        let _guard = install_request_backend_override(Some(RequestBackendPreference::CpuOnly));
        assert_eq!(
            GgmlCpuGraphConfig::resolve_family_runtime_backend(AutoGpuPolicy::ExceptMetal),
            GgmlCpuGraphBackend::Cpu
        );
    }
}

#[test]
fn declared_heterogeneous_outputs_compute_once_and_preserve_declaration_order() {
    reset_test_compute_gate_attempt_count();
    reset_test_native_graph_submission_count();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("runner should initialize");
    let mut graph = runner.start_graph();
    let input = graph.new_tensor_1d_f32(3, "input").expect("input");
    graph.set_input(input).expect("input flag");
    let doubled = graph.add(input, input).expect("doubled output");
    let winner = graph.top1_argmax(input).expect("i32 output");
    graph.set_output(doubled).expect("f32 output flag");
    graph.set_output(winner).expect("i32 output flag");
    graph
        .set_f32_slice(input, &[1.0, 3.0, 2.0], "input")
        .expect("input upload");

    let outputs = graph
        .compute_declared_outputs(&[
            GgmlCpuGraphOutputSpec::F32 {
                tensor: doubled,
                expected_len: 3,
            },
            GgmlCpuGraphOutputSpec::I32 {
                tensor: winner,
                expected_len: 1,
            },
        ])
        .expect("one heterogeneous graph compute");

    assert_eq!(test_compute_gate_attempt_count(), 1);
    assert_eq!(test_native_graph_submission_count(), 1);
    assert_eq!(
        outputs,
        vec![
            GgmlCpuGraphOutputValue::F32(vec![2.0, 6.0, 4.0]),
            GgmlCpuGraphOutputValue::I32(vec![1]),
        ]
    );
}

#[test]
fn declared_output_validation_rejects_type_size_output_and_duplicates_before_compute() {
    // Keep each builder in its own scope: the test seam proves validation
    // failures have not reached the native compute submission.
    for case in ["type", "size", "non-output", "duplicate"] {
        reset_test_compute_gate_attempt_count();
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("runner should initialize");
        let mut graph = runner.start_graph();
        let input = graph.new_tensor_1d_f32(2, "input").expect("input");
        graph.set_input(input).expect("input flag");
        let output = graph.add(input, input).expect("output");
        if case != "non-output" {
            graph.set_output(output).expect("output flag");
        }
        graph
            .set_f32_slice(input, &[1.0, 2.0], "input")
            .expect("input upload");

        let result = match case {
            "type" => graph.compute_declared_outputs(&[GgmlCpuGraphOutputSpec::I32 {
                tensor: output,
                expected_len: 2,
            }]),
            "size" => graph.compute_declared_outputs(&[GgmlCpuGraphOutputSpec::F32 {
                tensor: output,
                expected_len: 1,
            }]),
            "non-output" => graph.compute_declared_outputs(&[GgmlCpuGraphOutputSpec::F32 {
                tensor: output,
                expected_len: 2,
            }]),
            "duplicate" => graph.compute_declared_outputs(&[
                GgmlCpuGraphOutputSpec::F32 {
                    tensor: output,
                    expected_len: 2,
                },
                GgmlCpuGraphOutputSpec::F32 {
                    tensor: output,
                    expected_len: 2,
                },
            ]),
            _ => unreachable!(),
        };
        assert!(result.is_err(), "{case} declaration must fail");
        assert_eq!(
            test_compute_gate_attempt_count(),
            0,
            "{case} must not compute"
        );
    }
}

#[test]
fn declared_output_terminal_failure_poison_prevents_recompute() {
    reset_test_compute_gate_attempt_count();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("runner should initialize");
    let mut graph = runner.start_graph();
    let input = graph.new_tensor_1d_f32(1, "input").expect("input");
    graph.set_input(input).expect("input flag");
    let output = graph.add(input, input).expect("output");
    graph.set_output(output).expect("output flag");
    graph
        .set_f32_slice(input, &[1.0], "input")
        .expect("input upload");
    install_test_graph_compute_status_override(ffi::GGML_STATUS_BACKEND_POISONED);

    assert!(matches!(
        graph.compute_declared_outputs(&[GgmlCpuGraphOutputSpec::F32 {
            tensor: output,
            expected_len: 1,
        }]),
        Err(GgmlCpuGraphError::BackendPoisoned)
    ));
    assert_eq!(test_compute_gate_attempt_count(), 1);
    assert!(matches!(
        graph.compute_declared_outputs(&[GgmlCpuGraphOutputSpec::F32 {
            tensor: output,
            expected_len: 1,
        }]),
        Err(GgmlCpuGraphError::GraphSessionPoisoned)
    ));
    assert_eq!(test_compute_gate_attempt_count(), 1);
}

#[test]
fn declared_output_readback_failure_poisons_without_resubmitting() {
    reset_test_compute_gate_attempt_count();
    reset_test_native_graph_submission_count();
    reset_test_tensor_readback_count();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("runner should initialize");
    let mut graph = runner.start_graph();
    let input = graph.new_tensor_1d_f32(1, "input").expect("input");
    graph.set_input(input).expect("input flag");
    let output = graph.add(input, input).expect("output");
    graph.set_output(output).expect("output flag");
    graph
        .set_f32_slice(input, &[1.0], "input")
        .expect("input upload");
    install_test_tensor_readback_status_override(ffi::GGML_STATUS_EXECUTION_FAILED);

    assert!(matches!(
        graph.compute_declared_outputs(&[GgmlCpuGraphOutputSpec::F32 {
            tensor: output,
            expected_len: 1,
        }]),
        Err(GgmlCpuGraphError::ExecutionFailed)
    ));
    assert_eq!(test_compute_gate_attempt_count(), 1);
    assert_eq!(test_native_graph_submission_count(), 1);
    assert_eq!(test_tensor_readback_count(), 1);

    assert!(matches!(
        graph.compute_declared_outputs(&[GgmlCpuGraphOutputSpec::F32 {
            tensor: output,
            expected_len: 1,
        }]),
        Err(GgmlCpuGraphError::GraphSessionPoisoned)
    ));
    // `finish_readback_status` does not revisit compute, admission, or the
    // already-finalized backend-private lease reconciliation path.
    assert_eq!(test_compute_gate_attempt_count(), 1);
    assert_eq!(test_native_graph_submission_count(), 1);
    assert_eq!(test_tensor_readback_count(), 1);
}

#[test]
fn extended_unary_math_ops_compute_expected_values() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_1d_f32(4, "input")
        .expect("input allocation should succeed");
    graph
        .set_input(input)
        .expect("input set_input should succeed");

    let sqr = graph.sqr(input).expect("sqr should build");
    let sqrt = graph.sqrt(input).expect("sqrt should build");
    let log = graph.log(input).expect("log should build");
    let exp = graph.exp(input).expect("exp should build");
    let softplus = graph.softplus(input).expect("softplus should build");
    for output in [sqr, sqrt, log, exp, softplus] {
        graph
            .set_output(output)
            .expect("set_output should succeed before allocation");
    }

    let values = [0.25_f32, 1.0, 2.0, 4.0];
    graph
        .set_f32_slice(input, &values, "input")
        .expect("input upload should succeed");
    let outputs = graph
        .compute_outputs_f32(&[
            (sqr, values.len()),
            (sqrt, values.len()),
            (log, values.len()),
            (exp, values.len()),
            (softplus, values.len()),
        ])
        .expect("extended unary graph should compute");

    assert_f32_close(&outputs[0], &values.map(|value| value * value), 1.0e-6);
    assert_f32_close(&outputs[1], &values.map(f32::sqrt), 1.0e-6);
    assert_f32_close(&outputs[2], &values.map(f32::ln), 1.0e-6);
    assert_f32_close(&outputs[3], &values.map(f32::exp), 1.0e-5);
    assert_f32_close(&outputs[4], &values.map(softplus_reference), 1.0e-6);
}

#[test]
fn parameterized_swoosh_computes_expected_values_and_rejects_non_finite_parameters() {
    const OFFSET: f32 = 1.0;
    const SHIFT: f32 = -0.08;
    const LINEAR_SCALE: f32 = 0.08;

    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_1d_f32(7, "swoosh_input")
        .expect("input allocation should succeed");
    graph
        .set_input(input)
        .expect("input set_input should succeed");
    let output = graph
        .swoosh(input, OFFSET, SHIFT, LINEAR_SCALE)
        .expect("swoosh should build");
    graph
        .set_output(output)
        .expect("set_output should succeed before allocation");

    let values = [-40.0_f32, -8.0, -1.0, 0.0, 1.0, 8.0, 40.0];
    graph
        .set_f32_slice(input, &values, "swoosh_input")
        .expect("input upload should succeed");
    let actual = graph
        .compute_output_f32(output, values.len())
        .expect("swoosh graph should compute");
    let expected =
        values.map(|value| softplus_reference(value - OFFSET) - LINEAR_SCALE * value - SHIFT);
    assert_f32_close(&actual, &expected, 1.0e-6);

    drop(graph);
    let graph = runner.start_graph();
    let invalid = graph
        .new_tensor_1d_f32(1, "invalid_swoosh_input")
        .expect("input allocation should succeed");
    let invalid = graph.swoosh(invalid, f32::NAN, SHIFT, LINEAR_SCALE);
    assert!(matches!(
        invalid,
        Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_swoosh parameters must be finite"
        })
    ));
}

/// Metal `supports_op` must declare parameterized SWOOSH for contiguous f32
/// rows. Without this, XASR encoder graphs fail at
/// `ggml_metal_op_encode_impl` with `unsupported op 'SWOOSH'`.
#[test]
fn metal_device_declares_swoosh_support_when_present() {
    use crate::device::execution_route::ExecutionProvider;
    use crate::ggml_runtime::ggml_available_devices;

    let Some(metal) = ggml_available_devices().into_iter().find(|device| {
        ExecutionProvider::from_backend_name(&device.name) == ExecutionProvider::Metal
    }) else {
        eprintln!(
            "metal_device_declares_swoosh_support_when_present: Metal device absent - skipping"
        );
        return;
    };
    assert!(
        metal.supports_swoosh(),
        "Metal must declare GGML_UNARY_OP_SWOOSH for contiguous f32 rows"
    );
}

/// Same `graph.swoosh` values as the CPU reference, executed on a live
/// Metal runner. Covers both the scalar unary kernel (7 elems) and the
/// vectorized c4 kernel (8 elems). Skips on hosts without Metal.
#[test]
fn parameterized_swoosh_matches_cpu_reference_on_metal() {
    const OFFSET: f32 = 1.0;
    const SHIFT: f32 = -0.08;
    const LINEAR_SCALE: f32 = 0.08;

    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.backend = GgmlCpuGraphBackend::Metal;
    let mut runner = match GgmlCpuGraphRunner::new(config) {
        Ok(runner) => runner,
        Err(error) => {
            eprintln!(
                "parameterized_swoosh_matches_cpu_reference_on_metal: Metal unavailable ({error}) - skipping"
            );
            return;
        }
    };

    for values in [
        [-40.0_f32, -8.0, -1.0, 0.0, 1.0, 8.0, 40.0].as_slice(),
        [-40.0, -8.0, -1.0, 0.0, 1.0, 8.0, 21.0, 40.0].as_slice(),
    ] {
        let mut graph = runner.start_graph();
        let input = graph
            .new_tensor_1d_f32(values.len(), "swoosh_input")
            .expect("input allocation should succeed");
        graph
            .set_input(input)
            .expect("input set_input should succeed");
        let output = graph
            .swoosh(input, OFFSET, SHIFT, LINEAR_SCALE)
            .expect("swoosh should build");
        graph
            .set_output(output)
            .expect("set_output should succeed before allocation");
        graph
            .set_f32_slice(input, values, "swoosh_input")
            .expect("input upload should succeed");
        let actual = graph
            .compute_output_f32(output, values.len())
            .expect("swoosh graph should compute on metal");
        let expected: Vec<f32> = values
            .iter()
            .map(|value| softplus_reference(value - OFFSET) - LINEAR_SCALE * value - SHIFT)
            .collect();
        assert_f32_close(&actual, &expected, 1.0e-5);
    }
}

#[test]
fn extended_reduction_and_binary_ops_compute_expected_values() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(3, 2, "input")
        .expect("input allocation should succeed");
    let scalar = graph
        .new_tensor_1d_f32(1, "scalar")
        .expect("scalar allocation should succeed");
    graph
        .set_input(input)
        .expect("input set_input should succeed");
    graph
        .set_input(scalar)
        .expect("scalar set_input should succeed");

    let sub = graph.sub(input, scalar).expect("sub should build");
    let div = graph.div(input, scalar).expect("div should build");
    let sum = graph.sum(input).expect("sum should build");
    let sum_rows = graph.sum_rows(input).expect("sum_rows should build");
    let mean_rows = graph.mean_rows(input).expect("mean_rows should build");
    for output in [sub, div, sum, sum_rows, mean_rows] {
        graph
            .set_output(output)
            .expect("set_output should succeed before allocation");
    }

    let values = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    graph
        .set_f32_slice(input, &values, "input")
        .expect("input upload should succeed");
    graph
        .set_f32_slice(scalar, &[2.0], "scalar")
        .expect("scalar upload should succeed");
    let outputs = graph
        .compute_outputs_f32(&[(sub, 6), (div, 6), (sum, 1), (sum_rows, 2), (mean_rows, 2)])
        .expect("extended reduction graph should compute");

    assert_f32_close(&outputs[0], &[-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], 1.0e-6);
    assert_f32_close(&outputs[1], &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], 1.0e-6);
    assert_f32_close(&outputs[2], &[21.0], 1.0e-6);
    assert_f32_close(&outputs[3], &[6.0, 15.0], 1.0e-6);
    assert_f32_close(&outputs[4], &[2.0, 5.0], 1.0e-6);
}

#[test]
fn moonshine_gptj_rope_uses_interleaved_mode_zero() {
    let params =
        GgmlRopeExtParams::moonshine_gptj(32, 194, 10_000.0).expect("rope params should build");
    // GGML_ROPE_TYPE_NORMAL (0) is the interleaved / GPT-J pairing used by Moonshine.
    assert_eq!(params.mode, 0);
    assert_eq!(params.n_dims, 32);
    assert_eq!(params.freq_base, 10_000.0);
    assert_eq!(params.freq_scale, 1.0);
}

#[test]
fn tanh_and_partial_gptj_rope_build_and_compute_finite() {
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("runner should build");
    let mut runner = runner;
    let mut graph = runner.start_graph();
    // [head_dim=4, heads=2, tokens=3]; rotate only the first 2 dims (partial rotary).
    let states = graph
        .new_tensor_3d_f32(4, 2, 3, "states")
        .expect("states alloc");
    let positions = graph.new_tensor_1d_i32(3, "positions").expect("pos alloc");
    graph.set_input(states).expect("states input");
    graph.set_input(positions).expect("positions input");
    let activated = graph.tanh(states).expect("tanh should build");
    let params =
        GgmlRopeExtParams::moonshine_gptj(2, 194, 10_000.0).expect("rope params should build");
    let roped = graph
        .rope_ext(activated, positions, params)
        .expect("rope should build");
    graph.set_output(roped).expect("output");
    let values: Vec<f32> = (0..24).map(|i| (i as f32) * 0.1 - 1.0).collect();
    graph
        .set_f32_slice(states, &values, "states")
        .expect("set states");
    graph
        .set_i32_slice(positions, &[0, 1, 2], "positions")
        .expect("set positions");
    let out = graph.compute_output_f32(roped, 24).expect("compute");
    assert_eq!(out.len(), 24);
    assert!(out.iter().all(|v| v.is_finite()));
}

fn test_tensor_metadata(
    name: &str,
    dims: &[u64],
    ggml_type: i32,
    type_name: &str,
    size_bytes: u64,
) -> GgufTensorMetadata {
    GgufTensorMetadata {
        name: name.to_string(),
        dims: dims.to_vec(),
        ggml_type,
        type_name: type_name.to_string(),
        size_bytes,
        offset_bytes: 0,
    }
}

fn reference_softmax(scores: &[f32]) -> Vec<f32> {
    let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut weights = Vec::with_capacity(scores.len());
    let mut denom = 0.0_f32;
    for score in scores {
        let weight = (*score - max_score).exp();
        denom += weight;
        weights.push(weight);
    }
    weights.into_iter().map(|weight| weight / denom).collect()
}

fn assert_f32_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "slice length mismatch");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "element {index}: {actual} != {expected} within {tolerance}"
        );
    }
}

#[test]
fn tiny_graph_compute_add_success() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let output = runner
        .compute_add_f32(&[1.0, 2.5, -3.0], &[4.0, -0.5, 7.0])
        .expect("tiny add graph should compute");
    assert_eq!(output, vec![5.0, 2.0, 4.0]);
}

// Coverage for the CPU per-token step-buffer pool (`GgmlCpuStepBufferPool`
// / `bind_ctx_tensors_grow_to_fit`): a step whose required size fits the
// current capacity must reuse the same backend buffer object (no
// alloc/free), a step that needs more must grow it, and releasing the
// pool must return it to a fresh, empty state.
mod cpu_step_buffer_pool {
    use super::*;

    fn cpu_no_scheduler_runner() -> GgmlCpuGraphRunner {
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu graph runner should initialize")
    }

    fn pool_buffer_ptr(runner: &GgmlCpuGraphRunner) -> Option<std::ptr::NonNull<std::ffi::c_void>> {
        runner
            .cpu_step_buffer_pool
            .buffer
            .as_ref()
            .map(|buffer| buffer.raw())
    }

    #[test]
    fn a_step_within_capacity_reuses_the_same_buffer_object() {
        let mut runner = cpu_no_scheduler_runner();
        runner
            .compute_add_f32(&[1.0, 2.0, 3.0, 4.0], &[1.0, 1.0, 1.0, 1.0])
            .expect("first (smaller) step should compute");
        let first_capacity = runner.cpu_step_buffer_pool.capacity_bytes;
        let first_buffer_ptr = pool_buffer_ptr(&runner);
        assert!(first_capacity > 0, "first step should have allocated");

        // Same length again: required size is identical, so this must
        // reuse the pooled buffer rather than reallocate.
        let output = runner
            .compute_add_f32(&[5.0, 6.0, 7.0, 8.0], &[1.0, 1.0, 1.0, 1.0])
            .expect("second (same-size) step should compute");
        assert_eq!(output, vec![6.0, 7.0, 8.0, 9.0]);
        assert_eq!(
            runner.cpu_step_buffer_pool.capacity_bytes, first_capacity,
            "same-size step must not grow the pool"
        );
        assert_eq!(
            pool_buffer_ptr(&runner),
            first_buffer_ptr,
            "same-size step must reuse the same buffer object, not reallocate"
        );
    }

    #[test]
    fn a_step_exceeding_capacity_grows_the_buffer() {
        let mut runner = cpu_no_scheduler_runner();
        runner
            .compute_add_f32(&[1.0, 2.0], &[1.0, 1.0])
            .expect("first (smaller) step should compute");
        let first_capacity = runner.cpu_step_buffer_pool.capacity_bytes;
        let first_buffer_ptr = pool_buffer_ptr(&runner);

        // A much larger step must not fit the tiny first allocation, so
        // the pool must grow (and rebind to a new, bigger buffer object).
        let big_lhs = vec![1.0_f32; 4096];
        let big_rhs = vec![2.0_f32; 4096];
        let output = runner
            .compute_add_f32(&big_lhs, &big_rhs)
            .expect("larger step should compute");
        assert_eq!(output, vec![3.0_f32; 4096]);
        assert!(
            runner.cpu_step_buffer_pool.capacity_bytes > first_capacity,
            "larger step must grow the pool's capacity"
        );
        assert_ne!(
            pool_buffer_ptr(&runner),
            first_buffer_ptr,
            "growing must rebind to a new buffer object"
        );

        // A subsequent step back down to a small size must reuse the
        // now-larger pooled buffer rather than shrinking/reallocating.
        let grown_capacity = runner.cpu_step_buffer_pool.capacity_bytes;
        let grown_buffer_ptr = pool_buffer_ptr(&runner);
        runner
            .compute_add_f32(&[9.0, 9.0], &[1.0, 1.0])
            .expect("small step after growth should compute");
        assert_eq!(runner.cpu_step_buffer_pool.capacity_bytes, grown_capacity);
        assert_eq!(pool_buffer_ptr(&runner), grown_buffer_ptr);
    }

    #[test]
    fn release_at_session_end_frees_the_pool_instead_of_staying_resident() {
        let mut runner = cpu_no_scheduler_runner();
        runner
            .compute_add_f32(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0])
            .expect("step should compute");
        assert!(runner.cpu_step_buffer_pool.capacity_bytes > 0);
        assert!(pool_buffer_ptr(&runner).is_some());

        runner.release_cpu_step_buffer_pool();

        assert_eq!(runner.cpu_step_buffer_pool.capacity_bytes, 0);
        assert!(pool_buffer_ptr(&runner).is_none());

        // The runner must still be usable afterwards (a later session
        // simply re-grows the pool from empty).
        let output = runner
            .compute_add_f32(&[4.0, 5.0], &[1.0, 1.0])
            .expect("step after release should still compute");
        assert_eq!(output, vec![5.0, 6.0]);
        assert!(runner.cpu_step_buffer_pool.capacity_bytes > 0);
    }

    #[test]
    fn one_shot_prepare_bypasses_the_cpu_step_pool_for_liveness_allocation() {
        const ELEMENTS: usize = 4096;
        const ADDITIONS: usize = 32;
        let mut runner = cpu_no_scheduler_runner();
        {
            let mut graph = runner.start_graph();
            let input = graph
                .new_tensor_1d_f32(ELEMENTS, "one_shot_input")
                .expect("input");
            let increment = graph
                .new_tensor_1d_f32(ELEMENTS, "one_shot_increment")
                .expect("increment");
            graph.set_input(input).expect("input flag");
            graph.set_input(increment).expect("increment flag");
            let mut output = input;
            for _ in 0..ADDITIONS {
                output = graph.add(output, increment).expect("add node");
            }
            graph.set_output(output).expect("output flag");
            graph
                .prepare_one_shot_outputs_for_upload(&[output])
                .expect("one-shot liveness prepare");
            assert!(graph.graph_allocator.is_some());
            assert!(graph.buffer.is_none());
            let naive = (ADDITIONS + 2) * ELEMENTS * std::mem::size_of::<f32>();
            assert!(
                graph
                    .prepared_direct_graph_allocation_bytes()
                    .is_some_and(|bytes| bytes < (naive / 2) as u64),
                "one-shot graph should recycle the addition chain"
            );
        }
        assert_eq!(runner.cpu_step_buffer_pool.capacity_bytes, 0);
    }

    #[test]
    fn metal_does_not_use_cpu_step_scratch() {
        // The pool is only wired up for the CPU, no-scheduler path; a
        // Metal/GPU-configured runner's `start_graph()` must leave
        // `cpu_step_buffer_pool` untouched even after computing, so this
        // reuse logic can never interact with the already-correct
        // scheduler-driven (`ggml_gallocr`-backed) allocation those
        // backends use.
        let Ok(mut runner) = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
            context_bytes: GgmlCpuGraphConfig::conservative_default().context_bytes,
            graph_size: GgmlCpuGraphConfig::conservative_default().graph_size,
            n_threads: None,
            backend: GgmlCpuGraphBackend::Metal,
            use_scheduler: false,
        }) else {
            // No Metal device on this host/CI runner: nothing to assert.
            return;
        };
        let _ = runner.compute_add_f32(&[1.0, 2.0], &[1.0, 1.0]);
        assert_eq!(runner.cpu_step_buffer_pool.capacity_bytes, 0);
        assert!(pool_buffer_ptr(&runner).is_none());
    }
}

#[test]
fn native_capture_is_reserved_for_persistent_sessions() {
    let mut ephemeral_runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut ephemeral = ephemeral_runner.start_graph();
    let input = ephemeral
        .new_tensor_2d_f32(2, 1, "input")
        .expect("ephemeral input");
    ephemeral.set_input(input).expect("set_input");
    let out = ephemeral.mul(input, input).expect("mul");
    ephemeral.set_output(out).expect("set_output");
    ephemeral
        .prepare_outputs_for_upload(&[out])
        .expect("prepare ephemeral");
    assert_eq!(
        ephemeral.prepared_graph_capture_allowed_for_test(),
        Some(false),
        "start_graph one-shot cgraphs must not opt into CUDA/HIP capture"
    );

    let mut persistent_runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut session = persistent_runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session should open");
    {
        let graph = session.builder();
        let input = graph
            .new_tensor_2d_f32(2, 1, "input")
            .expect("persistent input");
        graph.set_input(input).expect("set_input");
        let out = graph.mul(input, input).expect("mul");
        graph.set_output(out).expect("set_output");
        graph
            .prepare_outputs_for_upload(&[out])
            .expect("prepare persistent");
    }
    assert_eq!(
        session.prepared_graph_capture_allowed_for_test(),
        Some(true),
        "persistent sessions must opt the owned cgraph into native capture"
    );
}

#[test]
fn full_graph_trace_survives_warmup_and_records_every_native_compute() {
    use super::super::backend_graph_lifecycle::BackendGraphLifecycleBinding;
    let ordinary = GgmlGraphLifecycleCollector::new();
    let ordinary_guard = ordinary.install();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
    let mut session = runner.start_persistent_graph_session(1024 * 1024).unwrap();
    let graph = session.builder();
    let input = graph.new_tensor_1d_f32(1, "trace input").unwrap();
    graph.set_input(input).unwrap();
    let output = graph.mul(input, input).unwrap();
    graph.set_output(output).unwrap();
    graph.prepare_outputs_for_upload(&[output]).unwrap();
    graph.set_f32_slice(input, &[2.0], "warmup").unwrap();
    assert_eq!(graph.compute_output_f32(output, 1).unwrap(), [4.0]);
    assert!(
        !ordinary
            .snapshot()
            .events
            .iter()
            .any(|event| matches!(event.kind, GgmlGraphLifecycleEventKind::InputWrite { .. }))
    );
    drop(ordinary_guard);

    // Simulate the performance cache left by a prior unsupported probe.
    // A complete diagnostic must query the binding despite that cache.
    let backend_addr = graph.backend.as_ptr() as usize;
    super::THREAD_CAPTURE_UNSUPPORTED_BACKEND_ADDRS.with(|cache| {
        cache.borrow_mut().insert(backend_addr);
    });
    let full = GgmlGraphLifecycleCollector::new();
    full.enable_full_compute_trace();
    let _full_guard = full.install();
    let native_observer_available = matches!(
        graph.backend_graph_lifecycle,
        BackendGraphLifecycleBinding::Available { .. }
    );
    for value in 1..=9 {
        let value = value as f32;
        graph
            .set_f32_slice(input, &[value], "diagnostic input")
            .unwrap();
        assert_eq!(
            graph.compute_output_f32(output, 1).unwrap(),
            [value * value]
        );
    }
    let events = full.snapshot().events;
    let mut latest_input = None;
    let mut counts = [0_usize; 5];
    for event in events {
        match event.kind {
            GgmlGraphLifecycleEventKind::InputWrite {
                input_generation,
                bytes,
            } => {
                assert_eq!(bytes, 4);
                latest_input = Some(input_generation);
                counts[0] += 1;
            }
            GgmlGraphLifecycleEventKind::ComputeStarted {
                input_generation_consumed,
                ..
            } => {
                assert_eq!(input_generation_consumed, latest_input);
                assert!(latest_input.is_some());
                counts[1] += 1;
            }
            GgmlGraphLifecycleEventKind::ComputeCompleted { .. } => counts[2] += 1,
            GgmlGraphLifecycleEventKind::OutputRead { .. } => counts[3] += 1,
            GgmlGraphLifecycleEventKind::CaptureStateObserved { .. } => counts[4] += 1,
            _ => {}
        }
    }
    assert_eq!(&counts[..4], &[9, 9, 9, 9]);
    assert_eq!(counts[4], if native_observer_available { 18 } else { 0 });

    // A cached unsupported result must not hide a malformed live binding.
    graph.backend_graph_lifecycle = BackendGraphLifecycleBinding::Incompatible;
    graph
        .set_f32_slice(input, &[3.0], "failing diagnostic")
        .unwrap();
    assert!(matches!(
        graph.compute_output_f32(output, 1),
        Err(GgmlCpuGraphError::GraphLifecycleEvidenceFailed { .. })
    ));
    assert!(matches!(
        graph.compute_output_f32(output, 1),
        Err(GgmlCpuGraphError::GraphSessionPoisoned)
    ));
    super::THREAD_CAPTURE_UNSUPPORTED_BACKEND_ADDRS.with(|cache| {
        cache.borrow_mut().remove(&backend_addr);
    });
}

#[test]
fn persistent_graph_session_reuses_built_graph_across_runs() {
    // Build `out = input * input` (element-wise square) ONCE into a
    // persistent session, then re-run it twice with different input data
    // WITHOUT rebuilding — the prepared cgraph is reused. This is the
    // build-once/re-run mechanism qwen decode graph reuse will stand on.
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut session = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session should open");
    let graph = session.builder();
    let input = graph
        .new_tensor_2d_f32(4, 1, "input")
        .expect("input tensor");
    graph.set_input(input).expect("set_input");
    let out = graph.mul(input, input).expect("element-wise square");
    graph.set_output(out).expect("set_output");
    // Allocate the cgraph ONCE (stores prepared_graph).
    graph
        .prepare_outputs_for_upload(&[out])
        .expect("prepare allocates the graph once");

    // First run.
    graph
        .set_f32_slice(input, &[1.0, 2.0, 3.0, 4.0], "input")
        .expect("set input run 1");
    let r1 = graph
        .compute_outputs_f32(&[(out, 4)])
        .expect("reuse compute run 1");
    assert_eq!(r1, vec![vec![1.0, 4.0, 9.0, 16.0]]);

    // Second run: refresh ONLY the input data, recompute the SAME graph.
    graph
        .set_f32_slice(input, &[2.0, 2.0, 5.0, 0.5], "input")
        .expect("set input run 2");
    let r2 = graph
        .compute_outputs_f32(&[(out, 4)])
        .expect("reuse compute run 2");
    assert_eq!(r2, vec![vec![4.0, 4.0, 25.0, 0.25]]);
}

#[test]
fn same_shape_persistent_graph_reuses_until_shape_changes() {
    let request = GgmlGraphLifecycleCollector::new();
    let _trace = request.install();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut reuse = super::GgmlSameShapePersistentGraph::default();
    let shape = super::GgmlGraphShapeKey::new(4, 1, 0, 0);
    let (graph, reused) = reuse
        .builder_for_shape(&mut runner, shape)
        .expect("first same-shape open");
    assert!(!reused, "first open for a shape must build");
    let input = graph
        .new_tensor_2d_f32(4, 1, "input")
        .expect("input tensor");
    graph.set_input(input).expect("set_input");
    let out = graph.mul(input, input).expect("element-wise square");
    graph.set_output(out).expect("set_output");
    graph.prepare_outputs_for_upload(&[out]).expect("prepare");
    graph
        .set_f32_slice(input, &[1.0, 2.0, 3.0, 4.0], "input")
        .expect("upload");
    assert_eq!(
        graph.compute_output_f32(out, 4).expect("compute 1"),
        vec![1.0, 4.0, 9.0, 16.0]
    );

    assert_eq!(request.graph_build_count(), 1);
    let (graph, reused) = reuse
        .builder_for_shape(&mut runner, shape)
        .expect("second same-shape open");
    assert!(reused, "identical shape must reuse the persistent session");
    graph
        .set_f32_slice(input, &[2.0, 2.0, 5.0, 0.5], "input")
        .expect("upload reused");
    assert_eq!(
        graph.compute_output_f32(out, 4).expect("compute 2"),
        vec![4.0, 4.0, 25.0, 0.25]
    );
    assert_eq!(
        request.graph_build_count(),
        1,
        "stable steps must not rebuild"
    );

    let (graph, reused) = reuse
        .builder_for_shape(&mut runner, super::GgmlGraphShapeKey::new(2, 1, 0, 0))
        .expect("shape change must rebuild");
    assert!(!reused, "a new shape must not reuse the previous session");
    assert_eq!(request.graph_build_count(), 2);
    let input = graph
        .new_tensor_2d_f32(2, 1, "input")
        .expect("resized input");
    graph.set_input(input).expect("set_input");
    let out = graph.mul(input, input).expect("square");
    graph.set_output(out).expect("set_output");
    graph
        .prepare_outputs_for_upload(&[out])
        .expect("prepare resized");
    graph
        .set_f32_slice(input, &[3.0, 4.0], "input")
        .expect("upload resized");
    assert_eq!(
        graph.compute_output_f32(out, 2).expect("compute resized"),
        vec![9.0, 16.0]
    );
    reuse.drop_session();
    let (_, reused) = reuse
        .builder_for_shape(&mut runner, super::GgmlGraphShapeKey::new(2, 1, 0, 0))
        .expect("drop_session must force a rebuild");
    assert!(!reused, "dropping the session must not reuse it");
}

#[test]
fn metadata_context_bytes_keeps_capacity_headroom_at_the_default_bump() {
    let tiny = GgmlCpuGraphConfig::metadata_context_bytes(64);
    let reuse = GgmlCpuGraphConfig::metadata_context_bytes(4_096);
    let full = GgmlCpuGraphConfig::metadata_context_bytes(16_384);
    assert!(
        tiny < 64 * 1024,
        "tiny device-head metadata must stay a small exact reservation, got {tiny}"
    );
    assert_eq!(
        reuse,
        super::DEFAULT_CONTEXT_BYTES,
        "4096-slot capacity is headroom; the bump must stay the historical 1MiB, got {reuse}"
    );
    assert!(
        full > 4 * 1024 * 1024,
        "16384-node encoder metadata must keep the full llama.cpp reservation, got {full}"
    );
}

#[test]
fn persistent_session_node_capacity_is_smaller_than_full_runner_budget() {
    let full = GgmlCpuGraphConfig::metadata_context_bytes(16_384);
    let reuse = GgmlCpuGraphConfig::metadata_context_bytes(4_096);
    assert!(
        reuse < full,
        "reuse-sized metadata {reuse} must be strictly smaller than runner budget {full}"
    );
    assert!(
        full - reuse >= 2 * 1024 * 1024,
        "right-sizing a 16384-node session to 4096 must drop at least 2MiB, saved {}",
        full - reuse
    );
    let mut config = GgmlCpuGraphConfig::default();
    config.set_graph_node_capacity(16_384);
    let mut runner = GgmlCpuGraphRunner::new(config).expect("large runner");
    let mut session = runner
        .start_persistent_graph_session_with_node_capacity(4_096)
        .expect("reuse-sized session must open on a larger runner");
    let graph = session.builder();
    let input = graph.new_tensor_1d_f32(4, "input").expect("input tensor");
    graph.set_input(input).expect("set_input");
    let out = graph.mul(input, input).expect("square");
    graph.set_output(out).expect("set_output");
    graph.prepare_outputs_for_upload(&[out]).expect("prepare");
    graph
        .set_f32_slice(input, &[1.0, 2.0, 3.0, 4.0], "input")
        .expect("upload");
    assert_eq!(
        graph.compute_output_f32(out, 4).expect("compute"),
        vec![1.0, 4.0, 9.0, 16.0]
    );
}

#[test]
fn persistent_session_parks_idle_runner_graph_context() {
    let mut config = GgmlCpuGraphConfig::default();
    config.set_graph_node_capacity(16_384);
    let full = GgmlCpuGraphConfig::metadata_context_bytes(16_384);
    assert!(
        full >= 2 * 1024 * 1024,
        "16384-node runner metadata must be at least 2MiB, got {full}"
    );
    let mut runner = GgmlCpuGraphRunner::new(config).expect("large runner");
    assert_eq!(
        runner.runner_graph_context_bytes_for_test(),
        0,
        "start_graph metadata must stay unallocated until a transient graph needs it"
    );
    {
        let graph = runner.start_graph();
        drop(graph);
    }
    assert_eq!(
        runner.runner_graph_context_bytes_for_test(),
        full,
        "start_graph must materialize the runner metadata arena"
    );
    let mut session = runner
        .start_persistent_graph_session_with_node_capacity(4_096)
        .expect("reuse-sized session must park the idle runner context");
    assert_eq!(
        session._context.mem_size(),
        GgmlCpuGraphConfig::metadata_context_bytes(4_096),
        "a smaller session must not inherit the oversized prefill arena"
    );
    assert_eq!(
        runner.runner_graph_context_bytes_for_test(),
        0,
        "persistent session must not keep a second full runner metadata arena"
    );
    {
        let graph = session.builder();
        let input = graph.new_tensor_1d_f32(4, "input").expect("input tensor");
        graph.set_input(input).expect("set_input");
        let out = graph.mul(input, input).expect("square");
        graph.set_output(out).expect("set_output");
        graph.prepare_outputs_for_upload(&[out]).expect("prepare");
        graph
            .set_f32_slice(input, &[1.0, 2.0, 3.0, 4.0], "input")
            .expect("upload");
        assert_eq!(
            graph.compute_output_f32(out, 4).expect("compute"),
            vec![1.0, 4.0, 9.0, 16.0]
        );
    }
    drop(session);
    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_1d_f32(4, "fallback")
        .expect("fallback input");
    graph.set_input(input).expect("set_input");
    let out = graph.mul(input, input).expect("square");
    graph.set_output(out).expect("set_output");
    graph.prepare_outputs_for_upload(&[out]).expect("prepare");
    graph
        .set_f32_slice(input, &[2.0, 3.0, 4.0, 5.0], "fallback")
        .expect("upload");
    assert_eq!(
        graph.compute_output_f32(out, 4).expect("compute"),
        vec![4.0, 9.0, 16.0, 25.0]
    );
    drop(graph);
    assert!(
        runner.runner_graph_context_bytes_for_test() >= 2 * 1024 * 1024,
        "start_graph must restore the parked runner metadata arena"
    );
}

#[test]
fn persistent_direct_graph_reuses_intermediate_storage_by_lifetime() {
    const ELEMENTS: usize = 4096;
    const ADDITIONS: usize = 64;
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut session = runner
        .start_persistent_graph_session(GgmlCpuGraphConfig::metadata_context_bytes(4096))
        .expect("persistent session should open");
    let (input, increment, output) = {
        let graph = session.builder();
        let input = graph
            .new_tensor_1d_f32(ELEMENTS, "input")
            .expect("input tensor");
        let increment = graph
            .new_tensor_1d_f32(ELEMENTS, "increment")
            .expect("increment tensor");
        graph.set_input(input).expect("input flag");
        graph.set_input(increment).expect("increment flag");
        let mut output = input;
        for _ in 0..ADDITIONS {
            output = graph.add(output, increment).expect("add node");
        }
        graph.set_output(output).expect("output flag");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("liveness-aware graph allocation");
        (input, increment, output)
    };

    let allocated = session
        .prepared_allocation_bytes()
        .expect("direct persistent graph owns a graph allocator");
    let naive = (ADDITIONS + 2) * ELEMENTS * std::mem::size_of::<f32>();
    assert!(
        allocated < (naive / 2) as u64,
        "liveness allocation {allocated} should be far below declaration-order sum {naive}"
    );

    let graph = session.builder();
    graph
        .set_f32_slice(input, &vec![0.0; ELEMENTS], "input")
        .expect("input upload");
    graph
        .set_f32_slice(increment, &vec![1.0; ELEMENTS], "increment")
        .expect("increment upload");
    let values = graph
        .compute_output_f32(output, ELEMENTS)
        .expect("compute reused graph");
    assert!(values.iter().all(|value| *value == ADDITIONS as f32));
}

#[test]
fn failed_direct_graph_allocation_leaves_builder_retryable() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut session = runner
        .start_persistent_graph_session(GgmlCpuGraphConfig::metadata_context_bytes(4096))
        .expect("persistent session should open");
    let (input, output) = {
        let graph = session.builder();
        let input = graph.new_tensor_1d_f32(4, "input").expect("input tensor");
        graph.set_input(input).expect("input flag");
        let output = graph.mul(input, input).expect("square graph");
        graph.set_output(output).expect("output flag");
        let forward = graph
            .build_forward_graph(&[output])
            .expect("forward graph should build");
        let error = graph
            .allocate_direct_graph_with(forward, |_forward, _backend| {
                Err(memory_admission_failure(
                    "direct-gallocr/test-injected",
                    "injected allocation failure",
                ))
            })
            .expect_err("injected allocation must fail");
        assert!(matches!(error, GgmlCpuGraphError::MemoryAdmission { .. }));
        assert!(
            !graph.frozen,
            "a failed allocation must not freeze the builder"
        );
        assert!(graph.graph_allocator.is_none());
        assert!(graph.prepared_graph.is_none());
        (input, output)
    };

    let graph = session.builder();
    graph
        .prepare_outputs_for_upload(&[output])
        .expect("the same builder must remain retryable after allocation failure");
    graph
        .set_f32_slice(input, &[1.0, 2.0, 3.0, 4.0], "input")
        .expect("input upload");
    assert_eq!(
        graph
            .compute_output_f32(output, 4)
            .expect("retried graph should compute"),
        vec![1.0, 4.0, 9.0, 16.0]
    );
}

#[test]
fn persistent_graph_session_reuses_built_graph_for_i32_output() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut session = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session should open");
    let graph = session.builder();
    let logits = graph.new_tensor_2d_f32(5, 1, "logits").expect("logits");
    graph.set_input(logits).expect("set_input");
    let top1 = graph.top1_argmax(logits).expect("top1");
    graph.set_output(top1).expect("set_output");
    graph
        .prepare_outputs_for_upload(&[top1])
        .expect("prepare allocates the graph once");

    graph
        .set_f32_slice(logits, &[-2.0, 0.5, 7.0, 9.25, 1.0], "logits")
        .expect("set logits run 1");
    let r1 = graph.compute_output_i32(top1, 1).expect("reuse run 1");
    assert_eq!(r1, vec![3]);

    graph
        .set_f32_slice(logits, &[12.0, 0.5, 7.0, 9.25, 1.0], "logits")
        .expect("set logits run 2");
    let r2 = graph.compute_output_i32(top1, 1).expect("reuse run 2");
    assert_eq!(r2, vec![0]);
}

#[test]
fn copied_weight_materialization_cannot_issue_host_import_capability() {
    let identity = crate::ggml_runtime::StrongFileIdentity::test_fixture(11);
    assert!(
        GgmlWeightMaterialization::host_import_capability_for_kind(
            GgmlWeightMaterializationKind::DeviceCopied,
            Some(identity),
        )
        .is_none(),
        "copied-buffer fallback must not issue a host-import capability"
    );
    assert!(
        GgmlWeightMaterialization::host_import_capability_for_kind(
            GgmlWeightMaterializationKind::HostImported,
            Some(identity),
        )
        .is_some(),
        "only host-import materialization may issue the host capability"
    );
}

/// `mul_mat` a zero-copy `GgmlLoadedWeightContext` leaf (a tensor that lives in
/// a SEPARATE ggml context, bound via `ggml_backend_tensor_alloc`, never
/// `set_input`/`set_f32_slice`'d) and compute the correct result. cohere binds
/// such leaves through `GgmlStaticTensorArena`; the qwen audio encoder uses the
/// builder instead. If the builder's allocator clobbered or re-allocated the
/// cross-context leaf this would return wrong values or crash — it must leave
/// an already-buffered leaf alone. Passing unblocks binding the audio encoder's
/// 2D weights zero-copy (the ~2.4 GB f32 dequant win) without an arena rewrite.
#[test]
fn builder_graph_mul_mats_a_zero_copy_loaded_weight_leaf() {
    use crate::ggml_runtime::gguf_write::{
        GgufWriteTensor, GgufWriteTensorType, write_gguf_file_v0,
    };
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().expect("temp dir");
    let pack = dir.path().join("loaded_leaf.gguf");
    // W is ggml [in=3, out=2]: out0 = [1,2,3], out1 = [4,5,6] (row-major, ne0=in
    // contiguous). mul_mat(W, x) with x=[1,1,1] -> [1+2+3, 4+5+6] = [6, 15].
    let w: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let data: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensors = vec![
        GgufWriteTensor {
            name: "loaded.weight".to_string(),
            dims: vec![3, 2],
            tensor_type: GgufWriteTensorType::F32,
            data: data.clone(),
        },
        // Same bytes, but a family metadata contract may describe the
        // logical matrix as [rows, columns]. The static external view
        // must reinterpret that storage as ggml [columns, rows] without
        // allocating or copying a second weight payload.
        GgufWriteTensor {
            name: "loaded.rows_by_columns".to_string(),
            dims: vec![2, 3],
            tensor_type: GgufWriteTensorType::F32,
            data,
        },
        GgufWriteTensor {
            name: "loaded.q".to_string(),
            dims: vec![8, 2],
            tensor_type: GgufWriteTensorType::F32,
            data: (1..=16)
                .map(|value| value as f32)
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
        GgufWriteTensor {
            name: "loaded.v".to_string(),
            dims: vec![8, 1],
            tensor_type: GgufWriteTensorType::F32,
            data: (17..=24)
                .map(|value| value as f32)
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
        GgufWriteTensor {
            name: "loaded.half".to_string(),
            dims: vec![8],
            tensor_type: GgufWriteTensorType::F16,
            data: vec![0; 16],
        },
    ];
    write_gguf_file_v0(&pack, &BTreeMap::new(), &tensors).expect("write tiny gguf");

    let services = crate::models::native_execution_services::test_native_execution_services();
    let _nes =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let runtime_source = crate::validate_ggml_runtime_source_path(&pack).expect("runtime source");
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let loaded = runner
        .load_gguf_weight_context(&runtime_source)
        .expect("load zero-copy weight context");
    assert!(loaded.f32_vector("loaded.v", 8).is_some());
    assert!(loaded.f32_vector("loaded.v", 7).is_none());
    assert!(loaded.f32_vector("loaded.half", 8).is_none());
    assert!(loaded.f32_vector("loaded.q", 16).is_none());
    assert!(loaded.f32_vector("missing", 8).is_none());
    let half = |dims: &[u64]| loaded.tensor_with_layout("loaded.half", ffi::GGML_TYPE_F16, dims);
    assert!(half(&[8, 1, 1, 1]).is_some());
    for dims in [&[][..], &[8, 0], &[4, 2], &[u64::MAX], &[8, 1, 1, 1, 1]] {
        assert!(half(dims).is_none());
    }
    assert!(
        loaded.resident_host_import_capability().is_some(),
        "mmap-backed host materialization must sign as host import"
    );
    assert!(
        loaded.resident_device_copy_capability().is_none(),
        "host-import materialization must not sign as device copy"
    );
    let shared_loaded = runner
        .load_gguf_weight_context(&runtime_source)
        .expect("share the live pack-wide weight context");
    assert!(
        loaded.shares_storage_with(&shared_loaded),
        "same pack and cached backend must share one live native binding"
    );
    assert_eq!(
        runner.loaded_weight_binding_identity(&loaded),
        runner.loaded_weight_binding_identity(&shared_loaded),
        "one owner/backend must expose exactly one loaded-weight binding identity"
    );
    let mut external_view_arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(4))
        .expect("external view arena should initialize");
    let reoriented = external_view_arena
        .reshape_loaded_tensor_2d(
            loaded
                .tensor("loaded.rows_by_columns")
                .expect("reoriented loaded tensor present"),
            3,
            2,
            "loaded_rows_by_columns_view",
        )
        .expect("loaded tensor should reshape without a payload copy");
    let fused_qv = external_view_arena
        .try_fuse_adjacent_loaded_tensors_2d(
            loaded.tensor("loaded.q").expect("loaded q tensor"),
            loaded.tensor("loaded.v").expect("loaded v tensor"),
            "loaded_qv_fused_view",
        )
        .expect("adjacent loaded tensor fusion should validate")
        .expect("writer preserves adjacent q/v payloads");
    let arena_sentinel = external_view_arena
        .new_tensor_1d_f32(1, "external_view_arena_sentinel")
        .expect("arena sentinel should allocate");
    external_view_arena
        .set_f32_slice(arena_sentinel, &[0.0], "external_view_arena_sentinel")
        .expect("arena allocation should initialize the external view");
    {
        let mut graph = runner.start_graph();
        let input = graph
            .new_tensor_2d_f32(8, 1, "fused_qv_input")
            .expect("fused qv input tensor");
        let out = graph
            .mul_mat(external_view_arena.graph_tensor(fused_qv), input)
            .expect("mul_mat fused loaded q/v leaf");
        graph
            .set_f32_slice(input, &[1.0; 8], "fused_qv_input")
            .expect("upload fused qv input");
        assert_eq!(
            graph
                .compute_output_f32(out, 3)
                .expect("compute fused loaded q/v leaf"),
            vec![36.0, 100.0, 164.0]
        );
    }
    {
        let mut graph = runner.start_graph();
        let input = graph
            .new_tensor_2d_f32(3, 1, "reoriented_input")
            .expect("reoriented input tensor");
        let out = graph
            .mul_mat(external_view_arena.graph_tensor(reoriented), input)
            .expect("mul_mat reoriented loaded leaf");
        graph
            .set_f32_slice(input, &[1.0, 1.0, 1.0], "reoriented_input")
            .expect("upload reoriented input");
        assert_eq!(
            graph
                .compute_output_f32(out, 2)
                .expect("compute reoriented loaded leaf"),
            vec![6.0, 15.0]
        );
    }
    let weight = loaded
        .tensor("loaded.weight")
        .expect("loaded tensor present")
        .as_graph_tensor();

    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(3, 1, "input")
        .expect("input tensor");
    // Define ops BEFORE uploading data (set_f32_slice freezes the graph).
    let out = graph.mul_mat(weight, input).expect("mul_mat loaded leaf");
    graph
        .set_f32_slice(input, &[1.0, 1.0, 1.0], "input")
        .expect("upload input");
    let result = graph.compute_output_f32(out, 2).expect("compute");
    assert_eq!(result, vec![6.0, 15.0]);

    #[cfg(target_os = "macos")]
    {
        let scheduled_config = GgmlCpuGraphConfig {
            backend: GgmlCpuGraphBackend::Metal,
            use_scheduler: true,
            ..GgmlCpuGraphConfig::default()
        };
        let scheduled_runner = GgmlCpuGraphRunner::new(scheduled_config)
            .expect("scheduled Metal runner should initialize");
        let scheduled_loaded = scheduled_runner
            .load_gguf_weight_context(&runtime_source)
            .expect("scheduled Metal weight context");

        let mut direct_config = scheduled_config;
        direct_config.use_scheduler = false;
        let direct_runner =
            GgmlCpuGraphRunner::new(direct_config).expect("direct Metal runner should initialize");
        let direct_loaded = direct_runner
            .load_gguf_weight_context(&runtime_source)
            .expect("direct Metal weight context");
        assert!(
            scheduled_loaded.shares_storage_with(&direct_loaded),
            "same runtime mapping across cached Metal runners must share one binding"
        );
    }
}

fn tiny_loaded_weight_pack() -> (tempfile::TempDir, crate::ggml_runtime::GgmlRuntimeSource) {
    use crate::ggml_runtime::gguf_write::{
        GgufWriteTensor, GgufWriteTensorType, write_gguf_file_v0,
    };
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().expect("temp dir");
    let pack = dir.path().join("loaded_owner.gguf");
    let w: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let data: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_gguf_file_v0(
        &pack,
        &BTreeMap::new(),
        &[GgufWriteTensor {
            name: "loaded.weight".to_string(),
            dims: vec![3, 2],
            tensor_type: GgufWriteTensorType::F32,
            data,
        }],
    )
    .expect("write tiny gguf");
    let runtime_source = crate::validate_ggml_runtime_source_path(&pack).expect("runtime source");
    (dir, runtime_source)
}

#[test]
fn transient_weight_subset_filters_before_allocation_and_isolates_full_pack_cache() {
    use crate::ggml_runtime::gguf_write::{
        GgufWriteTensor, GgufWriteTensorType, write_gguf_file_v0,
    };
    let services = crate::models::native_execution_services::test_native_execution_services();
    let _nes =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let dir = tempfile::tempdir().unwrap();
    let pack = dir.path().join("mixed.gguf");
    let tensors = [
        "other.weight",
        "audio.weight",
        "audio2.weight",
        "audio.bias",
    ]
    .into_iter()
    .enumerate()
    .map(|(i, name)| GgufWriteTensor {
        name: name.to_owned(),
        dims: vec![2, 2],
        tensor_type: GgufWriteTensorType::F32,
        data: ((i + 1) as f32).to_le_bytes().repeat(4),
    })
    .collect::<Vec<_>>();
    write_gguf_file_v0(&pack, &Default::default(), &tensors).unwrap();
    let source = crate::validate_ggml_runtime_source_path(&pack).unwrap();
    let preflight =
        crate::ggml_runtime::GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap();
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let _force = super::force_copied_weight_binding();
    let before = system_memory_committed(&services);
    let subset = runner
        .load_transient_weight_subset(&preflight, "audio.")
        .unwrap();

    assert!(subset.resident_device_copy_capability().is_some());
    for (name, expected) in [("audio.weight", 2.0f32), ("audio.bias", 4.0f32)] {
        let tensor = subset.tensor(name).unwrap();
        let mut values = [0.0f32; 4];
        // SAFETY: the fixture uses four f32 elements per live tensor.
        unsafe {
            ffi::ggml_backend_tensor_get(
                tensor.raw.as_ptr(),
                values.as_mut_ptr().cast(),
                0,
                std::mem::size_of_val(&values),
            );
        }
        assert_eq!(values, [expected; 4]);
    }
    assert!(subset.tensor("audio2.weight").is_none());
    assert!(subset.tensor("other.weight").is_none());
    let ctx = subset.inner._context.raw.as_ptr();
    // Count backend-visible tensors, not just the Rust lookup table.
    unsafe {
        let first = ffi::ggml_get_first_tensor(ctx);
        assert!(!first.is_null());
        let second = ffi::ggml_get_next_tensor(ctx, first);
        assert!(!second.is_null());
        assert!(ffi::ggml_get_next_tensor(ctx, second).is_null());
    }
    let full = runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .unwrap();
    let buffer_bytes = |loaded: &super::GgmlLoadedWeightContext| {
        let super::GgmlWeightMaterialization::DeviceCopied { _buffer, .. } =
            &loaded.inner.materialization
        else {
            panic!("expected device copy")
        };
        unsafe { ffi::ggml_backend_buffer_get_size(_buffer.raw().as_ptr()) }
    };
    assert!(buffer_bytes(&subset) < buffer_bytes(&full));
    assert!(full.tensor("other.weight").is_some());
    assert!(!full.shares_storage_with(&subset));
    assert!(
        runner
            .load_transient_weight_subset(&preflight, "absent.")
            .is_err()
    );
    let again = runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .unwrap();
    assert!(full.shares_storage_with(&again));
    drop((full, again, subset));
    assert_eq!(system_memory_committed(&services), before);
}

fn system_memory_committed(
    services: &crate::models::native_execution_services::NativeExecutionServices,
) -> u64 {
    services
        .memory_broker()
        .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
        .committed_bytes
}

#[test]
fn shipped_load_gguf_weight_context_reuses_same_lane_owner_then_retires() {
    use crate::models::runtime_receipts::LeaseReceiptShadow;

    let services = crate::models::native_execution_services::test_native_execution_services();
    let _nes =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let (_dir, runtime_source) = tiny_loaded_weight_pack();
    let preflight =
        crate::ggml_runtime::GgufRuntimeSourcePreflight::from_runtime_source(&runtime_source)
            .expect("preflight");
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let after_runner = system_memory_committed(&services);

    let first = runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .expect("shipped preflight load");
    assert!(
        first.resident_host_import_capability().is_some(),
        "CPU host-import is the shipped owner for this fixture"
    );
    let after_first = system_memory_committed(&services);
    assert!(
        after_first > after_runner,
        "first load must charge the NES broker"
    );

    let second = runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .expect("second shipped preflight load");
    let via_test_helper = runner
        .load_gguf_weight_context(&runtime_source)
        .expect("test helper shares the shipped owner path");
    assert!(
        first.shares_storage_with(&second),
        "same content and lane must reuse one owner"
    );
    assert!(
        first.shares_storage_with(&via_test_helper),
        "load_gguf_weight_context* must share the NES owner"
    );
    assert_eq!(
        system_memory_committed(&services),
        after_first,
        "same-lane reuse must not admit a second physical owner"
    );
    assert_eq!(
        services
            .runtime_receipts()
            .reconcile_live_leases(services.memory_broker()),
        LeaseReceiptShadow::Matched,
        "broker and receipt shadow must stay aligned on reuse"
    );

    drop(first);
    drop(second);
    drop(via_test_helper);
    assert_eq!(
        system_memory_committed(&services),
        after_runner,
        "dropping the last loaded-weight handle must retire the owner"
    );
    assert_eq!(
        services
            .runtime_receipts()
            .reconcile_live_leases(services.memory_broker()),
        LeaseReceiptShadow::Matched,
        "broker and receipt shadow must stay aligned after retirement"
    );

    drop(runner);
    assert_eq!(system_memory_committed(&services), 0);
    assert_eq!(
        services
            .runtime_receipts()
            .reconcile_live_leases(services.memory_broker()),
        LeaseReceiptShadow::Matched
    );
}

#[test]
fn shipped_load_gguf_weight_context_reuses_owner_across_two_runners() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let _nes =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let (_dir, runtime_source) = tiny_loaded_weight_pack();
    let preflight =
        crate::ggml_runtime::GgufRuntimeSourcePreflight::from_runtime_source(&runtime_source)
            .expect("preflight");
    let first_runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("first runner should initialize");
    let second_runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("second runner should initialize");
    let first = first_runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .expect("first runner load");
    let after_first = system_memory_committed(&services);
    let second = second_runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .expect("second runner load");
    assert!(
        first.shares_storage_with(&second),
        "encoder and decoder runners on one NES thread must share one pack-wide owner"
    );
    assert_eq!(
        system_memory_committed(&services),
        after_first,
        "a second runner must not admit a second physical owner"
    );
    drop(first);
    drop(second);
    drop(first_runner);
    drop(second_runner);
    assert_eq!(system_memory_committed(&services), 0);
}

#[test]
fn shipped_load_gguf_weight_context_host_import_and_copy_are_distinct_owners() {
    use crate::models::runtime_receipts::LeaseReceiptShadow;

    let services = crate::models::native_execution_services::test_native_execution_services();
    let _nes =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let (_dir, runtime_source) = tiny_loaded_weight_pack();
    let preflight =
        crate::ggml_runtime::GgufRuntimeSourcePreflight::from_runtime_source(&runtime_source)
            .expect("preflight");
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");

    let host = runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .expect("host-import owner");
    assert!(host.resident_host_import_capability().is_some());
    assert!(host.resident_device_copy_capability().is_none());
    let after_host = system_memory_committed(&services);
    let host_receipts = services.runtime_receipts().summary();

    let _force = super::force_copied_weight_binding();
    let copied = runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .expect("copied-weight owner");
    assert!(copied.resident_device_copy_capability().is_some());
    assert!(copied.resident_host_import_capability().is_none());
    assert!(
        !host.shares_storage_with(&copied),
        "host-import failure/copy fallback is a second physical owner"
    );
    assert!(
        system_memory_committed(&services) > after_host,
        "copied-weight owner must admit its own broker charge"
    );
    let both_receipts = services.runtime_receipts().summary();
    assert!(
        both_receipts.live_owner_count > host_receipts.live_owner_count,
        "two physical owners must publish two receipt owners, host={host_receipts:?}, both={both_receipts:?}"
    );
    assert!(
        both_receipts.live_resource_count > host_receipts.live_resource_count,
        "two physical owners must publish two receipt resources, host={host_receipts:?}, both={both_receipts:?}"
    );

    let copied_again = runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .expect("same-lane copied reuse");
    assert!(copied.shares_storage_with(&copied_again));

    drop(host);
    drop(copied);
    drop(copied_again);
    drop(runner);
    assert_eq!(system_memory_committed(&services), 0);
    assert_eq!(
        services
            .runtime_receipts()
            .reconcile_live_leases(services.memory_broker()),
        LeaseReceiptShadow::Matched
    );
}

#[test]
fn shipped_load_gguf_weight_context_does_not_share_across_nes_or_lanes() {
    let first_services = crate::models::native_execution_services::test_native_execution_services();
    let second_services =
        crate::models::native_execution_services::test_native_execution_services();
    let (_dir, runtime_source) = tiny_loaded_weight_pack();
    let preflight =
        crate::ggml_runtime::GgufRuntimeSourcePreflight::from_runtime_source(&runtime_source)
            .expect("preflight");

    let _first_nes = crate::models::native_execution_services::install_native_execution_services(
        &first_services,
    );
    let first_runner =
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).expect("first NES runner");
    let first = first_runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .expect("first NES owner");

    let _second_nes = crate::models::native_execution_services::install_native_execution_services(
        &second_services,
    );
    let second_runner =
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).expect("second NES runner");
    let second = second_runner
        .load_gguf_weight_context_from_preflight(&preflight)
        .expect("second NES owner");
    assert!(
        !first.shares_storage_with(&second),
        "distinct NES roots must not share loaded-weight owners"
    );

    #[cfg(target_os = "macos")]
    {
        let metal = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
            backend: GgmlCpuGraphBackend::Metal,
            use_scheduler: true,
            ..GgmlCpuGraphConfig::default()
        });
        if let Ok(metal_runner) = metal {
            let metal_loaded = metal_runner
                .load_gguf_weight_context_from_preflight(&preflight)
                .expect("Metal lane owner");
            assert!(
                !second.shares_storage_with(&metal_loaded),
                "CPU and Metal lanes must not share a loaded-weight owner"
            );
        }
    }
}

#[test]
fn inference_threads_switch_on_persistent_graph_without_redundant_setters() {
    use crate::models::graph_runtime_config::install_request_inference_threads_override;
    let services = crate::models::native_execution_services::test_native_execution_services();
    let _root =
        crate::models::native_execution_services::install_native_execution_services(&services);
    for use_scheduler in [false, true] {
        let mut runner = {
            let _threads = install_request_inference_threads_override(Some(2));
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
                n_threads: Some(5),
                use_scheduler,
                ..GgmlCpuGraphConfig::conservative_default()
            })
            .unwrap()
        };
        let mut session = runner.start_persistent_graph_session(1024 * 1024).unwrap();
        let graph = session.builder();
        let input = graph.new_tensor_1d_f32(2, "input").unwrap();
        graph.set_input(input).unwrap();
        let output = graph.mul(input, input).unwrap();
        graph.set_output(output).unwrap();
        let _initial = install_request_inference_threads_override(Some(2));
        graph.prepare_outputs_for_upload(&[output]).unwrap();
        let mut planned = 0;
        for (threads, expected, calls) in [
            (Some(2), 2, 1),
            (Some(3), 3, 2),
            (Some(3), 3, 2),
            (None, 5, 3),
            (Some(2), 2, 4),
        ] {
            let _threads = install_request_inference_threads_override(threads);
            graph.set_f32_slice(input, &[2.0, 3.0], "input").unwrap();
            assert_eq!(graph.compute_output_f32(output, 2).unwrap(), [4.0, 9.0]);
            assert_eq!(runner.applied_cpu_threads_for_test(), expected);
            if use_scheduler {
                planned = planned.max(expected);
                assert_eq!(graph.scheduler_planned_threads, planned);
            }
            assert_eq!(
                runner.cpu_threads.as_ref().unwrap().setter_calls.get(),
                calls
            );
        }
    }
}

#[test]
fn inference_threads_reject_invalid_pool_sizes_before_native_compute() {
    use crate::models::graph_runtime_config::install_request_inference_threads_override;
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
    let _threads = install_request_inference_threads_override(Some(super::GGML_MAX_N_THREADS + 1));
    assert!(matches!(
        runner.compute_add_f32(&[1.0], &[2.0]),
        Err(GgmlCpuGraphError::ThreadCountOutOfRange { .. })
    ));
    assert_eq!(
        runner.applied_cpu_threads_for_test(),
        super::GGML_DEFAULT_N_THREADS
    );
}

#[test]
fn persistent_graph_session_reuses_built_graph_on_scheduler_path() {
    // Same build-once/re-run proof, but with the backend scheduler enabled
    // (the path Metal uses): prepare allocates through one frozen memory
    // plan, then each compute calls sched_graph_compute without creating a
    // new plan/reset. This de-risks reusing a graph across decode steps on
    // the scheduler/Metal path.
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.use_scheduler = true;
    let mut runner =
        GgmlCpuGraphRunner::new(config).expect("scheduler cpu graph runner should initialize");
    let mut session = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session should open");
    let graph = session.builder();
    let input = graph
        .new_tensor_2d_f32(4, 1, "input")
        .expect("input tensor");
    graph.set_input(input).expect("set_input");
    let out = graph.mul(input, input).expect("element-wise square");
    graph.set_output(out).expect("set_output");
    graph
        .prepare_outputs_for_upload(&[out])
        .expect("prepare allocates the graph once");

    graph
        .set_f32_slice(input, &[1.0, 2.0, 3.0, 4.0], "input")
        .expect("set input run 1");
    let r1 = graph
        .compute_outputs_f32(&[(out, 4)])
        .expect("reuse compute run 1");
    assert_eq!(r1, vec![vec![1.0, 4.0, 9.0, 16.0]]);

    graph
        .set_f32_slice(input, &[2.0, 2.0, 5.0, 0.5], "input")
        .expect("set input run 2");
    let r2 = graph
        .compute_outputs_f32(&[(out, 4)])
        .expect("reuse compute run 2");
    assert_eq!(r2, vec![vec![4.0, 4.0, 25.0, 0.25]]);
}

#[test]
fn sibling_persistent_graphs_rebind_the_shared_scheduler_before_reuse() {
    // A scheduler has one graph-specific gallocr binding. Model stages such
    // as a bidirectional recurrent stack keep two persistent graphs on one
    // runner and alternate between them; preparing or computing the sibling
    // invalidates the prior graph's tensor buffers until it is rebound.
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.use_scheduler = true;
    let mut runner =
        GgmlCpuGraphRunner::new(config).expect("scheduler CPU runner should initialize");

    let mut first = runner
        .start_persistent_graph_session(config.context_bytes)
        .expect("first persistent session");
    let (first_input, first_output) = {
        let graph = first.builder();
        let input = graph.new_tensor_1d_f32(2, "first_input").expect("input");
        graph.set_input(input).expect("input flag");
        let output = graph.mul(input, input).expect("square");
        graph.set_output(output).expect("output flag");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("prepare first graph");
        (input, output)
    };
    first
        .builder()
        .set_f32_slice(first_input, &[2.0, 3.0], "first_input")
        .expect("first upload");
    assert_eq!(
        first
            .builder()
            .compute_output_f32(first_output, 2)
            .expect("first compute"),
        vec![4.0, 9.0]
    );

    let mut second = runner
        .start_persistent_graph_session(config.context_bytes)
        .expect("second persistent session");
    let (second_input, second_output) = {
        let graph = second.builder();
        let input = graph.new_tensor_1d_f32(2, "second_input").expect("input");
        graph.set_input(input).expect("input flag");
        let output = graph.add(input, input).expect("double");
        graph.set_output(output).expect("output flag");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("prepare second graph");
        (input, output)
    };
    second
        .builder()
        .set_f32_slice(second_input, &[5.0, 7.0], "second_input")
        .expect("second upload");
    assert_eq!(
        second
            .builder()
            .compute_output_f32(second_output, 2)
            .expect("second compute"),
        vec![10.0, 14.0]
    );

    // Reusing the first graph after the sibling ran used to write through
    // its dangling buffer binding and abort inside ggml_backend_tensor_set.
    first
        .builder()
        .set_f32_slice(first_input, &[4.0, 6.0], "first_input")
        .expect("first graph should rebind before upload");
    assert_eq!(
        first
            .builder()
            .compute_output_f32(first_output, 2)
            .expect("rebound first graph should compute"),
        vec![16.0, 36.0]
    );
}

#[test]
fn persistent_graph_session_drops_builder_before_context() {
    let source = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ggml_runtime/cpu_graph.rs"),
    )
    .expect("read cpu_graph.rs");
    let struct_body = source
        .split("pub(crate) struct GgmlPersistentGraphSession {")
        .nth(1)
        .expect("session struct")
        .split('}')
        .next()
        .expect("struct body");
    let builder = struct_body
        .find("builder: GgmlCpuGraphBuilder")
        .expect("builder");
    let context = struct_body
        .find("_context: GgmlContextGuard")
        .expect("context");
    let scheduler = struct_body
        .find("_scheduler: Option<GgmlBackendSchedulerGuard>")
        .expect("scheduler");
    assert!(
        builder < context && context < scheduler,
        "builder must drop before the context/scheduler it aliases, got builder@{builder} context@{context} scheduler@{scheduler}"
    );

    let runner = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/ggml_runtime/cpu_graph/runner.rs"),
    )
    .expect("read cpu_graph/runner.rs");
    let park = runner
        .split("fn park_idle_runner_graph_context(")
        .nth(1)
        .expect("park_idle_runner_graph_context")
        .split("\n    fn ")
        .next()
        .expect("park body");
    let reset = park
        .find("ggml_backend_sched_reset")
        .expect("park must reset the scheduler");
    let drop_context = park
        .find("self.context = None")
        .expect("park drops context");
    assert!(
        reset < drop_context,
        "idle runner context must be detached from the scheduler before it is freed, got reset@{reset} drop@{drop_context}"
    );
}

fn scheduler_start_graph_then_persistent_session_drop(config: GgmlCpuGraphConfig) {
    let mut runner = GgmlCpuGraphRunner::new(config).expect("scheduler runner should initialize");
    {
        let output = runner
            .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
            .expect("one-shot start_graph compute");
        assert_eq!(output, vec![4.0, 6.0]);
    }
    let mut session = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session after start_graph");
    let graph = session.builder();
    let input = graph
        .new_tensor_1d_f32(2, "persistent_input")
        .expect("input");
    graph.set_input(input).expect("input flag");
    let output = graph.mul(input, input).expect("square");
    graph.set_output(output).expect("output flag");
    graph
        .prepare_outputs_for_upload(&[output])
        .expect("prepare persistent graph");
    graph
        .set_f32_slice(input, &[2.0, 3.0], "persistent_input")
        .expect("upload");
    assert_eq!(
        graph
            .compute_output_f32(output, 2)
            .expect("persistent compute"),
        vec![4.0, 9.0]
    );
    drop(session);
    drop(runner);
}

#[test]
fn scheduler_start_graph_then_persistent_session_drop_does_not_segfault() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.use_scheduler = true;
    scheduler_start_graph_then_persistent_session_drop(config);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_scheduler_start_graph_then_persistent_session_drop_does_not_segfault() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.backend = GgmlCpuGraphBackend::Metal;
    config.use_scheduler = true;
    if GgmlCpuGraphRunner::new(config).is_err() {
        return;
    }
    scheduler_start_graph_then_persistent_session_drop(config);
}

#[test]
fn scheduler_graph_compute_add_success() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.use_scheduler = true;
    let mut runner =
        GgmlCpuGraphRunner::new(config).expect("scheduler cpu graph runner should initialize");
    let output = runner
        .compute_add_f32(&[1.0, 2.5, -3.0], &[4.0, -0.5, 7.0])
        .expect("scheduler tiny add graph should compute");
    assert_eq!(output, vec![5.0, 2.0, 4.0]);
}

#[test]
fn scheduler_graph_with_injected_broker_clears_candidate_pending_state() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let broker = std::sync::Arc::clone(services.memory_broker());
    let _scope =
        crate::models::native_execution_services::install_native_execution_services(&services);

    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.use_scheduler = true;
    let mut runner =
        GgmlCpuGraphRunner::new(config).expect("scheduler cpu graph runner should initialize");
    let output = runner
        .compute_add_f32(&[1.0, 2.5, -3.0], &[4.0, -0.5, 7.0])
        .expect("atomically admitted scheduler graph should compute");
    assert_eq!(output, vec![5.0, 2.0, 4.0]);

    let usage = broker.usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory);
    assert_eq!(usage.pending_bytes, 0);
    assert!(!usage.exclusive_pending);
}

#[test]
fn scheduler_rebinds_keep_only_retained_growth_live() {
    use crate::device::execution_memory::MemoryDomainKey;
    use crate::models::runtime_receipts::LeaseReceiptShadow;

    let services = crate::models::native_execution_services::test_native_execution_services();
    let _scope =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.use_scheduler = true;
    let mut runner = GgmlCpuGraphRunner::new(config).expect("scheduler runner");
    let receipts = services.runtime_receipts();
    let broker = services.memory_broker();
    let compute = |runner: &mut GgmlCpuGraphRunner| {
        let mut graph = runner.start_graph();
        let input = graph.new_tensor_1d_f32(2, "input").unwrap();
        graph.set_input(input).unwrap();
        let output = graph.mul(input, input).unwrap();
        graph.set_output(output).unwrap();
        graph
            .prepare_one_shot_outputs_for_upload(&[output])
            .unwrap();
        graph.set_f32_slice(input, &[2.0, 3.0], "input").unwrap();
        assert_eq!(graph.compute_output_f32(output, 2).unwrap(), [4.0, 9.0]);
    };
    compute(&mut runner);
    let warm = receipts.summary();
    let domain = MemoryDomainKey::SystemMemory;
    let usage = broker.usage(&domain);
    let lease_count = |runner: &GgmlCpuGraphRunner| {
        runner
            .scheduler
            .as_ref()
            .unwrap()
            .memory_owner
            .scheduler_leases
            .lock()
            .unwrap()
            .len()
    };
    assert_eq!(
        lease_count(&runner),
        1,
        "must exercise scheduler-owned allocation"
    );
    for _ in 0..1030 {
        compute(&mut runner);
    }
    let live = receipts.summary();
    assert_eq!(lease_count(&runner), 1);
    assert_eq!(live.live_owner_count, warm.live_owner_count);
    assert_eq!(live.completeness.dropped_owners, 0);
    assert!(live.completeness.live_state_complete);
    assert_eq!(broker.usage(&domain), usage);
    assert_eq!(
        receipts.reconcile_live_leases_quiescent(broker),
        LeaseReceiptShadow::Matched
    );

    // Growing the same arena must add a real charge, and a later smaller
    // graph must not release either part of the high-water allocation.
    {
        let mut graph = runner.start_graph();
        let input = graph.new_tensor_1d_f32(65536, "large").unwrap();
        graph.set_input(input).unwrap();
        let output = graph.mul(input, input).unwrap();
        graph.set_output(output).unwrap();
        graph
            .prepare_one_shot_outputs_for_upload(&[output])
            .unwrap();
    }
    let grown = broker.usage(&domain);
    assert!(grown.committed_bytes > usage.committed_bytes);
    compute(&mut runner);
    assert_eq!(lease_count(&runner), 2);
    assert_eq!(broker.usage(&domain), grown);
    assert_eq!(
        receipts.reconcile_live_leases(broker),
        LeaseReceiptShadow::Matched
    );
    drop(runner);
    assert_eq!(system_memory_committed(&services), 0);
    assert_eq!(receipts.summary().live_owner_count, 0);
    assert_eq!(
        receipts.reconcile_live_leases(broker),
        LeaseReceiptShadow::Matched
    );
}

#[test]
fn real_context_owner_overflow_still_blocks_activation_reconciliation() {
    use crate::models::runtime_receipts::{
        LeaseReceiptShadow, LeaseReceiptShadowIncomparable, ReceiptCompletenessReason,
    };

    let services = crate::models::native_execution_services::test_native_execution_services();
    let _scope =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let receipts = services.runtime_receipts();
    let broker = services.memory_broker();
    let contexts: Vec<_> = (0..1025)
        .map(|_| GgmlContextGuard::new(4096, "ggml.test-live-context").unwrap())
        .collect();
    assert_eq!(system_memory_committed(&services), 1025 * 4096);
    assert_eq!(receipts.summary().completeness.dropped_owners, 1);
    let incomplete = LeaseReceiptShadow::Incomparable {
        reason: LeaseReceiptShadowIncomparable::ReceiptsIncomplete(
            ReceiptCompletenessReason::OwnerCapacityExceeded,
        ),
    };
    assert_eq!(receipts.reconcile_live_leases_quiescent(broker), incomplete);
    drop(contexts);
    assert_eq!(system_memory_committed(&services), 0);
    assert_eq!(receipts.reconcile_live_leases_quiescent(broker), incomplete);
}

#[test]
fn direct_persistent_graph_with_injected_broker_clears_candidate_pending_state() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let broker = std::sync::Arc::clone(services.memory_broker());
    let _scope =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let domain = crate::device::execution_memory::MemoryDomainKey::SystemMemory;
    let baseline = broker.usage(&domain);
    {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("direct cpu graph runner should initialize");
        let mut session = runner
            .start_persistent_graph_session(1024 * 1024)
            .expect("persistent session should open");
        let graph = session.builder();
        let input = graph.new_tensor_1d_f32(4, "input").expect("input tensor");
        graph.set_input(input).expect("input flag");
        let output = graph.mul(input, input).expect("square graph");
        graph.set_output(output).expect("output flag");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("direct graph allocation should be admitted atomically");
        graph
            .set_f32_slice(input, &[1.0, 2.0, 3.0, 4.0], "input")
            .expect("input upload");
        assert_eq!(
            graph
                .compute_output_f32(output, 4)
                .expect("direct graph should compute"),
            vec![1.0, 4.0, 9.0, 16.0]
        );

        let usage = broker.usage(&domain);
        assert_eq!(usage.pending_bytes, 0);
        assert!(!usage.exclusive_pending);
        assert!(usage.committed_bytes > baseline.committed_bytes);
    }
    let released = broker.usage(&domain);
    assert_eq!(released.pending_bytes, baseline.pending_bytes);
    assert_eq!(released.committed_bytes, baseline.committed_bytes);
    assert_eq!(released.exclusive_pending, baseline.exclusive_pending);
}

#[test]
fn persistent_graph_session_retains_native_backend_after_runner_drop() {
    let (mut session, input, output) = {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("direct cpu graph runner should initialize");
        let mut session = runner
            .start_persistent_graph_session(1024 * 1024)
            .expect("persistent session should open");
        let graph = session.builder();
        let input = graph.new_tensor_1d_f32(3, "input").expect("input tensor");
        graph.set_input(input).expect("input flag");
        let output = graph.mul(input, input).expect("square graph");
        graph.set_output(output).expect("output flag");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("persistent graph allocation");
        (session, input, output)
    };

    let graph = session.builder();
    graph
        .set_f32_slice(input, &[2.0, 3.0, 4.0], "input")
        .expect("input upload after runner drop");
    assert_eq!(
        graph
            .compute_output_f32(output, 3)
            .expect("session-owned backend must remain live"),
        vec![4.0, 9.0, 16.0]
    );
}

#[test]
fn scheduler_working_set_cannot_be_replaced_while_session_retains_it() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.use_scheduler = true;
    let mut runner =
        GgmlCpuGraphRunner::new(config).expect("scheduler cpu graph runner should initialize");
    let session = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session should open");
    assert_eq!(
        runner.release_transient_scheduler_working_set(),
        Err(GgmlCpuGraphError::PersistentGraphSessionActive)
    );
    drop(session);
    runner
        .release_transient_scheduler_working_set()
        .expect("scheduler replacement should proceed after the session drops");
}

#[test]
fn request_compute_residency_releases_after_persistent_session_drops() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.use_scheduler = true;
    let mut runner =
        GgmlCpuGraphRunner::new(config).expect("scheduler cpu graph runner should initialize");
    let session = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session should open");
    assert_eq!(
        runner.release_request_compute_residency(),
        Err(GgmlCpuGraphError::PersistentGraphSessionActive)
    );
    drop(session);
    runner
        .release_request_compute_residency()
        .expect("request residency should release after the session drops");
}

#[test]
fn request_compute_residency_is_ok_on_direct_cpu_runner() {
    let runner_config = GgmlCpuGraphConfig::conservative_default();
    assert!(!runner_config.use_scheduler);
    let mut runner =
        GgmlCpuGraphRunner::new(runner_config).expect("direct cpu graph runner should initialize");
    runner
        .release_request_compute_residency()
        .expect("cpu has no backend trim ABI and must stay a no-op");
}

#[test]
fn vulkan_device_local_buffer_policy_does_not_force_ggml_env() {
    crate::test_process_env::with_test_process_env(
        [
            ("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", None),
            ("GGML_VK_DISABLE_FLOAT_CONTROLS_PATCH", None),
            ("GGML_VK_ENABLE_FLOAT_CONTROLS_PATCH", None),
        ],
        || {
            crate::ggml_runtime::apply_vulkan_device_local_buffer_policy();
            assert!(
                std::env::var_os("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM").is_none(),
                "ReBAR GPUs have no DeviceLocal-only heap; the host must not exclude HostVisible types"
            );
            assert_eq!(
                std::env::var("GGML_VK_DISABLE_FLOAT_CONTROLS_PATCH").as_deref(),
                Ok("1"),
                "host must disable SPIR-V float-controls patching before vulkan device init"
            );
        },
    );
}

#[test]
fn metadata_context_commits_exact_system_memory_and_refunds_on_drop() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let broker = std::sync::Arc::clone(services.memory_broker());
    let _scope =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let domain = crate::device::execution_memory::MemoryDomainKey::SystemMemory;
    let baseline = broker.usage(&domain);
    let context_bytes = GgmlCpuGraphConfig::metadata_context_bytes(37);
    {
        let _context = GgmlContextGuard::new(context_bytes, "ggml.test-exact-metadata-context")
            .expect("metadata context should be admitted before ggml_init");
        let admitted = broker.usage(&domain);
        assert_eq!(admitted.pending_bytes, baseline.pending_bytes);
        assert_eq!(
            admitted.committed_bytes,
            baseline
                .committed_bytes
                .saturating_add(context_bytes as u64)
        );
    }
    assert_eq!(broker.usage(&domain), baseline);
}

#[test]
fn metadata_context_fails_capacity_before_ggml_init() {
    let broker = std::sync::Arc::new(crate::device::execution_memory::DeviceMemoryBrokerSet::new(
        crate::device::execution_memory::DeviceMemoryPolicy {
            maximum_owned_basis_points: 9_500,
            minimum_headroom_bytes: u64::MAX,
        },
    ));
    let services =
        crate::models::native_execution_services::NativeExecutionServices::new_with_broker(
            std::sync::Arc::new(crate::device::execution_policy::DefaultExecutionPolicyResolver),
            std::sync::Arc::clone(&broker),
        )
        .expect("test execution services");
    let _scope =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let error = match GgmlContextGuard::new(
        GgmlCpuGraphConfig::metadata_context_bytes(37),
        "ggml.test-rejected-metadata-context",
    ) {
        Ok(_) => panic!("insufficient headroom must reject before allocation"),
        Err(error) => error,
    };
    assert!(matches!(error, GgmlCpuGraphError::MemoryAdmission { .. }));
    assert_eq!(
        broker
            .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
            .committed_bytes,
        0
    );
}

#[test]
fn weight_and_state_tensor_arenas_coexist_and_remain_readable() {
    assert_eq!(
        super::GgmlStaticTensorArenaUsage::Weights.backend_buffer_usage(),
        ffi::GGML_BACKEND_BUFFER_USAGE_WEIGHTS
    );
    assert_eq!(
        super::GgmlStaticTensorArenaUsage::State.backend_buffer_usage(),
        ffi::GGML_BACKEND_BUFFER_USAGE_COMPUTE
    );

    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut weights = runner
        .start_static_tensor_arena(1024 * 1024)
        .expect("weight arena should initialize");
    let weight = weights
        .new_tensor_1d_f32(2, "resident_weight")
        .expect("weight tensor should allocate");
    weights
        .set_f32_slice(weight, &[2.0, 3.0], "resident_weight")
        .expect("weight tensor should upload");

    let mut state = runner
        .start_state_tensor_arena(1024 * 1024)
        .expect("state arena should initialize");
    let cache = state
        .new_tensor_1d_f32(2, "resident_state")
        .expect("state tensor should allocate");
    state
        .set_f32_slice(cache, &[5.0, 7.0], "resident_state")
        .expect("state tensor should upload");

    let mut graph = runner.start_graph();
    let weight_output = graph
        .new_tensor_1d_f32(2, "weight_output")
        .expect("weight output should allocate");
    let state_output = graph
        .new_tensor_1d_f32(2, "state_output")
        .expect("state output should allocate");
    let weight_read = graph
        .cpy(weights.graph_tensor(weight), weight_output)
        .expect("weight read should build");
    let state_read = graph
        .cpy(state.graph_tensor(cache), state_output)
        .expect("state read should build");
    graph
        .set_output(weight_read)
        .expect("weight read should be an output");
    graph
        .set_output(state_read)
        .expect("state read should be an output");

    let outputs = graph
        .compute_outputs_f32(&[(weight_read, 2), (state_read, 2)])
        .expect("both persistent arenas should be readable");
    assert_eq!(outputs, vec![vec![2.0, 3.0], vec![5.0, 7.0]]);
}

#[test]
fn persistent_sessions_ping_pong_external_state_and_reset_cleanly() {
    let config = GgmlCpuGraphConfig::conservative_default();
    let mut runner = GgmlCpuGraphRunner::new(config).expect("CPU graph runner");
    let mut state = runner
        .start_state_tensor_arena(1024 * 1024)
        .expect("state arena");
    let bank0 = state
        .new_tensor_1d_f32(1, "ping_pong_bank0")
        .expect("bank0");
    let bank1 = state
        .new_tensor_1d_f32(1, "ping_pong_bank1")
        .expect("bank1");
    state
        .set_f32_slice(bank0, &[0.0], "ping_pong_bank0")
        .expect("initialize bank0");
    state
        .set_f32_slice(bank1, &[0.0], "ping_pong_bank1")
        .expect("initialize bank1");

    let build_session = |runner: &mut GgmlCpuGraphRunner,
                         source: GgmlStaticTensor,
                         destination: GgmlStaticTensor,
                         input_name: &'static str| {
        let mut session = runner
            .start_persistent_graph_session(config.context_bytes)
            .expect("persistent session");
        let graph = session.builder();
        let input = graph.new_tensor_1d_f32(1, input_name).expect("step input");
        graph.set_input(input).expect("step input marker");
        let output = graph
            .add(state.graph_tensor(source), input)
            .expect("state increment");
        let write = graph
            .cpy(output, state.graph_tensor(destination))
            .expect("state copy");
        graph
            .add_side_effect_root(write)
            .expect("state side-effect root");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("prepare persistent graph");
        (session, input, output)
    };
    let (mut zero_to_one, input0, output0) =
        build_session(&mut runner, bank0, bank1, "ping_pong_input0");
    let (mut one_to_zero, input1, output1) =
        build_session(&mut runner, bank1, bank0, "ping_pong_input1");

    let step = |session: &mut GgmlPersistentGraphSession,
                input: GgmlCpuTensor<'static>,
                output: GgmlCpuTensor<'static>| {
        let graph = session.builder();
        graph
            .set_f32_slice(input, &[1.0], "ping_pong_increment")
            .expect("upload increment");
        graph
            .compute_output_f32(output, 1)
            .expect("compute ping-pong step")[0]
    };

    assert_eq!(step(&mut zero_to_one, input0, output0), 1.0);
    assert_eq!(step(&mut one_to_zero, input1, output1), 2.0);
    assert_eq!(step(&mut zero_to_one, input0, output0), 3.0);
    assert_eq!(step(&mut one_to_zero, input1, output1), 4.0);

    // A new logical generation only needs to clear its source bank. The
    // first A->B graph overwrites the destination in full before it can
    // become authoritative.
    state
        .set_f32_slice(bank0, &[0.0], "ping_pong_bank0")
        .expect("reset source bank");
    assert_eq!(step(&mut zero_to_one, input0, output0), 1.0);
    assert_eq!(step(&mut one_to_zero, input1, output1), 2.0);
}

fn assert_transient_scheduler_release_drops_owner_and_rebuilds_runner(
    backend: GgmlCpuGraphBackend,
) {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let broker = std::sync::Arc::clone(services.memory_broker());
    let _scope =
        crate::models::native_execution_services::install_native_execution_services(&services);

    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.backend = backend;
    config.use_scheduler = true;
    let mut runner =
        GgmlCpuGraphRunner::new(config).expect("scheduler cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .expect("static tensor arena should initialize");
    let weight = arena
        .new_tensor_2d_f16(2, 2, "resident_weight")
        .expect("resident weight should allocate");
    arena
        .set_f16_bits_slice(weight, &[0x3c00, 0x0000, 0x0000, 0x3c00], "resident_weight")
        .expect("resident weight should upload");
    let retired_scheduler_leases = std::sync::Arc::downgrade(
        &runner
            .scheduler
            .as_ref()
            .expect("scheduler was requested")
            .memory_owner
            .scheduler_leases,
    );
    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(2, 1, "input")
        .expect("input should allocate");
    graph.set_input(input).expect("input should be marked");
    let output = graph
        .mul_mat(arena.graph_tensor(weight), input)
        .expect("resident weight should be usable");
    graph.set_output(output).expect("output should be marked");
    graph
        .prepare_outputs_for_upload(&[output])
        .expect("scheduler should allocate first graph");
    graph
        .set_f32_slice(input, &[2.0, 3.0], "input")
        .expect("input should upload");
    let values = graph
        .compute_output_f32(output, 2)
        .expect("first scheduler graph should compute");
    assert_eq!(values, vec![2.0, 3.0]);
    drop(graph);
    assert_eq!(
        runner
            .scheduler
            .as_ref()
            .expect("scheduler was requested")
            .memory_owner
            .active_graph_address
            .get(),
        None,
        "the one-shot graph must detach before its external arena can drop"
    );
    assert!(retired_scheduler_leases.upgrade().is_some());

    runner
        .release_transient_scheduler_working_set()
        .expect("completed transient graph working set should release");
    assert!(
        retired_scheduler_leases.upgrade().is_none(),
        "retired scheduler leases must drop with the native gallocr"
    );
    let released = broker.usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory);
    assert_eq!(released.pending_bytes, 0);
    assert!(!released.exclusive_pending);

    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(2, 1, "input_after_release")
        .expect("second input should allocate");
    graph
        .set_input(input)
        .expect("second input should be marked");
    let output = graph
        .mul_mat(arena.graph_tensor(weight), input)
        .expect("resident weight must survive scheduler release");
    graph
        .set_output(output)
        .expect("second output should be marked");
    graph
        .prepare_outputs_for_upload(&[output])
        .expect("rebuilt scheduler should allocate graph");
    graph
        .set_f32_slice(input, &[4.0, 5.0], "input_after_release")
        .expect("second input should upload");
    let values = graph
        .compute_output_f32(output, 2)
        .expect("rebuilt scheduler should remain reusable");
    assert_eq!(values, vec![4.0, 5.0]);
}

#[test]
fn transient_scheduler_release_drops_owner_and_rebuilds_runner() {
    assert_transient_scheduler_release_drops_owner_and_rebuilds_runner(GgmlCpuGraphBackend::Cpu);
}

#[test]
fn transient_scheduler_release_retains_private_leases_until_trim_can_retry() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let broker = std::sync::Arc::clone(services.memory_broker());
    let _scope =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.use_scheduler = true;
    let mut runner =
        GgmlCpuGraphRunner::new(config).expect("scheduler cpu graph runner should initialize");
    let output = runner
        .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
        .expect("scheduler graph should allocate and compute");
    assert_eq!(output, vec![4.0, 6.0]);

    let retired = runner
        .scheduler
        .as_ref()
        .expect("scheduler was requested")
        .memory_owner
        .private_leases();
    assert!(
        !retired.is_empty(),
        "scheduler allocation should retain backend-private accounting"
    );
    let usage_before_failure =
        broker.usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory);
    let error = runner
        .release_transient_scheduler_working_set_with(|_| {
            Err(GgmlCpuGraphError::BackendSchedulerPoisoned)
        })
        .expect_err("injected trim failure must fail the release");
    assert!(matches!(error, GgmlCpuGraphError::BackendSchedulerPoisoned));

    let retained = runner
        .scheduler
        .as_ref()
        .expect("failed release installs an empty replacement")
        .memory_owner
        .private_leases();
    assert_eq!(retained.len(), retired.len());
    assert!(retired.iter().all(|lease| {
        retained
            .iter()
            .any(|candidate| candidate.shares_reservation_with(lease))
    }));
    assert_eq!(
        broker.usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory),
        usage_before_failure,
        "a failed trim must not refund bytes that may still be physically cached"
    );

    runner
        .release_transient_scheduler_working_set()
        .expect("a later successful trim should release retained accounting");
    assert!(
        runner
            .scheduler
            .as_ref()
            .expect("successful release keeps an empty scheduler")
            .memory_owner
            .private_leases()
            .is_empty(),
        "retained private leases must detach after the retry succeeds"
    );
    let released = broker.usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory);
    assert_eq!(released.pending_bytes, 0);
    assert!(!released.exclusive_pending);
    assert!(!released.quarantined);
    let output = runner
        .compute_add_f32(&[5.0, 6.0], &[7.0, 8.0])
        .expect("runner should remain reusable after trim retry");
    assert_eq!(output, vec![12.0, 14.0]);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_transient_scheduler_release_drops_owner_and_rebuilds_runner() {
    assert_transient_scheduler_release_drops_owner_and_rebuilds_runner(GgmlCpuGraphBackend::Metal);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_scheduler_exact_zero_private_quote_uses_domain_headroom() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let broker = std::sync::Arc::clone(services.memory_broker());
    let _scope =
        crate::models::native_execution_services::install_native_execution_services(&services);
    assert!(broker.minimum_headroom_bytes() > 0);

    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Metal,
        use_scheduler: true,
        ..GgmlCpuGraphConfig::default()
    })
    .expect("Metal scheduler runner should initialize");
    let output = runner
        .compute_add_f32(&[1.0, 2.0], &[3.0, 4.0])
        .expect("Metal exact-zero private quote should admit under headroom policy");
    assert_eq!(output, vec![4.0, 6.0]);

    let usage = broker.usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory);
    assert_eq!(usage.pending_bytes, 0);
    assert!(!usage.exclusive_pending);
}

#[test]
fn runner_reports_scheduler_usage() {
    let mut direct = GgmlCpuGraphConfig::conservative_default();
    direct.use_scheduler = false;
    let direct_runner = GgmlCpuGraphRunner::new(direct).expect("direct runner should initialize");
    assert!(!direct_runner.uses_scheduler());

    let mut scheduled = GgmlCpuGraphConfig::conservative_default();
    scheduled.use_scheduler = true;
    let scheduled_runner =
        GgmlCpuGraphRunner::new(scheduled).expect("scheduler runner should initialize");
    assert!(scheduled_runner.uses_scheduler());
}

#[test]
fn tensor_set_get_f32_on_2d_tensor() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let tensor = graph
        .new_tensor_2d_f32(2, 2, "tensor")
        .expect("2d tensor allocation should succeed");
    graph
        .set_input(tensor)
        .expect("set_input should succeed before allocation");
    graph
        .set_output(tensor)
        .expect("set_output should succeed before allocation");

    graph
        .set_f32_1d(tensor, 0, 1.25)
        .expect("set_f32_1d for index 0 should succeed");
    graph
        .set_f32_1d(tensor, 1, -2.0)
        .expect("set_f32_1d for index 1 should succeed");
    graph
        .set_f32_1d(tensor, 2, 3.5)
        .expect("set_f32_1d for index 2 should succeed");
    graph
        .set_f32_1d(tensor, 3, 8.0)
        .expect("set_f32_1d for index 3 should succeed");

    let value = graph
        .get_f32_1d(tensor, 2)
        .expect("get_f32_1d should return the written value");
    assert!((value - 3.5).abs() < 1.0e-6);

    let output = graph
        .compute_output_f32(tensor, 4)
        .expect("single-tensor forward graph should compute");
    assert_eq!(output, vec![1.25, -2.0, 3.5, 8.0]);
}

#[test]
fn row_visitor_reuses_one_host_row_and_matches_full_readback() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let tensor = graph
        .new_tensor_2d_f32(2, 3, "rows")
        .expect("2d tensor allocation should succeed");
    graph
        .set_input(tensor)
        .expect("set_input should succeed before allocation");
    graph
        .set_output(tensor)
        .expect("set_output should succeed before allocation");
    graph
        .set_f32_slice(tensor, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "rows")
        .expect("row-major upload");

    let mut visited = Vec::new();
    let mut max_row_len = 0usize;
    reset_test_tensor_readback_count();
    graph
        .compute_output_f32_rows_for_each(tensor, 2, 3, |index, row| {
            max_row_len = max_row_len.max(row.len());
            visited.push((index, row.to_vec()));
            Ok(())
        })
        .expect("row visitor should compute once and stream rows");
    assert_eq!(
        test_tensor_readback_count(),
        1,
        "rows that fit in one transfer chunk must share a single tensor_get"
    );
    assert_eq!(
        max_row_len, 2,
        "visitor working set must be one logit row, not the full matrix"
    );
    assert_eq!(
        visited,
        vec![
            (0, vec![1.0, 2.0]),
            (1, vec![3.0, 4.0]),
            (2, vec![5.0, 6.0]),
        ]
    );
}

#[test]
fn graph_can_compute_multiple_f32_outputs() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let lhs = graph
        .new_tensor_1d_f32(3, "lhs")
        .expect("lhs allocation should succeed");
    let rhs = graph
        .new_tensor_1d_f32(3, "rhs")
        .expect("rhs allocation should succeed");
    graph.set_input(lhs).expect("lhs input should be accepted");
    graph.set_input(rhs).expect("rhs input should be accepted");
    let sum = graph.add(lhs, rhs).expect("add should build");
    let product = graph.mul(lhs, rhs).expect("mul should build");
    graph
        .set_f32_slice(lhs, &[1.0, 2.0, 3.0], "lhs")
        .expect("lhs upload should succeed");
    graph
        .set_f32_slice(rhs, &[4.0, 5.0, 6.0], "rhs")
        .expect("rhs upload should succeed");

    let outputs = graph
        .compute_outputs_f32(&[(sum, 3), (product, 3)])
        .expect("multi-output graph should compute");
    assert_eq!(outputs, vec![vec![5.0, 7.0, 9.0], vec![4.0, 10.0, 18.0]]);
}

#[test]
fn prelude_like_tiny_graph_with_conv_add_gelu_reshape_permute_and_view() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();

    let mel = graph
        .new_tensor_2d_f32(4, 2, "mel")
        .expect("mel allocation should succeed");
    let conv1_w = graph
        .new_tensor_3d_f32(3, 2, 2, "conv1_w")
        .expect("conv1_w allocation should succeed");
    let conv1_b = graph
        .new_tensor_2d_f32(1, 2, "conv1_b")
        .expect("conv1_b allocation should succeed");
    let conv2_w = graph
        .new_tensor_3d_f32(3, 2, 3, "conv2_w")
        .expect("conv2_w allocation should succeed");
    let conv2_b = graph
        .new_tensor_2d_f32(1, 3, "conv2_b")
        .expect("conv2_b allocation should succeed");

    graph.set_input(mel).expect("mel set_input should succeed");
    graph
        .set_input(conv1_w)
        .expect("conv1_w set_input should succeed");
    graph
        .set_input(conv1_b)
        .expect("conv1_b set_input should succeed");
    graph
        .set_input(conv2_w)
        .expect("conv2_w set_input should succeed");
    graph
        .set_input(conv2_b)
        .expect("conv2_b set_input should succeed");

    let conv1 = graph
        .conv_1d(conv1_w, mel, 1, 1, 1)
        .expect("conv1 op should build");
    let conv1 = graph
        .add(conv1, conv1_b)
        .expect("conv1 bias add should build");
    let conv1 = graph.gelu(conv1).expect("conv1 gelu should build");

    let conv2 = graph
        .conv_1d(conv2_w, conv1, 2, 1, 1)
        .expect("conv2 op should build");
    let conv2 = graph
        .add(conv2, conv2_b)
        .expect("conv2 bias add should build");
    let conv2 = graph.gelu(conv2).expect("conv2 gelu should build");

    let reshaped = graph
        .reshape_3d(conv2, 2, 3, 1)
        .expect("reshape_3d should build");
    let permuted = graph
        .permute(reshaped, 1, 0, 2, 3)
        .expect("permute should build");
    let contiguous = graph
        .cont(permuted)
        .expect("contiguous projection should build");
    let flattened = graph
        .reshape_2d(contiguous, 3, 2)
        .expect("reshape_2d should build");
    let output_tensor = graph
        .view_2d(flattened, 3, 2, 3 * std::mem::size_of::<f32>(), 0)
        .expect("view_2d should build");
    graph
        .set_output(output_tensor)
        .expect("set_output should succeed before allocation");

    let _ = output_tensor;
}

#[test]
fn grouped_attention_keeps_every_token_in_its_query_head() {
    for name in ["HIP0", "ROCm0", "CUDA0", "Vulkan0", "unknown"] {
        let capabilities =
            GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Gpu, name);
        assert_eq!(
            capabilities.prefer_strided_gqa,
            cfg!(target_os = "windows") && matches!(name, "HIP0" | "ROCm0")
        );
    }
    let mut runner =
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).expect("CPU graph");
    // Execute both layouts on CPU with exactly representable, distinct
    // values for every head. Include both sides of the single-token cliff.
    for (width, queries, kv, heads) in [
        (345, 1, 4, 16),
        (346, 1, 4, 16),
        (347, 1, 4, 16),
        (7, 1, 2, 6),
        (3, 1, 2, 2),
        (7, 5, 2, 6),
        (8, 6, 2, 8),
        (3, 2, 2, 2),
    ] {
        let mut compute = |grouped| {
            let mut graph = runner.start_graph();
            graph.backend_capabilities.prefer_strided_gqa = grouped;
            let left = graph.new_tensor_3d_f32(width, 3, kv, "kv").expect("kv");
            let right = graph
                .new_tensor_3d_f32(width, queries, heads, "q")
                .expect("q");
            graph.set_input(left).expect("kv input");
            graph.set_input(right).expect("q input");
            let out = graph
                .mul_mat_grouped_values(left, right)
                .expect("attention");
            assert_eq!(
                graph.tensor_shape_4d(out).expect("shape"),
                [3, queries, heads, 1]
            );
            graph.set_output(out).expect("output");
            let values = |size: usize, period: usize| {
                (0..size)
                    .map(|i| (i % period) as f32 - 5.0)
                    .collect::<Vec<_>>()
            };
            graph
                .set_f32_slice(left, &values(width * 3 * kv, 13), "kv")
                .expect("upload kv");
            graph
                .set_f32_slice(right, &values(width * queries * heads, 17), "q")
                .expect("upload q");
            graph
                .compute_output_f32(out, 3 * queries * heads)
                .expect("product")
        };
        assert_eq!(
            compute(false),
            compute(true),
            "width={width}, queries={queries}"
        );
    }
    let mut graph = runner.start_graph();
    graph.backend_capabilities.prefer_strided_gqa = true;
    let kv = graph.new_tensor_3d_f32(7, 3, 2, "kv").unwrap();
    let q = graph.new_tensor_3d_f32(7, 1, 3, "q").unwrap();
    assert!(graph.mul_mat_grouped_values(kv, q).is_err());
}

#[test]
fn grouped_attention_keeps_causal_and_unwritten_rows_masked() {
    let mut runner =
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).expect("CPU graph");
    // Query counts and fixed KV spans on either side of the HIP regression.
    for (span, queries) in [(90, 90), (147, 147), (345, 1), (346, 1), (402, 1)] {
        let mut compute = |fold: bool| {
            let mut graph = runner.start_graph();
            graph.backend_capabilities.prefer_strided_gqa = fold;
            let k = graph.new_tensor_3d_f32(4, span, 2, "k").expect("keys");
            let q = graph
                .new_tensor_3d_f32(4, queries, 8, "q")
                .expect("queries");
            let v = graph.new_tensor_3d_f32(span, 4, 2, "v").expect("values");
            let mask = graph
                .new_tensor_2d_f32(span, queries, "mask")
                .expect("mask");
            for tensor in [k, q, v, mask] {
                graph.set_input(tensor).expect("input");
            }
            let scores = graph.mul_mat(k, q).expect("scores");
            let probs = graph
                .soft_max_ext(scores, Some(mask), 0.5, 0.0)
                .expect("mask scores");
            let out = graph
                .mul_mat_grouped_values(v, probs)
                .expect("weighted values");
            graph.set_output(out).expect("output");
            let data = |count: usize| {
                (0..count)
                    .map(|i| (i % 23) as f32 / 23.0)
                    .collect::<Vec<_>>()
            };
            graph.set_f32_slice(k, &data(8 * span), "k").expect("keys");
            graph
                .set_f32_slice(q, &data(32 * queries), "q")
                .expect("queries");
            let visible = if queries == 1 { 91 } else { span };
            let mut values = data(8 * span);
            for row in values.chunks_mut(span) {
                row[visible..].fill(1000.0);
            }
            graph.set_f32_slice(v, &values, "v").expect("values");
            let mut bias = vec![f32::NEG_INFINITY; span * queries];
            for (i, row) in bias.chunks_mut(span).enumerate() {
                row[..visible - queries + i + 1].fill(0.0);
            }
            graph.set_f32_slice(mask, &bias, "mask").expect("bias");
            graph
                .compute_output_f32(out, 32 * queries)
                .expect("context")
        };
        let reference = compute(false);
        let folded = compute(true);
        for (&a, &b) in reference.iter().zip(&folded) {
            assert!(
                (0.0..=1.0).contains(&b) && (a - b).abs() < 1e-5,
                "span={span} queries={queries} {a} vs {b}"
            );
        }
    }
}

#[test]
fn tiny_graph_mul_mat_success() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let lhs = graph
        .new_tensor_2d_f32(2, 2, "lhs")
        .expect("lhs allocation should succeed");
    let rhs = graph
        .new_tensor_2d_f32(2, 2, "rhs")
        .expect("rhs allocation should succeed");

    graph.set_input(lhs).expect("lhs set_input should succeed");
    graph.set_input(rhs).expect("rhs set_input should succeed");

    let product = graph.mul_mat(lhs, rhs).expect("mul_mat should build");
    graph
        .set_output(product)
        .expect("set_output should succeed before allocation");

    graph
        .set_f32_slice(lhs, &[1.0, 2.0, 3.0, 4.0], "lhs")
        .expect("lhs upload should succeed");
    graph
        .set_f32_slice(rhs, &[5.0, 6.0, 7.0, 8.0], "rhs")
        .expect("rhs upload should succeed");

    let output = graph
        .compute_output_f32(product, 4)
        .expect("mul_mat graph should compute");
    assert_eq!(output, vec![17.0, 39.0, 23.0, 53.0]);
}

#[test]
fn q8_matmul_preserves_column_order_across_the_single_column_boundary() {
    use crate::ggml_runtime::GgmlKvElementType;

    // Each 32-value block has scale 1. Integer sums stay exact, even with
    // different reduction orders. Exercise tails on both matrix axes.
    const K: usize = 96;
    const M: usize = 17;
    let values = |rows: usize, seed: usize| -> Vec<f32> {
        (0..rows * K)
            .map(|i| match i % 32 {
                0 => 127.0,
                1 => -127.0,
                _ => ((i * seed + i / 32) % 203) as f32 - 101.0,
            })
            .collect()
    };
    let weights = values(M, 7);
    let packed = GgmlKvElementType::Q8_0
        .quantize_rows_from_f32(&weights, K, M)
        .expect("pack Q8_0 weights");
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).expect("CPU");
    for n in [1, 2, 9] {
        let inputs = values(n, 13);
        let mut graph = runner.start_graph();
        let a = graph
            .new_tensor_2d_typed(K, M, ffi::GGML_TYPE_Q8_0, "a")
            .unwrap();
        let b = graph.new_tensor_2d_f32(K, n, "b").unwrap();
        graph.set_input(a).unwrap();
        graph.set_input(b).unwrap();
        let product = graph.mul_mat(a, b).unwrap();
        graph.set_output(product).unwrap();
        graph.set_bytes_slice(a, &packed, "a").unwrap();
        graph.set_f32_slice(b, &inputs, "b").unwrap();
        let actual = graph.compute_output_f32(product, M * n).unwrap();
        for (col, input) in inputs.chunks_exact(K).enumerate() {
            for (row, weight) in weights.chunks_exact(K).enumerate() {
                let dot: f32 = input.iter().zip(weight).map(|(x, y)| x * y).sum();
                assert_eq!(actual[col * M + row], dot, "n={n}, col={col}, row={row}");
            }
        }
    }
}

#[test]
fn graph_can_use_static_f16_weight_tensor() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .expect("static tensor arena should initialize");
    let weight = arena
        .new_tensor_2d_f16(2, 2, "static_weight")
        .expect("static f16 tensor should allocate");
    arena
        .set_f16_bits_slice(weight, &[0x3c00, 0x0000, 0x0000, 0x3c00], "static_weight")
        .expect("static weight upload should succeed");

    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(2, 1, "input")
        .expect("input should allocate");
    graph.set_input(input).expect("input should be marked");
    let output = graph
        .mul_mat(arena.graph_tensor(weight), input)
        .expect("static weight should be usable in graph");
    graph.set_output(output).expect("output should be marked");
    graph
        .set_f32_slice(input, &[2.0, 3.0], "input")
        .expect("input upload should succeed");
    let output = graph
        .compute_output_f32(output, 2)
        .expect("graph should compute with static f16 tensor");
    assert_eq!(output, vec![2.0, 3.0]);
}

#[test]
fn graph_can_use_static_f16_view_tensor() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .expect("static tensor arena should initialize");
    let base = arena
        .new_tensor_2d_f16(2, 4, "static_weight_base")
        .expect("static base tensor should allocate");
    let view = arena
        .view_2d(
            base,
            2,
            2,
            2 * std::mem::size_of::<u16>(),
            4 * std::mem::size_of::<u16>(),
            "static_weight_view",
        )
        .expect("static view should allocate");
    arena
        .set_f16_bits_slice(
            base,
            &[
                0x3c00, 0x0000, 0x0000, 0x3c00, // identity
                0x4000, 0x0000, 0x0000, 0x4000, // 2 * identity
            ],
            "static_weight_base",
        )
        .expect("static base upload should succeed");

    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(2, 1, "input")
        .expect("input should allocate");
    graph.set_input(input).expect("input should be marked");
    let output = graph
        .mul_mat(arena.graph_tensor(view), input)
        .expect("static view should be usable in graph");
    graph.set_output(output).expect("output should be marked");
    graph
        .set_f32_slice(input, &[3.0, 4.0], "input")
        .expect("input upload should succeed");
    let output = graph
        .compute_output_f32(output, 2)
        .expect("graph should compute with static f16 view tensor");
    assert_eq!(output, vec![6.0, 8.0]);
}

#[test]
fn graph_mul_mat_accepts_f16_rhs_input() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .expect("static tensor arena should initialize");
    let weight = arena
        .new_tensor_2d_f16(2, 2, "static_weight")
        .expect("static f16 tensor should allocate");
    arena
        .set_f16_bits_slice(weight, &[0x3c00, 0x0000, 0x0000, 0x3c00], "static_weight")
        .expect("static weight upload should succeed");

    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f16(2, 1, "input_f16")
        .expect("input should allocate");
    graph.set_input(input).expect("input should be marked");
    let output = graph
        .mul_mat(arena.graph_tensor(weight), input)
        .expect("mul_mat should accept f16 rhs");
    let output_f32 = graph
        .cast(output, ffi::GGML_TYPE_F32)
        .expect("output cast should build");
    graph
        .set_output(output_f32)
        .expect("output should be marked");
    graph
        .set_f16_bits_slice(input, &[0x4000, 0x4200], "input_f16")
        .expect("input upload should succeed");
    let output = graph
        .compute_output_f32(output_f32, 2)
        .expect("graph should compute with f16 rhs input");
    assert_eq!(output, vec![2.0, 3.0]);
}

#[test]
fn f32_rhs_range_precision_policy_is_cuda_like_f16_gpu_only() {
    let cuda = GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Gpu, "CUDA0");
    assert!(mul_mat_requires_f32_precision_to_preserve_range(
        cuda,
        ffi::GGML_TYPE_F16,
        ffi::GGML_TYPE_F32,
    ));
    let vulkan =
        GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Gpu, "Vulkan0");
    let cpu = GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Cpu, "CPU");
    let metal = GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Metal, "Metal");
    for (capabilities, lhs, rhs) in [
        (vulkan, ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32),
        (cpu, ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32),
        (metal, ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32),
        (cuda, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_F32),
        (cuda, ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F16),
    ] {
        assert!(!mul_mat_requires_f32_precision_to_preserve_range(
            capabilities,
            lhs,
            rhs,
        ));
    }
}

#[test]
fn range_preserving_projection_keeps_a_wide_finite_result() {
    let mut runner =
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).expect("CPU runner");
    let mut graph = runner.start_graph();
    // Exercise the CUDA precision decision on every CI host. Execution
    // here is still CPU. A real device check covers the native kernel.
    graph.backend_capabilities =
        GgmlBackendCapabilities::from_backend_for_test(GgmlCpuGraphBackend::Gpu, "CUDA0");
    let weight = graph.new_tensor_2d_f16(2, 1, "weight").unwrap();
    let input = graph.new_tensor_2d_f32(2, 1, "input").unwrap();
    let out = graph.mul_mat_preserving_f32_range(weight, input).unwrap();
    // SAFETY: the graph owns this live native tensor for the entire test.
    let layout = unsafe { &*out.raw.as_ptr().cast::<ffi::GgmlTensorAllocPrefix>() };
    assert_eq!(layout.op_params[0], ffi::GGML_PREC_F32);
    graph.set_output(out).unwrap();
    graph
        .set_f16_bits_slice(weight, &[0x3c00, 0x3c00], "weight")
        .unwrap();
    graph.set_f32_slice(input, &[40_000.0; 2], "input").unwrap();
    assert_eq!(graph.compute_output_f32(out, 1).unwrap(), [80_000.0]);
}

#[test]
fn accumulation_precision_rejects_unsupported_ops() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let graph = runner.start_graph();
    let input = graph.new_tensor_2d_f32(2, 1, "input").unwrap();
    assert!(matches!(
        input.set_accumulation_precision(ffi::GGML_PREC_F32),
        Err(GgmlCpuGraphError::UnsupportedInputs { .. })
    ));
}

#[test]
fn explicit_flash_attn_precision_reaches_native_op_params() {
    use super::GgmlFlashAttentionPrecision;

    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let graph = runner.start_graph();
    let q = graph.new_tensor_2d_f32(64, 2, "q").unwrap();
    let k = graph.new_tensor_2d_f32(64, 2, "k").unwrap();
    let v = graph.new_tensor_2d_f32(64, 2, "v").unwrap();
    for (precision, expected) in [
        (
            GgmlFlashAttentionPrecision::Default,
            ffi::GGML_PREC_UNDEFINED,
        ),
        (GgmlFlashAttentionPrecision::F32, ffi::GGML_PREC_F32),
    ] {
        let output = graph
            .flash_attn_ext_with_precision(q, k, v, None, 1.0, 0.0, 0.0, precision)
            .expect("precision-tagged attention should build");
        let layout = unsafe { *(output.raw.as_ptr() as *const ffi::GgmlTensorAllocPrefix) };
        assert_eq!(layout.op_params[3], expected);
    }
}

#[test]
fn explicit_mul_mat_precision_reaches_native_op_params() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .expect("static tensor arena should initialize");
    let weight = arena
        .new_tensor_2d_f16(2, 2, "static_weight")
        .expect("static f16 tensor should allocate");
    let graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(2, 1, "input")
        .expect("input should allocate");
    let precise = graph
        .mul_mat_with_precision(arena.graph_tensor(weight), input, GgmlMatmulPrecision::F32)
        .expect("precision-tagged matmul should build");
    let default = graph
        .mul_mat_with_precision(
            arena.graph_tensor(weight),
            input,
            GgmlMatmulPrecision::Default,
        )
        .expect("default-precision matmul should build");
    let precise_layout = unsafe { *(precise.raw.as_ptr() as *const ffi::GgmlTensorAllocPrefix) };
    let default_layout = unsafe { *(default.raw.as_ptr() as *const ffi::GgmlTensorAllocPrefix) };
    assert_eq!(precise_layout.op_params[0], ffi::GGML_PREC_F32);
    assert_eq!(default_layout.op_params[0], ffi::GGML_PREC_UNDEFINED);
}

#[test]
fn graph_side_effect_root_can_copy_f32_into_static_f16_tensor() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .expect("static tensor arena should initialize");
    let target = arena
        .new_tensor_2d_f16(2, 1, "static_target")
        .expect("static f16 target should allocate");
    arena
        .set_f16_bits_slice(target, &[0x0000, 0x0000], "static_target")
        .expect("static target should initialize");

    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(2, 1, "input")
        .expect("input should allocate");
    graph.set_input(input).expect("input should be settable");
    let input_flat = graph
        .reshape_1d(input, 2)
        .expect("input should reshape to one dimension");
    let target_flat = graph
        .view_1d(arena.graph_tensor(target), 2, 0)
        .expect("target view should build");
    let write = graph
        .cpy(input_flat, target_flat)
        .expect("f32 to f16 cpy should build");
    graph
        .add_side_effect_root(write)
        .expect("side effect root should register before allocation");
    let output_buffer = graph
        .new_tensor_1d_f32(2, "output_buffer")
        .expect("output buffer should allocate");
    let output = graph
        .cpy(target_flat, output_buffer)
        .expect("f16 to f32 cpy should build");
    graph
        .set_output(output)
        .expect("output should be settable before allocation");

    graph
        .set_f32_slice(input, &[1.5, -2.0], "input")
        .expect("input upload should succeed");
    let output = graph
        .compute_output_f32(output, 2)
        .expect("graph should compute side effect before output");
    assert_eq!(output, vec![1.5, -2.0]);
}

#[test]
fn norm_scale_add_with_repeat_smoke() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(2, 2, "input")
        .expect("input allocation should succeed");
    let bias_base = graph
        .new_tensor_1d_f32(2, "bias_base")
        .expect("bias_base allocation should succeed");
    graph
        .set_input(input)
        .expect("input set_input should succeed");
    graph
        .set_input(bias_base)
        .expect("bias_base set_input should succeed");

    let normed = graph.norm(input, 1.0e-5).expect("norm should build");
    let _ = graph
        .rms_norm(input, 1.0e-5)
        .expect("rms_norm should build for encoder seam completeness");
    let scaled = graph.scale(normed, 0.5).expect("scale should build");
    let bias = graph
        .repeat(bias_base, scaled)
        .expect("repeat should build for broadcast bias");
    let shifted = graph.add(scaled, bias).expect("add should build");
    graph
        .set_output(shifted)
        .expect("set_output should succeed before allocation");

    graph
        .set_f32_slice(input, &[1.0, 2.0, -1.0, 3.0], "input")
        .expect("input upload should succeed");
    graph
        .set_f32_slice(bias_base, &[0.1, -0.1], "bias_base")
        .expect("bias upload should succeed");

    let output = graph
        .compute_output_f32(shifted, 4)
        .expect("norm/scale/add graph should compute");
    assert!(output.iter().all(|value| value.is_finite()));
}

#[test]
fn qwen_llm_primitive_ops_smoke() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let states = graph
        .new_tensor_3d_f32(4, 2, 2, "states")
        .expect("states allocation should succeed");
    let positions = graph
        .new_tensor_1d_i32(2, "positions")
        .expect("positions allocation should succeed");
    graph.set_input(states).expect("states should be input");
    graph
        .set_input(positions)
        .expect("positions should be input");

    let params =
        GgmlRopeExtParams::qwen_neox(4, 64, 1_000_000.0).expect("rope params should build");
    let rope = graph
        .rope_ext(states, positions, params)
        .expect("rope_ext should build");
    let rope = graph.cont(rope).expect("rope output should materialize");
    let silu = graph.silu(rope).expect("silu should build");
    let expanded = graph
        .repeat_4d(silu, 4, 2, 2, 2)
        .expect("repeat_4d should build");
    let cast_f16 = graph
        .cast(expanded, ffi::GGML_TYPE_F16)
        .expect("cast to f16 should build");
    let cast_f32 = graph
        .cast(cast_f16, ffi::GGML_TYPE_F32)
        .expect("cast back to f32 should build");
    graph
        .set_output(cast_f32)
        .expect("output should be settable");

    let values: Vec<f32> = (0..16).map(|index| index as f32 * 0.125 - 1.0).collect();
    graph
        .set_f32_slice(states, &values, "states")
        .expect("states upload should succeed");
    graph
        .set_i32_slice(positions, &[0, 1], "positions")
        .expect("positions upload should succeed");
    let output = graph
        .compute_output_f32(cast_f32, 32)
        .expect("primitive graph should compute");
    assert_eq!(output.len(), 32);
    assert!(output.iter().all(|value| value.is_finite()));
}

#[test]
fn batched_rope_ext_sequence_axis_matches_serial_positions() {
    fn compute_rope(values: &[f32], positions: &[i32], n_seq: usize) -> Vec<f32> {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu graph runner should initialize");
        let mut graph = runner.start_graph();
        let states = graph
            .new_tensor_3d_f32(4, 1, n_seq, "states")
            .expect("states should allocate");
        let positions_tensor = graph
            .new_tensor_1d_i32(n_seq, "positions")
            .expect("positions should allocate");
        graph.set_input(states).expect("states should be input");
        graph
            .set_input(positions_tensor)
            .expect("positions should be input");
        let params =
            GgmlRopeExtParams::qwen_neox(4, 64, 1_000_000.0).expect("rope params should build");
        let output = graph
            .rope_ext(states, positions_tensor, params)
            .expect("rope_ext should build");
        graph.set_output(output).expect("output should be settable");
        graph
            .set_f32_slice(states, values, "states")
            .expect("states upload should succeed");
        graph
            .set_i32_slice(positions_tensor, positions, "positions")
            .expect("positions upload should succeed");
        graph
            .compute_output_f32(output, values.len())
            .expect("rope_ext should compute")
    }

    let seq0 = [1.0, 0.5, -0.25, 0.75];
    let seq1 = [-0.3, 0.8, 1.25, -1.0];
    let batched_values = [
        seq0[0], seq0[1], seq0[2], seq0[3], seq1[0], seq1[1], seq1[2], seq1[3],
    ];
    let batched = compute_rope(&batched_values, &[0, 7], 2);
    let serial0 = compute_rope(&seq0, &[0], 1);
    let serial1 = compute_rope(&seq1, &[7], 1);

    assert_f32_close(&batched[0..4], &serial0, 1.0e-5);
    assert_f32_close(&batched[4..8], &serial1, 1.0e-5);
}

#[test]
fn batched_set_rows_sequence_indices_match_serial_planes() {
    fn compute_set_rows(n_seq: usize, src_values: &[f32], rows: &[i32]) -> Vec<f32> {
        const HEAD_DIM: usize = 2;
        const MAX_POSITIONS: usize = 4;
        const KV_HEADS: usize = 2;

        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu graph runner should initialize");
        let mut graph = runner.start_graph();
        let dst = graph
            .new_tensor_4d_f32(HEAD_DIM, MAX_POSITIONS, KV_HEADS, n_seq, "dst")
            .expect("dst should allocate");
        let src = graph
            .new_tensor_4d_f32(HEAD_DIM, 1, KV_HEADS, n_seq, "src")
            .expect("src should allocate");
        let row_indices = graph
            .new_tensor_4d_typed(1, 1, n_seq, 1, ffi::GGML_TYPE_I32, "row_indices")
            .expect("row indices should allocate");
        graph.set_input(dst).expect("dst should be input");
        graph.set_input(src).expect("src should be input");
        graph
            .set_input(row_indices)
            .expect("row indices should be input");
        let output = graph
            .set_rows(dst, src, row_indices)
            .expect("set_rows should build for [1,1,N,1] indices");
        graph.set_output(output).expect("output should be settable");

        let dst_values = vec![0.0; HEAD_DIM * MAX_POSITIONS * KV_HEADS * n_seq];
        graph
            .set_f32_slice(dst, &dst_values, "dst")
            .expect("dst upload should succeed");
        graph
            .set_f32_slice(src, src_values, "src")
            .expect("src upload should succeed");
        graph
            .set_i32_slice(row_indices, rows, "row_indices")
            .expect("row indices upload should succeed");
        graph
            .compute_output_f32(output, dst_values.len())
            .expect("set_rows should compute")
    }

    let batched_src = [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0];
    let batched = compute_set_rows(2, &batched_src, &[1, 3]);
    let serial0 = compute_set_rows(1, &batched_src[0..4], &[1]);
    let serial1 = compute_set_rows(1, &batched_src[4..8], &[3]);
    let plane_len = serial0.len();

    assert_f32_close(&batched[0..plane_len], &serial0, 0.0);
    assert_f32_close(&batched[plane_len..plane_len * 2], &serial1, 0.0);
}

#[test]
fn set_rows_accepts_row_contiguous_permuted_source() {
    const HEAD_DIM: usize = 2;
    const HEADS: usize = 2;
    const TOKENS: usize = 2;
    const SEQUENCES: usize = 2;
    const MAX_POSITIONS: usize = 4;

    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let dst = graph
        .new_tensor_4d_f32(HEAD_DIM, MAX_POSITIONS, HEADS, SEQUENCES, "dst")
        .expect("dst should allocate");
    let src_input = graph
        .new_tensor_4d_f32(HEAD_DIM, HEADS, TOKENS, SEQUENCES, "src")
        .expect("src should allocate");
    let row_indices = graph
        .new_tensor_4d_typed(TOKENS, 1, SEQUENCES, 1, ffi::GGML_TYPE_I32, "row_indices")
        .expect("row indices should allocate");
    graph.set_input(dst).expect("dst should be input");
    graph.set_input(src_input).expect("src should be input");
    graph
        .set_input(row_indices)
        .expect("row indices should be input");

    let src_permuted = graph
        .permute(src_input, 0, 2, 1, 3)
        .expect("source permutation should build");
    assert!(
        !unsafe { ffi::ggml_is_contiguous(src_permuted.raw.as_ptr()) },
        "[D,H,T,S] -> [D,T,H,S] must not be fully contiguous"
    );
    assert!(
        unsafe { ffi::ggml_is_contiguous_rows(src_permuted.raw.as_ptr()) },
        "[D,H,T,S] -> [D,T,H,S] must preserve row contiguity"
    );
    let output = graph
        .set_rows(dst, src_permuted, row_indices)
        .expect("set_rows should accept a row-contiguous permuted source");
    graph.set_output(output).expect("output should be settable");

    let src_values: Vec<f32> = (0..HEAD_DIM * HEADS * TOKENS * SEQUENCES)
        .map(|index| index as f32 + 1.0)
        .collect();
    let dst_values = vec![0.0; HEAD_DIM * MAX_POSITIONS * HEADS * SEQUENCES];
    let rows = [1_i32, 3, 0, 2];
    graph
        .set_f32_slice(dst, &dst_values, "dst")
        .expect("dst upload should succeed");
    graph
        .set_f32_slice(src_input, &src_values, "src")
        .expect("src upload should succeed");
    graph
        .set_i32_slice(row_indices, &rows, "row_indices")
        .expect("row indices upload should succeed");
    let output = graph
        .compute_output_f32(output, dst_values.len())
        .expect("set_rows should compute");

    for sequence in 0..SEQUENCES {
        for head in 0..HEADS {
            for token in 0..TOKENS {
                let row = rows[sequence * TOKENS + token] as usize;
                for dim in 0..HEAD_DIM {
                    let source_index =
                        dim + HEAD_DIM * (head + HEADS * (token + TOKENS * sequence));
                    let output_index =
                        dim + HEAD_DIM * (row + MAX_POSITIONS * (head + HEADS * sequence));
                    assert_eq!(output[output_index], src_values[source_index]);
                }
            }
            for row in 0..MAX_POSITIONS {
                if rows[sequence * TOKENS..(sequence + 1) * TOKENS].contains(&(row as i32)) {
                    continue;
                }
                for dim in 0..HEAD_DIM {
                    let output_index =
                        dim + HEAD_DIM * (row + MAX_POSITIONS * (head + HEADS * sequence));
                    assert_eq!(output[output_index], 0.0);
                }
            }
        }
    }
}

#[test]
fn batched_set_rows_multiple_query_rows_match_serial_planes() {
    fn compute_set_rows(
        n_seq: usize,
        token_count: usize,
        src_values: &[f32],
        rows: &[i32],
    ) -> Vec<f32> {
        const HEAD_DIM: usize = 2;
        const MAX_POSITIONS: usize = 4;
        const KV_HEADS: usize = 2;

        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu graph runner should initialize");
        let mut graph = runner.start_graph();
        let dst = graph
            .new_tensor_4d_f32(HEAD_DIM, MAX_POSITIONS, KV_HEADS, n_seq, "dst")
            .expect("dst should allocate");
        let src = graph
            .new_tensor_4d_f32(HEAD_DIM, token_count, KV_HEADS, n_seq, "src")
            .expect("src should allocate");
        let row_indices = graph
            .new_tensor_4d_typed(token_count, 1, n_seq, 1, ffi::GGML_TYPE_I32, "row_indices")
            .expect("row indices should allocate");
        graph.set_input(dst).expect("dst should be input");
        graph.set_input(src).expect("src should be input");
        graph
            .set_input(row_indices)
            .expect("row indices should be input");
        let output = graph
            .set_rows(dst, src, row_indices)
            .expect("set_rows should build for [T,1,N,1] indices");
        graph.set_output(output).expect("output should be settable");

        let dst_values = vec![0.0; HEAD_DIM * MAX_POSITIONS * KV_HEADS * n_seq];
        graph
            .set_f32_slice(dst, &dst_values, "dst")
            .expect("dst upload should succeed");
        graph
            .set_f32_slice(src, src_values, "src")
            .expect("src upload should succeed");
        graph
            .set_i32_slice(row_indices, rows, "row_indices")
            .expect("row indices upload should succeed");
        graph
            .compute_output_f32(output, dst_values.len())
            .expect("set_rows should compute")
    }

    let seq0_src = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0];
    let seq1_src = [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0];
    let batched_src = [
        seq0_src[0],
        seq0_src[1],
        seq0_src[2],
        seq0_src[3],
        seq0_src[4],
        seq0_src[5],
        seq0_src[6],
        seq0_src[7],
        seq1_src[0],
        seq1_src[1],
        seq1_src[2],
        seq1_src[3],
        seq1_src[4],
        seq1_src[5],
        seq1_src[6],
        seq1_src[7],
    ];
    let batched = compute_set_rows(2, 2, &batched_src, &[0, 1, 2, 3]);
    let serial0 = compute_set_rows(1, 2, &seq0_src, &[0, 1]);
    let serial1 = compute_set_rows(1, 2, &seq1_src, &[2, 3]);
    let plane_len = serial0.len();

    assert_f32_close(&batched[0..plane_len], &serial0, 0.0);
    assert_f32_close(&batched[plane_len..plane_len * 2], &serial1, 0.0);
}

#[test]
fn set_rows_rejects_indices_with_dim3_batching() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    let dst = graph
        .new_tensor_4d_f32(2, 4, 2, 2, "dst")
        .expect("dst should allocate");
    let src = graph
        .new_tensor_4d_f32(2, 1, 2, 2, "src")
        .expect("src should allocate");
    let row_indices = graph
        .new_tensor_4d_typed(1, 1, 1, 2, ffi::GGML_TYPE_I32, "row_indices")
        .expect("row indices should allocate");

    match graph.set_rows(dst, src, row_indices) {
        Ok(_) => panic!("set_rows should reject indices.ne3 > 1"),
        Err(GgmlCpuGraphError::UnsupportedInputs { reason }) => {
            assert_eq!(reason, "ggml_set_rows indices.ne3 must equal 1");
        }
        Err(err) => panic!("unexpected set_rows error: {err}"),
    }
}

#[test]
fn batched_flash_attn_ext_mask_planes_match_serial_runs() {
    fn compute_flash_attn(
        n_seq: usize,
        q_values: &[f32],
        k_values: &[f32],
        v_values: &[f32],
        mask_bits: &[u16],
    ) -> Vec<f32> {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu graph runner should initialize");
        let mut graph = runner.start_graph();
        let q = graph
            .new_tensor_4d_f32(2, 1, 1, n_seq, "q")
            .expect("q should allocate");
        let k = graph
            .new_tensor_4d_f32(2, 2, 1, n_seq, "k")
            .expect("k should allocate");
        let v = graph
            .new_tensor_4d_f32(2, 2, 1, n_seq, "v")
            .expect("v should allocate");
        let mask = graph
            .new_tensor_4d_typed(2, 1, 1, n_seq, ffi::GGML_TYPE_F16, "mask")
            .expect("mask should allocate");
        graph.set_input(q).expect("q should be input");
        graph.set_input(k).expect("k should be input");
        graph.set_input(v).expect("v should be input");
        graph.set_input(mask).expect("mask should be input");
        let output = graph
            .flash_attn_ext(q, k, v, Some(mask), (2.0_f32).sqrt().recip(), 0.0, 0.0)
            .expect("flash_attn_ext should build");
        graph.set_output(output).expect("output should be settable");
        graph
            .set_f32_slice(q, q_values, "q")
            .expect("q upload should succeed");
        graph
            .set_f32_slice(k, k_values, "k")
            .expect("k upload should succeed");
        graph
            .set_f32_slice(v, v_values, "v")
            .expect("v upload should succeed");
        graph
            .set_f16_bits_slice(mask, mask_bits, "mask")
            .expect("mask upload should succeed");
        graph
            .compute_output_f32(output, 2 * n_seq)
            .expect("flash_attn_ext should compute")
    }

    let neg_inf = f32_to_f16_bits_for_test(f32::NEG_INFINITY);
    let zero = f32_to_f16_bits_for_test(0.0);
    let q = [1.0, 0.0, 0.0, 1.0];
    let k = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
    let v = [10.0, 20.0, 30.0, 40.0, -5.0, -6.0, 50.0, 60.0];
    let mask = [zero, neg_inf, neg_inf, zero];

    let batched = compute_flash_attn(2, &q, &k, &v, &mask);
    let serial0 = compute_flash_attn(1, &q[0..2], &k[0..4], &v[0..4], &mask[0..2]);
    let serial1 = compute_flash_attn(1, &q[2..4], &k[4..8], &v[4..8], &mask[2..4]);

    assert_f32_close(&batched[0..2], &serial0, 1.0e-4);
    assert_f32_close(&batched[2..4], &serial1, 1.0e-4);
}

#[test]
fn unary_ops_and_transpose_smoke() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let input = graph
        .new_tensor_2d_f32(2, 3, "input")
        .expect("input allocation should succeed");
    graph.set_input(input).expect("input should be input");

    let relu = graph.relu(input).expect("relu should build");
    let sigmoid = graph.sigmoid(relu).expect("sigmoid should build");
    let transposed = graph.transpose(sigmoid).expect("transpose should build");
    let restored = graph
        .transpose(transposed)
        .expect("second transpose should build");
    let restored = graph.cont(restored).expect("restored cont should build");
    graph
        .set_output(restored)
        .expect("output should be settable");

    graph
        .set_f32_slice(input, &[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0], "input")
        .expect("input upload should succeed");
    let output = graph
        .compute_output_f32(restored, 6)
        .expect("unary ops graph should compute");
    let expected: Vec<f32> = [0.0_f32, 0.0, 0.0, 1.0, 2.0, 3.0]
        .into_iter()
        .map(|value| 1.0 / (1.0 + (-value).exp()))
        .collect();
    for (actual, expected) in output.into_iter().zip(expected) {
        assert!((actual - expected).abs() <= 1.0e-5);
    }
}

#[test]
fn convolution_axes_reject_overflow_before_native_calls() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.backend = GgmlCpuGraphBackend::Cpu;
    let mut runner = GgmlCpuGraphRunner::new(config).unwrap();
    let graph = runner.start_graph();
    let kernel = graph
        .new_tensor_4d_typed(1, 1, 1, 1, ffi::GGML_TYPE_F16, "kernel")
        .unwrap();
    let input = graph.new_tensor_4d_f32(2, 2, 1, 1, "input").unwrap();
    let reasons = [
        "conv stride exceeds ggml int boundary",
        "conv padding exceeds ggml int boundary",
        "conv dilation exceeds ggml int boundary",
    ];
    for overflow in [i32::MAX as usize + 1, usize::MAX] {
        for i in 0..6 {
            let mut axes = [1, 1, 0, 0, 1, 1];
            axes[i] = overflow;
            let [s0, s1, p0, p1, d0, d1] = axes;
            for result in [
                graph.conv_2d(kernel, input, s0, s1, p0, p1, d0, d1),
                graph.conv_2d_direct(kernel, input, s0, s1, p0, p1, d0, d1),
                graph.conv_2d_dw_direct(kernel, input, s0, s1, p0, p1, d0, d1),
            ] {
                assert!(
                    matches!(result,Err(GgmlCpuGraphError::UnsupportedInputs { reason }) if reason == reasons[i/2])
                );
            }
            if i % 2 == 0 {
                let result = graph.conv_1d(kernel, input, s0, p0, d0);
                assert!(
                    matches!(result,Err(GgmlCpuGraphError::UnsupportedInputs { reason }) if reason == reasons[i/2])
                );
            }
        }
    }
}

#[test]
fn conv_1d_valid_f32_preserves_patch_precision_and_channel_order() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let mut graph = runner.start_graph();
    let kernel = graph.new_tensor_4d_f32(3, 1, 2, 2, "kernel").unwrap();
    let input = graph.new_tensor_4d_f32(5, 1, 2, 1, "input").unwrap();
    let output = graph.conv_1d_valid_f32(kernel, input, 2).unwrap();
    // SAFETY: the graph owns this live MUL_MAT output throughout the test.
    let layout = unsafe { &*output.raw.as_ptr().cast::<ffi::GgmlTensorAllocPrefix>() };
    assert_eq!(layout.op_params[0], ffi::GGML_PREC_F32);
    // Source-precision selection is only wired into the Apple Metal backend.
    #[cfg(target_os = "macos")]
    assert_eq!(layout.op_params[3], ffi::GGML_PREC_F32);
    graph.set_input(kernel).unwrap();
    graph.set_input(input).unwrap();
    graph
        .set_f32_slice(
            kernel,
            &[1., -1., 0., 0., 0., 0., 0., 0., 1., 0., 1., 0.],
            "kernel",
        )
        .unwrap();
    // The first difference would vanish with half-precision patches.
    let delta = 1.0 / 4096.0;
    graph
        .set_f32_slice(
            input,
            &[1. + delta, 1., 5., 2., 9., 1., 2., 3., 4., 5.],
            "input",
        )
        .unwrap();
    assert_eq!(
        graph.compute_output_f32(output, 4).unwrap(),
        [delta, 3., 7., 13.]
    );
}

#[test]
fn conv_1d_valid_f32_reads_overlapping_windows_without_padding() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let mut graph = runner.start_graph();
    let kernel = graph.new_tensor_4d_f32(3, 1, 1, 1, "kernel").unwrap();
    let input = graph.new_tensor_4d_f32(7, 1, 1, 1, "input").unwrap();
    let one_patch = graph.new_tensor_4d_f32(3, 1, 1, 1, "one_patch").unwrap();
    let single = graph.conv_1d_valid_f32(kernel, one_patch, 2).unwrap();
    assert_eq!(graph.tensor_shape_4d(single).unwrap(), [1, 1, 1, 1]);
    let output = graph.conv_1d_valid_f32(kernel, input, 2).unwrap();
    graph.set_input(kernel).unwrap();
    graph.set_input(input).unwrap();
    graph
        .set_f32_slice(kernel, &[1., 0., 2.], "kernel")
        .unwrap();
    graph
        .set_f32_slice(input, &[1., 2., 3., 4., 5., 6., 7.], "input")
        .unwrap();
    assert_eq!(graph.compute_output_f32(output, 3).unwrap(), [7., 13., 19.]);
}

#[test]
fn conv_1d_valid_f32_rejects_invalid_inputs_before_native_assertions() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let graph = runner.start_graph();
    let kernel = graph.new_tensor_4d_f32(3, 1, 2, 2, "kernel").unwrap();
    let input = graph.new_tensor_4d_f32(5, 1, 2, 1, "input").unwrap();
    let half = graph.new_tensor_4d_f16(3, 1, 2, 2, "half").unwrap();
    let tall = graph.new_tensor_4d_f32(3, 2, 2, 2, "tall").unwrap();
    assert!(graph.conv_1d_valid_f32(tall, input, 1).is_err());
    assert!(graph.conv_1d_valid_f32(half, input, 1).is_err());
    assert!(graph.conv_1d_valid_f32(kernel, input, 0).is_err());
    assert!(graph.conv_1d_valid_f32(kernel, input, usize::MAX).is_err());
    for [t, h, c, n] in [[2, 1, 2, 1], [5, 1, 1, 1], [5, 2, 2, 1], [5, 1, 2, 2]] {
        let bad = graph.new_tensor_4d_f32(t, h, c, n, "bad input").unwrap();
        assert!(graph.conv_1d_valid_f32(kernel, bad, 1).is_err());
    }
}

#[test]
fn depthwise_conv_2d_variants_smoke() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.backend = GgmlCpuGraphBackend::Cpu;
    let mut runner = GgmlCpuGraphRunner::new(config).expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let kernel = graph
        .new_tensor_4d_typed(1, 1, 1, 1, ffi::GGML_TYPE_F16, "kernel")
        .expect("kernel allocation should succeed");
    let input = graph
        .new_tensor_4d_f32(2, 2, 1, 1, "input")
        .expect("input allocation should succeed");
    graph.set_input(kernel).expect("kernel should be input");
    graph.set_input(input).expect("input should be input");

    let dw = graph
        .depthwise_conv_2d(kernel, input, 1, 1, 0, 0, 1, 1)
        .expect("depthwise conv should build");
    let dw_direct = graph
        .conv_2d_dw_direct(kernel, input, 1, 1, 0, 0, 1, 1)
        .expect("direct depthwise conv should build");
    let dw_output = graph
        .new_tensor_4d_f32(2, 2, 1, 1, "dw_output")
        .expect("dw output buffer should allocate");
    let dw_direct_output = graph
        .new_tensor_4d_f32(2, 2, 1, 1, "dw_direct_output")
        .expect("direct dw output buffer should allocate");
    let dw = graph
        .cpy(dw, dw_output)
        .expect("dw copy to f32 output should build");
    let dw_direct = graph
        .cpy(dw_direct, dw_direct_output)
        .expect("direct dw copy to f32 output should build");

    graph
        .set_f16_bits_slice(kernel, &[0x4000], "kernel")
        .expect("kernel upload should succeed");
    graph
        .set_f32_slice(input, &[1.0, 2.0, 3.0, 4.0], "input")
        .expect("input upload should succeed");
    let outputs = graph
        .compute_outputs_f32(&[(dw, 4), (dw_direct, 4)])
        .expect("depthwise conv variants should compute");
    assert_eq!(outputs[0], vec![2.0, 4.0, 6.0, 8.0]);
    assert!(outputs[0].iter().all(|value| value.is_finite()));
    assert!(outputs[1].iter().all(|value| value.is_finite()));
}

/// `depthwise_conv_2d` routes to the fused `GGML_OP_CONV_2D_DW` op on every
/// backend, including Metal (which gained a native CONV_2D_DW kernel upstream).
/// This runs the same tiny depthwise conv on a real Metal runner and checks it
/// matches the CPU reference, exercising the native Metal kernel path rather
/// than the retired IM2COL + MUL_MAT detour. Skips on hosts without a Metal GPU.
#[test]
fn depthwise_conv_2d_executes_on_metal_backend() {
    let mut config = GgmlCpuGraphConfig::conservative_default();
    config.backend = GgmlCpuGraphBackend::Metal;
    let mut runner = match GgmlCpuGraphRunner::new(config) {
        Ok(runner) => runner,
        Err(error) => {
            eprintln!(
                "depthwise_conv_2d_executes_on_metal_backend: Metal unavailable ({error}) - skipping"
            );
            return;
        }
    };
    let mut graph = runner.start_graph();
    let kernel = graph
        .new_tensor_4d_typed(1, 1, 1, 1, ffi::GGML_TYPE_F16, "kernel")
        .expect("kernel allocation should succeed");
    let input = graph
        .new_tensor_4d_f32(2, 2, 1, 1, "input")
        .expect("input allocation should succeed");
    graph.set_input(kernel).expect("kernel should be input");
    graph.set_input(input).expect("input should be input");

    let dw = graph
        .depthwise_conv_2d(kernel, input, 1, 1, 0, 0, 1, 1)
        .expect("depthwise conv should build");
    let dw_output = graph
        .new_tensor_4d_f32(2, 2, 1, 1, "dw_output")
        .expect("dw output buffer should allocate");
    let dw = graph
        .cpy(dw, dw_output)
        .expect("dw copy to f32 output should build");

    graph
        .set_f16_bits_slice(kernel, &[0x4000], "kernel")
        .expect("kernel upload should succeed");
    graph
        .set_f32_slice(input, &[1.0, 2.0, 3.0, 4.0], "input")
        .expect("input upload should succeed");
    let outputs = graph
        .compute_outputs_f32(&[(dw, 4)])
        .expect("depthwise conv should compute on the metal backend");
    assert_eq!(outputs[0], vec![2.0, 4.0, 6.0, 8.0]);
}

/// `group_norm` with `n_groups == n_channels` (per-channel instance norm),
/// the wav2vec2 `feat_extract_norm=="group"` case. Input is `[ne0=2, ne1=1,
/// ne2=2 channels]`; each channel's 2 elements are normalized to mean 0 /
/// var 1. Reference computed in numpy (eps 1e-5).
#[test]
fn group_norm_per_channel_matches_numpy_reference() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    // 2 channels of 2 elements each, laid out ne0-fastest: ch0=[1,3], ch1=[-2,2].
    let input = graph
        .new_tensor_3d_f32(2, 1, 2, "gn_input")
        .expect("group_norm input should allocate");
    graph.set_input(input).expect("input should be marked");
    let normed = graph
        .group_norm(input, 2, 1.0e-5)
        .expect("group_norm should build with n_groups == channels");
    graph.set_output(normed).expect("output should be marked");
    graph
        .set_f32_slice(input, &[1.0, 3.0, -2.0, 2.0], "gn_input")
        .expect("input upload should succeed");
    let output = graph
        .compute_output_f32(normed, 4)
        .expect("group_norm graph should compute");
    let expected = [-0.999_995, 0.999_995, -0.999_998_75, 0.999_998_75];
    for (actual, expected) in output.iter().copied().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1.0e-4,
            "group_norm {actual} != {expected}"
        );
    }
}

/// `concat` two `[d, n]` tensors along the channel axis (dim 1): the building
/// block that stitches the per-group conv outputs of the wav2vec2 grouped
/// pos-conv back into one tensor.
#[test]
fn concat_along_dim1_stacks_rows() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let a = graph
        .new_tensor_2d_f32(2, 1, "concat_a")
        .expect("a should allocate");
    let b = graph
        .new_tensor_2d_f32(2, 2, "concat_b")
        .expect("b should allocate");
    graph.set_input(a).expect("a input");
    graph.set_input(b).expect("b input");
    let cat = graph
        .concat(a, b, 1)
        .expect("concat should build along dim 1");
    graph.set_output(cat).expect("output should be marked");
    graph
        .set_f32_slice(a, &[1.0, 2.0], "concat_a")
        .expect("a upload");
    graph
        .set_f32_slice(b, &[3.0, 4.0, 5.0, 6.0], "concat_b")
        .expect("b upload");
    let output = graph.compute_output_f32(cat, 6).expect("concat compute");
    assert_eq!(output, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

/// Grouped Conv1d emulated by a per-group loop of `conv_1d` over channel-sliced
/// views + `concat` — the exact construction the wav2vec2 grouped positional
/// conv uses (groups != 1 and != channels). Tiny case: in=4, out=4, groups=2,
/// kernel=2, T=3, no padding/bias. Reference computed with a PyTorch grouped
/// `nn.Conv1d` (values embedded below in ggml kernel layout `[K, in/g, out/g]`).
#[test]
fn grouped_conv_1d_via_per_group_loop_matches_pytorch_reference() {
    const G: usize = 2;
    const IN: usize = 4;
    const OUT: usize = 4;
    const K: usize = 2;
    const T: usize = 3;
    const T_OUT: usize = T - K + 1;
    const IN_G: usize = IN / G;
    const OUT_G: usize = OUT / G;

    // ggml conv_1d kernel layout per group: [K, in/g, out/g], K-fastest.
    let kernel_g: [[f32; K * IN_G * OUT_G]; G] = [
        [
            0.03492, -0.3012, 0.15921, 0.15689, -0.26724, -0.07494, -0.29291, 0.12974,
        ],
        [
            -0.13468, 0.35127, 0.35494, 0.05094, -0.21316, -0.29368, -0.05491, -0.14071,
        ],
    ];
    // ggml data layout [T, IN] (T-fastest within each channel row).
    let data: [f32; T * IN] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
    // PyTorch reference output [OUT, T_OUT] flat.
    let expected: [f32; OUT * T_OUT] = [
        0.804, 0.85383, -0.43474, -0.94009, 5.35462, 5.97708, -5.23606, -5.93852,
    ];

    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::conservative_default().context_bytes)
        .expect("static arena should initialize");
    // Stage the per-group kernels as f16 arena tensors (the layout the
    // wav2vec2 graph uses for conv kernels). Allocate ALL tensors first (the
    // arena freezes on the first upload), then upload.
    let kernel_handles: Vec<_> = (0..G)
        .map(|_| {
            arena
                .new_tensor_3d_typed(K, IN_G, OUT_G, ffi::GGML_TYPE_F16, "gconv_k")
                .expect("group kernel should allocate")
        })
        .collect();
    for g in 0..G {
        let bits: Vec<u16> = kernel_g[g]
            .iter()
            .copied()
            .map(f32_to_f16_bits_for_test)
            .collect();
        arena
            .set_f16_bits_slice(kernel_handles[g], &bits, "gconv_k")
            .expect("group kernel upload");
    }

    let mut graph = runner.start_graph();
    let data_t = graph
        .new_tensor_2d_f32(T, IN, "gconv_data")
        .expect("data should allocate");
    graph.set_input(data_t).expect("data input");

    // Per-group: slice in/g input channels (a view along ne1), conv_1d, concat.
    let element = std::mem::size_of::<f32>();
    let mut group_outputs = Vec::with_capacity(G);
    #[allow(clippy::needless_range_loop)]
    for g in 0..G {
        let in_view = graph
            .view_2d(data_t, T, IN_G, T * element, g * IN_G * T * element)
            .expect("input channel slice view");
        let in_view = graph.cont(in_view).expect("input slice cont");
        let conv = graph
            .conv_1d(arena.graph_tensor(kernel_handles[g]), in_view, 1, 0, 1)
            .expect("per-group conv_1d should build");
        group_outputs.push(graph.cont(conv).expect("group conv cont"));
    }
    let mut grouped = group_outputs[0];
    for &next in &group_outputs[1..] {
        grouped = graph
            .concat(grouped, next, 1)
            .expect("concat group outputs");
    }
    graph.set_output(grouped).expect("output should be marked");
    graph
        .set_f32_slice(data_t, &data, "gconv_data")
        .expect("data upload");
    let output = graph
        .compute_output_f32(grouped, OUT * T_OUT)
        .expect("grouped conv graph should compute");
    for (i, (actual, expected)) in output.iter().copied().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 5.0e-3,
            "grouped_conv elem {i}: {actual} != {expected}"
        );
    }
}

/// LayerNorm OVER CHANNELS — the wav2vec2 `feat_extract_norm=="layer"` case.
/// Conv output is `[T, C]` (T-fastest); HF normalizes over the channel dim C
/// for each time step, then applies an affine gamma/beta `[C]`. The graph
/// does this by transposing to `[C, T]`, `norm` over ne0=C, scale+shift,
/// transpose back. Reference computed in numpy: for each column t, normalize
/// the C values to mean 0 / var 1 (eps 1e-5), then `y = gamma*xhat + beta`.
#[test]
fn layer_norm_over_channels_matches_numpy_reference() {
    const T: usize = 2;
    const C: usize = 3;
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    // [T, C] layout, T-fastest within each channel row:
    //   ch0 = [1, 4], ch1 = [2, 0], ch2 = [3, -4]. So column t=0 = [1,2,3],
    //   column t=1 = [4,0,-4].
    let conv = graph
        .new_tensor_2d_f32(T, C, "ln_conv")
        .expect("conv input should allocate");
    let gamma = graph
        .new_tensor_1d_f32(C, "ln_gamma")
        .expect("gamma should allocate");
    let beta = graph
        .new_tensor_1d_f32(C, "ln_beta")
        .expect("beta should allocate");
    graph.set_input(conv).expect("conv input");
    graph.set_input(gamma).expect("gamma input");
    graph.set_input(beta).expect("beta input");
    // transpose [T, C] -> [C, T] so norm runs over ne0 = channels.
    let feat_major = graph.transpose(conv).expect("transpose to [C, T]");
    let feat_major = graph.cont(feat_major).expect("transpose cont");
    let normed = graph.norm(feat_major, 1.0e-5).expect("norm over channels");
    let scaled = graph.mul(normed, gamma).expect("affine scale");
    let shifted = graph.add(scaled, beta).expect("affine shift");
    // transpose back to [T, C].
    let back = graph.transpose(shifted).expect("transpose back to [T, C]");
    let back = graph.cont(back).expect("transpose back cont");
    graph.set_output(back).expect("output should be marked");
    graph
        .set_f32_slice(conv, &[1.0, 4.0, 2.0, 0.0, 3.0, -4.0], "ln_conv")
        .expect("conv upload");
    graph
        .set_f32_slice(gamma, &[2.0, 1.0, 0.5], "ln_gamma")
        .expect("gamma upload");
    graph
        .set_f32_slice(beta, &[0.1, -0.2, 0.3], "ln_beta")
        .expect("beta upload");
    let output = graph
        .compute_output_f32(back, T * C)
        .expect("layer-norm-over-channels graph should compute");
    // numpy reference, output in [T, C] layout (T-fastest within each channel):
    //   col0 [1,2,3] -> xhat=[-1.2247,0,1.2247]; y=[2*xhat0+.1, xhat1-.2, .5*xhat2+.3]
    //                  = [-2.3494, -0.2, 0.9124]
    //   col1 [4,0,-4] -> xhat=[1.2247,0,-1.2247]; y=[2.5494, -0.2, -0.3124]
    // [T,C]-flat (ch-major, t-fastest): ch0=[y00,y10], ch1=[y01,y11], ch2=[y02,y12]
    let expected = [
        -2.349_5, 2.549_5, // ch0
        -0.2, -0.2, // ch1
        0.912_4, -0.312_4, // ch2
    ];
    for (i, (actual, expected)) in output.iter().copied().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-3,
            "layer_norm_over_channels elem {i}: {actual} != {expected}"
        );
    }
}

#[test]
fn qwen_decode_flash_attention_matches_reference() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let q = graph
        .new_tensor_3d_f32(2, 1, 1, "q")
        .expect("q allocation should succeed");
    let k = graph
        .new_tensor_3d_f32(2, 2, 1, "k")
        .expect("k allocation should succeed");
    let v = graph
        .new_tensor_3d_f32(2, 2, 1, "v")
        .expect("v allocation should succeed");
    graph.set_input(q).expect("q should be input");
    graph.set_input(k).expect("k should be input");
    graph.set_input(v).expect("v should be input");

    let scale = (2.0_f32).sqrt().recip();
    let output = graph
        .flash_attn_ext(q, k, v, None, scale, 0.0, 0.0)
        .expect("flash attention should build");
    graph.set_output(output).expect("output should be settable");

    graph
        .set_f32_slice(q, &[1.0, 0.0], "q")
        .expect("q upload should succeed");
    graph
        .set_f32_slice(k, &[1.0, 0.0, 0.0, 1.0], "k")
        .expect("k upload should succeed");
    graph
        .set_f32_slice(v, &[10.0, 20.0, 30.0, 40.0], "v")
        .expect("v upload should succeed");

    let actual = graph
        .compute_output_f32(output, 2)
        .expect("flash attention should compute");
    let weights = reference_softmax(&[scale, 0.0]);
    let expected = [
        weights[0] * 10.0 + weights[1] * 30.0,
        weights[0] * 20.0 + weights[1] * 40.0,
    ];
    for (actual, expected) in actual.iter().copied().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1.0e-4,
            "{actual} != {expected}"
        );
    }
}

#[test]
fn kv_cache_view_copy_and_set_rows_smoke() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .expect("static arena should initialize");
    let cache = arena
        .new_tensor_4d_typed(2, 4, 1, 1, ffi::GGML_TYPE_F16, "kv_cache")
        .expect("kv cache should allocate");
    arena
        .set_f16_bits_slice(cache, &[0; 8], "kv_cache")
        .expect("kv cache should initialize");

    let mut graph = runner.start_graph();
    let src = graph
        .new_tensor_4d_f32(2, 2, 1, 1, "src")
        .expect("src should allocate");
    let rows = graph
        .new_tensor_1d_i32(2, "rows")
        .expect("rows should allocate");
    let output_buffer = graph
        .new_tensor_4d_f32(2, 4, 1, 1, "output")
        .expect("output should allocate");
    graph.set_input(src).expect("src should be input");
    graph.set_input(rows).expect("rows should be input");

    let cache_tensor = arena.graph_tensor(cache);
    let write_rows = graph
        .set_rows(cache_tensor, src, rows)
        .expect("set_rows should build");
    graph
        .add_kv_write_root(write_rows)
        .expect("set_rows should be a side effect root");

    let row_stride = 2 * std::mem::size_of::<u16>();
    let cache_window = graph
        .view_4d(
            cache_tensor,
            2,
            2,
            1,
            1,
            row_stride,
            row_stride * 4,
            row_stride * 4,
            row_stride,
        )
        .expect("cache view should build");
    let window_src = graph
        .new_tensor_4d_f32(2, 2, 1, 1, "window_src")
        .expect("window source should allocate");
    graph
        .set_input(window_src)
        .expect("window source should be input");
    let write_window = graph
        .cpy_into_view(window_src, cache_window)
        .expect("copy into view should build");
    graph
        .add_kv_write_root(write_window)
        .expect("copy into view should be a side effect root");

    let output = graph
        .cpy(cache_tensor, output_buffer)
        .expect("cache readback should build");
    graph.set_output(output).expect("output should be settable");

    graph
        .set_f32_slice(src, &[1.0, 2.0, 3.0, 4.0], "src")
        .expect("src upload should succeed");
    graph
        .set_i32_slice(rows, &[0, 3], "rows")
        .expect("rows upload should succeed");
    graph
        .set_f32_slice(window_src, &[5.0, 6.0, 7.0, 8.0], "window_src")
        .expect("window source upload should succeed");
    let output = graph
        .compute_output_f32(output, 8)
        .expect("kv cache graph should compute");
    assert_eq!(output, vec![1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 3.0, 4.0]);
}

#[test]
fn set_rows_and_flash_attn_accept_q8_0_kv_on_cpu() {
    // Tiny native-GQA-shaped flash path: q heads=2, kv heads=1, head_dim=32.
    const HEAD_DIM: usize = 32;
    const KV_SPAN: usize = 2;
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .expect("static arena should initialize");
    let key = arena
        .new_tensor_4d_typed(HEAD_DIM, KV_SPAN, 1, 1, ffi::GGML_TYPE_Q8_0, "q8_k")
        .expect("q8 key");
    let value = arena
        .new_tensor_4d_typed(HEAD_DIM, KV_SPAN, 1, 1, ffi::GGML_TYPE_Q8_0, "q8_v")
        .expect("q8 value");
    let zero =
        vec![0_u8; unsafe { ffi::ggml_row_size(ffi::GGML_TYPE_Q8_0, HEAD_DIM as i64) * KV_SPAN }];
    arena.set_bytes_slice(key, &zero, "q8_k").expect("zero key");
    arena
        .set_bytes_slice(value, &zero, "q8_v")
        .expect("zero value");

    let mut graph = runner.start_graph();
    let q = graph.new_tensor_4d_f32(HEAD_DIM, 1, 2, 1, "q").expect("q");
    let src_k = graph
        .new_tensor_4d_f32(HEAD_DIM, 1, 1, 1, "src_k")
        .expect("src_k");
    let src_v = graph
        .new_tensor_4d_f32(HEAD_DIM, 1, 1, 1, "src_v")
        .expect("src_v");
    let rows = graph.new_tensor_1d_i32(1, "rows").expect("rows");
    graph.set_input(q).expect("q input");
    graph.set_input(src_k).expect("src_k input");
    graph.set_input(src_v).expect("src_v input");
    graph.set_input(rows).expect("rows input");

    let key_t = arena.graph_tensor(key);
    let value_t = arena.graph_tensor(value);
    let write_k = graph.set_rows(key_t, src_k, rows).expect("set_rows q8 k");
    let write_v = graph.set_rows(value_t, src_v, rows).expect("set_rows q8 v");
    graph.add_kv_write_root(write_k).expect("k side effect");
    graph.add_kv_write_root(write_v).expect("v side effect");
    let attended = graph
        .flash_attn_ext(
            q,
            key_t,
            value_t,
            None,
            1.0 / (HEAD_DIM as f32).sqrt(),
            0.0,
            0.0,
        )
        .expect("flash_attn q8");
    graph.set_output(attended).expect("output");

    let mut q_vals = vec![0.0_f32; HEAD_DIM * 2];
    let mut kv_vals = vec![0.0_f32; HEAD_DIM];
    for i in 0..HEAD_DIM {
        q_vals[i] = 0.01 * (i as f32);
        q_vals[HEAD_DIM + i] = -0.01 * (i as f32);
        kv_vals[i] = 0.02 * (i as f32) - 0.3;
    }
    graph.set_f32_slice(q, &q_vals, "q").expect("q upload");
    graph
        .set_f32_slice(src_k, &kv_vals, "src_k")
        .expect("src_k upload");
    graph
        .set_f32_slice(src_v, &kv_vals, "src_v")
        .expect("src_v upload");
    graph
        .set_i32_slice(rows, &[0], "rows")
        .expect("rows upload");
    let output = graph
        .compute_output_f32(attended, HEAD_DIM * 2)
        .expect("q8 flash path should compute");
    assert!(output.iter().all(|v| v.is_finite()));
    assert!(output.iter().any(|v| *v != 0.0));
}

#[test]
fn attention_like_qk_softmax_v_smoke() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let q = graph
        .new_tensor_2d_f32(2, 2, "q")
        .expect("q allocation should succeed");
    let k = graph
        .new_tensor_2d_f32(2, 2, "k")
        .expect("k allocation should succeed");
    let v = graph
        .new_tensor_2d_f32(2, 2, "v")
        .expect("v allocation should succeed");
    graph.set_input(q).expect("q set_input should succeed");
    graph.set_input(k).expect("k set_input should succeed");
    graph.set_input(v).expect("v set_input should succeed");

    let kq = graph.mul_mat(k, q).expect("kq matmul should build");
    let mask = graph
        .new_tensor_3d_f32(2, 2, 1, "kq_mask")
        .expect("kq_mask allocation should succeed");
    graph
        .set_input(mask)
        .expect("kq_mask set_input should succeed");
    let probs = graph
        .soft_max_ext(kq, Some(mask), 1.0, 0.0)
        .expect("soft_max_ext should build");
    let attended = graph.mul_mat(v, probs).expect("kqv matmul should build");
    let _ = graph.soft_max(kq).expect("soft_max wrapper should build");
    graph
        .set_output(attended)
        .expect("set_output should succeed before allocation");

    graph
        .set_f32_slice(q, &[0.5, -0.25, 1.0, 0.75], "q")
        .expect("q upload should succeed");
    graph
        .set_f32_slice(k, &[1.0, 0.0, 0.5, 1.0], "k")
        .expect("k upload should succeed");
    graph
        .set_f32_slice(v, &[0.2, 0.8, -0.4, 1.2], "v")
        .expect("v upload should succeed");
    graph
        .set_f32_slice(mask, &[0.0, -f32::INFINITY, 0.0, 0.0], "kq_mask")
        .expect("kq_mask upload should succeed");

    let output = graph
        .compute_output_f32(attended, 4)
        .expect("attention-like graph should compute");
    assert!(output.iter().all(|value| value.is_finite()));
}

#[test]
fn embedding_lookup_get_rows_is_finite() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let embeddings = graph
        .new_tensor_2d_f32(3, 4, "embeddings")
        .expect("embeddings allocation should succeed");
    let token_ids = graph
        .new_tensor_1d_i32(2, "token_ids")
        .expect("token id allocation should succeed");
    graph
        .set_input(embeddings)
        .expect("embeddings set_input should succeed");
    graph
        .set_input(token_ids)
        .expect("token ids set_input should succeed");

    let gathered = graph
        .get_rows(embeddings, token_ids)
        .expect("get_rows should build");
    graph
        .set_output(gathered)
        .expect("set_output should succeed before allocation");

    graph
        .set_f32_slice(
            embeddings,
            &[
                1.0, 2.0, 3.0, //
                4.0, 5.0, 6.0, //
                7.0, 8.0, 9.0, //
                10.0, 11.0, 12.0,
            ],
            "embeddings",
        )
        .expect("embeddings upload should succeed");
    graph
        .set_i32_slice(token_ids, &[1, 3], "token_ids")
        .expect("token ids upload should succeed");

    let output = graph
        .compute_output_f32(gathered, 6)
        .expect("embedding lookup graph should compute");
    assert_eq!(output, vec![4.0, 5.0, 6.0, 10.0, 11.0, 12.0]);
    assert!(output.iter().all(|value| value.is_finite()));
}

#[test]
fn top1_argmax_matches_top_k_single_column() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let logits = graph
        .new_tensor_2d_f32(5, 1, "logits")
        .expect("logits allocation should succeed");
    graph
        .set_input(logits)
        .expect("logits set_input should succeed");

    let top1 = graph.top1_argmax(logits).expect("top1 argmax should build");
    let topk = graph.top_k(logits, 1).expect("top_k(1) should build");
    graph
        .set_output(top1)
        .expect("set_output should succeed before allocation");

    graph
        .set_f32_slice(logits, &[-2.0, 0.5, 7.0, 9.25, 1.0], "logits")
        .expect("logits upload should succeed");

    let top1_index = graph
        .compute_output_i32(top1, 1)
        .expect("top1 argmax should compute");
    let topk_index = graph
        .compute_output_i32(topk, 1)
        .expect("top_k(1) should compute");
    assert_eq!(top1_index, vec![3]);
    assert_eq!(topk_index, vec![3]);
}

#[test]
fn stride_two_patch_projection_preserves_kernel_order_and_odd_borders() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let mut g = runner.start_graph();
    let src = g.new_tensor_4d_f32(5, 3, 1, 1, "mel").unwrap();
    let kernel = g
        .new_tensor_4d_typed(3, 3, 1, 2, ffi::GGML_TYPE_F16, "weights")
        .unwrap();
    g.set_input(src).unwrap();
    g.set_input(kernel).unwrap();
    let out = g.conv_3x3_single_channel_stride2_mm(kernel, src).unwrap();
    g.set_output(out).unwrap();
    g.prepare_one_shot_outputs_for_upload(&[out]).unwrap();
    g.set_f32_slice(src, &(1..=15).map(|i| i as f32).collect::<Vec<_>>(), "mel")
        .unwrap();
    let mut weights = [0u16; 18];
    weights[0] = 0x3c00; // first output channel reads the upper-left neighbor
    weights[9 + 8] = 0x3c00; // second reads the lower-right neighbor
    g.set_f16_bits_slice(kernel, &weights, "weights").unwrap();
    assert_eq!(
        g.compute_output_f32(out, 12).unwrap(),
        [0., 0., 0., 0., 7., 9., 7., 9., 0., 0., 0., 0.]
    );
}

#[test]
fn greedy_block_binds_only_the_score_buffer_and_checks_the_ids() {
    for width in [2, 1] {
        reset_test_tensor_readback_count();
        reset_test_compute_gate_attempt_count();
        let collector = GgmlGraphLifecycleCollector::new();
        let _guard = collector.install();
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut g = runner.start_graph();
        let scores = g.new_tensor_2d_f32(width, 2, "scores").unwrap();
        g.set_input(scores).unwrap();
        let ids = g.greedy_proposal_index(scores).unwrap();
        g.set_output(scores).unwrap();
        g.set_output(ids).unwrap();
        g.prepare_outputs_for_upload(&[scores, ids]).unwrap();
        let values = &[1.0, 3.0, 4.0, 0.0][..width * 2];
        g.set_f32_slice(scores, values, "scores").unwrap();
        let (rows, inputs) = g.compute_greedy_block(scores, ids, width, 2).unwrap();
        let (actual, evidence) = rows.into_parts();
        assert_eq!(actual, values);
        assert_eq!(inputs, if width == 2 { [1, 0] } else { [0, 0] });
        assert_eq!(test_tensor_readback_count(), 2);
        assert_eq!(test_compute_gate_attempt_count(), 1);
        let reads: Vec<_> = collector
            .snapshot()
            .events
            .iter()
            .filter_map(|e| match e.kind {
                GgmlGraphLifecycleEventKind::OutputRead {
                    bytes,
                    compute_sequence,
                    output_generation_consumed,
                } => Some((
                    bytes,
                    (
                        e.graph_instance,
                        e.graph_generation,
                        compute_sequence,
                        output_generation_consumed,
                    ),
                )),
                _ => None,
            })
            .collect();
        let witnesses = evidence.unwrap();
        assert_eq!(witnesses.len(), 2);
        assert_eq!(
            reads,
            [(
                std::mem::size_of_val(values) as u64,
                witnesses[0].compute_identity()
            )]
        );
        for (index, row) in witnesses.iter().enumerate() {
            assert_eq!(row.compute_identity(), reads[0].1);
            assert_eq!((row.identity_tuple().4, row.identity_tuple().5), (index, 2));
        }

        install_test_tensor_readback_status_override(ffi::GGML_STATUS_EXECUTION_FAILED);
        super::TEST_TENSOR_READBACK_STATUS_DELAY.with(|delay| delay.set(1));
        assert!(matches!(
            g.compute_greedy_block(scores, ids, width, 2),
            Err(GgmlCpuGraphError::ExecutionFailed)
        ));
        assert!(collector.snapshot().events.iter().any(|e| matches!(
            e.kind,
            GgmlGraphLifecycleEventKind::Poisoned {
                reason: super::super::GgmlGraphPoisonReason::ReadbackFailed
            }
        )));
        assert!(matches!(
            g.compute_greedy_block(scores, ids, width, 2),
            Err(GgmlCpuGraphError::GraphSessionPoisoned)
        ));
        assert_eq!(test_tensor_readback_count(), 4);
        assert_eq!(test_compute_gate_attempt_count(), 2);
    }
}

#[test]
fn independent_mixed_outputs_keep_their_readbacks() {
    let collector = GgmlGraphLifecycleCollector::new();
    let _guard = collector.install();
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
    let mut g = runner.start_graph();
    let scores = g.new_tensor_2d_f32(2, 1, "scores").unwrap();
    g.set_input(scores).unwrap();
    let ids = g.top1_argmax_first_max(scores).unwrap();
    g.set_output(scores).unwrap();
    g.set_output(ids).unwrap();
    g.prepare_outputs_for_upload(&[scores, ids]).unwrap();
    g.set_f32_slice(scores, &[1.0, 2.0], "scores").unwrap();
    let (values, indices) = g
        .compute_outputs_f32_i32(&[(scores, 2)], &[(ids, 1)])
        .unwrap();
    assert_eq!(values, [vec![1.0, 2.0]]);
    assert_eq!(indices, [vec![1]]);
    assert_eq!(
        g.compute_outputs_f32_i32(&[], &[(ids, 1)]).unwrap().1,
        [vec![1]]
    );
    let bytes: Vec<_> = collector
        .snapshot()
        .events
        .iter()
        .filter_map(|e| match e.kind {
            GgmlGraphLifecycleEventKind::OutputRead { bytes, .. } => Some(bytes),
            _ => None,
        })
        .collect();
    assert_eq!(bytes, [8, 4, 4]);
}

#[test]
fn greedy_block_returns_separate_score_rows_and_their_device_inputs() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let mut g = runner.start_graph();
    let gate_up = g.new_tensor_2d_f32(4, 2, "gate_up").unwrap();
    g.set_input(gate_up).unwrap();
    let scores = g.swiglu(gate_up).unwrap();
    let proposed = g.greedy_proposal_index(scores).unwrap();
    g.set_output(scores).unwrap();
    g.set_output(proposed).unwrap();
    g.prepare_outputs_for_upload(&[scores, proposed]).unwrap();
    g.set_f32_slice(
        gate_up,
        &[0.0, 1.0, 2.0, 3.0, 2.0, 0.0, 4.0, 1.0],
        "gate_up",
    )
    .unwrap();
    let (rows, ids) = g.compute_greedy_block(scores, proposed, 2, 2).unwrap();
    assert_eq!(ids, [1, 0]);
    let (logits, _) = rows.into_parts();
    assert_eq!(logits.len(), 4);
    assert_eq!(logits[0], 0.0);
    assert!((logits[1] - 3.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-5);
    assert!((logits[2] - 8.0 / (1.0 + (-2.0f32).exp())).abs() < 1e-5);
    assert_eq!(logits[3], 0.0);
}

#[test]
fn native_rowwise_first_max_argmax_preserves_tie_order() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let logits = graph
        .new_tensor_2d_f32(4, 3, "native_rowwise_logits")
        .expect("logits allocation should succeed");
    graph
        .set_input(logits)
        .expect("logits set_input should succeed");
    let top1 = graph
        .top1_argmax_first_max(logits)
        .expect("native rowwise first-max argmax should build");
    graph
        .set_output(top1)
        .expect("set_output should succeed before allocation");
    graph
        .set_f32_slice(
            logits,
            &[
                1.0, 5.0, 5.0, 2.0, // first maximum is index 1
                9.0, 3.0, 2.0, 1.0, // maximum is index 0
                7.0, 7.0, 7.0, 7.0, // first maximum is index 0
            ],
            "native_rowwise_logits",
        )
        .expect("logits upload should succeed");

    assert_eq!(
        graph
            .compute_output_i32(top1, 3)
            .expect("native rowwise argmax should compute"),
        vec![1, 0, 0]
    );
}

fn native_argmax_first_row(row: &[f32]) -> Result<i32, GgmlCpuGraphError> {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())?;
    let mut graph = runner.start_graph();
    let logits = graph.new_tensor_2d_f32(row.len(), 1, "layer1_native_logits")?;
    graph.set_input(logits)?;
    let token = graph.top1_argmax_first_max(logits)?;
    graph.set_output(token)?;
    graph.set_f32_slice(logits, row, "layer1_native_logits")?;
    Ok(graph.compute_output_i32(token, 1)?[0])
}

#[test]
#[ignore = "requires a direct CUDA device"]
fn cuda_first_max_cross_warp_ties_and_invalid_rows() {
    let mut config =
        GgmlCpuGraphConfig::runtime_default_for_resolved_backend(GgmlCpuGraphBackend::Gpu);
    config.use_scheduler = false;
    let mut runner = GgmlCpuGraphRunner::new(config).unwrap();
    assert_eq!(
        runner.execution_identity.actual_provider,
        crate::device::execution_route::ExecutionProvider::Cuda
    );
    assert!(
        runner
            .backend_capabilities()
            .supports_native_argmax_first_op()
    );
    let mut session = runner.start_persistent_graph_session(1024 * 1024).unwrap();
    let graph = session.builder();
    let mut row = vec![-1.0; 151_936];
    let input = graph
        .new_tensor_2d_f32(row.len(), 1, "cuda_first_max")
        .unwrap();
    graph.set_input(input).unwrap();
    let token = graph.top1_argmax_first_max(input).unwrap();
    graph.set_output(token).unwrap();
    graph.prepare_outputs_for_upload(&[token]).unwrap();
    // Tie across warps and loop iterations, then refresh the same graph.
    for (index, score, expected) in [
        (151_935, 1.0, 151_935),
        (1024, 1.0, 1024),
        (31, 1.0, 31),
        (32, 2.0, 32),
        (0, f32::NAN, -1),
    ] {
        row[index] = score;
        graph.set_f32_slice(input, &row, "cuda_first_max").unwrap();
        assert_eq!(graph.compute_output_i32(token, 1).unwrap(), [expected]);
    }
}

#[test]
fn layer1_native_argmax_first_cpu_contract_cases() {
    const FIRERED_VOCAB: usize = 7832;
    assert_eq!(
        native_argmax_first_row(&[2.0, 1.0, 5.0, 5.0]).expect("exact tie"),
        2,
        "shipped native ARGMAX_FIRST must keep the first maximum"
    );
    assert_eq!(
        native_argmax_first_row(&[1.0, 7.0, 3.0, 0.0]).expect("unique max"),
        1
    );
    assert_eq!(
        native_argmax_first_row(&[5.0, 5.0, 5.0, 5.0]).expect("all equal"),
        0
    );
    assert_eq!(
        native_argmax_first_row(&[-4.0, -1.0, -1.0, -8.0]).expect("negatives"),
        1
    );

    let mut firered = vec![0.0_f32; FIRERED_VOCAB];
    firered[100] = 1.0;
    firered[200] = 1.0;
    assert_eq!(
        native_argmax_first_row(&firered).expect("FireRed vocab width"),
        100
    );

    // Every backend uses the same fail-closed non-finite sentinel. This
    // prevents a provider-specific NaN reduction order from becoming a
    // legal token.
    assert_eq!(
        native_argmax_first_row(&[f32::NAN, 3.0, 3.0, 1.0]).expect("leading NaN"),
        -1
    );
    assert_eq!(
        native_argmax_first_row(&[3.0, f32::NAN, 3.0, 1.0]).expect("interior NaN"),
        -1
    );
    assert_eq!(
        native_argmax_first_row(&[1.0, f32::INFINITY, 1.0, 0.0]).expect("+inf"),
        -1
    );

    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    let logits = graph
        .new_tensor_3d_f32(4, 1, 2, "unsupported_rank3")
        .expect("rank-3 logits");
    assert!(
        graph.top1_argmax_first_max(logits).is_err(),
        "unsupported shape must fail closed"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn metal_argmax_first_refresh_keeps_lowest_tied_index() {
    if !crate::ggml_runtime::ggml_available_devices()
        .iter()
        .any(|device| {
            use crate::device::execution_route::ExecutionProvider;
            ExecutionProvider::from_backend_name(&device.name) == ExecutionProvider::Metal
        })
    {
        return;
    }
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Metal,
        use_scheduler: false,
        ..GgmlCpuGraphConfig::conservative_default()
    })
    .expect("direct Metal runner");
    assert_eq!(runner.backend_kind(), GgmlCpuGraphBackend::Metal);
    assert!(
        runner
            .backend_capabilities()
            .supports_native_argmax_first_op()
    );
    let mut session = runner.start_persistent_graph_session(1024 * 1024).unwrap();
    let graph = session.builder();
    let logits = graph.new_tensor_2d_f32(4097, 1, "metal_logits").unwrap();
    graph.set_input(logits).unwrap();
    let token = graph.top1_argmax_first_max(logits).unwrap();
    graph.set_output(token).unwrap();
    graph.prepare_outputs_for_upload(&[token]).unwrap();
    for (first, expected) in [(63, 63), (1025, 1025), (0, 0), (63, 63), (31, -1)] {
        let mut row = vec![-2.0; 4097];
        row[first] = -0.0;
        row[4096] = 0.0;
        if expected == -1 {
            row[2048] = f32::NAN;
        }
        graph.set_f32_slice(logits, &row, "metal_logits").unwrap();
        assert_eq!(graph.compute_output_i32(token, 1).unwrap(), vec![expected]);
    }
}

#[test]
fn layer1_native_argmax_first_repeated_refresh_updates_scalar() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut session = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session");
    let (logits, token) = {
        let graph = session.builder();
        let logits = graph
            .new_tensor_2d_f32(4, 1, "layer1_refresh_logits")
            .expect("logits");
        graph.set_input(logits).expect("set_input");
        let token = graph
            .top1_argmax_first_max(logits)
            .expect("native ARGMAX_FIRST");
        graph.set_output(token).expect("set_output");
        graph.prepare_outputs_for_upload(&[token]).expect("prepare");
        (logits, token)
    };
    session
        .builder()
        .set_f32_slice(logits, &[2.0, 1.0, 5.0, 5.0], "layer1_refresh_logits")
        .expect("upload tie");
    assert_eq!(
        session.builder().compute_output_i32(token, 1).expect("tie"),
        vec![2]
    );
    session
        .builder()
        .set_f32_slice(logits, &[9.0, 1.0, 5.0, 5.0], "layer1_refresh_logits")
        .expect("upload refresh");
    assert_eq!(
        session
            .builder()
            .compute_output_i32(token, 1)
            .expect("refresh"),
        vec![0]
    );
}

#[test]
fn layer2_reusable_native_graph_stays_active_and_rebuilds_on_topology_change() {
    // Drive the shipped persistent-session and native first-max ops, not a
    // test-only graph clone. Same topology stays prepared; a new shape
    // requires a new session.
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut session = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session");
    let (logits, token) = {
        let graph = session.builder();
        let logits = graph
            .new_tensor_2d_f32(4, 1, "layer2_logits")
            .expect("logits");
        graph.set_input(logits).expect("set_input");
        let token = graph
            .top1_argmax_first_max(logits)
            .expect("native ARGMAX_FIRST");
        graph.set_output(token).expect("set_output");
        graph.prepare_outputs_for_upload(&[token]).expect("prepare");
        (logits, token)
    };
    let nodes = session
        .prepared_native_node_count_for_test()
        .expect("reuse must materialize a prepared graph");
    assert!(nodes > 0);

    session
        .builder()
        .set_f32_slice(logits, &[2.0, 1.0, 5.0, 5.0], "layer2_logits")
        .expect("upload 1");
    assert_eq!(
        session
            .builder()
            .compute_output_i32(token, 1)
            .expect("run 1"),
        vec![2]
    );
    assert_eq!(
        session.prepared_native_node_count_for_test(),
        Some(nodes),
        "reuse must stay active across input refresh"
    );

    session
        .builder()
        .set_f32_slice(logits, &[0.0, 4.0, 1.0, 4.0], "layer2_logits")
        .expect("upload 2");
    assert_eq!(
        session
            .builder()
            .compute_output_i32(token, 1)
            .expect("run 2"),
        vec![1],
        "persistent scalar output must observe the refreshed row"
    );
    assert_eq!(session.prepared_native_node_count_for_test(), Some(nodes));

    drop(session);
    let mut rebuilt = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("rebuild session");
    let (wide, wide_token) = {
        let graph = rebuilt.builder();
        let wide = graph
            .new_tensor_2d_f32(8, 1, "layer2_wide_logits")
            .expect("wide logits");
        graph.set_input(wide).expect("set_input wide");
        let wide_token = graph
            .top1_argmax_first_max(wide)
            .expect("native ARGMAX_FIRST wide");
        graph.set_output(wide_token).expect("set_output wide");
        graph
            .prepare_outputs_for_upload(&[wide_token])
            .expect("prepare wide");
        (wide, wide_token)
    };
    let rebuilt_nodes = rebuilt
        .prepared_native_node_count_for_test()
        .expect("topology change must rebuild a prepared graph");
    assert!(rebuilt_nodes > 0);
    rebuilt
        .builder()
        .set_f32_slice(
            wide,
            &[1.0, 1.0, 1.0, 9.0, 9.0, 0.0, 0.0, 0.0],
            "layer2_wide_logits",
        )
        .expect("upload wide");
    assert_eq!(
        rebuilt
            .builder()
            .compute_output_i32(wide_token, 1)
            .expect("wide run"),
        vec![3]
    );
}

#[test]
fn layer2_reusable_kv_set_rows_refresh_is_visible() {
    const HIDDEN: usize = 2;
    const MAX_POS: usize = 4;
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut session = runner
        .start_persistent_graph_session(1024 * 1024)
        .expect("persistent session");
    let (dst, src, rows, output) = {
        let graph = session.builder();
        let dst = graph
            .new_tensor_2d_f32(HIDDEN, MAX_POS, "layer2_kv")
            .expect("kv dst");
        let src = graph
            .new_tensor_2d_f32(HIDDEN, 1, "layer2_kv_src")
            .expect("kv src");
        let rows = graph
            .new_tensor_1d_i32(1, "layer2_kv_rows")
            .expect("kv rows");
        graph.set_input(dst).expect("dst input");
        graph.set_input(src).expect("src input");
        graph.set_input(rows).expect("rows input");
        let output = graph.set_rows(dst, src, rows).expect("set_rows");
        graph.set_output(output).expect("kv output");
        graph
            .prepare_outputs_for_upload(&[output])
            .expect("prepare kv");
        (dst, src, rows, output)
    };
    let nodes = session
        .prepared_native_node_count_for_test()
        .expect("kv graph must be reusable");

    session
        .builder()
        .set_f32_slice(dst, &[0.0; HIDDEN * MAX_POS], "layer2_kv")
        .expect("zero kv");
    session
        .builder()
        .set_f32_slice(src, &[1.0, 2.0], "layer2_kv_src")
        .expect("src0");
    session
        .builder()
        .set_i32_slice(rows, &[0], "layer2_kv_rows")
        .expect("row0");
    let after0 = session
        .builder()
        .compute_output_f32(output, HIDDEN * MAX_POS)
        .expect("kv step 0");
    assert_eq!(&after0[0..2], &[1.0, 2.0]);
    assert_eq!(session.prepared_native_node_count_for_test(), Some(nodes));

    session
        .builder()
        .set_f32_slice(dst, &after0, "layer2_kv")
        .expect("reload kv");
    session
        .builder()
        .set_f32_slice(src, &[3.0, 4.0], "layer2_kv_src")
        .expect("src1");
    session
        .builder()
        .set_i32_slice(rows, &[1], "layer2_kv_rows")
        .expect("row1");
    let after1 = session
        .builder()
        .compute_output_f32(output, HIDDEN * MAX_POS)
        .expect("kv step 1");
    assert_eq!(&after1[0..2], &[1.0, 2.0], "row 0 must remain");
    assert_eq!(&after1[2..4], &[3.0, 4.0], "row 1 must refresh");
    assert_eq!(session.prepared_native_node_count_for_test(), Some(nodes));
}

#[test]
fn decoder_attention_like_smoke_with_embedding_and_top1() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();

    let token_embedding = graph
        .new_tensor_2d_f32(4, 8, "token_embedding")
        .expect("token embedding allocation should succeed");
    let token_ids = graph
        .new_tensor_1d_i32(2, "token_ids")
        .expect("token ids allocation should succeed");
    let position_embedding = graph
        .new_tensor_2d_f32(4, 2, "position_embedding")
        .expect("position embedding allocation should succeed");
    let gain = graph
        .new_tensor_1d_f32(4, "gain")
        .expect("gain allocation should succeed");
    let output_proj = graph
        .new_tensor_2d_f32(4, 8, "output_proj")
        .expect("output projection allocation should succeed");

    graph
        .set_input(token_embedding)
        .expect("token embedding set_input should succeed");
    graph
        .set_input(token_ids)
        .expect("token ids set_input should succeed");
    graph
        .set_input(position_embedding)
        .expect("position embedding set_input should succeed");
    graph
        .set_input(gain)
        .expect("gain set_input should succeed");
    graph
        .set_input(output_proj)
        .expect("output projection set_input should succeed");

    let state = graph
        .get_rows(token_embedding, token_ids)
        .expect("token embedding lookup should build");
    let state = graph
        .add(state, position_embedding)
        .expect("token + position add should build");

    let q = graph
        .reshape_3d(state, 2, 2, 2)
        .expect("reshape for attention q should build");
    let k = graph
        .reshape_3d(state, 2, 2, 2)
        .expect("reshape for attention k should build");
    let v = graph
        .reshape_3d(state, 2, 2, 2)
        .expect("reshape for attention v should build");

    let scores = graph.mul_mat(k, q).expect("qk matmul should build");
    let scores = graph.cont(scores).expect("qk cont should build");
    let probs = graph.soft_max(scores).expect("qk softmax should build");
    let v_t = graph
        .permute(v, 1, 0, 2, 3)
        .expect("v transpose should build");
    let v_t = graph.cont(v_t).expect("v cont should build");
    let context = graph.mul_mat(v_t, probs).expect("av matmul should build");

    let context = graph
        .permute(context, 0, 2, 1, 3)
        .expect("context permute should build");
    let context = graph.cont(context).expect("context cont should build");
    let context = graph
        .reshape_2d(context, 4, 2)
        .expect("context reshape should build");
    let context = graph
        .mul(context, gain)
        .expect("elementwise gain should build");
    let state = graph
        .add(context, state)
        .expect("residual add should build");

    let logits = graph
        .mul_mat(output_proj, state)
        .expect("output projection should build");
    let last_token_logits = graph
        .view_2d(
            logits,
            8,
            1,
            8 * std::mem::size_of::<f32>(),
            8 * std::mem::size_of::<f32>(),
        )
        .expect("last-token logits view should build");
    let top1 = graph
        .top1_argmax(last_token_logits)
        .expect("top1 argmax should build");
    graph
        .set_output(top1)
        .expect("set_output should succeed before allocation");

    let token_embedding_values: Vec<f32> = (0..32)
        .map(|index| ((index % 11) as f32 - 5.0) * 0.125)
        .collect();
    graph
        .set_f32_slice(token_embedding, &token_embedding_values, "token_embedding")
        .expect("token embedding upload should succeed");
    graph
        .set_i32_slice(token_ids, &[1, 4], "token_ids")
        .expect("token ids upload should succeed");
    graph
        .set_f32_slice(
            position_embedding,
            &[
                0.01, 0.02, //
                0.03, 0.04, //
                0.05, 0.06, //
                0.07, 0.08,
            ],
            "position_embedding",
        )
        .expect("position embedding upload should succeed");
    graph
        .set_f32_slice(gain, &[1.0, 0.9, 1.1, 1.0], "gain")
        .expect("gain upload should succeed");
    let output_proj_values: Vec<f32> = (0..32)
        .map(|index| ((index % 7) as f32 - 3.0) * 0.1)
        .collect();
    graph
        .set_f32_slice(output_proj, &output_proj_values, "output_proj")
        .expect("output projection upload should succeed");

    let top1_index = graph
        .compute_output_i32(top1, 1)
        .expect("decoder-like graph top1 should compute");
    assert_eq!(top1_index.len(), 1);
    assert!(
        (0..8).contains(&top1_index[0]),
        "top1 token id should be in vocabulary range, got {:?}",
        top1_index
    );
}

#[test]
fn fail_closed_for_add_shape_mismatch() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    let lhs = graph
        .new_tensor_1d_f32(3, "lhs")
        .expect("lhs allocation should succeed");
    let rhs = graph
        .new_tensor_1d_f32(2, "rhs")
        .expect("rhs allocation should succeed");
    match graph.add(lhs, rhs) {
        Ok(_) => panic!("shape mismatch must fail closed"),
        Err(error) => assert_eq!(
            error,
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_add rhs cannot broadcast to lhs shape",
            }
        ),
    }
}

#[test]
fn ssm_conv_builds_20_tap_graph_with_expected_shape() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    let state_and_input = graph
        .new_tensor_3d_f32(27, 3, 2, "ssm_state_and_input")
        .expect("state and input allocation should succeed");
    let kernel = graph
        .new_tensor_2d_f32(20, 3, "ssm_kernel")
        .expect("kernel allocation should succeed");

    let output = graph
        .ssm_conv(state_and_input, kernel)
        .expect("20-tap ssm convolution should build");
    assert_eq!(
        graph.tensor_shape_4d(output).expect("output shape"),
        [3, 8, 2, 1]
    );
}

#[test]
fn ssm_conv_rejects_invalid_type_and_shape_before_native_assertions() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    let f16_state_and_input = graph
        .new_tensor_3d_f16(27, 3, 2, "ssm_f16_state_and_input")
        .expect("f16 state and input allocation should succeed");
    let kernel = graph
        .new_tensor_2d_f32(20, 3, "ssm_kernel")
        .expect("kernel allocation should succeed");
    assert_eq!(
        graph
            .ssm_conv(f16_state_and_input, kernel)
            .expect_err("non-f32 state and input must fail closed"),
        GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_ssm_conv state_and_input must be f32",
        }
    );

    let short_state_and_input = graph
        .new_tensor_3d_f32(18, 3, 2, "ssm_short_state_and_input")
        .expect("short state and input allocation should succeed");
    assert_eq!(
        graph
            .ssm_conv(short_state_and_input, kernel)
            .expect_err("state shorter than kernel history must fail closed"),
        GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_ssm_conv state_and_input.ne0 is shorter than kernel history",
        }
    );
}

#[test]
fn lstm_seq_builds_real_seg3_layer_shapes_for_both_gate_orders_and_directions() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    let x = graph
        .new_tensor_3d_f32(60, 8, 1, "lstm_x")
        .expect("input allocation should succeed");
    let w = graph
        .new_tensor_2d_f32(60, 512, "lstm_w")
        .expect("input weights allocation should succeed");
    let r = graph
        .new_tensor_2d_f32(128, 512, "lstm_r")
        .expect("recurrent weights allocation should succeed");
    let input_bias = graph
        .new_tensor_1d_f32(512, "lstm_input_bias")
        .expect("input bias allocation should succeed");
    let recurrent_bias = graph
        .new_tensor_1d_f32(1024, "lstm_recurrent_bias")
        .expect("recurrent bias allocation should succeed");

    let forward = graph
        .lstm_seq(x, w, r, input_bias, GgmlLstmGateOrder::Iofc, false)
        .expect("IOFC forward LSTM graph should build");
    let reverse = graph
        .lstm_seq(x, w, r, recurrent_bias, GgmlLstmGateOrder::Ifgo, true)
        .expect("IFGO reverse LSTM graph should build");
    assert_eq!(
        graph
            .tensor_shape_4d(forward)
            .expect("forward output shape"),
        [128, 8, 1, 1]
    );
    assert_eq!(
        graph
            .tensor_shape_4d(reverse)
            .expect("reverse output shape"),
        [128, 8, 1, 1]
    );

    let upper_x = graph
        .new_tensor_3d_f32(256, 8, 1, "lstm_upper_x")
        .expect("upper-layer input allocation should succeed");
    let upper_w = graph
        .new_tensor_2d_f32(256, 512, "lstm_upper_w")
        .expect("upper-layer input weights allocation should succeed");
    let upper = graph
        .lstm_seq(
            upper_x,
            upper_w,
            r,
            recurrent_bias,
            GgmlLstmGateOrder::Iofc,
            false,
        )
        .expect("upper Seg3 LSTM graph should build");
    assert_eq!(
        graph.tensor_shape_4d(upper).expect("upper output shape"),
        [128, 8, 1, 1]
    );
}

#[test]
fn lstm_seq_rust_ffi_executes_ifgo_reverse_with_recurrent_bias() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let x = graph
        .new_tensor_3d_f32(1, 2, 1, "lstm_e2e_x")
        .expect("input allocation should succeed");
    let w = graph
        .new_tensor_2d_f32(1, 4, "lstm_e2e_w")
        .expect("input weights allocation should succeed");
    let r = graph
        .new_tensor_2d_f32(1, 4, "lstm_e2e_r")
        .expect("recurrent weights allocation should succeed");
    let b = graph
        .new_tensor_1d_f32(8, "lstm_e2e_b")
        .expect("recurrent bias allocation should succeed");
    let output = graph
        .lstm_seq(x, w, r, b, GgmlLstmGateOrder::Ifgo, true)
        .expect("reverse IFGO graph should build");
    graph.set_input(x).expect("mark x as input");
    graph.set_input(w).expect("mark w as input");
    graph.set_input(r).expect("mark r as input");
    graph.set_input(b).expect("mark b as input");
    graph.set_output(output).expect("mark output");

    // IFGO weights: only the candidate gate reads x. Both halves of the
    // 8H bias are non-zero so this also verifies Wb + Rb semantics.
    graph
        .set_f32_slice(x, &[1.0, 2.0], "lstm_e2e_x")
        .expect("upload input");
    graph
        .set_f32_slice(w, &[0.0, 0.0, 1.0, 0.0], "lstm_e2e_w")
        .expect("upload input weights");
    graph
        .set_f32_slice(r, &[0.0; 4], "lstm_e2e_r")
        .expect("upload recurrent weights");
    graph
        .set_f32_slice(
            b,
            &[0.1, -0.1, 0.2, -0.2, 0.1, -0.2, 0.2, 0.3],
            "lstm_e2e_b",
        )
        .expect("upload recurrent bias");
    let actual = graph
        .compute_output_f32(output, 2)
        .expect("execute LSTM through the Rust FFI seam");

    let sigmoid = |value: f32| 1.0 / (1.0 + (-value).exp());
    let input_gate = sigmoid(0.2);
    let forget_gate = sigmoid(-0.3);
    let output_gate = sigmoid(0.1);
    // Reverse traversal visits x[1] first, but result rows retain their
    // original time indices.
    let cell_t1 = input_gate * 2.4_f32.tanh();
    let expected_t1 = output_gate * cell_t1.tanh();
    let cell_t0 = forget_gate * cell_t1 + input_gate * 1.4_f32.tanh();
    let expected_t0 = output_gate * cell_t0.tanh();
    let expected = [expected_t0, expected_t1];
    for (index, (observed, reference)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (observed - reference).abs() <= 1.0e-6,
            "LSTM FFI output {index} drifted: observed={observed} reference={reference}"
        );
    }
}

#[test]
fn lstm_seq_rejects_invalid_type_shape_bias_and_hidden_before_native_assertions() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    let f16_x = graph
        .new_tensor_3d_f16(240, 8, 2, "lstm_f16_x")
        .expect("f16 input allocation should succeed");
    let x = graph
        .new_tensor_3d_f32(240, 8, 2, "lstm_x")
        .expect("input allocation should succeed");
    let w = graph
        .new_tensor_2d_f32(240, 512, "lstm_w")
        .expect("input weights allocation should succeed");
    let bad_w = graph
        .new_tensor_2d_f32(239, 512, "lstm_bad_w")
        .expect("invalid input weights allocation should succeed");
    let r = graph
        .new_tensor_2d_f32(128, 512, "lstm_r")
        .expect("recurrent weights allocation should succeed");
    let b = graph
        .new_tensor_1d_f32(512, "lstm_b")
        .expect("bias allocation should succeed");

    assert_eq!(
        graph
            .lstm_seq(f16_x, w, r, b, GgmlLstmGateOrder::Iofc, false)
            .expect_err("non-f32 input must fail closed"),
        GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_lstm_seq x must be f32",
        }
    );
    assert_eq!(
        graph
            .lstm_seq(x, bad_w, r, b, GgmlLstmGateOrder::Iofc, false)
            .expect_err("input/weight shape mismatch must fail closed"),
        GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_lstm_seq w.ne0 must equal x.ne0",
        }
    );

    let bad_bias = graph
        .new_tensor_1d_f32(513, "lstm_bad_bias")
        .expect("invalid bias allocation should succeed");
    assert_eq!(
        graph
            .lstm_seq(x, w, r, bad_bias, GgmlLstmGateOrder::Iofc, false)
            .expect_err("invalid bias shape must fail closed"),
        GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_lstm_seq b must have shape [4 * hidden] or [8 * hidden]",
        }
    );

    let large_w = graph
        .new_tensor_2d_f32(240, 1028, "lstm_large_w")
        .expect("large input weights allocation should succeed");
    let large_r = graph
        .new_tensor_2d_f32(257, 1028, "lstm_large_r")
        .expect("large recurrent weights allocation should succeed");
    let large_b = graph
        .new_tensor_1d_f32(1028, "lstm_large_b")
        .expect("large bias allocation should succeed");
    assert_eq!(
        graph
            .lstm_seq(x, large_w, large_r, large_b, GgmlLstmGateOrder::Iofc, false,)
            .expect_err("hidden sizes greater than 256 must fail closed"),
        GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_lstm_seq hidden size must be in 1..=256",
        }
    );
}

#[test]
fn fail_closed_for_flash_attn_ext_requires_mask_for_max_bias() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    let q = graph
        .new_tensor_2d_f32(2, 2, "q")
        .expect("q allocation should succeed");
    let k = graph
        .new_tensor_2d_f32(2, 2, "k")
        .expect("k allocation should succeed");
    let v = graph
        .new_tensor_2d_f32(2, 2, "v")
        .expect("v allocation should succeed");
    match graph.flash_attn_ext(q, k, v, None, 1.0, 0.5, 0.0) {
        Ok(_) => panic!("flash_attn_ext max_bias without mask must fail closed"),
        Err(error) => assert_eq!(
            error,
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_ext max_bias > 0 requires a mask tensor",
            }
        ),
    }
}

#[test]
fn flash_attn_ext_metal_head_dim_whitelist_matches_ggml_metal_device_support_check() {
    // Every whitelisted head_dim must be accepted on Metal...
    for &head_dim in METAL_FLASH_ATTN_EXT_SUPPORTED_HEAD_DIMS {
        assert!(
            flash_attn_ext_head_dim_supported_on_backend(GgmlCpuGraphBackend::Metal, head_dim),
            "head_dim={head_dim} should be Metal-supported"
        );
    }
    // ...and a handful of unsupported values (including moonshine's
    // relative-position head sizes 36/52, the concrete future-caller risk
    // this guard exists for) must be rejected on Metal.
    for head_dim in [1, 16, 36, 52, 60, 100, 200, 577] {
        assert!(
            !flash_attn_ext_head_dim_supported_on_backend(GgmlCpuGraphBackend::Metal, head_dim),
            "head_dim={head_dim} should not be Metal-supported"
        );
    }
    // Cpu/Gpu never enforce the whitelist -- only Metal's kernel dispatch
    // is fixed to this set of head sizes.
    for head_dim in [1, 36, 52, 64, 577] {
        assert!(flash_attn_ext_head_dim_supported_on_backend(
            GgmlCpuGraphBackend::Cpu,
            head_dim
        ));
        assert!(flash_attn_ext_head_dim_supported_on_backend(
            GgmlCpuGraphBackend::Gpu,
            head_dim
        ));
    }
}

#[test]
fn flash_attn_ext_rejects_unsupported_metal_head_dim_end_to_end() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    // head_dim=3 is not in the Metal whitelist; the guard must fire even
    // though this graph never touches a real Metal backend (backend_kind
    // is a config value the builder carries, independent of which
    // physical device the test happens to run compute on).
    let mut metal_graph = graph;
    metal_graph.backend_kind = GgmlCpuGraphBackend::Metal;
    let q = metal_graph
        .new_tensor_4d_f32(3, 1, 1, 1, "q")
        .expect("q should allocate");
    let k = metal_graph
        .new_tensor_4d_f32(3, 2, 1, 1, "k")
        .expect("k should allocate");
    let v = metal_graph
        .new_tensor_4d_f32(3, 2, 1, 1, "v")
        .expect("v should allocate");
    match metal_graph.flash_attn_ext(q, k, v, None, 1.0, 0.0, 0.0) {
        Ok(_) => panic!("flash_attn_ext must reject head_dim=3 on the Metal backend"),
        Err(GgmlCpuGraphError::FlashAttnExtUnsupportedMetalHeadDim {
            head_dim,
            supported,
        }) => {
            assert_eq!(head_dim, 3);
            assert_eq!(supported, METAL_FLASH_ATTN_EXT_SUPPORTED_HEAD_DIMS);
        }
        Err(err) => panic!("unexpected flash_attn_ext error: {err}"),
    }
}

#[test]
fn flash_attn_rel_pos_rejects_non_cpu_backend_kind() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
        .expect("cpu graph runner should initialize");
    let graph = runner.start_graph();
    let mut metal_graph = graph;
    metal_graph.backend_kind = GgmlCpuGraphBackend::Metal;
    assert!(!metal_graph.supports_flash_attn_rel_pos());

    let q = metal_graph
        .new_tensor_3d_f32(4, 2, 1, "q")
        .expect("q should allocate");
    match metal_graph.flash_attn_rel_pos(q, q, q, q, q, None, 1.0) {
        Ok(_) => panic!("flash_attn_rel_pos must reject non-CPU backends"),
        Err(GgmlCpuGraphError::FlashAttnRelPosCpuOnly {
            backend: GgmlCpuGraphBackend::Metal,
        }) => {}
        Err(err) => panic!("unexpected flash_attn_rel_pos error: {err}"),
    }
}

#[test]
fn uploads_weight_tensor_from_f32_payload() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let tensor = graph
        .new_tensor_2d_f32(2, 2, "weight_f32")
        .expect("f32 tensor allocation should succeed");
    let values = [1.0_f32, -2.5_f32, 3.25_f32, 0.5_f32];
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let metadata = test_tensor_metadata(
        "encoder.weight.f32",
        &[2, 2],
        super::ffi::GGML_TYPE_F32,
        "f32",
        bytes.len() as u64,
    );
    let payload = GgufWeightTensorPayload {
        metadata: &metadata,
        bytes: &bytes,
        dims: vec![2, 2],
        num_elements: 4,
        element_type: GgufWeightTensorElementType::F32,
    };

    graph
        .set_weight_tensor_from_payload(tensor, &payload)
        .expect("f32 payload upload should succeed");
    assert_eq!(
        graph
            .get_f32_1d(tensor, 2)
            .expect("f32 upload should be readable"),
        3.25
    );
}

#[test]
fn uploads_weight_tensor_from_f16_payload() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let tensor = graph
        .new_tensor_3d_f16(2, 2, 1, "weight_f16")
        .expect("f16 tensor allocation should succeed");
    let bits = [0x3c00_u16, 0x3800_u16, 0x4000_u16, 0x0000_u16];
    let mut bytes = Vec::new();
    for value in bits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let metadata = test_tensor_metadata(
        "encoder.weight.f16",
        &[2, 2, 1],
        super::ffi::GGML_TYPE_F16,
        "f16",
        bytes.len() as u64,
    );
    let payload = GgufWeightTensorPayload {
        metadata: &metadata,
        bytes: &bytes,
        dims: vec![2, 2, 1],
        num_elements: 4,
        element_type: GgufWeightTensorElementType::F16,
    };

    graph
        .set_weight_tensor_from_payload(tensor, &payload)
        .expect("f16 payload upload should succeed");
    assert_eq!(
        graph
            .tensor_nelements(tensor)
            .expect("f16 tensor should expose nelements"),
        4
    );
}

#[test]
fn zero_tensor_bytes_includes_the_tail_without_touching_other_state() {
    use std::sync::{Arc, atomic::AtomicBool};

    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .unwrap();
    let tensor = arena.new_tensor_4d_f16(16, 1025, 2, 2, "padded").unwrap();
    let other = arena.new_tensor_3d_f16(2, 2, 2, "adjacent").unwrap();
    let elements = 16 * 1025 * 2 * 2;
    arena
        .set_f16_bits_slice(tensor, &vec![0x7e00; elements], "padded")
        .unwrap();
    arena
        .set_f16_bits_slice(other, &[0x3c00; 8], "adjacent")
        .unwrap();
    let canceled = Arc::new(AtomicBool::new(true));
    let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(Arc::clone(&canceled)));
    let result = arena.zero_tensor_bytes(tensor, "padded");
    assert!(crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&canceled, previous));
    assert!(matches!(result, Err(GgmlCpuGraphError::Aborted)));
    assert!(
        arena
            .read_f16_bits_slice(tensor, elements)
            .unwrap()
            .iter()
            .all(|&v| v == 0x7e00)
    );
    arena.zero_tensor_bytes(tensor, "padded").unwrap();
    assert!(
        arena
            .read_f16_bits_slice(tensor, elements)
            .unwrap()
            .iter()
            .all(|&v| v == 0)
    );
    assert_eq!(
        arena.read_f16_bits_slice(other, 8).unwrap(),
        vec![0x3c00; 8]
    );
}

#[test]
fn static_arena_uploads_raw_quantized_weight_payload() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::default().context_bytes)
        .expect("static arena should initialize");
    let bytes = vec![0_u8; 34];
    let metadata = test_tensor_metadata(
        "llm.weight.q8",
        &[32, 1],
        super::ffi::GGML_TYPE_Q8_0,
        "q8_0",
        bytes.len() as u64,
    );
    let payload = GgufWeightTensorPayload {
        metadata: &metadata,
        bytes: &bytes,
        dims: vec![32, 1],
        num_elements: 32,
        element_type: GgufWeightTensorElementType::RawGgml {
            ggml_type: super::ffi::GGML_TYPE_Q8_0,
        },
    };

    let tensor = arena
        .new_tensor_from_weight_payload(&payload)
        .expect("raw q8 tensor should allocate");
    arena
        .set_weight_tensor_from_payload(tensor, &payload)
        .expect("raw q8 payload upload should succeed");

    let graph = runner.start_graph();
    let tensor = arena.graph_tensor(tensor);
    assert_eq!(graph.tensor_nbytes(tensor), bytes.len());
    assert_eq!(graph.tensor_type(tensor), super::ffi::GGML_TYPE_Q8_0);
    assert_eq!(
        graph
            .tensor_nelements(tensor)
            .expect("q8 tensor logical element count"),
        32
    );
}

#[test]
fn fail_closed_for_weight_upload_shape_mismatch() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let tensor = graph
        .new_tensor_2d_f32(2, 2, "shape_target")
        .expect("f32 tensor allocation should succeed");
    let values = [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32];
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let metadata = test_tensor_metadata(
        "encoder.weight.mismatch",
        &[4],
        super::ffi::GGML_TYPE_F32,
        "f32",
        bytes.len() as u64,
    );
    let payload = GgufWeightTensorPayload {
        metadata: &metadata,
        bytes: &bytes,
        dims: vec![4],
        num_elements: 4,
        element_type: GgufWeightTensorElementType::F32,
    };

    let error = graph
        .set_weight_tensor_from_payload(tensor, &payload)
        .expect_err("shape mismatch must fail");
    assert!(matches!(
        error,
        GgmlCpuGraphError::TensorUploadShapeMismatch { .. }
    ));
}

#[test]
fn fail_closed_for_weight_upload_byte_mismatch() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let tensor = graph
        .new_tensor_1d_f16(2, "byte_target")
        .expect("f16 tensor allocation should succeed");
    let metadata = test_tensor_metadata(
        "encoder.weight.byte_mismatch",
        &[2],
        super::ffi::GGML_TYPE_F16,
        "f16",
        2,
    );
    let payload = GgufWeightTensorPayload {
        metadata: &metadata,
        bytes: &[0_u8, 0_u8],
        dims: vec![2],
        num_elements: 2,
        element_type: GgufWeightTensorElementType::F16,
    };

    let error = graph
        .set_weight_tensor_from_payload(tensor, &payload)
        .expect_err("byte mismatch must fail");
    assert!(matches!(
        error,
        GgmlCpuGraphError::TensorUploadByteSizeMismatch { .. }
    ));
}

#[test]
fn fail_closed_after_allocation_for_graph_mutation_paths() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut graph = runner.start_graph();
    let tensor = graph
        .new_tensor_1d_f32(2, "frozen_base")
        .expect("base tensor allocation should succeed");
    let values = [1.0_f32, 2.0_f32];
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let metadata = test_tensor_metadata(
        "encoder.weight.freeze",
        &[2],
        super::ffi::GGML_TYPE_F32,
        "f32",
        bytes.len() as u64,
    );
    let payload = GgufWeightTensorPayload {
        metadata: &metadata,
        bytes: &bytes,
        dims: vec![2],
        num_elements: 2,
        element_type: GgufWeightTensorElementType::F32,
    };
    graph
        .set_weight_tensor_from_payload(tensor, &payload)
        .expect("initial upload should allocate backend buffer");

    let new_tensor_error = graph
        .new_tensor_1d_f32(1, "post_alloc")
        .expect_err("new tensor after allocation must fail");
    assert!(matches!(
        new_tensor_error,
        GgmlCpuGraphError::GraphFrozenAfterAllocation { .. }
    ));

    let set_input_error = graph
        .set_input(tensor)
        .expect_err("set_input after allocation must fail");
    assert!(matches!(
        set_input_error,
        GgmlCpuGraphError::GraphFrozenAfterAllocation { .. }
    ));
}

#[test]
fn fail_closed_for_unsupported_operation() {
    let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let error = runner
        .compute_binary_f32(&[1.0], &[2.0], GgmlCpuBinaryOp::Mul)
        .expect_err("unsupported op must fail closed");

    assert_eq!(
        error,
        GgmlCpuGraphError::UnsupportedOperation {
            operation: GgmlCpuBinaryOp::Mul
        }
    );
}

#[test]
fn fail_closed_for_invalid_context_bytes() {
    match GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
        context_bytes: 0,
        ..GgmlCpuGraphConfig::default()
    }) {
        Ok(_) => panic!("zero context bytes must fail closed"),
        Err(error) => assert_eq!(error, GgmlCpuGraphError::InvalidContextBytes),
    }
}

#[test]
fn fail_closed_for_invalid_thread_count() {
    match GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
        n_threads: Some(0),
        ..GgmlCpuGraphConfig::default()
    }) {
        Ok(_) => panic!("zero thread count must fail closed"),
        Err(error) => assert_eq!(error, GgmlCpuGraphError::InvalidThreadCount),
    }
}

#[test]
fn thread_count_env_parser_accepts_positive_integer() {
    assert_eq!(
        GgmlCpuGraphConfig::parse_thread_count_env(Some(" 8 ")),
        Some(8)
    );
}

#[test]
fn default_thread_count_scales_with_workload_profile() {
    assert_eq!(
        GgmlCpuGraphConfig::adaptive_thread_count_for_available(
            1,
            GgmlCpuGraphBackend::Cpu,
            GgmlCpuGraphThreadingWorkload::Default
        ),
        1
    );
    assert_eq!(
        GgmlCpuGraphConfig::adaptive_thread_count_for_available(
            8,
            GgmlCpuGraphBackend::Cpu,
            GgmlCpuGraphThreadingWorkload::Default
        ),
        6
    );
    assert_eq!(
        GgmlCpuGraphConfig::adaptive_thread_count_for_available(
            16,
            GgmlCpuGraphBackend::Cpu,
            GgmlCpuGraphThreadingWorkload::Default
        ),
        12
    );
    assert_eq!(
        GgmlCpuGraphConfig::adaptive_thread_count_for_available(
            8,
            GgmlCpuGraphBackend::Cpu,
            GgmlCpuGraphThreadingWorkload::EncoderPrelude
        ),
        7
    );
    assert_eq!(
        GgmlCpuGraphConfig::adaptive_thread_count_for_available(
            8,
            GgmlCpuGraphBackend::Cpu,
            GgmlCpuGraphThreadingWorkload::Decoder
        ),
        4
    );
    for backend in [GgmlCpuGraphBackend::Metal, GgmlCpuGraphBackend::Gpu] {
        assert_eq!(
            GgmlCpuGraphConfig::adaptive_thread_count_for_available(
                8,
                backend,
                GgmlCpuGraphThreadingWorkload::Default
            ),
            2
        );
        assert_eq!(
            GgmlCpuGraphConfig::adaptive_thread_count_for_available(
                8,
                backend,
                GgmlCpuGraphThreadingWorkload::EncoderPrelude
            ),
            5
        );
        assert_eq!(
            GgmlCpuGraphConfig::adaptive_thread_count_for_available(
                8,
                backend,
                GgmlCpuGraphThreadingWorkload::Decoder
            ),
            2
        );
    }
}

#[test]
fn thread_count_env_parser_ignores_invalid_values() {
    for value in [
        None,
        Some(""),
        Some("  "),
        Some("0"),
        Some("-1"),
        Some("abc"),
    ] {
        assert_eq!(GgmlCpuGraphConfig::parse_thread_count_env(value), None);
    }
}

#[test]
fn backend_env_parser_accepts_metal_aliases() {
    assert_eq!(
        GgmlCpuGraphConfig::parse_backend_env_with_default(
            Some(" metal "),
            GgmlCpuGraphBackend::Cpu
        ),
        GgmlCpuGraphBackend::Metal
    );
}

#[test]
fn backend_env_parser_accepts_generic_gpu_aliases() {
    let default_gpu_backend = GgmlCpuGraphConfig::default_gpu_backend_for_target();
    assert_eq!(
        GgmlCpuGraphConfig::parse_backend_env_with_default(Some("GPU"), GgmlCpuGraphBackend::Cpu),
        default_gpu_backend
    );
    for value in [Some("hip"), Some("ROCM"), Some(" cuda "), Some("vulkan")] {
        assert_eq!(
            GgmlCpuGraphConfig::parse_backend_env_with_default(value, GgmlCpuGraphBackend::Cpu),
            GgmlCpuGraphBackend::Gpu
        );
    }
}

#[test]
fn backend_env_parser_uses_default_backend_when_unset_or_unknown() {
    for value in [None, Some(""), Some(" "), Some("unknown")] {
        assert_eq!(
            GgmlCpuGraphConfig::parse_backend_env_with_default(value, GgmlCpuGraphBackend::Metal),
            GgmlCpuGraphBackend::Metal
        );
    }
    assert_eq!(
        GgmlCpuGraphConfig::parse_backend_env_with_default(Some("cpu"), GgmlCpuGraphBackend::Metal),
        GgmlCpuGraphBackend::Cpu
    );
    assert_eq!(
        GgmlCpuGraphConfig::parse_backend_env_with_default(Some("cpu"), GgmlCpuGraphBackend::Cpu),
        GgmlCpuGraphBackend::Cpu
    );
}

#[test]
fn loaded_matmul_weight_candidate_covers_direct_gpu_quantized_2d_weights() {
    for ggml_type in [
        super::ffi::GGML_TYPE_F32,
        super::ffi::GGML_TYPE_F16,
        super::ffi::GGML_TYPE_Q8_0,
        super::ffi::GGML_TYPE_Q4_0,
        super::ffi::GGML_TYPE_Q3_K,
        super::ffi::GGML_TYPE_Q4_K,
        super::ffi::GGML_TYPE_Q5_K,
        super::ffi::GGML_TYPE_Q6_K,
    ] {
        assert!(
            super::is_loaded_matmul_weight_candidate(test_layout(ggml_type, [256, 32, 1, 1])),
            "ggml_type={ggml_type} should be probed before direct GPU load"
        );
    }
}

#[test]
fn loaded_matmul_weight_candidate_ignores_non_matmul_weight_shapes() {
    assert!(!super::is_loaded_matmul_weight_candidate(test_layout(
        super::ffi::GGML_TYPE_F32,
        [256, 0, 1, 1]
    )));
    assert!(!super::is_loaded_matmul_weight_candidate(test_layout(
        super::ffi::GGML_TYPE_F32,
        [3, 3, 1, 16]
    )));
    assert!(!super::is_loaded_matmul_weight_candidate(test_layout(
        26,
        [256, 32, 1, 1]
    )));
}

fn test_layout(
    ggml_type: std::ffi::c_int,
    ne: [i64; super::ffi::GGML_MAX_DIMS],
) -> super::ffi::GgmlTensorLayoutPrefix {
    super::ffi::GgmlTensorLayoutPrefix {
        type_: ggml_type,
        buffer: std::ptr::null_mut(),
        ne,
        nb: [0; super::ffi::GGML_MAX_DIMS],
    }
}

#[test]
// Probes the LIVE GPU (`runtime_gpu_is_available()` initializes the Metal
// backend → ~20s/process on a Metal host) and is Metal-host-specific, so it is
// ignored by default. Validate the GPU-preferring default on a Metal host with
// `cargo nextest run --run-ignored all -E 'test(backend_runtime_default_prefers_gpu)'`.
// CI runs on Linux (no Metal) where the CPU branch is the meaningful one.
#[ignore = "probes live Metal (~20s); Metal-host-only — run via --run-ignored"]
fn backend_runtime_default_prefers_gpu_when_available() {
    // The pure no-env default-selection logic (NOT env-honoring
    // `resolve_runtime_backend()`, which would also be flaky under the parallel
    // suite's set_var/remove_var races + the committed test default cpu).
    let backend = GgmlCpuGraphConfig::default_runtime_backend();
    if runtime_gpu_is_available() {
        assert_eq!(
            backend,
            GgmlCpuGraphConfig::default_gpu_backend_for_target()
        );
    } else {
        assert_eq!(backend, GgmlCpuGraphBackend::Cpu);
    }
}

#[test]
fn backend_env_cpu_forces_cpu_even_when_gpu_exists() {
    assert_eq!(
        GgmlCpuGraphConfig::parse_backend_env_with_default(Some("cpu"), GgmlCpuGraphBackend::Metal),
        GgmlCpuGraphBackend::Cpu
    );
}

#[test]
fn backend_env_unknown_defaults_to_runtime_default() {
    // This validates the PARSE logic (unknown/empty/None -> the passed default),
    // which is independent of the live default, so use a fixed representative
    // default rather than probing the GPU (`runtime_gpu_is_available()` inits
    // Metal ~20s). The Cpu-default case is covered by
    // `backend_env_parser_can_default_to_cpu`.
    let default_backend = GgmlCpuGraphBackend::Metal;
    for value in [None, Some(""), Some(" "), Some("unknown")] {
        assert_eq!(
            GgmlCpuGraphConfig::parse_backend_env_with_default(value, default_backend),
            default_backend
        );
    }
}

#[test]
fn backend_env_parser_can_default_to_cpu() {
    for value in [None, Some(""), Some(" "), Some("unknown")] {
        assert_eq!(
            GgmlCpuGraphConfig::parse_backend_env_with_default(value, GgmlCpuGraphBackend::Cpu),
            GgmlCpuGraphBackend::Cpu
        );
    }
}

#[test]
fn thread_count_env_parser_ignores_out_of_range_values() {
    let out_of_range = ((std::ffi::c_int::MAX as usize) + 1).to_string();
    assert_eq!(
        GgmlCpuGraphConfig::parse_thread_count_env(Some(&out_of_range)),
        None
    );
}

#[test]
fn cpu_accelerator_env_parser_supports_off_and_none() {
    for value in [Some("off"), Some("none"), Some("0"), Some(" OFF ")] {
        assert_eq!(
            GgmlCpuGraphConfig::parse_cpu_accelerator_env(value),
            GgmlCpuGraphCpuAcceleratorPolicy::Disabled
        );
    }
}

#[test]
fn cpu_accelerator_env_parser_supports_blas_and_auto_default() {
    assert_eq!(
        GgmlCpuGraphConfig::parse_cpu_accelerator_env(Some("blas")),
        GgmlCpuGraphCpuAcceleratorPolicy::Blas
    );
    for value in [
        None,
        Some(""),
        Some("auto"),
        Some("default"),
        Some("unknown"),
    ] {
        assert_eq!(
            GgmlCpuGraphConfig::parse_cpu_accelerator_env(value),
            GgmlCpuGraphCpuAcceleratorPolicy::Auto
        );
    }
}

#[test]
fn cpu_accelerator_default_is_disabled_on_metal_when_env_unset() {
    for backend in [GgmlCpuGraphBackend::Metal, GgmlCpuGraphBackend::Gpu] {
        assert_eq!(
            GgmlCpuGraphConfig::resolve_runtime_cpu_accelerator_policy_with_env(None, backend),
            GgmlCpuGraphCpuAcceleratorPolicy::Disabled
        );
        assert_eq!(
            GgmlCpuGraphConfig::resolve_runtime_cpu_accelerator_policy_with_env(Some(" "), backend,),
            GgmlCpuGraphCpuAcceleratorPolicy::Disabled
        );
    }
}

#[test]
fn cpu_accelerator_default_is_auto_on_cpu_when_env_unset() {
    assert_eq!(
        GgmlCpuGraphConfig::resolve_runtime_cpu_accelerator_policy_with_env(
            None,
            GgmlCpuGraphBackend::Cpu,
        ),
        GgmlCpuGraphCpuAcceleratorPolicy::Auto
    );
}

#[test]
fn cpu_accelerator_enabled_with_env_matches_policy_resolution() {
    for value in [Some("off"), Some("none"), Some("0"), Some(" OFF ")] {
        assert!(!GgmlCpuGraphConfig::cpu_accelerator_enabled_with_env(
            value,
            GgmlCpuGraphBackend::Cpu
        ));
    }
    for value in [None, Some(""), Some("auto"), Some("blas"), Some("default")] {
        assert!(GgmlCpuGraphConfig::cpu_accelerator_enabled_with_env(
            value,
            GgmlCpuGraphBackend::Cpu
        ));
    }
    assert!(!GgmlCpuGraphConfig::cpu_accelerator_enabled_with_env(
        None,
        GgmlCpuGraphBackend::Metal
    ));
    assert!(!GgmlCpuGraphConfig::cpu_accelerator_enabled_with_env(
        None,
        GgmlCpuGraphBackend::Gpu
    ));
}
