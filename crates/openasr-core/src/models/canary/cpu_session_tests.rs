use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Mutex, mpsc};
use std::time::Duration;

use super::*;
use crate::api::backend::WorkProgressObserver;
use crate::arch::builtin_adapter_descriptor;
use crate::content_store::{admit_file, open_declared_lease};
use crate::device::execution_policy::ExecutionIntent;
use crate::ggml_runtime::{AutoGpuPolicy, ResolvedFamilyRuntimeInput};
use crate::models::ggml_asr_executor::{
    GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrPreparedAudioView,
};
use crate::models::graph_runtime_config::install_request_inference_threads_override;
use crate::models::native_execution_services::{
    install_activation_reservation_context, install_native_execution_services,
    quote_and_reserve_candidate_activation, resolve_candidate_activation_lane,
    test_native_execution_services,
};
use crate::models::pack_verifier::{PackCandidate, PackVerifier, VerifiedPack};
use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

fn write_fixture(path: &Path) {
    let spec = TinyGgufFixtureSpec::canary_oasr_v1_runtime_ready("canary-session");
    write_tiny_gguf_runtime_source(path, &spec).unwrap();
}

#[test]
fn cold_sealed_waiter_cancels_before_the_builder_finishes() {
    let temp = tempfile::tempdir().unwrap();
    let loose = temp.path().join("direct.oasr");
    write_fixture(&loose);
    let root = temp.path().join("store");
    let installed = admit_file(&loose, &root, |_| Ok(())).unwrap();
    let lease = open_declared_lease(&root, &installed.digest, installed.size_bytes).unwrap();
    let pack = PackVerifier.verify_admission_lease(&lease).unwrap();
    let services = test_native_execution_services();
    let _services = install_native_execution_services(&services);
    let candidate =
        resolve_candidate_activation_lane(&services, &pack, ExecutionIntent::CpuOnly).unwrap();
    let reservation = quote_and_reserve_candidate_activation(&services, &candidate, &pack).unwrap();
    let _cohort = install_activation_reservation_context(Some(reservation.context()));
    let sessions = CpuSessions::default();
    let p = pack.preflight();
    let source = p.runtime_source();
    let quote = PreparedRuntimeQuoteContext {
        model_architecture: CANARY_GGML_ARCHITECTURE_ID,
        metadata: p.metadata(),
        tensor_index: p.tensor_index(),
        backend: GgmlCpuGraphBackend::Cpu,
    };
    let control = crate::TranscriptionControl::new();
    let ticket = sessions.models.ticket(source, ()).unwrap();
    let (entered, entering) = mpsc::sync_channel(1);
    let (send, recv) = mpsc::channel();
    std::thread::scope(|scope| {
        let model = sessions
            .models
            .get_or_try_insert_with(
                &ticket,
                || false,
                quote,
                || {
                    scope.spawn(|| {
                        let result = sessions.models.get_or_try_insert_with(
                            &ticket,
                            || {
                                let _ = entered.try_send(());
                                control.is_canceled()
                            },
                            quote,
                            || panic!("duplicate load"),
                            cache_error,
                            |e| CanaryExecutorError::Prepare(e.to_string()),
                        );
                        send.send(result.err().map(|e| e.to_string())).unwrap();
                    });
                    entering.recv_timeout(Duration::from_secs(5)).unwrap();
                    control.request_cancel();
                    assert!(
                        recv.recv_timeout(Duration::from_secs(5))
                            .unwrap()
                            .unwrap()
                            .contains("canceled")
                    );
                    Model::load(p)
                },
                cache_error,
                |e| CanaryExecutorError::Prepare(e.to_string()),
            )
            .unwrap();
        let hit = sessions
            .models
            .get_or_try_insert_with(
                &ticket,
                || false,
                quote,
                || panic!("rebuilt after publication"),
                cache_error,
                |e| CanaryExecutorError::Prepare(e.to_string()),
            )
            .unwrap();
        assert!(Arc::ptr_eq(&model, &hit));
    });
}

#[test]
fn loose_requests_release_the_mapping_and_sealed_sessions_isolate_cancellation() {
    let temp = tempfile::tempdir().unwrap();
    let loose = temp.path().join("direct.oasr");
    write_fixture(&loose);
    let root = temp.path().join("store");
    let installed = admit_file(&loose, &root, |_| Ok(())).unwrap();
    let open_sealed = || {
        let lease = open_declared_lease(&root, &installed.digest, installed.size_bytes).unwrap();
        PackVerifier.verify_admission_lease(&lease).unwrap()
    };
    crate::test_process_env::with_test_process_env(
        [
            (
                "OPENASR_HOME",
                Some(temp.path().join("home").into_os_string()),
            ),
            ("OPENASR_MODELS_DIR", Some(root.clone().into_os_string())),
        ],
        || {
            let executor = CanaryGgmlExecutor::default();
            let services = test_native_execution_services();
            let broker = services.memory_broker();
            let run = |pack: VerifiedPack, context: crate::RequestExecutionContext| {
                let _services = install_native_execution_services(&services);
                let candidate =
                    resolve_candidate_activation_lane(&services, &pack, ExecutionIntent::CpuOnly)
                        .unwrap();
                let reservation =
                    quote_and_reserve_candidate_activation(&services, &candidate, &pack).unwrap();
                let _cohort = install_activation_reservation_context(Some(reservation.context()));
                let _threads = install_request_inference_threads_override(Some(1));
                let preference = GgmlAsrBackendPreference::CpuOnly;
                let runtime = ResolvedFamilyRuntimeInput::resolve(
                    preference.request_backend_override(),
                    AutoGpuPolicy::AllBackends,
                );
                let samples: Vec<_> = (0..1_040)
                    .map(|index| {
                        0.4 * (std::f32::consts::TAU * 440.0 * index as f32
                            / CANARY_SAMPLE_RATE_HZ as f32)
                            .sin()
                    })
                    .collect();
                let rate = NonZeroU32::new(CANARY_SAMPLE_RATE_HZ).unwrap();
                let envelope = InvocationEnvelope::new(rate, samples.len()).unwrap();
                let options = Default::default();
                let plan = plan_decoder_state(&GgmlAsrDecoderStatePlanningInput {
                    preflight: pack.preflight(),
                    invocation: InvocationShapeInput::new(rate, samples.len()).unwrap(),
                    envelope,
                    request_options: &options,
                    backend: runtime.backend(),
                })
                .unwrap();
                executor.execute_view(&GgmlAsrExecutionViewRequest {
                    execution_services: Arc::clone(&services),
                    decoder_state: GgmlAsrDecoderState::planned(plan, envelope),
                    selected_family: builtin_adapter_descriptor(CANARY_GGML_ARCHITECTURE_ID),
                    verified_pack: pack,
                    prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(samples),
                    request_options: options,
                    backend_preference: preference,
                    resolved_runtime: runtime,
                    execution_context: Arc::new(context),
                })
            };
            let loose_run = || {
                let pack = PackVerifier
                    .verify_candidate(PackCandidate::new(loose.clone()))
                    .unwrap();
                let source = pack.preflight().runtime_source();
                assert!(!is_sealed_store_source(source));
                let weak = Arc::downgrade(&source.backing_mmap());
                let output = run(
                    pack,
                    crate::RequestExecutionContext::uncancellable("direct"),
                )
                .unwrap();
                assert!(
                    weak.upgrade().is_none(),
                    "direct request left a live file mapping"
                );
                assert_eq!(broker.pack_weight_residency_live_count(), 0);
                output
            };
            let expected = loose_run();
            assert_eq!(loose_run(), expected);
            let sealed = open_sealed();
            let source = sealed.preflight().runtime_source();
            assert!(is_sealed_store_source(source));
            let shared_mapping = Arc::downgrade(&source.backing_mmap());
            assert_eq!(
                run(
                    sealed,
                    crate::RequestExecutionContext::uncancellable("warm sealed")
                )
                .unwrap(),
                expected
            );
            assert_eq!(
                broker.pack_weight_residency_live_count(),
                1,
                "sealed model not resident"
            );

            let baseline = executor.cpu_sessions.sessions.usage_for_test();
            assert_eq!(baseline.0, 1);
            assert!(baseline.1 > 0);
            let next = open_sealed();
            let next_source = next.preflight().runtime_source();
            let next_mapping = Arc::downgrade(&next_source.backing_mmap());
            let model = executor.cpu_sessions.models.ready(next_source, ()).unwrap();
            assert!(Arc::ptr_eq(
                &model.binding.preflight.runtime_source().backing_mmap(),
                &shared_mapping.upgrade().unwrap(),
            ));
            drop(model);
            assert_eq!(
                run(next, crate::RequestExecutionContext::uncancellable("reuse")).unwrap(),
                expected
            );
            assert!(
                next_mapping.ptr_eq(&shared_mapping) || next_mapping.upgrade().is_none(),
                "warm request retained a second mapping"
            );
            assert_eq!(executor.cpu_sessions.sessions.usage_for_test(), baseline);
            let control = Arc::new(crate::TranscriptionControl::new());
            let (reached_decode, reached) = mpsc::sync_channel(1);
            let (release_decode, release) = mpsc::channel();
            let release = Mutex::new(Some(release));
            let context = crate::RequestExecutionContext::new(None, Arc::clone(&control))
                .with_decode_work_progress_observer(WorkProgressObserver::new(move |_, _| {
                    if let Some(release) = release.lock().unwrap().take() {
                        reached_decode.send(()).unwrap();
                        release.recv_timeout(Duration::from_secs(20)).unwrap();
                    }
                }));
            std::thread::scope(|scope| {
                let canceled = scope.spawn(|| run(open_sealed(), context));
                reached
                    .recv_timeout(Duration::from_secs(20))
                    .expect("synthetic inference reached decode");
                let (peer_started, peer) = mpsc::channel();
                let (release_peer, peer_release) = mpsc::channel();
                // On hosts with two teams, await real peer decode before
                // cancellation. A constrained host queues behind the lease.
                let parallel = std::thread::available_parallelism().is_ok_and(|n| n.get() > 2);
                let run = &run;
                let open_sealed = &open_sealed;
                let survivor = scope.spawn(move || {
                    let pack = open_sealed();
                    let context = crate::RequestExecutionContext::uncancellable("peer");
                    let context = if parallel {
                        let gate = Mutex::new(Some(peer_release));
                        context.with_decode_work_progress_observer(WorkProgressObserver::new(
                            move |_, _| {
                                if let Some(release) = gate.lock().unwrap().take() {
                                    peer_started.send(()).unwrap();
                                    release.recv_timeout(Duration::from_secs(20)).unwrap();
                                }
                            },
                        ))
                    } else {
                        peer_started.send(()).unwrap();
                        context
                    };
                    run(pack, context)
                });
                peer.recv_timeout(Duration::from_secs(20))
                    .expect("peer reached its rendezvous");
                assert_eq!(broker.pack_weight_residency_live_count(), 1);
                assert!(shared_mapping.upgrade().is_some());
                control.request_cancel();
                release_decode.send(()).unwrap();
                assert!(
                    canceled
                        .join()
                        .unwrap()
                        .unwrap_err()
                        .to_string()
                        .contains("canceled")
                );
                if parallel {
                    release_peer.send(()).unwrap();
                }
                assert_eq!(survivor.join().unwrap().unwrap(), expected);
            });
            assert_eq!(
                run(
                    open_sealed(),
                    crate::RequestExecutionContext::uncancellable("recovery")
                )
                .unwrap(),
                expected
            );
            assert_eq!(broker.pack_weight_residency_live_count(), 1);
            assert_eq!(executor.cpu_sessions.sessions.usage_for_test(), baseline);
            GgmlAsrViewExecutor::unload_idle_state(&executor);
            assert_eq!(executor.cpu_sessions.sessions.usage_for_test(), (0, 0));
            assert_eq!(broker.pack_weight_residency_live_count(), 0);
            assert!(shared_mapping.upgrade().is_none());
        },
    );
}
