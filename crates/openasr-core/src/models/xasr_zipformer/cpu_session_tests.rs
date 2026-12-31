use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use crate::api::backend::WorkProgressObserver;
use crate::arch::{XASR_ZIPFORMER_GGML_ARCHITECTURE_ID, builtin_adapter_descriptor};
use crate::device::execution_policy::ExecutionIntent;
use crate::ggml_runtime::{
    AutoGpuPolicy, GgufWriteTensor, GgufWriteTensorType, GgufWriteValue,
    ResolvedFamilyRuntimeInput, write_gguf_file_v0,
};
use crate::models::ggml_asr_executor::{
    GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrExecutionResult,
    GgmlAsrExecutionViewRequest, GgmlAsrPreparedAudioView, GgmlAsrViewExecutor,
};
use crate::models::graph_runtime_config::install_request_inference_threads_override;
use crate::models::native_execution_services::session::is_sealed_store_source;
#[cfg(unix)]
use crate::models::native_execution_services::session::matches_sealed_generation;
use crate::models::native_execution_services::{
    current_execution_lane_key, install_candidate_activation_pack,
    install_native_execution_services, resolve_candidate_activation_lane,
    run_execution_candidate_attempt, test_native_execution_services,
};
use crate::models::pack_verifier::{PackCandidate, PackVerifier, VerifiedPack};
use crate::testing::TinyGgufFixtureSpec;

use super::executor::XasrZipformerGgmlExecutor;
use super::runtime_contract::{
    parse_xasr_zipformer_execution_metadata, xasr_zipformer_loader_ready_runtime_tensors,
};
use crate::content_store::{admit_file, open_declared_lease};

#[cfg(test)]
fn write_fixture(path: &Path) {
    let fixture =
        TinyGgufFixtureSpec::xasr_zipformer_oasr_v1_metadata_ready_for_runtime_fail_closed(
            "xasr-session",
        )
        .with_metadata("xasr.feature_dim", "80")
        .with_metadata("xasr.left_context_len", "32")
        .with_string_array_metadata(
            "tokenizer.ggml.tokens",
            (0..32).map(|id| format!("piece{id}")),
        );
    let metadata = parse_xasr_zipformer_execution_metadata(&fixture.metadata).unwrap();
    let values = fixture
        .metadata
        .into_iter()
        .map(|(key, value)| (key, GgufWriteValue::String(value)))
        .chain(
            fixture
                .metadata_string_arrays
                .into_iter()
                .map(|(key, value)| (key, GgufWriteValue::StringArray(value))),
        )
        .collect();
    let tensors = xasr_zipformer_loader_ready_runtime_tensors(&metadata)
        .into_iter()
        .map(|(name, dims)| {
            let count = dims.iter().product::<u64>();
            // Keep the deep conv stem finite without making BiasNorm's
            // denominator zero, and give the joiner a stable nonblank class.
            let output_bias =
                name == super::package_import::compact_xasr_name("joiner.output_linear.bias");
            let data = (0..count)
                .flat_map(|index| {
                    let value: f32 = if output_bias && index == 1 {
                        1.0
                    } else {
                        (((index % 17) as f32) - 8.5) * 0.001
                    };
                    value.to_le_bytes()
                })
                .collect();
            GgufWriteTensor {
                name,
                dims,
                tensor_type: GgufWriteTensorType::F32,
                data,
            }
        })
        .collect::<Vec<_>>();
    write_gguf_file_v0(path, &values, &tensors).unwrap();
}

#[test]
fn file_cpu_admission_and_sealed_sessions_isolate_cancellation() {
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
            let executor = XasrZipformerGgmlExecutor::default();
            let services = test_native_execution_services();
            let broker = services.memory_broker();
            let run = |pack: VerifiedPack, context: crate::RequestExecutionContext| {
                let _services = install_native_execution_services(&services);
                let candidate =
                    resolve_candidate_activation_lane(&services, &pack, ExecutionIntent::CpuOnly)
                        .unwrap();
                let _quote = install_candidate_activation_pack(pack.clone());
                let outcome = run_execution_candidate_attempt(&services, &candidate, || {
                    let _threads = install_request_inference_threads_override(Some(1));
                    let preference = GgmlAsrBackendPreference::CpuOnly;
                    let runtime = ResolvedFamilyRuntimeInput::resolve(
                        preference.request_backend_override(),
                        AutoGpuPolicy::AllBackends,
                    );
                    let lane = current_execution_lane_key(runtime.backend());
                    executor.execute_view(&GgmlAsrExecutionViewRequest {
                        execution_services: Arc::clone(&services),
                        decoder_state: GgmlAsrDecoderState::NoPersistentState,
                        selected_family: builtin_adapter_descriptor(
                            XASR_ZIPFORMER_GGML_ARCHITECTURE_ID,
                        ),
                        verified_pack: pack,
                        prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(vec![0.0; 3_200]),
                        request_options: Default::default(),
                        backend_preference: preference,
                        resolved_runtime: runtime,
                        execution_context: Arc::new(context.with_native_execution_lane(lane)),
                    })
                });
                assert!(
                    outcome.candidate_failure.is_none(),
                    "{:?}",
                    outcome.candidate_failure
                );
                outcome.result
            };
            let loose_run = || {
                let pack = PackVerifier
                    .verify_candidate(PackCandidate::new(loose.clone()))
                    .unwrap();
                let source = pack.preflight().runtime_source();
                assert!(!is_sealed_store_source(source));
                let weak = Arc::downgrade(&source.backing_mmap());
                let output: GgmlAsrExecutionResult = run(
                    pack,
                    crate::RequestExecutionContext::uncancellable("direct"),
                )
                .unwrap();
                (output, weak)
            };
            let (expected, mapping) = loose_run();
            assert!(mapping.upgrade().is_some());
            assert_eq!(loose_run().0, expected);
            assert_eq!(broker.pack_weight_residency_live_count(), 1);
            executor.evict_prepared_runtime_content_id(&format!("sha256:{}", installed.digest));
            assert!(mapping.upgrade().is_none());
            assert_eq!(broker.pack_weight_residency_live_count(), 0);
            let sealed = open_sealed();
            assert!(is_sealed_store_source(sealed.preflight().runtime_source()));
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
                let (peer_started, peer) = mpsc::channel();
                let (release_peer, peer_release) = mpsc::channel();
                let parallel = std::thread::available_parallelism().is_ok_and(|n| n.get() > 2);
                let run = &run;
                let open_sealed = &open_sealed;
                let canceled = scope.spawn(|| run(open_sealed(), context));
                reached
                    .recv_timeout(Duration::from_secs(20))
                    .expect("synthetic inference reached decode");
                assert!(
                    crate::models::native_execution_services::session::test_active_cpu_file_sessions(
                    ) > 0,
                    "a CPU file must hold a process budget permit on every platform"
                );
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
                        context
                    };
                    run(pack, context)
                });
                if parallel {
                    peer.recv_timeout(Duration::from_secs(20))
                        .expect("peer decoded before candidate commit");
                }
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
            GgmlAsrViewExecutor::unload_idle_state(&executor);
            assert_eq!(broker.pack_weight_residency_live_count(), 0);
        },
    );
}

#[test]
fn cpu_stream_sessions_share_one_accounted_model() {
    use super::runtime::{XasrHeadPlan, xasr_runtime_system_memory_quote};
    use crate::device::execution_memory::MemoryDomainKey;
    use crate::models::ggml_asr_executor::{
        GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest,
    };
    use crate::models::native_execution_services::{
        ActivationReservationContext, install_activation_reservation_context,
    };

    let temp = tempfile::tempdir().unwrap();
    let loose = temp.path().join("model.oasr");
    write_fixture(&loose);
    let root = temp.path().join("store");
    let installed = admit_file(&loose, &root, |_| Ok(())).unwrap();
    let lease = open_declared_lease(&root, &installed.digest, installed.size_bytes).unwrap();
    let pack = PackVerifier.verify_admission_lease(&lease).unwrap();
    crate::test_process_env::with_test_process_env(
        [("OPENASR_MODELS_DIR", Some(root.into_os_string()))],
        || {
            let services = test_native_execution_services();
            let _services = install_native_execution_services(&services);
            let _cohort =
                install_activation_reservation_context(Some(ActivationReservationContext::mint()));
            let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
                Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
                AutoGpuPolicy::Never,
            );
            let request = GgmlAsrStreamingSessionRequest {
                execution_services: Arc::clone(&services),
                decoder_state: GgmlAsrDecoderState::NoPersistentState,
                verified_pack: pack.clone(),
                selected_family: builtin_adapter_descriptor(XASR_ZIPFORMER_GGML_ARCHITECTURE_ID),
                request_options: Default::default(),
                configured_diarize: false,
                backend_preference: GgmlAsrBackendPreference::CpuOnly,
                resolved_runtime,
                execution_lane: current_execution_lane_key(resolved_runtime.backend()),
                final_text_processor: None,
                session_context: crate::NativeAsrSessionContext::new("shared-cpu-model"),
                session_config: crate::NativeAsrStreamingSessionConfig::new().into(),
            };
            let executor = XasrZipformerGgmlExecutor::default();
            let usage = || {
                services
                    .memory_broker()
                    .usage(&MemoryDomainKey::SystemMemory)
                    .committed_bytes
            };
            let first = executor.start_streaming_session(&request).unwrap();
            let first_usage = usage();
            let second = executor.start_streaming_session(&request).unwrap();
            let increment = usage().saturating_sub(first_usage);
            let proof = pack.preflight();
            let model_quote = xasr_runtime_system_memory_quote(
                proof.metadata(),
                proof.tensor_index(),
                proof.runtime_source().content_id(),
                XasrHeadPlan::Host,
            )
            .unwrap();
            assert!(
                increment < model_quote.retained_bytes / 4,
                "second CPU stream retained {increment} bytes, model quote {}",
                model_quote.retained_bytes
            );
            drop((first, second));
        },
    );
}

#[test]
fn silent_stream_limit_does_not_block_cpu_file() {
    use crate::models::ggml_asr_executor::{
        GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest,
    };
    use crate::models::native_execution_services::{
        ActivationReservationContext, install_activation_reservation_context,
        install_resolved_execution_lane,
    };
    let temp = tempfile::tempdir().unwrap();
    let loose = temp.path().join("model.oasr");
    write_fixture(&loose);
    let root = temp.path().join("store");
    let installed = admit_file(&loose, &root, |_| Ok(())).unwrap();
    let lease = open_declared_lease(&root, &installed.digest, installed.size_bytes).unwrap();
    let pack = PackVerifier.verify_admission_lease(&lease).unwrap();
    crate::test_process_env::with_test_process_env(
        [("OPENASR_MODELS_DIR", Some(root.into_os_string()))],
        || {
            let services = test_native_execution_services();
            let _services = install_native_execution_services(&services);
            let _cohort =
                install_activation_reservation_context(Some(ActivationReservationContext::mint()));
            let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
                Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
                AutoGpuPolicy::Never,
            );
            let lane = current_execution_lane_key(resolved_runtime.backend());
            let family = builtin_adapter_descriptor(XASR_ZIPFORMER_GGML_ARCHITECTURE_ID);
            let request = GgmlAsrStreamingSessionRequest {
                execution_services: Arc::clone(&services),
                decoder_state: GgmlAsrDecoderState::NoPersistentState,
                verified_pack: pack.clone(),
                selected_family: family.clone(),
                request_options: Default::default(),
                configured_diarize: false,
                backend_preference: GgmlAsrBackendPreference::CpuOnly,
                resolved_runtime,
                execution_lane: lane.clone(),
                final_text_processor: None,
                session_context: crate::NativeAsrSessionContext::new("silent-limit"),
                session_config: crate::NativeAsrStreamingSessionConfig::new().into(),
            };
            let executor = XasrZipformerGgmlExecutor::default();
            let streams = (0..4)
                .map(|_| executor.start_streaming_session(&request).unwrap())
                .collect::<Vec<_>>();
            let control = Arc::new(crate::TranscriptionControl::new());
            let file = GgmlAsrExecutionViewRequest {
                execution_services: Arc::clone(&services),
                decoder_state: GgmlAsrDecoderState::NoPersistentState,
                verified_pack: pack.clone(),
                selected_family: family,
                prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(vec![0.0; 3200]),
                request_options: Default::default(),
                backend_preference: GgmlAsrBackendPreference::CpuOnly,
                resolved_runtime,
                execution_context: Arc::new(crate::RequestExecutionContext::new(
                    None,
                    Arc::clone(&control),
                )),
            };
            std::thread::scope(|scope| {
                let (tx, rx) = mpsc::channel();
                let executor = &executor;
                let services = &services;
                scope.spawn(move || {
                    let _services = install_native_execution_services(services);
                    let _lane = install_resolved_execution_lane(lane);
                    let _cohort = install_activation_reservation_context(Some(
                        ActivationReservationContext::files(1),
                    ));
                    let _threads = install_request_inference_threads_override(Some(1));
                    tx.send(executor.execute_view(&file)).unwrap();
                });
                let result = rx.recv_timeout(Duration::from_secs(15));
                if result.is_err() {
                    control.request_cancel();
                }
                drop(streams);
                result
                    .expect("silent streams blocked CPU file")
                    .expect("CPU file failed");
            });
        },
    );
}

#[cfg(unix)]
#[test]
fn replacing_a_sealed_object_rejects_the_old_generation_even_with_identical_bytes() {
    use std::fs;
    let temp = tempfile::tempdir().unwrap();
    let loose = temp.path().join("direct.oasr");
    write_fixture(&loose);
    let root = temp.path().join("store");
    let installed = admit_file(&loose, &root, |_| Ok(())).unwrap();
    let id = format!("sha256:{}", installed.digest);
    let held = crate::validate_ggml_runtime_source_path(&installed.object_path).unwrap();
    assert!(matches_sealed_generation(&root, &held, &id));
    fs::rename(&installed.object_path, temp.path().join("old.oasr")).unwrap();
    fs::copy(&loose, &installed.object_path).unwrap();
    crate::content_store::seal_object(&installed.object_path).unwrap();
    let current = crate::validate_ggml_runtime_source_path(&installed.object_path).unwrap();
    assert_eq!(
        held.freshly_hashed_content_id(),
        current.freshly_hashed_content_id()
    );
    assert!(matches_sealed_generation(&root, &current, &id));
    assert!(!matches_sealed_generation(&root, &held, &id));
}
