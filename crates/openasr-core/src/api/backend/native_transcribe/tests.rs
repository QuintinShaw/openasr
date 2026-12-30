use super::*;

// The inventory and selected-embedder gates read only native_transcribe.rs.
// Apply their exclusions to the out-of-line production modules as well.
#[test]
fn native_transcribe_modules_preserve_inventory_and_embedder_policies() {
    use syn::visit::{self, Visit};

    fn architecture(expr: &syn::Expr) -> bool {
        match expr {
            syn::Expr::Path(path) => path.path.is_ident("model_architecture"),
            syn::Expr::Field(field) => {
                matches!(&field.member, syn::Member::Named(name) if name == "model_architecture")
            }
            syn::Expr::MethodCall(call) => call.method == "model_architecture",
            _ => false,
        }
    }

    struct InventoryGate<'a>(&'a Path);
    impl<'ast> Visit<'ast> for InventoryGate<'_> {
        fn visit_path(&mut self, path: &'ast syn::Path) {
            for segment in &path.segments {
                let name = segment.ident.to_string();
                assert!(
                    !name.ends_with("_GGML_ARCHITECTURE_ID")
                        || name == "QWEN3_FORCED_ALIGNER_GGML_ARCHITECTURE_ID",
                    "{}: family override {name}",
                    self.0.display()
                );
            }
            visit::visit_path(self, path);
        }

        fn visit_expr_binary(&mut self, expr: &'ast syn::ExprBinary) {
            if matches!(expr.op, syn::BinOp::Eq(_) | syn::BinOp::Ne(_)) {
                for (subject, other) in [(&expr.left, &expr.right), (&expr.right, &expr.left)] {
                    if architecture(subject)
                        && let syn::Expr::Lit(value) = other.as_ref()
                    {
                        assert!(
                            !matches!(value.lit, syn::Lit::Str(_)),
                            "{}: literal family comparison",
                            self.0.display()
                        );
                    }
                }
            }
            visit::visit_expr_binary(self, expr);
        }

        fn visit_expr_match(&mut self, expr: &'ast syn::ExprMatch) {
            if architecture(&expr.expr) {
                for arm in &expr.arms {
                    let check = |pat: &syn::Pat| {
                        if let syn::Pat::Lit(value) = pat {
                            assert!(
                                !matches!(value.lit, syn::Lit::Str(_)),
                                "{}: literal family match",
                                self.0.display()
                            );
                        }
                    };
                    match &arm.pat {
                        syn::Pat::Or(or) => or.cases.iter().for_each(check),
                        pat => check(pat),
                    }
                }
            }
            visit::visit_expr_match(self, expr);
        }
    }

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/api/backend/native_transcribe");
    for entry in std::fs::read_dir(dir).expect("native transcription modules") {
        let path = entry.expect("module entry").path();
        if !path.ends_with("tests.rs") && path.extension().is_some_and(|ext| ext == "rs") {
            let source = std::fs::read_to_string(&path).expect("read production module");
            assert!(
                !source.contains("embedder_pack_installed()"),
                "{}: must honor selected embedder",
                path.display()
            );
            InventoryGate(&path)
                .visit_file(&syn::parse_file(&source).expect("parse production module"));
        }
    }
}

#[test]
fn truncated_slice_source_range_maps_packed_window_to_original_audio() {
    let timeline = TimelineMap::from_anchors(vec![
        crate::longform::TimelineAnchor {
            processed_seconds: 0.0,
            original_seconds: 10.0,
        },
        crate::longform::TimelineAnchor {
            processed_seconds: 1.0,
            original_seconds: 20.0,
        },
        crate::longform::TimelineAnchor {
            processed_seconds: 2.0,
            original_seconds: 40.0,
        },
    ]);
    let slice = crate::longform::AudioSlice {
        index: 7,
        kind: AudioSliceKind::Vad,
        start_sample: 16_000,
        end_sample: 32_000,
        content_start_sample: 16_000,
        content_end_sample: 32_000,
    };
    let range = source_audio_range_for_slice(&slice, &timeline);
    assert_eq!(range.start_seconds, 20.0);
    assert_eq!(range.end_seconds, 40.0);

    let truncation = DecodeTruncation {
        reason: crate::DecodeTruncationReason::BudgetExhausted,
        transcript_covers_up_to_seconds: None,
    };
    assert_eq!(
        format_truncated_slice_provenance(3, &truncation, range),
        "3@?:budget-exhausted:input=[20s,40s)"
    );
}

#[test]
fn forced_aligner_session_plan_matches_validated_provider_topologies() {
    assert_eq!(
        forced_aligner_session_plan(ExecutionPlacement::CpuOnly, ExecutionProvider::Cpu),
        Ok(ForcedAlignerSessionPlan::Uniform),
    );
    assert_eq!(
        forced_aligner_session_plan(ExecutionPlacement::FullDevice, ExecutionProvider::Metal),
        Ok(ForcedAlignerSessionPlan::Uniform),
    );
    for provider in [
        ExecutionProvider::Cuda,
        ExecutionProvider::Hip,
        ExecutionProvider::Vulkan,
    ] {
        assert_eq!(
            forced_aligner_session_plan(ExecutionPlacement::Hybrid, provider),
            Ok(ForcedAlignerSessionPlan::GpuAudioHybrid)
        );
    }
    for (placement, provider) in [
        (ExecutionPlacement::Hybrid, ExecutionProvider::Metal),
        (ExecutionPlacement::FullDevice, ExecutionProvider::Cuda),
        (ExecutionPlacement::FullDevice, ExecutionProvider::Vulkan),
        (ExecutionPlacement::FullDevice, ExecutionProvider::Hip),
    ] {
        assert!(
            forced_aligner_session_plan(placement, provider).is_err(),
            "provider {provider:?} must fail closed for {placement:?}",
        );
    }
}

#[test]
#[ignore = "host-local: needs the installed Qwen3-ForcedAligner q8 pack and an exact CUDA, HIP or Vulkan device"]
fn forced_aligner_exact_hybrid_q8_matches_cpu_on_jfk() {
    let raw = std::env::var("OPENASR_FORCED_ALIGNER_SMOKE_PROVIDER")
        .expect("OPENASR_FORCED_ALIGNER_SMOKE_PROVIDER must be cuda, hip or vulkan");
    let provider = match raw.to_ascii_lowercase().as_str() {
        "cuda" => ExecutionProvider::Cuda,
        "hip" => ExecutionProvider::Hip,
        "vulkan" => ExecutionProvider::Vulkan,
        _ => panic!("unsupported forced-aligner smoke provider {raw}"),
    };
    let exact_intent =
        asr_exact_smoke_intent(provider, std::env::var(ASR_EXACT_SMOKE_STABLE_ID_ENV).ok());
    let wav = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav");
    let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
        wav,
        "forced-aligner Exact Hybrid smoke",
        "forced-aligner Exact Hybrid smoke",
    )
    .expect("JFK fixture loads");
    let pcm = crate::PcmBuffer::from_vec(samples);
    let audio_seconds = pcm.len() as f32 / 16_000.0;
    let text = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
    let input = Transcription {
        text: text.to_string(),
        language: Some("English".to_string()),
        segments: vec![segment(0.0, audio_seconds, text)],
        ..Transcription::default()
    };
    let services = native_execution_services_for_test();
    let execution_context =
        crate::RequestExecutionContext::uncancellable("forced-aligner Exact Hybrid q8 smoke");
    let cpu = refine_transcription_word_timestamps_with_forced_aligner_policy(
        input.clone(),
        pcm.full_slice(),
        Some("English"),
        services.as_ref(),
        &ExecutionIntent::CpuOnly,
        &execution_context,
        None,
        crate::subtitle::ForcedAlignmentFailurePolicy::FailClosed,
    )
    .expect("CPU forced alignment");

    let telemetry = crate::GgmlExecutionTelemetryCollector::new();
    let _telemetry_guard = telemetry.install();
    let accelerated = refine_transcription_word_timestamps_with_forced_aligner_policy(
        input,
        pcm.full_slice(),
        Some("English"),
        services.as_ref(),
        &exact_intent,
        &execution_context,
        None,
        crate::subtitle::ForcedAlignmentFailurePolicy::FailClosed,
    )
    .expect("Exact Hybrid forced alignment");
    let observed = telemetry.snapshot();
    assert!(
        !observed.observed_compute_nodes_by_backend.is_empty(),
        "Exact Hybrid aligner must execute backend graph nodes"
    );
    let observed_target_gpu = observed
        .observed_compute_nodes_by_backend
        .iter()
        .filter(|(backend, _)| ExecutionProvider::from_backend_name(backend) == provider)
        .map(|(_, nodes)| nodes)
        .sum::<u64>();
    let observed_cpu = observed
        .observed_compute_nodes_by_backend
        .iter()
        .filter(|(backend, _)| backend.to_ascii_lowercase().contains("cpu"))
        .map(|(_, nodes)| nodes)
        .sum::<u64>();
    assert!(
        observed_target_gpu > 0 && observed_cpu > 0,
        "Exact {provider:?} Hybrid aligner must execute both its target GPU stage and CPU stages: {:?}",
        observed.observed_compute_nodes_by_backend,
    );
    assert!(
        observed
            .observed_compute_nodes_by_backend
            .keys()
            .all(|backend| {
                let observed_provider = ExecutionProvider::from_backend_name(backend);
                observed_provider == provider || observed_provider == ExecutionProvider::Cpu
            }),
        "Exact {provider:?} Hybrid aligner observed an unrelated backend: {:?}",
        observed.observed_compute_nodes_by_backend,
    );

    assert_eq!(cpu.segments.len(), accelerated.segments.len());
    let mut drift_ms = Vec::new();
    let mut output_bytes = Vec::new();
    for (cpu_segment, accelerated_segment) in cpu.segments.iter().zip(&accelerated.segments) {
        assert_eq!(cpu_segment.text, accelerated_segment.text);
        assert_eq!(cpu_segment.words.len(), accelerated_segment.words.len());
        for (cpu_word, accelerated_word) in cpu_segment.words.iter().zip(&accelerated_segment.words)
        {
            assert_eq!(cpu_word.word, accelerated_word.word);
            drift_ms.push(
                (f64::from(cpu_word.start) - f64::from(accelerated_word.start)).abs() * 1000.0,
            );
            drift_ms
                .push((f64::from(cpu_word.end) - f64::from(accelerated_word.end)).abs() * 1000.0);
            output_bytes.extend_from_slice(accelerated_word.word.as_bytes());
            output_bytes.push(0);
            output_bytes.extend_from_slice(&accelerated_word.start.to_le_bytes());
            output_bytes.extend_from_slice(&accelerated_word.end.to_le_bytes());
        }
    }
    assert!(!drift_ms.is_empty(), "forced aligner must emit word spans");
    drift_ms.sort_by(f64::total_cmp);
    let median_ms = drift_ms[drift_ms.len() / 2];
    let p95_ms = drift_ms[(drift_ms.len() - 1) * 95 / 100];
    let max_ms = drift_ms[drift_ms.len() - 1];
    let output_sha256 = crate::testing::benchmark_sha256_bytes([output_bytes]);
    eprintln!(
        "FORCED_ALIGNER_EXACT_HYBRID_Q8 provider={provider:?} words={} endpoints={} median_ms={median_ms:.3} p95_ms={p95_ms:.3} max_ms={max_ms:.3} output_sha256={output_sha256} observed_compute_nodes={:?}",
        drift_ms.len() / 2,
        drift_ms.len(),
        observed.observed_compute_nodes_by_backend,
    );
    assert!(median_ms < 80.0, "median drift {median_ms:.3}ms");
    assert!(p95_ms <= 160.0, "p95 drift {p95_ms:.3}ms");
    assert!(max_ms <= 320.0, "maximum drift {max_ms:.3}ms");
}

#[test]
fn multichunk_cpu_decoder_hint_is_auto_only() {
    let architecture = crate::arch::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID;
    assert!(should_prefer_cpu_decoder_for_multichunk_metal(
        architecture,
        &ExecutionIntent::Auto,
        2,
        GgmlCpuGraphBackend::Metal,
    ));
    assert!(!should_prefer_cpu_decoder_for_multichunk_metal(
        architecture,
        &ExecutionIntent::AcceleratedOnly,
        2,
        GgmlCpuGraphBackend::Metal,
    ));
    assert!(!should_prefer_cpu_decoder_for_multichunk_metal(
        architecture,
        &ExecutionIntent::ConstrainedAcceleratedOnly(AcceleratedDeviceConstraint::Provider(
            crate::device::execution_route::ExecutionProvider::Metal,
        ),),
        2,
        GgmlCpuGraphBackend::Metal,
    ));
}

#[test]
fn request_context_quant_prefers_model_ref_over_content_digest() {
    let object = Path::new(
        "/models/objects/sha256/0044546efb95d4d08e85f5574da2b042a5a4fb2490678c666b65404f1ac94c04/content",
    );
    assert_eq!(
        quant_tag_for_log("moss-transcribe-diarize:q4", object),
        "q4_k"
    );
    assert_eq!(
        quant_tag_for_log("moss-transcribe-diarize", object),
        "unknown"
    );
}

#[test]
fn request_context_quant_accepts_only_known_legacy_parent_tags() {
    assert_eq!(
        quant_tag_for_log(
            "moss-transcribe-diarize",
            Path::new("/models/moss-transcribe-diarize/q8_0/model.oasr")
        ),
        "q8_0"
    );
    assert_eq!(
        quant_tag_for_log(
            "moss-transcribe-diarize",
            Path::new("/arbitrary/not-a-quant/model.oasr")
        ),
        "unknown"
    );
}

#[test]
fn native_request_auto_honors_backend_environment_as_typed_intent() {
    assert_eq!(
        request_execution_intent_with_backend_env(None, Some("cpu")),
        ExecutionIntent::CpuOnly
    );
    assert_eq!(
        request_execution_intent_with_backend_env(
            Some(crate::ExecutionTarget::Auto),
            Some("metal")
        ),
        ExecutionIntent::ConstrainedAcceleratedOnly(AcceleratedDeviceConstraint::Provider(
            ExecutionProvider::Metal
        ))
    );
    assert_eq!(
        request_execution_intent_with_backend_env(None, Some("rocm")),
        ExecutionIntent::ConstrainedAcceleratedOnly(AcceleratedDeviceConstraint::Provider(
            ExecutionProvider::Hip
        ))
    );
    assert_eq!(
        request_execution_intent_with_backend_env(None, Some("gpu")),
        ExecutionIntent::AcceleratedOnly
    );
}

#[test]
fn native_request_explicit_target_preserves_product_constraint() {
    assert_eq!(
        request_execution_intent_with_backend_env(Some(crate::ExecutionTarget::Cpu), Some("cuda")),
        ExecutionIntent::CpuOnly
    );
    assert_eq!(
        request_execution_intent_with_backend_env(
            Some(crate::ExecutionTarget::Accelerated),
            Some("cpu")
        ),
        ExecutionIntent::AcceleratedOnly
    );
    assert_eq!(
        request_execution_intent_with_backend_env(
            Some(crate::ExecutionTarget::Accelerated),
            Some("vulkan")
        ),
        ExecutionIntent::ConstrainedAcceleratedOnly(AcceleratedDeviceConstraint::Provider(
            ExecutionProvider::Vulkan
        ))
    );
    assert_eq!(
        request_execution_intent_with_backend_env(
            Some(crate::ExecutionTarget::Device(
                "vulkan:amd-radeon-rx-7900-xtx".to_string()
            )),
            Some("cuda")
        ),
        ExecutionIntent::Exact(crate::ExactDeviceSelector::PublicId(
            "vulkan:amd-radeon-rx-7900-xtx".to_string()
        ))
    );
}

#[test]
fn native_request_unknown_or_missing_backend_environment_keeps_auto() {
    assert_eq!(
        request_execution_intent_with_backend_env(None, None),
        ExecutionIntent::Auto
    );
    assert_eq!(
        request_execution_intent_with_backend_env(None, Some("")),
        ExecutionIntent::Auto
    );
    assert_eq!(
        request_execution_intent_with_backend_env(None, Some("not-a-backend")),
        ExecutionIntent::Auto
    );
}

#[test]
fn canceled_longform_planning_maps_to_typed_backend_cancel() {
    let error = longform_planning_error_to_backend(LongFormSlicePlanningError::Planning(
        LongFormSliceError::Canceled,
    ));
    assert!(matches!(error, BackendError::TranscriptionCanceled));
}

#[test]
fn auxiliary_execution_policy_preserves_typed_longform_cancel() {
    let services = native_execution_services_for_test();
    let plan = resolve_longform_vad_execution_plan(services.as_ref(), &ExecutionIntent::Auto)
        .expect("Auto VAD plan");
    let error = run_auxiliary_stage_with_policy(
        services.as_ref(),
        &plan,
        "longform-vad",
        longform_vad_activation_quote_for_test(),
        |_| Err::<(), BackendError>(BackendError::TranscriptionCanceled),
    )
    .expect_err("canceled long-form VAD must fail the auxiliary stage");
    assert!(matches!(
        required_auxiliary_stage_error(error),
        BackendError::TranscriptionCanceled
    ));
}

#[test]
fn canceled_auxiliary_admission_never_executes_or_retries_vad() {
    use crate::device::execution_memory::{
        DeviceMemorySnapshot, DomainReservationRequest, MemoryDomainKey,
        MemoryObservationConfidence,
    };
    let services = native_execution_services_for_test();
    let plan =
        resolve_longform_vad_execution_plan(services.as_ref(), &ExecutionIntent::Auto).unwrap();
    let broker = services.memory_broker();
    let host = MemoryDomainKey::SystemMemory;
    let baseline = broker.usage(&host);
    let blocking = broker
        .try_reserve_batch(vec![DomainReservationRequest {
            domain: host.clone(),
            snapshot: DeviceMemorySnapshot {
                free_bytes: 1 << 32,
                total_bytes: 1 << 33,
                confidence: MemoryObservationConfidence::DeviceSnapshot,
            },
            peak_bytes: 4096,
            retained_bytes: 4096,
            observed_peak_bytes: None,
            requires_reconciliation: true,
            resource_id: "blocking".into(),
            cohort_id: None,
        }])
        .unwrap();
    let control = Arc::new(crate::TranscriptionControl::new());
    let _armed = control.arm_for_native_decode();
    control.request_cancel();
    let error = run_auxiliary_stage_with_policy::<()>(
        services.as_ref(),
        &plan,
        "longform-vad",
        longform_vad_activation_quote_for_test(),
        |_| panic!("must not enter a canceled VAD operation"),
    )
    .expect_err("canceled reservation");
    assert!(matches!(
        required_auxiliary_stage_error(error),
        BackendError::TranscriptionCanceled
    ));
    drop(blocking);
    assert_eq!(broker.usage(&host), baseline);
}

#[test]
fn run_auxiliary_stage_with_policy_installs_quote_and_does_not_capacity_exhaust() {
    let services = native_execution_services_for_test();
    let plan = resolve_longform_vad_execution_plan(services.as_ref(), &ExecutionIntent::Auto)
        .expect("Auto VAD plan");
    let installed = std::sync::atomic::AtomicBool::new(false);
    run_auxiliary_stage_with_policy(
        services.as_ref(),
        &plan,
        "longform-vad",
        longform_vad_activation_quote_for_test(),
        |_| {
            installed.store(
                crate::models::native_execution_services::current_candidate_activation_quote()
                    .is_some(),
                std::sync::atomic::Ordering::SeqCst,
            );
            Ok::<_, BackendError>(())
        },
    )
    .expect("shipped auxiliary stage must install its quote source");
    assert!(
        installed.load(std::sync::atomic::Ordering::SeqCst),
        "run_auxiliary_stage_with_policy must install CandidateActivationQuoteSource before the attempt"
    );
}

#[test]
fn voice_id_installs_nes_before_vad_materialize() {
    let source = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/api/backend/native_transcribe/decode.rs"),
    )
    .expect("read native_transcribe/decode.rs");
    let impl_body = source
        .split("fn run_native_transcription_impl(")
        .nth(1)
        .expect("run_native_transcription_impl")
        .split("\nfn ")
        .next()
        .expect("impl body");
    let install = impl_body
        .find("install_native_execution_services")
        .expect("Voice ID must install NES");
    let materialize = impl_body
        .find(".materialize(")
        .expect("external diarizer materialize");
    assert!(
        install < materialize,
        "Stream-VAD admission requires NES before ExternalDiarizer::materialize, got install@{install} materialize@{materialize}"
    );
}

#[test]
fn native_boundary_rejects_conflicting_speaker_modes_in_either_order() {
    let services = native_execution_services_for_test();
    let request = || TranscriptionRequest::new("unused.wav", "unused-model");
    for conflicting in [
        request().with_voice_id(true).with_anonymous_diarize(true),
        request().with_anonymous_diarize(true).with_voice_id(true),
    ] {
        assert!(matches!(
            run_native_transcription_fallible(conflicting, &services, None),
            Err(BackendError::NativeFailClosed { reason })
                if reason.contains("voice_id and anonymous_diarize")
        ));
    }
}

#[test]
fn native_boundary_rejects_speaker_embeddings_without_diarization() {
    let services = native_execution_services_for_test();
    let mut request = TranscriptionRequest::new("unused.wav", "unused-model");
    request.return_speaker_embeddings = true;
    assert!(matches!(
        run_native_transcription_fallible(request, &services, None),
        Err(BackendError::SpeakerEmbeddingsRequireDiarization)
    ));
}

#[test]
fn native_boundary_rejects_voice_id_before_any_realtime_model_load() {
    let services = native_execution_services_for_test();
    for source in [
        crate::RequestSource::CliLive,
        crate::RequestSource::ServerRealtime,
    ] {
        let mut request = TranscriptionRequest::new("unused.wav", "unused-model");
        request.voice_id = true;
        request.source = source;
        assert!(matches!(
            run_native_transcription_fallible(request, &services, None),
            Err(BackendError::VoiceIdUnsupportedForRealtime { request_source: label })
                if label == source.as_log_label()
        ));
    }

    let mut file_request = TranscriptionRequest::new("unused.wav", "unused-model");
    file_request.voice_id = true;
    file_request.source = crate::RequestSource::CliTranscribe;
    assert!(matches!(
        run_native_transcription_fallible(file_request, &services, None),
        Err(BackendError::NativeModelPackPathRequired)
    ));
}

#[test]
fn native_boundary_rejects_out_of_range_speaker_hints_before_model_resolution() {
    let services = native_execution_services_for_test();
    let max = crate::diarize::contract::MAX_DIARIZATION_SPEAKERS;
    for requested in [0, max + 1] {
        let mut request = TranscriptionRequest::new("unused.wav", "unused-model");
        request.diarize_speakers = Some(requested);
        let error = run_native_transcription_fallible(request, &services, None)
            .expect_err("an out-of-range hint must fail closed at the request boundary");
        assert!(matches!(
            &error,
            BackendError::NativeFailClosed { reason }
                if reason.contains(&format!("between 1 and {max}"))
                    && reason.contains(&format!("got {requested}"))
        ));
        assert_eq!(
            classify_backend_error_for_failure_log(&error),
            FailureCategory::Decode
        );
    }

    for requested in [1, max] {
        let mut request = TranscriptionRequest::new("unused.wav", "unused-model");
        request.voice_id = true;
        request.source = crate::RequestSource::CliTranscribe;
        request.diarize_speakers = Some(requested);
        assert!(matches!(
            run_native_transcription_fallible(request, &services, None),
            Err(BackendError::NativeModelPackPathRequired)
        ));
    }
}
use crate::GgmlAsrViewExecutor;
use crate::arch::DEFAULT_ENCODER_SAFE_CHUNK_SECONDS;
use std::sync::Mutex;

fn uncancellable_execution_context_for_test() -> Arc<crate::RequestExecutionContext> {
    Arc::new(crate::RequestExecutionContext::uncancellable(
        "test fixture",
    ))
}

fn native_execution_services_for_test() -> Arc<NativeExecutionServices> {
    crate::models::native_execution_services::test_native_execution_services()
}

fn longform_vad_activation_quote_for_test()
-> crate::models::native_execution_services::CandidateActivationQuoteSource {
    crate::models::native_execution_services::CandidateActivationQuoteSource::Declared(
        crate::diarize::vad::FireRedStreamVadModel::system_memory_quote()
            .expect("Stream-VAD declared resident quote"),
    )
}

fn auxiliary_stage_activation_quote_for_test(
    stage: &str,
) -> crate::models::native_execution_services::CandidateActivationQuoteSource {
    if stage == "longform-vad" {
        return longform_vad_activation_quote_for_test();
    }
    crate::models::native_execution_services::CandidateActivationQuoteSource::Declared(
        crate::models::system_memory_owner::SystemMemoryAllocationQuote::new(
            format!("aux.{stage}.test.declared-resident"),
            128 * 1024,
            96 * 1024,
        )
        .expect("test auxiliary declared resident"),
    )
}

const ASR_EXACT_SMOKE_PACK_ENV: &str = "OPENASR_ASR_SMOKE_PACK";
const ASR_EXACT_SMOKE_MODEL_ENV: &str = "OPENASR_ASR_SMOKE_MODEL";
const ASR_EXACT_SMOKE_PROVIDER_ENV: &str = "OPENASR_ASR_SMOKE_PROVIDER";
const ASR_EXACT_SMOKE_STABLE_ID_ENV: &str = "OPENASR_ASR_SMOKE_STABLE_ID";
const ASR_EXACT_SMOKE_FIXTURE_ENV: &str = "OPENASR_ASR_SMOKE_FIXTURE";
const ASR_EXACT_SMOKE_PRIVATE_ENV: &str = "OPENASR_ASR_SMOKE_PRIVATE";
const ASR_EXACT_SMOKE_AUDIO_PATH_ENV: &str = "OPENASR_ASR_SMOKE_AUDIO_PATH";
const ASR_EXACT_SMOKE_AUDIO_LABEL_ENV: &str = "OPENASR_ASR_SMOKE_AUDIO_LABEL";
const ASR_EXACT_SMOKE_AUDIO_SHA256_ENV: &str = "OPENASR_ASR_SMOKE_AUDIO_SHA256";
const ASR_EXACT_SMOKE_FRESH_MODE_ENV: &str = "OPENASR_ASR_SMOKE_FRESH_MODE";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AsrExactSmokeFreshMode {
    CpuOnly,
    ExactAccelerated,
}

fn asr_exact_smoke_fresh_mode(raw: &str) -> AsrExactSmokeFreshMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cpu" => AsrExactSmokeFreshMode::CpuOnly,
        "accelerated" => AsrExactSmokeFreshMode::ExactAccelerated,
        _ => panic!("OPENASR_ASR_SMOKE_FRESH_MODE must be cpu or accelerated"),
    }
}

fn render_safe_memory_bytes(value: crate::ggml_runtime::BackendMemoryBytes) -> String {
    match value {
        crate::ggml_runtime::BackendMemoryBytes::Known(bytes) => format!("known:{bytes}"),
        crate::ggml_runtime::BackendMemoryBytes::Unknown(reason) => {
            format!("unknown:{reason:?}")
        }
    }
}

fn emit_exact_smoke_safe_memory_receipts(
    observations: &[crate::models::native_execution_services::ExecutionBackendObservation],
) {
    for observation in observations {
        for receipt in &observation.memory_receipts {
            eprintln!(
                "ASR_EXACT_MEMORY_RECEIPT provider={} placement={:?} backend_kind={:?} lifecycle={:?} domain_kind={:?} heap_index={:?} device_used_bytes={} device_free_bytes={} backend_owned_live_bytes={} backend_owned_cached_bytes={} backend_owned_workspace_bytes={} backend_owned_observed_high_water_bytes={}",
                observation.actual_provider.as_str(),
                observation.placement,
                observation.backend_kind,
                receipt.lifecycle,
                receipt.domain_kind,
                receipt.heap_index,
                render_safe_memory_bytes(receipt.device_used_bytes),
                render_safe_memory_bytes(receipt.device_free_bytes),
                render_safe_memory_bytes(receipt.backend_owned_live_bytes),
                render_safe_memory_bytes(receipt.backend_owned_cached_bytes),
                render_safe_memory_bytes(receipt.backend_owned_workspace_bytes),
                render_safe_memory_bytes(receipt.backend_owned_observed_high_water_bytes),
            );
        }
    }
}

struct AsrExactSmokeAudio {
    label: &'static str,
    basename: &'static str,
    oracle_tier: &'static str,
    path: std::path::PathBuf,
    sha256: String,
    samples: Arc<Vec<f32>>,
    allow_matching_truncation: bool,
    longform_mode: LongFormMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AsrExactSmokeTextDriftBudget {
    max_segment_mismatches: usize,
    max_word_edits: usize,
}

fn required_asr_exact_smoke_env(name: &str) -> String {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| panic!("missing required host-local smoke environment variable {name}"))
}

fn asr_exact_smoke_fixture(raw: &str) -> (&'static str, std::path::PathBuf) {
    let fixture = raw.trim().to_ascii_lowercase();
    let (label, file) = match fixture.as_str() {
        "jfk" => ("jfk", "jfk.wav"),
        "jfk_repeated_15m" => ("jfk_repeated_15m", "jfk.wav"),
        "zh_sample" => ("zh_sample", "zh_sample.wav"),
        "en_zh_mixed" => ("en_zh_mixed", "en_zh_mixed.wav"),
        _ => panic!(
            "OPENASR_ASR_SMOKE_FIXTURE must be one of jfk, jfk_repeated_15m, zh_sample, en_zh_mixed"
        ),
    };
    (
        label,
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("fixtures")
            .join(file),
    )
}

fn private_asr_exact_smoke_audio_spec(
    raw: &str,
) -> (&'static str, &'static str, &'static str, bool) {
    match raw.trim().to_ascii_lowercase().as_str() {
        "sichuan_dialect_30s" => (
            "sichuan_dialect_30s",
            "sichuan_dialect_30s.wav",
            "stress_parity_only",
            false,
        ),
        "dolphin_sichuan_clip" => (
            "dolphin_sichuan_clip",
            "clip_sichuan.wav",
            "human_ground_truth_2_38s_only",
            false,
        ),
        "private_family_59s_normalized" => (
            "private_family_59s_normalized",
            "private_family_59s_16k_mono_f32.wav",
            "pinned_reference",
            false,
        ),
        "arabic_synthetic" => (
            "arabic_synthetic",
            "arabic_synthetic_16k_mono.wav",
            "routing_crash_parity_only",
            true,
        ),
        _ => panic!("OPENASR_ASR_SMOKE_AUDIO_LABEL is not an approved private-audio label"),
    }
}

fn parse_asr_exact_smoke_sha256(raw: &str) -> String {
    let normalized = raw.trim().to_ascii_lowercase();
    assert!(
        normalized.len() == 64 && normalized.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "OPENASR_ASR_SMOKE_AUDIO_SHA256 must be exactly 64 hexadecimal characters"
    );
    normalized
}

fn asr_exact_smoke_audio() -> AsrExactSmokeAudio {
    let private_path = std::env::var(ASR_EXACT_SMOKE_AUDIO_PATH_ENV)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());

    let (label, basename, oracle_tier, path, expected_sha256, allow_matching_truncation) =
        if let Some(private_path) = private_path {
            assert_eq!(
                std::env::var(ASR_EXACT_SMOKE_PRIVATE_ENV).ok().as_deref(),
                Some("1"),
                "private ASR smoke audio requires OPENASR_ASR_SMOKE_PRIVATE=1"
            );
            assert!(
                std::env::var(ASR_EXACT_SMOKE_FIXTURE_ENV)
                    .ok()
                    .is_none_or(|value| value.trim().is_empty()),
                "private ASR smoke audio cannot be combined with a public fixture"
            );
            let raw_label = required_asr_exact_smoke_env(ASR_EXACT_SMOKE_AUDIO_LABEL_ENV);
            let (label, basename, oracle_tier, allow_matching_truncation) =
                private_asr_exact_smoke_audio_spec(&raw_label);
            let path = std::path::PathBuf::from(private_path);
            assert!(
                path.is_absolute(),
                "private ASR smoke audio path must be absolute"
            );
            assert!(
                path.file_name()
                    .and_then(|value| value.to_str())
                    .is_some_and(|value| value.eq_ignore_ascii_case(basename)),
                "private ASR smoke audio basename does not match its approved label"
            );
            assert!(path.is_file(), "private ASR smoke audio is missing");
            let expected_sha256 = parse_asr_exact_smoke_sha256(&required_asr_exact_smoke_env(
                ASR_EXACT_SMOKE_AUDIO_SHA256_ENV,
            ));
            (
                label,
                basename,
                oracle_tier,
                path,
                Some(expected_sha256),
                allow_matching_truncation,
            )
        } else {
            assert!(
                std::env::var(ASR_EXACT_SMOKE_PRIVATE_ENV)
                    .ok()
                    .is_none_or(|value| value.trim().is_empty()),
                "OPENASR_ASR_SMOKE_PRIVATE requires a private audio path"
            );
            let (label, path) =
                asr_exact_smoke_fixture(&required_asr_exact_smoke_env(ASR_EXACT_SMOKE_FIXTURE_ENV));
            let basename = match label {
                "jfk" => "jfk.wav",
                "jfk_repeated_15m" => "jfk_repeated_15m.wav",
                "zh_sample" => "zh_sample.wav",
                "en_zh_mixed" => "en_zh_mixed.wav",
                _ => unreachable!("public fixture parser returned an unknown label"),
            };
            let oracle_tier = if label == "jfk_repeated_15m" {
                "public_fixture_longform_quality"
            } else {
                "public_fixture_parity"
            };
            (label, basename, oracle_tier, path, None, false)
        };

    let bytes = std::fs::read(&path)
        .unwrap_or_else(|_| panic!("ASR smoke audio could not be read after identity checks"));
    let source_sha256 = crate::testing::benchmark_sha256_bytes([bytes.as_slice()]);
    if let Some(expected_sha256) = expected_sha256 {
        assert_eq!(
            source_sha256, expected_sha256,
            "private ASR smoke audio SHA-256 does not match its declared identity"
        );
    }
    let mut samples =
        crate::api::audio_io::parse_wav_16khz_mono_f32(&bytes, "ASR Exact smoke audio")
            .unwrap_or_else(|_| panic!("ASR smoke audio is not a supported 16 kHz mono WAV"));
    let sha256 = if label == "jfk_repeated_15m" {
        samples = repeat_f32_samples_to_exact_len(&samples, 15 * 60 * 16_000);
        crate::testing::benchmark_sha256_f32(&samples)
    } else {
        source_sha256
    };
    AsrExactSmokeAudio {
        label,
        basename,
        oracle_tier,
        path,
        sha256,
        samples: Arc::new(samples),
        allow_matching_truncation,
        longform_mode: asr_exact_smoke_longform_mode(label),
    }
}

fn asr_exact_smoke_longform_mode(label: &str) -> LongFormMode {
    match label {
        // Keep the ASR Exact seam scoped to the main model. Stream-VAD has
        // its own CUDA/Vulkan 15-minute endurance gate and publishes a
        // separate placement contract; Fixed still exercises the complete
        // 30-second window/assembler/state lifecycle without conflating
        // auxiliary observations with this ASR-only evidence stream.
        "jfk_repeated_15m" => LongFormMode::Fixed,
        _ => LongFormMode::Off,
    }
}

fn asr_exact_smoke_text_drift_budget(
    label: &str,
    provider: ExecutionProvider,
) -> AsrExactSmokeTextDriftBudget {
    if label == "jfk_repeated_15m" {
        // Floating-point reductions may change a few greedy choices across 30
        // independently decoded windows. Keep this long-audio quality gate
        // much tighter than a conventional WER threshold while the short
        // fixtures continue to require byte-identical normalized text. The
        // bounds are provider-specific because the stable CUDA reduction
        // envelope is four edits while Vulkan remains at two.
        let max_edits = match provider {
            ExecutionProvider::Cuda => 4,
            ExecutionProvider::Vulkan => 2,
            _ => 0,
        };
        AsrExactSmokeTextDriftBudget {
            max_segment_mismatches: max_edits,
            max_word_edits: max_edits,
        }
    } else {
        AsrExactSmokeTextDriftBudget {
            max_segment_mismatches: 0,
            max_word_edits: 0,
        }
    }
}

fn repeat_f32_samples_to_exact_len(source: &[f32], target_len: usize) -> Vec<f32> {
    assert!(!source.is_empty(), "repeat source must not be empty");
    let mut output = Vec::with_capacity(target_len);
    while output.len() < target_len {
        let remaining = target_len - output.len();
        output.extend_from_slice(&source[..source.len().min(remaining)]);
    }
    output
}

#[test]
fn repeated_public_smoke_audio_has_exact_target_length_and_prefix() {
    let repeated = repeat_f32_samples_to_exact_len(&[1.0, 2.0, 3.0], 8);
    assert_eq!(repeated, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0]);
    assert_eq!(
        asr_exact_smoke_longform_mode("jfk_repeated_15m"),
        LongFormMode::Fixed
    );
    assert_eq!(asr_exact_smoke_longform_mode("jfk"), LongFormMode::Off);
    assert_eq!(
        asr_exact_smoke_text_drift_budget("jfk_repeated_15m", ExecutionProvider::Cuda),
        AsrExactSmokeTextDriftBudget {
            max_segment_mismatches: 4,
            max_word_edits: 4,
        }
    );
    assert_eq!(
        asr_exact_smoke_text_drift_budget("jfk_repeated_15m", ExecutionProvider::Vulkan),
        AsrExactSmokeTextDriftBudget {
            max_segment_mismatches: 2,
            max_word_edits: 2,
        }
    );
    assert_eq!(
        asr_exact_smoke_text_drift_budget("jfk", ExecutionProvider::Cuda),
        AsrExactSmokeTextDriftBudget {
            max_segment_mismatches: 0,
            max_word_edits: 0,
        }
    );
}

fn asr_exact_smoke_provider(raw: &str) -> ExecutionProvider {
    if raw.eq_ignore_ascii_case("cuda") {
        ExecutionProvider::Cuda
    } else if raw.eq_ignore_ascii_case("vulkan") {
        ExecutionProvider::Vulkan
    } else {
        panic!("OPENASR_ASR_SMOKE_PROVIDER must be cuda or vulkan")
    }
}

fn asr_exact_smoke_route(
    provider: ExecutionProvider,
    configured_stable_id: Option<String>,
) -> crate::ResolvedExecutionRoute {
    let inventory = enumerate_compute_devices_from_ggml(&crate::ggml_available_devices());
    let matching = inventory
        .iter()
        .filter(|device| device.provider == provider)
        .collect::<Vec<_>>();
    let stable_id = match configured_stable_id
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
    {
        Some(stable_id) => stable_id,
        None if matching.len() == 1 => matching[0].stable_id.clone(),
        None => panic!(
            "OPENASR_ASR_SMOKE_STABLE_ID is required unless exactly one requested provider device is visible"
        ),
    };
    matching
        .into_iter()
        .find(|device| device.stable_id == stable_id)
        .unwrap_or_else(|| panic!("configured Exact ASR smoke device is not visible"))
        .to_resolved_route()
}

fn asr_exact_smoke_intent(
    provider: ExecutionProvider,
    configured_stable_id: Option<String>,
) -> ExecutionIntent {
    let route = asr_exact_smoke_route(provider, configured_stable_id);
    ExecutionIntent::Exact(crate::ExactDeviceSelector::StableId {
        provider: Some(provider),
        stable_id: route.stable_id,
    })
}

fn assert_exact_stress_observations(
    observations: &[crate::models::native_execution_services::ExecutionBackendObservation],
    expected_route: &crate::ResolvedExecutionRoute,
) {
    assert!(
        !observations.is_empty(),
        "Exact stress request constructed no observed backend"
    );
    assert!(
        observations
            .iter()
            .all(|observation| observation.requested_route == *expected_route),
        "Exact stress request changed its requested route"
    );
    let placements = observations
        .iter()
        .map(|observation| observation.placement)
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(
        placements.len(),
        1,
        "Exact stress request published more than one committed placement"
    );
    assert!(
        observations.iter().any(|observation| {
            observation.backend_kind.is_gpu_class()
                && observation.actual_provider == expected_route.provider
                && observation.actual_stable_id == expected_route.stable_id
        }),
        "Exact stress request did not construct the requested accelerated device"
    );
    assert!(observations.iter().all(|observation| {
        if observation.backend_kind.is_gpu_class() {
            observation.actual_provider == expected_route.provider
                && observation.actual_stable_id == expected_route.stable_id
                && matches!(
                    observation.placement,
                    ExecutionPlacement::FullDevice | ExecutionPlacement::Hybrid
                )
                && (observation.placement != ExecutionPlacement::FullDevice
                    || !observation.use_scheduler)
        } else {
            observation.actual_provider == ExecutionProvider::Cpu
                && observation.placement == ExecutionPlacement::Hybrid
        }
    }));
}

fn asr_exact_stress_decode_is_in_progress(
    stage: TranscriptionStage,
    stage_fraction: Option<f32>,
) -> bool {
    stage == TranscriptionStage::Decode
        && stage_fraction.is_some_and(|fraction| fraction > 0.0 && fraction < 1.0)
}

fn asr_exact_smoke_request(
    fixture: &std::path::Path,
    model_ref: &str,
    pack: &std::path::Path,
    prepared_samples: Arc<Vec<f32>>,
    longform_mode: LongFormMode,
) -> TranscriptionRequest {
    TranscriptionRequest::new(fixture, model_ref)
        .with_model_pack_path(Some(pack.to_path_buf()))
        .with_prepared_samples(Some(prepared_samples))
        .with_punctuation(false)
        .with_word_timestamps(false)
        .with_word_timestamps_refine(false)
        .with_voice_id(false)
        .with_longform(Some(crate::LongFormOptions {
            mode: longform_mode,
            ..crate::LongFormOptions::default()
        }))
}

fn normalized_transcription_hash(transcription: &Transcription) -> String {
    crate::testing::benchmark_sha256_bytes([crate::normalize_text(&transcription.text).as_bytes()])
}

fn normalized_segment_hash(segment: &Segment) -> String {
    crate::testing::benchmark_sha256_bytes([crate::normalize_text(&segment.text).as_bytes()])
}

fn assert_exact_smoke_timestamps_are_valid(transcription: &Transcription, label: &str) {
    let mut previous_segment_start = 0.0_f32;
    let mut previous_segment_end = 0.0_f32;
    for (segment_index, segment) in transcription.segments.iter().enumerate() {
        assert!(
            segment.start.is_finite()
                && segment.end.is_finite()
                && segment.start >= 0.0
                && segment.end >= segment.start,
            "{label} segment {segment_index} has invalid timestamps"
        );
        assert!(
            segment.start >= previous_segment_start && segment.end >= previous_segment_end,
            "{label} segment {segment_index} timestamps are not monotonic"
        );
        previous_segment_start = segment.start;
        previous_segment_end = segment.end;

        let mut previous_word_start = segment.start;
        let mut previous_word_end = segment.start;
        for (word_index, word) in segment.words.iter().enumerate() {
            assert!(
                word.start.is_finite()
                    && word.end.is_finite()
                    && word.start >= 0.0
                    && word.end >= word.start,
                "{label} segment {segment_index} word {word_index} has invalid timestamps"
            );
            assert!(
                word.start >= previous_word_start && word.end >= previous_word_end,
                "{label} segment {segment_index} word {word_index} timestamps are not monotonic"
            );
            previous_word_start = word.start;
            previous_word_end = word.end;
        }
    }
}

fn assert_exact_smoke_structure_parity(
    cpu: &Transcription,
    accelerated: &Transcription,
    allow_matching_truncation: bool,
    timestamp_tolerance_seconds: f32,
) -> (usize, Option<usize>) {
    assert_eq!(
        cpu.segments.len(),
        accelerated.segments.len(),
        "CPU/accelerated segment count mismatch"
    );
    let mut segment_text_mismatches = 0usize;
    let mut first_segment_text_mismatch = None;
    for (segment_index, (cpu_segment, accelerated_segment)) in
        cpu.segments.iter().zip(&accelerated.segments).enumerate()
    {
        if normalized_segment_hash(cpu_segment) != normalized_segment_hash(accelerated_segment) {
            segment_text_mismatches += 1;
            first_segment_text_mismatch.get_or_insert(segment_index);
        }
        let start_delta = (cpu_segment.start - accelerated_segment.start).abs();
        let end_delta = (cpu_segment.end - accelerated_segment.end).abs();
        assert!(
            start_delta <= timestamp_tolerance_seconds && end_delta <= timestamp_tolerance_seconds,
            "CPU/accelerated segment timestamp mismatch at segment {segment_index}: \
             cpu_start={:.6} accelerated_start={:.6} start_delta={start_delta:.6} \
             cpu_end={:.6} accelerated_end={:.6} end_delta={end_delta:.6} tolerance={timestamp_tolerance_seconds:.6}",
            cpu_segment.start,
            accelerated_segment.start,
            cpu_segment.end,
            accelerated_segment.end,
        );
    }
    if allow_matching_truncation {
        assert_eq!(
            cpu.truncated_decodes.len(),
            accelerated.truncated_decodes.len(),
            "CPU/accelerated truncation count mismatch"
        );
        for (index, (cpu_truncation, accelerated_truncation)) in cpu
            .truncated_decodes
            .iter()
            .zip(&accelerated.truncated_decodes)
            .enumerate()
        {
            assert_eq!(
                cpu_truncation.slice_index, accelerated_truncation.slice_index,
                "CPU/accelerated truncation slice mismatch at index {index}"
            );
            assert_eq!(
                cpu_truncation.truncation.reason, accelerated_truncation.truncation.reason,
                "CPU/accelerated truncation reason mismatch at index {index}"
            );
            match (
                cpu_truncation.truncation.transcript_covers_up_to_seconds,
                accelerated_truncation
                    .truncation
                    .transcript_covers_up_to_seconds,
            ) {
                (None, None) => {}
                (Some(cpu_coverage), Some(accelerated_coverage)) => assert!(
                    cpu_coverage.is_finite()
                        && accelerated_coverage.is_finite()
                        && (cpu_coverage - accelerated_coverage).abs()
                            <= timestamp_tolerance_seconds,
                    "CPU/accelerated truncation coverage mismatch at index {index}"
                ),
                _ => {
                    panic!("CPU/accelerated truncation coverage presence mismatch at index {index}")
                }
            }
        }
    } else {
        assert!(
            cpu.truncated_decodes.is_empty() && accelerated.truncated_decodes.is_empty(),
            "ASR Exact smoke must not produce truncated decodes for this audio tier"
        );
    }
    (segment_text_mismatches, first_segment_text_mismatch)
}

fn exact_smoke_timestamp_tolerance_seconds(model_architecture: &str) -> f32 {
    if model_architecture == crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID {
        // MOSS emits centisecond timestamps as autoregressive text tokens.
        // Keep text and segment structure exact while allowing at most ten
        // centiseconds of backend-dependent anchor drift.
        0.100
    } else {
        0.050
    }
}

#[test]
fn exact_smoke_timestamp_tolerance_is_narrowly_moss_specific() {
    assert_eq!(
        exact_smoke_timestamp_tolerance_seconds(crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID),
        0.100
    );
    for architecture in [
        crate::arch::FUNASR_NANO_GGML_ARCHITECTURE_ID,
        crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
        "future-asr-family",
    ] {
        assert_eq!(exact_smoke_timestamp_tolerance_seconds(architecture), 0.050);
    }
}

/// Opt-in true-pack parity seam for every native ASR family. This test
/// accepts only a verified local pack plus either a committed public
/// fixture enum or a strictly allowlisted private WAV whose basename and
/// exact file SHA-256 are supplied separately. It never downloads or
/// serializes source text or absolute paths into test output.
/// Long-form and auxiliary-model placement belong to their own matrix so
/// this ASR-only seam never conflates their observations with a main
/// model's FullDevice contract.
#[test]
#[ignore = "host-local true-pack CPU/CUDA-or-Vulkan Exact smoke; requires explicit environment"]
fn asr_exact_pack_cpu_accelerated_smoke_and_parity() {
    let pack_path =
        std::path::PathBuf::from(required_asr_exact_smoke_env(ASR_EXACT_SMOKE_PACK_ENV));
    let model_ref = required_asr_exact_smoke_env(ASR_EXACT_SMOKE_MODEL_ENV);
    parse_model_ref(&model_ref).unwrap_or_else(|_| {
        panic!("OPENASR_ASR_SMOKE_MODEL must be a valid catalog model reference")
    });
    let provider =
        asr_exact_smoke_provider(&required_asr_exact_smoke_env(ASR_EXACT_SMOKE_PROVIDER_ENV));
    let configured_stable_id = std::env::var(ASR_EXACT_SMOKE_STABLE_ID_ENV).ok();
    let audio = asr_exact_smoke_audio();

    let verified_pack = Arc::new(
        PackVerifier
            .verify_candidate(PackCandidate::new(&pack_path))
            .unwrap_or_else(|_| panic!("OPENASR_ASR_SMOKE_PACK did not verify as an ASR pack")),
    );
    assert!(
        matches!(verified_pack.route(), PackRoute::Asr { .. }),
        "OPENASR_ASR_SMOKE_PACK must be an ASR pack"
    );
    let audio_seconds = audio.samples.len() as f64 / 16_000.0;

    let services = native_execution_services_for_test();
    let exact_intent = asr_exact_smoke_intent(provider, configured_stable_id);
    let selection_metadata = selection_metadata_from_gguf(&verified_pack.preflight().metadata);
    let selected_family =
        validate_runtime_source_and_select_adapter(&model_ref, &verified_pack, &selection_metadata)
            .unwrap_or_else(|_| {
                panic!("catalog model reference does not match the verified ASR pack")
            });
    let exact_plan =
        resolve_native_execution_plan(services.as_ref(), &selected_family, exact_intent.clone())
            .unwrap_or_else(|_| panic!("Exact accelerated plan could not be resolved"));
    let exact_candidates = exact_plan.candidates();
    assert!(
        !exact_candidates.is_empty(),
        "Exact execution must contain an accelerated candidate"
    );
    let expected_route = exact_candidates[0].device.route.clone();
    let declared_placements = exact_candidates
        .iter()
        .map(|candidate| candidate.placement)
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(expected_route.provider, provider);
    assert!(
        exact_candidates.iter().all(|candidate| {
            candidate.device.route == expected_route
                && matches!(
                    candidate.placement,
                    ExecutionPlacement::FullDevice | ExecutionPlacement::Hybrid
                )
        }),
        "Exact execution may try multiple placements, but must never change device or append CPU fallback"
    );

    let cpu_started = Instant::now();
    let cpu = run_native_transcription_with_verified_pack(
        asr_exact_smoke_request(
            &audio.path,
            &model_ref,
            &pack_path,
            Arc::clone(&audio.samples),
            audio.longform_mode,
        ),
        Arc::clone(&services),
        Some(ExecutionIntent::CpuOnly),
        Arc::clone(&verified_pack),
    )
    .unwrap_or_else(|_| panic!("CPU baseline failed"));
    let cpu_seconds = cpu_started.elapsed().as_secs_f64();

    let observations = crate::models::native_execution_services::ExecutionObservationSink::new();
    let accelerated_started = Instant::now();
    let accelerated = {
        let _observation_guard =
            crate::models::native_execution_services::install_execution_observation_sink(
                observations.clone(),
            );
        run_native_transcription_with_verified_pack(
            asr_exact_smoke_request(
                &audio.path,
                &model_ref,
                &pack_path,
                Arc::clone(&audio.samples),
                audio.longform_mode,
            ),
            Arc::clone(&services),
            Some(exact_intent),
            Arc::clone(&verified_pack),
        )
        .unwrap_or_else(|_| panic!("Exact accelerated transcription failed"))
    };
    let accelerated_seconds = accelerated_started.elapsed().as_secs_f64();

    assert!(
        !crate::normalize_text(&cpu.text).is_empty(),
        "CPU baseline produced an empty normalized transcript"
    );
    assert!(
        !crate::normalize_text(&accelerated.text).is_empty(),
        "Exact accelerated run produced an empty normalized transcript"
    );
    assert_exact_smoke_timestamps_are_valid(&cpu, "CPU baseline");
    assert_exact_smoke_timestamps_are_valid(&accelerated, "Exact accelerated");
    let (segment_text_mismatches, first_segment_text_mismatch) =
        assert_exact_smoke_structure_parity(
            &cpu,
            &accelerated,
            audio.allow_matching_truncation,
            exact_smoke_timestamp_tolerance_seconds(selected_family.model_architecture),
        );
    let cpu_hash = normalized_transcription_hash(&cpu);
    let accelerated_hash = normalized_transcription_hash(&accelerated);
    let text_drift_budget = asr_exact_smoke_text_drift_budget(audio.label, provider);
    let normalized_word_edits = crate::metrics::wer_counts(&accelerated.text, &cpu.text).errors;
    assert!(
        segment_text_mismatches <= text_drift_budget.max_segment_mismatches
            && normalized_word_edits <= text_drift_budget.max_word_edits,
        "CPU/accelerated normalized text drift exceeded the fixture budget: \
         segment_mismatches={segment_text_mismatches} segment_budget={} \
         word_edits={normalized_word_edits} word_budget={} \
         first_segment_mismatch={first_segment_text_mismatch:?}",
        text_drift_budget.max_segment_mismatches,
        text_drift_budget.max_word_edits,
    );
    if text_drift_budget.max_word_edits == 0 {
        assert_eq!(
            cpu_hash, accelerated_hash,
            "CPU/accelerated normalized text hash mismatch"
        );
    }
    let observations = observations.observations();
    assert!(
        !observations.is_empty(),
        "Exact accelerated execution must construct an observed backend"
    );
    assert!(observations.iter().all(|observation| {
        observation.requested_route == expected_route
            && declared_placements.contains(&observation.placement)
    }));
    let observed_placements = observations
        .iter()
        .map(|observation| observation.placement)
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(
        observed_placements.len(),
        1,
        "only the committed Exact candidate placement may publish observations"
    );
    let selected_placement = *observed_placements
        .iter()
        .next()
        .expect("non-empty observations yield one selected placement");
    let gpu_observations = observations
        .iter()
        .filter(|observation| observation.backend_kind.is_gpu_class())
        .collect::<Vec<_>>();
    assert!(
        !gpu_observations.is_empty(),
        "Exact FullDevice/Hybrid execution must construct at least one observed GPU backend"
    );
    assert!(gpu_observations.iter().all(|observation| {
        observation.actual_provider == expected_route.provider
            && observation.actual_stable_id == expected_route.stable_id
    }));
    if selected_placement == ExecutionPlacement::FullDevice {
        assert!(
            observations
                .iter()
                .all(|observation| observation.backend_kind.is_gpu_class()
                    && !observation.use_scheduler),
            "Exact FullDevice execution must construct only direct GPU runners"
        );
    }
    let peak_rss_bytes = crate::metrics::peak_rss_bytes().unwrap_or(0);
    eprintln!(
        "ASR_EXACT_SMOKE model={model_ref} audio_label={} audio_basename={} oracle_tier={} pack_content_id={} audio_sha256={} requested_provider={} requested_stable_id={} placement={:?} cpu_seconds={cpu_seconds:.6} cpu_rtf={:.6} accelerated_seconds={accelerated_seconds:.6} accelerated_rtf={:.6} peak_rss_bytes={peak_rss_bytes} cpu_segments={} accelerated_segments={} segment_text_mismatches={segment_text_mismatches} normalized_word_edits={normalized_word_edits} truncated_decodes={} normalized_text_sha256={accelerated_hash} observed_gpu_backends={}",
        audio.label,
        audio.basename,
        audio.oracle_tier,
        verified_pack.content_id(),
        audio.sha256,
        expected_route.provider.as_str(),
        expected_route.stable_id,
        selected_placement,
        cpu_seconds / audio_seconds.max(f64::MIN_POSITIVE),
        accelerated_seconds / audio_seconds.max(f64::MIN_POSITIVE),
        cpu.segments.len(),
        accelerated.segments.len(),
        accelerated.truncated_decodes.len(),
        gpu_observations.len(),
    );
}

/// Single-route memory receipt seam. Run this ignored test by exact name
/// in a newly spawned test process for each mode; unlike the parity seam
/// above it never initializes both CPU and an accelerator in one process.
/// Lines prefixed with `ASR_EXACT_MEMORY_RECEIPT` contain only typed
/// backend/device memory receipts and route-class facts. A private runner
/// must parse those lines in memory and persist only that allowlisted
/// projection; ordinary test/runtime diagnostics are not evidence-safe.
#[test]
#[ignore = "host-local fresh-process CPU-only or Exact accelerated ASR smoke"]
fn asr_exact_pack_fresh_single_route_memory_receipt() {
    let mode = asr_exact_smoke_fresh_mode(&required_asr_exact_smoke_env(
        ASR_EXACT_SMOKE_FRESH_MODE_ENV,
    ));
    let pack_path =
        std::path::PathBuf::from(required_asr_exact_smoke_env(ASR_EXACT_SMOKE_PACK_ENV));
    let model_ref = required_asr_exact_smoke_env(ASR_EXACT_SMOKE_MODEL_ENV);
    parse_model_ref(&model_ref).unwrap_or_else(|_| {
        panic!("OPENASR_ASR_SMOKE_MODEL must be a valid catalog model reference")
    });
    let audio = asr_exact_smoke_audio();
    let verified_pack = Arc::new(
        PackVerifier
            .verify_candidate(PackCandidate::new(&pack_path))
            .unwrap_or_else(|_| panic!("OPENASR_ASR_SMOKE_PACK did not verify as an ASR pack")),
    );
    assert!(matches!(verified_pack.route(), PackRoute::Asr { .. }));
    let intent = match mode {
        AsrExactSmokeFreshMode::CpuOnly => ExecutionIntent::CpuOnly,
        AsrExactSmokeFreshMode::ExactAccelerated => {
            let provider = asr_exact_smoke_provider(&required_asr_exact_smoke_env(
                ASR_EXACT_SMOKE_PROVIDER_ENV,
            ));
            asr_exact_smoke_intent(provider, std::env::var(ASR_EXACT_SMOKE_STABLE_ID_ENV).ok())
        }
    };
    let services = native_execution_services_for_test();
    let observations = crate::models::native_execution_services::ExecutionObservationSink::new();
    let transcription = {
        let _observation_guard =
            crate::models::native_execution_services::install_execution_observation_sink(
                observations.clone(),
            );
        run_native_transcription_with_verified_pack(
            asr_exact_smoke_request(
                &audio.path,
                &model_ref,
                &pack_path,
                Arc::clone(&audio.samples),
                audio.longform_mode,
            ),
            services,
            Some(intent),
            verified_pack,
        )
        .unwrap_or_else(|_| panic!("fresh single-route ASR transcription failed"))
    };
    assert!(
        !crate::normalize_text(&transcription.text).is_empty(),
        "fresh single-route ASR smoke produced an empty transcript"
    );
    let observations = observations.observations();
    assert!(
        !observations.is_empty(),
        "fresh single-route ASR smoke did not construct an observed backend"
    );
    assert!(
        observations
            .iter()
            .any(|observation| !observation.memory_receipts.is_empty()),
        "fresh single-route ASR smoke produced no typed memory receipt"
    );
    match mode {
        AsrExactSmokeFreshMode::CpuOnly => assert!(
            observations
                .iter()
                .all(|observation| observation.actual_provider == ExecutionProvider::Cpu)
        ),
        AsrExactSmokeFreshMode::ExactAccelerated => {
            let first = observations
                .first()
                .expect("accelerated memory receipt requires an observation");
            assert_eq!(
                first.placement,
                ExecutionPlacement::FullDevice,
                "accelerated memory receipt requires committed FullDevice placement"
            );
            assert!(matches!(
                first.actual_provider,
                ExecutionProvider::Cuda | ExecutionProvider::Vulkan
            ));
            assert!(
                observations.iter().all(|observation| {
                    observation.placement == ExecutionPlacement::FullDevice
                        && observation.backend_kind.is_gpu_class()
                        && !observation.use_scheduler
                        && observation.actual_provider == first.actual_provider
                        && observation.requested_route == first.requested_route
                }),
                "accelerated memory receipt must contain only one exact direct-GPU route"
            );
        }
    }
    emit_exact_smoke_safe_memory_receipts(&observations);
}

/// Fresh-process concurrency gate for one exact provider. Both requests
/// share the production execution services and verified pack, enter the
/// dispatcher together, and must retain independent outputs plus exact
/// aggregate route telemetry. A warmed actor may legitimately emit no new
/// backend-construction observation for one request.
#[test]
#[ignore = "host-local fresh-process two-request Exact accelerated ASR gate"]
fn asr_exact_pack_two_concurrent_requests_match() {
    let pack_path =
        std::path::PathBuf::from(required_asr_exact_smoke_env(ASR_EXACT_SMOKE_PACK_ENV));
    let model_ref = required_asr_exact_smoke_env(ASR_EXACT_SMOKE_MODEL_ENV);
    parse_model_ref(&model_ref)
        .unwrap_or_else(|_| panic!("OPENASR_ASR_SMOKE_MODEL must be a valid model reference"));
    let provider =
        asr_exact_smoke_provider(&required_asr_exact_smoke_env(ASR_EXACT_SMOKE_PROVIDER_ENV));
    let expected_route =
        asr_exact_smoke_route(provider, std::env::var(ASR_EXACT_SMOKE_STABLE_ID_ENV).ok());
    let intent = ExecutionIntent::Exact(crate::ExactDeviceSelector::StableId {
        provider: Some(provider),
        stable_id: expected_route.stable_id.clone(),
    });
    let audio = asr_exact_smoke_audio();
    let verified_pack = Arc::new(
        PackVerifier
            .verify_candidate(PackCandidate::new(&pack_path))
            .unwrap_or_else(|_| panic!("OPENASR_ASR_SMOKE_PACK did not verify as an ASR pack")),
    );
    let services = native_execution_services_for_test();
    let barrier = Arc::new(std::sync::Barrier::new(3));
    let (outcome_tx, outcome_rx) = std::sync::mpsc::sync_channel(2);
    let mut workers = Vec::with_capacity(2);
    for _ in 0..2 {
        let barrier = Arc::clone(&barrier);
        let outcome_tx = outcome_tx.clone();
        let services = Arc::clone(&services);
        let verified_pack = Arc::clone(&verified_pack);
        let intent = intent.clone();
        let pack_path = pack_path.clone();
        let model_ref = model_ref.clone();
        let audio_path = audio.path.clone();
        let samples = Arc::clone(&audio.samples);
        let longform_mode = audio.longform_mode;
        workers.push(std::thread::spawn(move || {
            let observations =
                crate::models::native_execution_services::ExecutionObservationSink::new();
            barrier.wait();
            let transcription =
                {
                    let _observation_guard = crate::models::native_execution_services::
                    install_execution_observation_sink(observations.clone());
                    run_native_transcription_with_verified_pack(
                        asr_exact_smoke_request(
                            &audio_path,
                            &model_ref,
                            &pack_path,
                            samples,
                            longform_mode,
                        ),
                        services,
                        Some(intent),
                        verified_pack,
                    )
                };
            let _ = outcome_tx.send((transcription, observations.observations()));
        }));
    }
    drop(outcome_tx);
    barrier.wait();
    let mut outcomes = (0..2)
        .map(|_| {
            let (result, observations) = outcome_rx
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("concurrent Exact ASR request must not hang");
            result
                .map(|transcription| (transcription, observations))
                .unwrap_or_else(|_| panic!("concurrent Exact ASR request failed"))
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker
            .join()
            .unwrap_or_else(|_| panic!("concurrent Exact ASR worker panicked"));
    }
    let (first, first_observations) = outcomes.remove(0);
    let (second, second_observations) = outcomes.remove(0);
    assert_eq!(
        normalized_transcription_hash(&first),
        normalized_transcription_hash(&second),
        "concurrent Exact requests produced different normalized text"
    );
    assert_exact_smoke_structure_parity(&first, &second, false, 0.05);
    let combined_observations = first_observations
        .iter()
        .chain(&second_observations)
        .cloned()
        .collect::<Vec<_>>();
    assert_exact_stress_observations(&combined_observations, &expected_route);
    eprintln!(
        "ASR_EXACT_STRESS mode=concurrent model={model_ref} provider={} status=pass requests=2 normalized_text_sha256={}",
        provider.as_str(),
        normalized_transcription_hash(&first),
    );
}

/// Mid-decode cancellation and same-services recovery gate. A canceled
/// request must return the typed terminal error promptly; the next exact
/// request must rebuild/reuse only healthy state and complete normally.
#[test]
#[ignore = "host-local fresh-process mid-decode cancel/recovery Exact accelerated ASR gate"]
fn asr_exact_pack_mid_decode_cancel_then_recovers() {
    let pack_path =
        std::path::PathBuf::from(required_asr_exact_smoke_env(ASR_EXACT_SMOKE_PACK_ENV));
    let model_ref = required_asr_exact_smoke_env(ASR_EXACT_SMOKE_MODEL_ENV);
    parse_model_ref(&model_ref)
        .unwrap_or_else(|_| panic!("OPENASR_ASR_SMOKE_MODEL must be a valid model reference"));
    let provider =
        asr_exact_smoke_provider(&required_asr_exact_smoke_env(ASR_EXACT_SMOKE_PROVIDER_ENV));
    let expected_route =
        asr_exact_smoke_route(provider, std::env::var(ASR_EXACT_SMOKE_STABLE_ID_ENV).ok());
    let intent = ExecutionIntent::Exact(crate::ExactDeviceSelector::StableId {
        provider: Some(provider),
        stable_id: expected_route.stable_id.clone(),
    });
    let audio = asr_exact_smoke_audio();
    let verified_pack = Arc::new(
        PackVerifier
            .verify_candidate(PackCandidate::new(&pack_path))
            .unwrap_or_else(|_| panic!("OPENASR_ASR_SMOKE_PACK did not verify as an ASR pack")),
    );
    let services = native_execution_services_for_test();
    let control = Arc::new(crate::api::backend::TranscriptionControl::new());
    let request_id = "exact-stress-cancel";
    let execution_context = Arc::new(crate::RequestExecutionContext::new(
        Some(request_id.to_string()),
        Arc::clone(&control),
    ));
    let (result_tx, result_rx) = std::sync::mpsc::sync_channel(1);
    let worker = {
        let services = Arc::clone(&services);
        let verified_pack = Arc::clone(&verified_pack);
        let intent = intent.clone();
        let request = asr_exact_smoke_request(
            &audio.path,
            &model_ref,
            &pack_path,
            Arc::clone(&audio.samples),
            audio.longform_mode,
        )
        .with_execution_context(execution_context);
        std::thread::spawn(move || {
            let observations =
                crate::models::native_execution_services::ExecutionObservationSink::new();
            let result =
                {
                    let _observation_guard = crate::models::native_execution_services::
                    install_execution_observation_sink(observations.clone());
                    run_native_transcription_with_verified_pack(
                        request,
                        services,
                        Some(intent),
                        verified_pack,
                    )
                };
            let _ = result_tx.send((result, observations.observations()));
        })
    };
    let decode_ready_deadline = Instant::now() + std::time::Duration::from_secs(60);
    loop {
        if native_transcription_progress_for_id(request_id).is_some_and(|progress| {
            asr_exact_stress_decode_is_in_progress(progress.stage, progress.stage_fraction)
        }) {
            break;
        }
        match result_rx.try_recv() {
            Ok(_) => {
                worker
                    .join()
                    .unwrap_or_else(|_| panic!("mid-decode Exact worker panicked"));
                panic!("Exact request completed before publishing real decode work");
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                worker
                    .join()
                    .unwrap_or_else(|_| panic!("mid-decode Exact worker panicked"));
                panic!("mid-decode Exact worker disconnected before publishing progress");
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
        assert!(
            Instant::now() < decode_ready_deadline,
            "Exact request did not publish real decode work before cancellation timeout"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    control.request_cancel();
    let (canceled, canceled_observations) = result_rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("mid-decode Exact cancellation must not hang");
    worker
        .join()
        .unwrap_or_else(|_| panic!("mid-decode Exact worker panicked"));
    let canceled = canceled.expect_err("mid-decode Exact cancellation must fail closed");
    assert!(
        matches!(canceled, BackendError::TranscriptionCanceled),
        "mid-decode Exact cancellation must remain typed"
    );
    // A canceled execution candidate intentionally does not commit its
    // observation journal. If an earlier stage did commit observations,
    // they must still prove the exact route; an empty journal is the
    // expected fail-closed outcome for a cancellation inside the main
    // candidate.
    if !canceled_observations.is_empty() {
        assert_exact_stress_observations(&canceled_observations, &expected_route);
    }

    let recovered_observations =
        crate::models::native_execution_services::ExecutionObservationSink::new();
    let recovered = {
        let _observation_guard =
            crate::models::native_execution_services::install_execution_observation_sink(
                recovered_observations.clone(),
            );
        run_native_transcription_with_verified_pack(
            asr_exact_smoke_request(
                &audio.path,
                &model_ref,
                &pack_path,
                Arc::clone(&audio.samples),
                audio.longform_mode,
            ),
            services,
            Some(intent),
            verified_pack,
        )
        .unwrap_or_else(|_| panic!("Exact ASR request did not recover after cancellation"))
    };
    assert!(
        !crate::normalize_text(&recovered.text).is_empty(),
        "recovered Exact ASR request produced empty text"
    );
    assert_exact_stress_observations(&recovered_observations.observations(), &expected_route);
    eprintln!(
        "ASR_EXACT_STRESS mode=cancel-recover model={model_ref} provider={} status=pass normalized_text_sha256={}",
        provider.as_str(),
        normalized_transcription_hash(&recovered),
    );
}

#[test]
fn exact_stress_decode_readiness_requires_strictly_in_progress_fraction() {
    assert!(!asr_exact_stress_decode_is_in_progress(
        TranscriptionStage::Decode,
        None,
    ));
    assert!(!asr_exact_stress_decode_is_in_progress(
        TranscriptionStage::Decode,
        Some(0.0),
    ));
    assert!(asr_exact_stress_decode_is_in_progress(
        TranscriptionStage::Decode,
        Some(0.5),
    ));
    assert!(!asr_exact_stress_decode_is_in_progress(
        TranscriptionStage::Decode,
        Some(1.0),
    ));
    assert!(!asr_exact_stress_decode_is_in_progress(
        TranscriptionStage::Decode,
        Some(f32::NAN),
    ));
    assert!(!asr_exact_stress_decode_is_in_progress(
        TranscriptionStage::Project,
        Some(0.5),
    ));
}

#[test]
fn private_asr_exact_smoke_audio_specs_are_safe_and_unique() {
    let labels = [
        "sichuan_dialect_30s",
        "dolphin_sichuan_clip",
        "private_family_59s_normalized",
        "arabic_synthetic",
    ];
    let mut basenames = std::collections::HashSet::new();
    for label in labels {
        let (canonical_label, basename, oracle_tier, _) = private_asr_exact_smoke_audio_spec(label);
        assert_eq!(canonical_label, label);
        assert!(!basename.is_empty());
        assert!(!basename.contains(['/', '\\']));
        assert!(!oracle_tier.is_empty());
        assert!(basenames.insert(basename));
    }
}

#[test]
fn private_asr_exact_smoke_sha256_parser_is_canonical() {
    assert_eq!(
        parse_asr_exact_smoke_sha256(
            "ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
        ),
        "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
    );
}

#[test]
fn nemotron_requires_external_automatic_detection() {
    assert!(validate_nemotron_plan(SpeakerPlan::Off, None, "moss").is_ok());
    assert!(validate_nemotron_plan(SpeakerPlan::InDecoder, None, "moss").is_err());
    assert!(validate_nemotron_plan(SpeakerPlan::External, None, "whisper").is_ok());
    for count in [0, 1, 8, 9] {
        assert!(validate_nemotron_plan(SpeakerPlan::External, Some(count), "whisper").is_err());
    }
}

#[test]
fn only_anonymous_sortformer_avoids_the_external_embedder() {
    assert!(!SpeakerPlan::External.needs_embedder(true, false, false));
    assert!(SpeakerPlan::External.needs_embedder(true, true, false));
    assert!(SpeakerPlan::External.needs_embedder(true, false, true));
    assert!(SpeakerPlan::External.needs_embedder(false, false, false));
    assert!(!SpeakerPlan::Off.needs_embedder(true, true, true));
}

/// The full user-intent x family-capability matrix, pinned because every
/// downstream decision (which source runs, whether an embedder is
/// required, whether the decoder is asked for speaker structure, whether
/// word anchors are forced on) reads this one value. The load-bearing rows
/// are the two `Off` ones: Voice ID off means no speaker structure even for
/// a family whose decode always writes some.
#[test]
fn speaker_plan_picks_exactly_one_source_per_request() {
    use SpeakerSegmentationSource::{External, InDecoder};

    assert_eq!(SpeakerPlan::resolve(false, InDecoder), SpeakerPlan::Off);
    assert_eq!(SpeakerPlan::resolve(false, External), SpeakerPlan::Off);
    assert_eq!(
        SpeakerPlan::resolve(true, InDecoder),
        SpeakerPlan::InDecoder
    );
    assert_eq!(SpeakerPlan::resolve(true, External), SpeakerPlan::External);
}

#[test]
fn return_speaker_embeddings_fail_closed_for_off_and_in_decoder_plans() {
    assert!(matches!(
        reject_return_speaker_embeddings_for_plan(false, SpeakerPlan::Off, "unused"),
        Ok(())
    ));
    assert!(matches!(
        reject_return_speaker_embeddings_for_plan(true, SpeakerPlan::Off, "unused"),
        Err(BackendError::SpeakerEmbeddingsRequireDiarization)
    ));
    assert!(matches!(
        reject_return_speaker_embeddings_for_plan(
            true,
            SpeakerPlan::InDecoder,
            "moss-transcribe-diarize"
        ),
        Err(BackendError::RequestOptionUnsupportedByModel {
            option: "return_speaker_embeddings",
            adapter: "moss-transcribe-diarize",
            ..
        })
    ));
    assert!(matches!(
        reject_return_speaker_embeddings_for_plan(true, SpeakerPlan::External, "whisper"),
        Ok(())
    ));
}

struct UnitCentroidEmbedder;

impl crate::diarize::embed::SpeakerEmbedder for UnitCentroidEmbedder {
    fn embed(
        &self,
        _samples: &[f32],
        _sample_rate_hz: u32,
    ) -> Result<crate::diarize::contract::SpeakerEmbedding, crate::diarize::embed::EmbedError> {
        Ok(crate::diarize::contract::SpeakerEmbedding::l2_normalized(
            vec![1.0, 0.0],
        ))
    }

    fn embedding_dim(&self) -> usize {
        2
    }

    fn identity(&self) -> Option<crate::diarize::embed::SpeakerEmbedderIdentity> {
        Some(
            crate::diarize::embed::SpeakerEmbedderIdentity::unlabeled_fixture(
                crate::diarize::embed::SpeakerEmbedderFamily::ReDimNet2,
                2,
                "sha256:test-pack",
            ),
        )
    }
}

fn mock_centroid_timeline() -> crate::diarize::contract::SpeakerTimeline {
    crate::diarize::contract::SpeakerTimeline {
        turns: Vec::new(),
        centroids: vec![(
            crate::diarize::contract::SpeakerId(0),
            crate::diarize::contract::SpeakerEmbedding(vec![1.0, 0.0]),
        )],
    }
}

fn verbose_json_omits_embedding_keys(payload: Option<SpeakerEmbeddingPayload>) -> bool {
    let transcription = Transcription {
        text: "hello".to_string(),
        speaker_embeddings: payload,
        ..Default::default()
    };
    let rendered = crate::render_transcription(&transcription, crate::ResponseFormat::VerboseJson)
        .expect("verbose_json should render");
    let parsed: serde_json::Value = serde_json::from_str(&rendered).expect("json");
    parsed.get("speaker_embeddings").is_none() && parsed.get("speaker_embedding_space").is_none()
}

#[test]
fn best_effort_speaker_embeddings_report_partial_and_empty_exports() {
    use crate::diarize::contract::{SpeakerId, SpeakerTurn, TimeRange};
    let mut timeline = mock_centroid_timeline();
    timeline.turns = (0..2)
        .map(|i| SpeakerTurn {
            range: TimeRange::new(i as f64, i as f64 + 0.3),
            speaker: SpeakerId(i),
            overlap: false,
        })
        .collect();
    let export = |timeline: &_, policy| {
        speaker_embeddings_payload(
            Some(policy),
            SpeakerPlan::External,
            timeline,
            Some(&UnitCentroidEmbedder),
        )
    };
    assert!(export(&timeline, SpeakerEmbeddingPolicy::Strict).is_err());
    for count in [1, 0] {
        timeline.centroids.truncate(count);
        let transcript = Transcription {
            text: "keep me".into(),
            speaker_embeddings: export(&timeline, SpeakerEmbeddingPolicy::BestEffort).unwrap(),
            ..Default::default()
        };
        let render = |format| {
            serde_json::from_str::<serde_json::Value>(
                &crate::render_transcription(&transcript, format).unwrap(),
            )
            .unwrap()
        };
        let json = render(crate::ResponseFormat::VerboseJson);
        assert_eq!(json["text"], "keep me");
        assert_eq!(json["speaker_embeddings"].as_object().unwrap().len(), count);
        assert_eq!(
            json["speaker_embeddings_omitted"]
                .as_object()
                .unwrap()
                .len(),
            2 - count
        );
        assert_eq!(
            json["speaker_embeddings_omitted"]["SPEAKER_01"],
            "insufficient_clean_speech"
        );
        assert!(
            render(crate::ResponseFormat::Json)
                .get("speaker_embeddings_omitted")
                .is_none()
        );
    }
    let mut invalid = mock_centroid_timeline();
    invalid.centroids[0].1.0[0] = f32::NAN;
    assert!(export(&invalid, SpeakerEmbeddingPolicy::BestEffort).is_err());
}

#[test]
fn native_success_path_omits_speaker_embedding_keys_without_opt_in() {
    let timeline = mock_centroid_timeline();
    let embedder = UnitCentroidEmbedder;
    let omitted =
        speaker_embeddings_payload(None, SpeakerPlan::External, &timeline, Some(&embedder))
            .expect("diarize without embeddings opt-in is success");
    assert!(
        omitted.is_none(),
        "external diarize must not copy centroids unless return_speaker_embeddings is set"
    );
    assert!(
        verbose_json_omits_embedding_keys(omitted),
        "default native success path must omit speaker_embeddings and speaker_embedding_space"
    );
    assert!(
        speaker_embeddings_payload(
            Some(SpeakerEmbeddingPolicy::Strict),
            SpeakerPlan::Off,
            &timeline,
            Some(&embedder)
        )
        .expect("off plan skips copy")
        .is_none()
    );
    assert!(
        speaker_embeddings_payload(
            Some(SpeakerEmbeddingPolicy::Strict),
            SpeakerPlan::InDecoder,
            &timeline,
            Some(&embedder)
        )
        .expect("in-decoder plan skips copy")
        .is_none()
    );
    let copied = speaker_embeddings_payload(
        Some(SpeakerEmbeddingPolicy::Strict),
        SpeakerPlan::External,
        &timeline,
        Some(&embedder),
    )
    .expect("opt-in external copy")
    .expect("centroids present");
    assert_eq!(copied.vectors["SPEAKER_00"], vec![1.0, 0.0]);
    assert!(!verbose_json_omits_embedding_keys(Some(copied)));
}

#[test]
fn native_asr_voice_id_and_forced_align_views_share_one_pcm_backing() {
    let prepared = PcmBuffer::from_vec((0..64).map(|sample| sample as f32).collect());
    let identity = prepared.backing_identity();

    assert!(voice_id_audio_view(&prepared, SpeakerPlan::Off).is_none());
    for plan in [SpeakerPlan::InDecoder, SpeakerPlan::External] {
        let voice_id = voice_id_audio_view(&prepared, plan)
            .expect("enabled Voice ID must borrow normalized PCM");
        assert_eq!(voice_id.backing_identity(), identity);
        assert_eq!(voice_id.as_ptr(), prepared.as_ptr());
    }

    assert!(forced_aligner_audio_view(&prepared, false).is_none());
    let align = forced_aligner_audio_view(&prepared, true)
        .expect("enabled forced aligner must borrow normalized PCM");
    let dispatch = GgmlAsrPreparedAudioView::mono_16khz_shared(prepared.slice(8..24));
    let align_request = GgmlAsrPreparedAudioView::mono_16khz_shared(align);
    assert_eq!(dispatch.samples_f32.backing_identity(), identity);
    assert_eq!(align_request.samples_f32.backing_identity(), identity);
    assert_eq!(
        dispatch.samples_f32.as_ptr(),
        prepared.as_ptr().wrapping_add(8)
    );
    assert_eq!(align_request.samples_f32.as_ptr(), prepared.as_ptr());
}

#[test]
fn resolving_an_already_shared_pcm_buffer_never_copies_the_recording() {
    let prepared = Arc::new(vec![0.25; 16_000]);
    let retained_by_preparer = Arc::clone(&prepared);
    let identity = Arc::as_ptr(&prepared) as usize;
    let samples_ptr = prepared.as_ptr();

    let resolved =
        resolve_prepared_audio_samples(Path::new("must-not-be-read.wav"), Some(prepared))
            .expect("in-memory PCM bypasses the path");

    assert_eq!(resolved.backing_identity(), identity);
    assert_eq!(
        resolved.backing_identity(),
        Arc::as_ptr(&retained_by_preparer) as usize
    );
    assert_eq!(resolved.as_ptr(), samples_ptr);
}

/// End of the chain for a moss-shaped decode: the family descriptor picks
/// the source, the plan turns the Voice ID switch into a decision, and the
/// family's own normalizer honors it. With Voice ID off the transcript
/// carries no trace of the markers the fixed decode prompt makes the model
/// write; with it on, the same decode yields recording-local turns at the
/// shared boundary. Uses the real reference-decode shape pinned by this
/// family's golden fixtures, so a change to either the descriptor or the
/// normalizer breaks it.
#[test]
fn a_moss_shaped_decode_honors_the_voice_id_switch_end_to_end() {
    use crate::models::moss_transcribe_diarize::speaker_segments::{
        MossTdDecodeExtent, normalize_moss_td_decode,
    };

    let descriptor = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID)
        .expect("moss-transcribe-diarize is a builtin architecture");
    assert_eq!(
        descriptor.execution_contract.speaker_segmentation,
        SpeakerSegmentationSource::InDecoder
    );
    let decoded = concat!(
        "[0.28][S01] And so, my fellow Americans,[2.32][3.22][S02] ask not what your ",
        "country can do for you,[7.71][8.12][S01] ask what you can do for your country.[10.59]",
    );

    let off = SpeakerPlan::resolve(false, descriptor.execution_contract.speaker_segmentation);
    assert_eq!(off, SpeakerPlan::Off);
    let normalized = normalize_moss_td_decode(
        decoded,
        MossTdDecodeExtent::complete(10.59),
        off == SpeakerPlan::InDecoder,
    );
    assert!(
        !normalized.text.contains('['),
        "Voice ID off must not leak markup: {:?}",
        normalized.text
    );
    assert_eq!(
        normalized.text,
        "And so, my fellow Americans, ask not what your country can do for you, \
         ask what you can do for your country."
    );
    for segment in &normalized.segments {
        assert!(!segment.text.contains("[S"));
        assert!(segment.speaker.is_none());
        assert!(segment.speaker_label.is_none());
    }

    let on = SpeakerPlan::resolve(true, descriptor.execution_contract.speaker_segmentation);
    assert_eq!(on, SpeakerPlan::InDecoder);
    let normalized = normalize_moss_td_decode(
        decoded,
        MossTdDecodeExtent::complete(10.59),
        on == SpeakerPlan::InDecoder,
    );
    assert!(!normalized.text.contains('['));
    let labels: Vec<_> = normalized
        .segments
        .iter()
        .map(|segment| segment.speaker_label.as_deref())
        .collect();
    assert_eq!(
        labels,
        vec![Some("SPEAKER_01"), Some("SPEAKER_02"), Some("SPEAKER_01")]
    );
    // Recording-local labels only: nothing here is a person yet. Naming
    // them is the separate identity stage, and it needs embeddings.
    for segment in &normalized.segments {
        assert!(segment.speaker_person_id.is_none());
    }
}

#[test]
fn family_auto_gpu_policy_lookup_matches_measured_metal_gates() {
    use crate::ggml_runtime::AutoGpuPolicy;

    // Regression pin: dolphin lets Auto pick any GPU-class backend
    // (it flipped from CPU-pinned once its encoder weight-placement fix
    // let Metal truly offload and beat CPU end-to-end). xasr-zipformer and
    // moonshine are `ExceptMetal`: Auto still prefers the generic GPU lane
    // but falls back to CPU on Apple Silicon Metal for their dispatch-bound
    // graph shapes. Qwen stays explicitly `AllBackends`; a family-specific
    // platform gate must not spread to a neighboring architecture.
    assert_eq!(
        crate::arch::family_auto_gpu_policy_for_model_architecture(
            crate::arch::XASR_ZIPFORMER_GGML_ARCHITECTURE_ID
        ),
        AutoGpuPolicy::ExceptMetal
    );
    assert_eq!(
        crate::arch::family_auto_gpu_policy_for_model_architecture(
            crate::arch::DOLPHIN_GGML_ARCHITECTURE_ID
        ),
        AutoGpuPolicy::AllBackends
    );
    assert_eq!(
        crate::arch::family_auto_gpu_policy_for_model_architecture(
            crate::arch::MOONSHINE_GGML_ARCHITECTURE_ID
        ),
        AutoGpuPolicy::ExceptMetal
    );
    assert_eq!(
        crate::arch::family_auto_gpu_policy_for_model_architecture(
            crate::arch::QWEN3_ASR_GGML_ARCHITECTURE_ID
        ),
        AutoGpuPolicy::AllBackends
    );
    // An unrecognized architecture defaults to the majority behavior
    // (Auto may use any GPU backend) rather than silently pinning an
    // unknown family to CPU.
    assert_eq!(
        crate::arch::family_auto_gpu_policy_for_model_architecture("not-a-real-architecture"),
        AutoGpuPolicy::AllBackends
    );
}

/// Regression for the gated-family-plus-Auto provenance mislabel: the
/// `core.native.backend` label must resolve through the same
/// family-aware gate the family's own executor used
/// (`GgmlCpuGraphConfig::resolve_family_runtime_backend`), not recompute
/// generically. Before this fix, `native_runtime_backend_label` called
/// `GgmlCpuGraphConfig::resolve_runtime_backend()` directly, which on a
/// host with a GPU device reports "metal" for an Auto request from a
/// CPU-gated family (xasr-zipformer today) that in fact ran entirely on
/// CPU; see `xasr_zipformer::graph_config::encoder_gpu_enabled`.
#[test]
fn native_runtime_backend_label_reflects_family_auto_gate_not_generic_resolver() {
    use crate::ggml_runtime::{
        AutoGpuPolicy, RequestBackendPreference, ResolvedFamilyRuntimeInput,
        install_request_backend_override, request_backend_override,
    };

    // `native_runtime_backend_label` itself takes an already-resolved
    // backend: resolution happens once, in
    // `ResolvedFamilyRuntimeInput::resolve`, not inside the label
    // formatter. This helper reproduces exactly that resolution step
    // from the still-live `request_backend_override()` TLS (the
    // pre-existing, unrelated per-request-override mechanism this test
    // exercises via `install_request_backend_override` below) plus a
    // family's `AutoGpuPolicy` gate, mirroring what the real call site
    // in `transcribe_native` does.
    let label_for = |policy: AutoGpuPolicy| {
        native_runtime_backend_label(
            ResolvedFamilyRuntimeInput::resolve(request_backend_override(), policy).backend(),
        )
    };

    // Auto, family gate fully disabled (`Never` shape): must report
    // "cpu" regardless of what the generic resolver would pick.
    assert_eq!(label_for(AutoGpuPolicy::Never), "cpu");

    // Auto, family gate enabled (`AllBackends` shape): reports exactly
    // what the generic resolver picks -- unchanged behavior.
    let generic_auto_label = match GgmlCpuGraphConfig::runtime_default().backend {
        GgmlCpuGraphBackend::Cpu => "cpu",
        GgmlCpuGraphBackend::Metal => "metal",
        GgmlCpuGraphBackend::Gpu => "gpu",
    };
    assert_eq!(label_for(AutoGpuPolicy::AllBackends), generic_auto_label);

    // `ExceptMetal`: reports "cpu" if and only if the generic resolver
    // would have picked Metal specifically; never touches a resolved
    // Cpu or generic Gpu (CUDA/HIP/Vulkan) pick.
    let except_metal_label = label_for(AutoGpuPolicy::ExceptMetal);
    if generic_auto_label == "metal" {
        assert_eq!(except_metal_label, "cpu");
    } else {
        assert_eq!(except_metal_label, generic_auto_label);
    }

    // An explicit accelerated request always reports the accelerated
    // backend, even for a family whose Auto default is gated to CPU --
    // the gate never overrides an explicit per-request choice.
    {
        let _guard = install_request_backend_override(Some(RequestBackendPreference::Accelerated));
        let label = label_for(AutoGpuPolicy::Never);
        assert!(label == "metal" || label == "gpu", "got {label}");
        assert_eq!(label, label_for(AutoGpuPolicy::AllBackends));
        assert_eq!(label, label_for(AutoGpuPolicy::ExceptMetal));
    }
}

fn test_plan(align: bool) -> ProgressPlan {
    ProgressPlan::build(ProgressPlanInput {
        audio_duration_s: 30.0,
        voice_id: false,
        external_diarize: false,
        segmenter: ProgressSegmenterKind::Auto,
        punctuate: false,
        align,
        backend: ProgressBackendClass::AutoOrCpu,
        persist: false,
    })
}

#[test]
fn external_diarization_progress_shares_are_bounded_and_provider_specific() {
    assert_eq!(completed_work_fraction(0, 0), 1.0);
    assert_eq!(completed_work_fraction(0, 4), 0.0);
    assert_eq!(completed_work_fraction(1, 4), 0.25);
    assert_eq!(completed_work_fraction(8, 4), 1.0);

    let seg3 = external_diarization_segment_share(ProgressSegmenterKind::Segmentation3_0);
    let auto = external_diarization_segment_share(ProgressSegmenterKind::Auto);
    let diarizen = external_diarization_segment_share(ProgressSegmenterKind::DiariZen);
    assert_eq!(seg3, auto);
    assert!(seg3 > 0.0);
    assert!(diarizen > seg3);
    assert!(diarizen < EXTERNAL_DIARIZATION_EMBEDDING_END);
    for share in [seg3, diarizen] {
        assert_eq!(
            external_diarization_embedding_progress(share, 0, 4),
            share,
            "embedding starts exactly where segmentation ends"
        );
        assert_eq!(
            external_diarization_embedding_progress(share, 4, 4),
            EXTERNAL_DIARIZATION_EMBEDDING_END,
            "embedding completion leaves an explicit clustering tail"
        );
    }
}

#[test]
fn forced_aligner_milestones_are_monotonic_and_fill_one_segment_window() {
    use crate::models::qwen::ForcedAlignerProgressEvent;

    let events = [
        ForcedAlignerProgressEvent::MelReady,
        ForcedAlignerProgressEvent::AudioEncodingStarted,
        ForcedAlignerProgressEvent::AudioEncoded,
        ForcedAlignerProgressEvent::PromptPrepared,
        ForcedAlignerProgressEvent::DecoderPrefillStarted,
        ForcedAlignerProgressEvent::DecoderPrefilled,
        ForcedAlignerProgressEvent::TimestampLogitsStarted { total: 4 },
        ForcedAlignerProgressEvent::TimestampLogits {
            completed: 1,
            total: 4,
        },
        ForcedAlignerProgressEvent::TimestampLogits {
            completed: 4,
            total: 4,
        },
        ForcedAlignerProgressEvent::Finalized,
    ];
    for backend in [
        crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
        crate::ggml_runtime::GgmlCpuGraphBackend::Metal,
        crate::ggml_runtime::GgmlCpuGraphBackend::Gpu,
    ] {
        let inner: Vec<f64> = events
            .iter()
            .copied()
            .map(|event| forced_aligner_inner_fraction(event, backend))
            .collect();
        assert!(inner.windows(2).all(|pair| pair[1] >= pair[0]));
        assert_eq!(inner.last().copied(), Some(1.0));

        let completed_before = 10.0;
        let segment_duration = 20.0;
        let total_duration = 50.0;
        let stage: Vec<f32> = inner
            .into_iter()
            .map(|fraction| {
                duration_weighted_fraction(
                    completed_before + segment_duration * fraction,
                    total_duration,
                )
            })
            .collect();
        assert!(stage.windows(2).all(|pair| pair[1] >= pair[0]));
        assert!((stage.last().copied().unwrap() - 0.6).abs() < 1e-6);
    }
    assert_eq!(
        forced_aligner_progress_detail(
            3,
            ForcedAlignerProgressEvent::TimestampLogits {
                completed: 2,
                total: 4,
            },
        ),
        "forced_aligner segment=3 phase=timestamp_logits:2/4"
    );
}

#[test]
fn native_progress_is_monotonic_across_stages_and_clears() {
    let _serial = progress_registry_test_lock();
    let id = "monotonic-phases";
    assert_eq!(native_transcription_progress_for_id(id), None);
    {
        let _handle = ProgressRegistryHandle::new(Some(id.to_string()));
        let reporter = ProgressReporter::install(Some(id.to_string()), test_plan(true));
        let decode = DecodeProgress::begin(reporter.clone(), 1000);
        let start = native_transcription_progress_for_id(id).expect("run is active");
        assert_eq!(start.stage, TranscriptionStage::Decode);
        assert_eq!(start.phase, NativeTranscriptionPhase::Decode);

        decode.complete_slice(400);
        let mid = native_transcription_progress_for_id(id).unwrap();
        assert_eq!(mid.stage, TranscriptionStage::Decode);
        assert!(mid.overall_fraction >= start.overall_fraction);
        assert!((mid.stage_fraction.unwrap() - 0.4).abs() < 1e-5);

        decode.complete_slice(600);
        let decoded = native_transcription_progress_for_id(id).unwrap();
        assert!(decoded.overall_fraction >= mid.overall_fraction);
        assert!((decoded.stage_fraction.unwrap() - 1.0).abs() < 1e-5);

        // Real pipeline order: Align before Project.
        reporter.enter_stage(TranscriptionStage::Align);
        let aligning = native_transcription_progress_for_id(id).unwrap();
        assert_eq!(aligning.phase, NativeTranscriptionPhase::Align);
        assert!(aligning.overall_fraction >= decoded.overall_fraction);

        reporter.report_fraction(0.5);
        let align_mid = native_transcription_progress_for_id(id).unwrap();
        assert!(align_mid.overall_fraction >= aligning.overall_fraction);

        // Lower stage report must not regress overall.
        reporter.report_fraction(0.1);
        let after = native_transcription_progress_for_id(id).unwrap();
        assert_eq!(after.overall_fraction, align_mid.overall_fraction);

        reporter.complete_stage_brief(TranscriptionStage::Project);
        let projected = native_transcription_progress_for_id(id).unwrap();
        assert_eq!(projected.phase, NativeTranscriptionPhase::Assemble);
        assert!(projected.overall_fraction >= after.overall_fraction);
    }
    assert_eq!(native_transcription_progress_for_id(id), None);
}

#[test]
fn native_progress_two_concurrent_requests_stay_independent_and_a_finishing_does_not_affect_b() {
    let _serial = progress_registry_test_lock();
    let id_a = "concurrent-a";
    let id_b = "concurrent-b";
    assert_eq!(native_transcription_progress_for_id(id_a), None);
    assert_eq!(native_transcription_progress_for_id(id_b), None);

    let handle_a = ProgressRegistryHandle::new(Some(id_a.to_string()));
    let handle_b = ProgressRegistryHandle::new(Some(id_b.to_string()));
    let ra = ProgressReporter::install(Some(id_a.to_string()), test_plan(false));
    let rb = ProgressReporter::install(Some(id_b.to_string()), test_plan(true));

    ra.enter_stage(TranscriptionStage::Decode);
    ra.report_fraction(0.4);
    rb.enter_stage(TranscriptionStage::Align);
    rb.report_fraction(0.9);

    let progress_a = native_transcription_progress_for_id(id_a).expect("A is active");
    let progress_b = native_transcription_progress_for_id(id_b).expect("B is active");
    assert_eq!(progress_a.stage, TranscriptionStage::Decode);
    assert!((progress_a.stage_fraction.unwrap() - 0.4).abs() < 1e-5);
    assert_eq!(progress_b.stage, TranscriptionStage::Align);
    assert!((progress_b.stage_fraction.unwrap() - 0.9).abs() < 1e-5);

    ra.report_fraction(0.5);
    let progress_b_after_a_advances = native_transcription_progress_for_id(id_b).unwrap();
    assert_eq!(
        progress_b_after_a_advances.overall_fraction,
        progress_b.overall_fraction
    );

    drop(handle_a);
    assert_eq!(native_transcription_progress_for_id(id_a), None);
    let progress_b_after_a_finishes =
        native_transcription_progress_for_id(id_b).expect("B must survive A finishing");
    assert_eq!(
        progress_b_after_a_finishes.overall_fraction,
        progress_b.overall_fraction
    );

    drop(handle_b);
    assert_eq!(native_transcription_progress_for_id(id_b), None);
}

#[test]
fn native_progress_detached_request_never_publishes() {
    let _serial = progress_registry_test_lock();
    let _handle = ProgressRegistryHandle::new(None);
    let reporter = ProgressReporter::install(None, test_plan(false));
    let decode = DecodeProgress::begin(reporter.clone(), 1000);
    decode.complete_slice(500);
    reporter.complete_stage_brief(TranscriptionStage::Project);
    assert_eq!(
        native_transcription_progress_for_id("native-progress-detached-request-probe"),
        None
    );
}

#[test]
fn native_progress_sequential_runs_reset_start_and_clear() {
    let _serial = progress_registry_test_lock();
    let id = "sequential-runs";
    assert_eq!(native_transcription_progress_for_id(id), None);

    {
        let _run1 = ProgressRegistryHandle::new(Some(id.to_string()));
        let r1 = ProgressReporter::install(Some(id.to_string()), test_plan(false));
        r1.enter_stage(TranscriptionStage::Decode);
        r1.report_fraction(0.1);
        r1.report_fraction(0.9);
        let run1_progress = native_transcription_progress_for_id(id).unwrap();
        assert!((run1_progress.stage_fraction.unwrap() - 0.9).abs() < 1e-5);
    }
    assert_eq!(native_transcription_progress_for_id(id), None);

    {
        let _run2 = ProgressRegistryHandle::new(Some(id.to_string()));
        let r2 = ProgressReporter::install(Some(id.to_string()), test_plan(false));
        r2.enter_stage(TranscriptionStage::Decode);
        r2.report_fraction(0.2);
        let run2_start = native_transcription_progress_for_id(id).unwrap();
        assert_eq!(run2_start.stage, TranscriptionStage::Decode);
        assert!((run2_start.stage_fraction.unwrap() - 0.2).abs() < 1e-5);

        r2.report_fraction(0.05);
        let run2_after_lower = native_transcription_progress_for_id(id).unwrap();
        assert_eq!(run2_after_lower.stage_fraction, run2_start.stage_fraction);

        r2.complete_stage_brief(TranscriptionStage::Project);
        let run2_projected = native_transcription_progress_for_id(id).unwrap();
        assert_eq!(run2_projected.stage, TranscriptionStage::Project);
        assert!(run2_projected.overall_fraction >= run2_start.overall_fraction);
    }
    assert_eq!(native_transcription_progress_for_id(id), None);
}

#[test]
fn native_transcription_progress_by_id_reports_none_with_no_active_runs() {
    let _serial = progress_registry_test_lock();
    clear_progress_registry_for_test();
    assert_eq!(native_transcription_progress_for_id("no-active-runs"), None);
}

#[test]
fn native_transcription_progress_by_id_reports_the_registered_run() {
    let _serial = progress_registry_test_lock();
    clear_progress_registry_for_test();
    let id = "progress-single-active";
    let _handle = ProgressRegistryHandle::new(Some(id.to_string()));
    let reporter = ProgressReporter::install(Some(id.to_string()), test_plan(false));
    reporter.enter_stage(TranscriptionStage::Decode);
    reporter.report_fraction(0.33);
    let progress = native_transcription_progress_for_id(id).expect("registered run progress");
    assert_eq!(progress.stage, TranscriptionStage::Decode);
    assert!((progress.stage_fraction.unwrap() - 0.33).abs() < 1e-5);
    assert!((progress.fraction - progress.overall_fraction).abs() < 1e-9);
    clear_progress_registry_for_test();
}

#[test]
fn native_transcription_progress_by_id_keeps_concurrent_runs_distinct() {
    let _serial = progress_registry_test_lock();
    clear_progress_registry_for_test();
    let id_a = "progress-a";
    let id_b = "progress-b";
    let _handle_a = ProgressRegistryHandle::new(Some(id_a.to_string()));
    let _handle_b = ProgressRegistryHandle::new(Some(id_b.to_string()));
    let ra = ProgressReporter::install(Some(id_a.to_string()), test_plan(false));
    let rb = ProgressReporter::install(Some(id_b.to_string()), test_plan(false));
    ra.enter_stage(TranscriptionStage::Decode);
    rb.enter_stage(TranscriptionStage::Decode);
    ra.report_fraction(0.25);
    rb.report_fraction(0.75);
    assert_eq!(
        native_transcription_progress_for_id(id_a)
            .expect("registered run A progress")
            .stage,
        TranscriptionStage::Decode
    );
    assert_eq!(
        native_transcription_progress_for_id(id_b)
            .expect("registered run B progress")
            .stage,
        TranscriptionStage::Decode
    );
    assert_eq!(
        native_transcription_progress_for_id(id_a)
            .unwrap()
            .stage_fraction,
        Some(0.25)
    );
    assert_eq!(
        native_transcription_progress_for_id(id_b)
            .unwrap()
            .stage_fraction,
        Some(0.75)
    );
    clear_progress_registry_for_test();
}

#[test]
fn decode_work_fraction_normalizes_completed_units_against_total() {
    let window = SliceProgressWindow {
        start_fraction: 0.0,
        span_fraction: 1.0,
    };
    assert!((decode_work_fraction(window, 1, 10) - 0.1).abs() < 1e-6);
    assert!((decode_work_fraction(window, 5, 10) - 0.5).abs() < 1e-6);
}

#[test]
fn decode_work_fraction_scales_by_the_slice_window() {
    // A slice that owns [0.2, 0.2 + 0.3) of the decode-phase fraction:
    // token progress must land inside that sub-range, not [0, 1].
    let window = SliceProgressWindow {
        start_fraction: 0.2,
        span_fraction: 0.3,
    };
    let at_start = decode_work_fraction(window, 1, 100);
    let at_half = decode_work_fraction(window, 50, 100);
    assert!((at_start - (0.2 + 0.3 * 0.01)).abs() < 1e-6);
    assert!((at_half - (0.2 + 0.3 * 0.50)).abs() < 1e-6);
    assert!(at_start >= window.start_fraction);
    assert!(at_half <= window.start_fraction + window.span_fraction);
}

#[test]
fn decode_work_fraction_caps_below_the_full_slice_span() {
    // Even once completed work reaches (or blows past) total work,
    // the window's own share must stay strictly under its full span --
    // `DecodeProgress::complete_slice` owns closing out the remaining
    // sliver, not work interpolation racing ahead of it.
    let window = SliceProgressWindow {
        start_fraction: 0.0,
        span_fraction: 1.0,
    };
    let at_cap = decode_work_fraction(window, 100, 100);
    let past_cap = decode_work_fraction(window, 501, 100);
    assert!((at_cap - DECODE_WORK_PROGRESS_SLICE_SHARE_CAP).abs() < 1e-6);
    assert!((past_cap - DECODE_WORK_PROGRESS_SLICE_SHARE_CAP).abs() < 1e-6);
    assert!(at_cap < window.start_fraction + window.span_fraction);
}

#[test]
fn decode_work_fraction_is_monotonic_in_completed_work() {
    let window = SliceProgressWindow {
        start_fraction: 0.1,
        span_fraction: 0.4,
    };
    let mut previous = decode_work_fraction(window, 0, 37);
    for completed_work in 1..200 {
        let current = decode_work_fraction(window, completed_work, 37);
        assert!(
            current >= previous,
            "fraction regressed at work {completed_work}: {previous} -> {current}"
        );
        previous = current;
    }
}

#[test]
fn decode_work_fraction_falls_back_to_the_cap_when_total_is_zero() {
    // A zero denominator (defensive: no builtin family emits
    // max_generated_tokens=0, `Seq2SeqGreedyDecodeConfig` fails closed on
    // it) must not divide by zero or report the window as fully done --
    // the cap is the safe fallback, matching an "unknown, assume
    // in-progress" reading.
    let window = SliceProgressWindow {
        start_fraction: 0.0,
        span_fraction: 1.0,
    };
    assert!(
        (decode_work_fraction(window, 0, 0) - DECODE_WORK_PROGRESS_SLICE_SHARE_CAP).abs() < 1e-6
    );
}

#[test]
fn slice_progress_window_places_slices_back_to_back_within_decode_stage() {
    // Windows are in stage-fraction space (0..=1 of decode), not overall.
    let _serial = progress_registry_test_lock();
    let id = "slice-window-back-to-back";
    let _handle = ProgressRegistryHandle::new(Some(id.to_string()));
    let reporter = ProgressReporter::install(Some(id.to_string()), test_plan(false));
    let decode = DecodeProgress::begin(reporter, 1000);
    let first = decode.slice_progress_window(400);
    assert!((first.start_fraction - 0.0).abs() < 1e-6);
    assert!((first.span_fraction - 0.4).abs() < 1e-6);

    decode.complete_slice(400);
    let second = decode.slice_progress_window(600);
    assert!((second.start_fraction - 0.4).abs() < 1e-6);
    assert!((second.span_fraction - 0.6).abs() < 1e-6);
    assert!((second.start_fraction + second.span_fraction - 1.0).abs() < 1e-6);
}

#[test]
fn slice_progress_window_is_the_full_decode_stage_for_a_single_slice_run() {
    let _serial = progress_registry_test_lock();
    let id = "slice-window-single-slice";
    let _handle = ProgressRegistryHandle::new(Some(id.to_string()));
    let reporter = ProgressReporter::install(Some(id.to_string()), test_plan(true));
    let decode = DecodeProgress::begin(reporter, 1000);
    let window = decode.slice_progress_window(1000);
    assert!((window.start_fraction - 0.0).abs() < 1e-6);
    assert!((window.span_fraction - 1.0).abs() < 1e-6);
}

#[test]
fn should_publish_decode_work_throttles_and_keeps_first_and_final_units() {
    assert!(should_publish_decode_work(1, 20));
    for completed_work in 2..DECODE_WORK_PROGRESS_PUBLISH_STRIDE {
        assert!(
            !should_publish_decode_work(completed_work, 20),
            "work unit {completed_work} should be throttled"
        );
    }
    assert!(should_publish_decode_work(
        DECODE_WORK_PROGRESS_PUBLISH_STRIDE,
        20
    ));
    assert!(should_publish_decode_work(20, 20));
}

/// End-to-end wiring: a request-local observer reports stage progress from
/// a different thread, proving it follows the request rather than TLS.
#[test]
fn decode_work_progress_crosses_threads_and_stays_inside_its_window() {
    let _serial = progress_registry_test_lock();
    let id = "token-step-sink-window";
    assert_eq!(native_transcription_progress_for_id(id), None);

    {
        let _handle = ProgressRegistryHandle::new(Some(id.to_string()));
        let reporter = ProgressReporter::install(Some(id.to_string()), test_plan(false));
        reporter.enter_stage(TranscriptionStage::Decode);
        let window = SliceProgressWindow {
            start_fraction: 0.0,
            span_fraction: 1.0,
        };
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observer = crate::api::backend::WorkProgressObserver::new({
            let reporter = reporter.clone();
            let observed = std::sync::Arc::clone(&observed);
            move |completed_work, total_work| {
                if should_publish_decode_work(completed_work, total_work) {
                    let fraction = decode_work_fraction(window, completed_work, total_work);
                    observed
                        .lock()
                        .expect("progress observations")
                        .push(fraction);
                    reporter.report_fraction(fraction);
                }
            }
        });
        let context = crate::RequestExecutionContext::uncancellable("cross-thread progress test")
            .with_decode_work_progress_observer(observer);
        std::thread::spawn(move || {
            for completed_work in 1..=40 {
                context
                    .decode_work_progress_observer()
                    .expect("observer follows context")
                    .report(completed_work, 40);
            }
        })
        .join()
        .expect("worker thread");

        let observed = observed.lock().expect("progress observations");
        assert_eq!(observed.len(), 11);
        for pair in observed.windows(2) {
            assert!(pair[0] <= pair[1], "progress regressed: {pair:?}");
        }
        assert!(observed.iter().all(|value| *value <= 1.0));
        assert!(
            (observed.last().copied().unwrap_or_default() - DECODE_WORK_PROGRESS_SLICE_SHARE_CAP)
                .abs()
                < 1e-6
        );
        let progress =
            native_transcription_progress_for_id(id).expect("observer published progress");
        assert_eq!(progress.stage, TranscriptionStage::Decode);
    }
    assert_eq!(native_transcription_progress_for_id(id), None);
}

/// Real-decode regression for the short-audio / single-pass progress gap
/// this change fixes: before it, `run_native_transcription` on audio
/// under the longform trigger (`fixtures/jfk.wav`, ~11s) never called
/// `publish_progress` at all -- its progress stayed unreadable for the
/// whole decode, and the UI fell back to a pure time estimate with no
/// relationship to real progress (see the recon this change is based
/// on). Runs a real firered-aed decode on a background thread while
/// polling this request's id-scoped progress from this thread, and
/// requires at least one snapshot strictly between 0 and the decode
/// ceiling -- proof of a genuine intermediate signal, not just an initial
/// 0.0 immediately followed by the ceiling. Attaches a real
/// transcription id via `with_execution_context` (unlike
/// `TranscriptionRequest::new`'s uncancellable default) since a detached
/// request never publishes at all under the id-scoped registry.
#[test]
#[ignore = "host-local: requires tmp/firered-aed-l-v2-q4_k.oasr (a real firered-aed pack)"]
fn real_decode_short_audio_reports_intermediate_token_level_progress() {
    let pack = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/firered-aed-l-v2-q4_k.oasr");
    if !pack.exists() {
        eprintln!("skipping: pack ({}) absent", pack.display());
        return;
    }
    let wav = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav");

    let id = "real-decode-short-audio";
    assert_eq!(native_transcription_progress_for_id(id), None);

    let pack = pack.canonicalize().expect("pack path must canonicalize");
    let wav = wav.canonicalize().expect("wav path must canonicalize");
    let execution_context = Arc::new(crate::RequestExecutionContext::new(
        Some(id.to_string()),
        Arc::new(crate::TranscriptionControl::new()),
    ));
    let request = TranscriptionRequest::new(wav, NATIVE_RUNTIME_MODEL_ID_AUTO)
        .with_model_pack_path(Some(pack))
        .with_execution_context(execution_context);

    let execution_services = native_execution_services_for_test();
    let decode_thread =
        std::thread::spawn(move || run_native_transcription(request, execution_services));

    let mut saw_intermediate_signal = false;
    let mut previous_fraction = 0.0_f32;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !decode_thread.is_finished() && std::time::Instant::now() < deadline {
        if let Some(progress) = native_transcription_progress_for_id(id) {
            assert_eq!(progress.phase, NativeTranscriptionPhase::Decode);
            // Monotonic even across raw polling (no lock held across
            // reads, but the registry's own lock guarantees a reader
            // never observes a regression).
            assert!(progress.fraction >= previous_fraction);
            previous_fraction = progress.fraction;
            if progress.overall_fraction > 0.0 && progress.overall_fraction < 0.99 {
                saw_intermediate_signal = true;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }

    let transcription = decode_thread
        .join()
        .expect("decode thread must not panic")
        .expect("real decode must succeed");
    assert!(
        transcription.text.to_uppercase().contains("COUNTRY"),
        "unexpected transcript: {:?}",
        transcription.text
    );
    assert!(
        saw_intermediate_signal,
        "expected at least one progress snapshot strictly between 0 and the decode ceiling; \
         short-audio decode must report continuous token-level progress, not stay silent \
         until completion"
    );
    assert_eq!(native_transcription_progress_for_id(id), None);
}

#[test]
fn native_runtime_model_refs_match_catalog_quant_aliases() {
    assert!(native_runtime_model_refs_match(
        "qwen3-asr-0.6b:q8",
        "qwen3-asr-0.6b:q8_0"
    ));
    assert!(native_runtime_model_refs_match(
        "qwen3-asr-0.6b:q4_k_m",
        "qwen3-asr-0.6b:q4_k"
    ));
    assert!(!native_runtime_model_refs_match(
        "qwen3-asr-0.6b",
        "qwen3-asr-0.6b:q8_0"
    ));
    // Quant-pinned request vs the BARE runtime source id (the loaded native
    // pack's openasr.model.id has no quant tag): must match — it names that
    // same single loaded pack. Regression guard for dictation / live captions,
    // which send "<id>:<quant>".
    assert!(native_runtime_model_refs_match(
        "qwen3-asr-0.6b:q8_0",
        "qwen3-asr-0.6b"
    ));
    assert!(!native_runtime_model_refs_match(
        "qwen3-asr-1.7b:q8",
        "qwen3-asr-0.6b:q8_0"
    ));
}

// Regression guard for the reported bug: a runtime source id whose
// `openasr.model.id` was baked by an older mimo-asr conversion tool as
// `family-quant` (hyphen-joined) instead of the catalog's `family:quant`
// colon convention must still match a colon-form request naming any
// recognized alias of that quant. Fixed forward in
// tooling/mimo-asr/convert_mimo_asr.py, but already-published packs still
// carry the old metadata, so the matcher must tolerate it.
#[test]
fn native_runtime_model_refs_match_legacy_hyphen_joined_runtime_source_id() {
    assert!(native_runtime_model_refs_match(
        "mimo-v2.5-asr:q4",
        "mimo-v2.5-asr-q4_k"
    ));
    assert!(native_runtime_model_refs_match(
        "mimo-v2.5-asr:q4_k",
        "mimo-v2.5-asr-q4_k"
    ));
    assert!(native_runtime_model_refs_match(
        "mimo-v2.5-asr:q8_0",
        "mimo-v2.5-asr-q8_0"
    ));
    // Different quant on each side: still a mismatch even through the
    // legacy hyphen fallback (fail-closed, not a blanket bare-family pass).
    assert!(!native_runtime_model_refs_match(
        "mimo-v2.5-asr:q8_0",
        "mimo-v2.5-asr-q4_k"
    ));
    // Different family: the hyphen split must not make an unrelated
    // family with a coincidentally quant-alias-shaped suffix match.
    assert!(!native_runtime_model_refs_match(
        "mimo-v2.5-asr:q4",
        "some-other-family-q4_k"
    ));
    // A genuinely single-word family with no quant suffix at all must
    // stay a bare-id match (no accidental split).
    assert!(native_runtime_model_refs_match(
        "whisper-runtime:q8_0",
        "whisper-runtime"
    ));
}

// The catalog product suffix for mixed Q4_K_M packs is
// "q4km" (tooling/publish-model/scripts/_catalog.py QUANT_METADATA), which
// is exactly what a user copies from `pull_recommended` /
// `openasr pull translator-test:q4km`. `canonical_quant_tag` must recognize it
// as an alias of q4_k so a request using it matches a runtime source
// tagged with any other spelling of the same quant.
#[test]
fn native_runtime_model_refs_match_catalog_q4km_product_suffix_alias() {
    assert!(native_runtime_model_refs_match(
        "translator-test:q4km",
        "translator-test:q4_k"
    ));
    assert!(native_runtime_model_refs_match(
        "translator-test:q4_k_m",
        "translator-test:q4km"
    ));
}

#[test]
fn implicit_native_longform_stays_off_for_short_audio() {
    let resolution =
        resolve_native_longform_policy_for_backend(None, 10.6, "", GgmlCpuGraphBackend::Cpu);
    assert_eq!(resolution.options.mode, LongFormMode::Off);
}

#[test]
fn implicit_native_longform_uses_auto_for_long_audio() {
    let resolution =
        resolve_native_longform_policy_for_backend(None, 120.0, "", GgmlCpuGraphBackend::Cpu);
    assert_eq!(resolution.options.mode, LongFormMode::Auto);
}

/// A `ScopedSlices` family decodes a recording whole whenever its context
/// can serve it, and only slices past that point. Slicing costs identity
/// (every seam restarts the in-decoder speaker numbering) and can clip
/// speech at cut points, so it must be the fallback, not the default: a
/// recording inside `integral_seconds` has to come back with longform off,
/// however long it is relative to the generic 30s auto-trigger.
#[test]
fn scoped_slice_family_decodes_a_recording_that_fits_its_context_whole() {
    let crate::arch::OpenAsrLongformSliceShape::ScopedSlices {
        integral_seconds,
        target_seconds,
        ..
    } = crate::arch::longform_slice_shape_for_model_architecture(
        crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID,
    )
    else {
        panic!("moss-transcribe-diarize must declare ScopedSlices");
    };

    // Well past the generic auto-trigger and past a single slice window,
    // but still inside what one prompt can serve.
    for audio_seconds in [
        DEFAULT_NATIVE_LONGFORM_AUTO_TRIGGER_SECONDS + 1.0,
        target_seconds + 1.0,
        integral_seconds,
    ] {
        let resolution = resolve_native_longform_policy_for_backend(
            None,
            audio_seconds,
            crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID,
            GgmlCpuGraphBackend::Cpu,
        );
        assert_eq!(
            resolution.options.mode,
            LongFormMode::Off,
            "{audio_seconds}s fits one decode and must not be sliced"
        );
    }

    // Just past it, slicing takes over rather than failing the request.
    let resolution = resolve_native_longform_policy_for_backend(
        None,
        integral_seconds + 1.0,
        crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(resolution.options.mode, LongFormMode::Energy);
    assert_eq!(resolution.options.chunk_seconds, target_seconds);
}

/// The integral path is an *automatic* policy decision. A caller that
/// explicitly asked for longform options still gets them, so an explicit
/// request is never silently overridden into a whole-recording decode its
/// context may not survive.
#[test]
fn an_explicit_longform_request_still_slices_inside_the_integral_window() {
    let requested = crate::LongFormOptions::default();
    let resolution = resolve_native_longform_policy_for_backend(
        Some(&requested),
        120.0,
        crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Cpu,
    );
    assert!(!matches!(requested.mode, LongFormMode::Off));
    assert!(!matches!(resolution.options.mode, LongFormMode::Off));
}

/// A `ScopedSlices` family gets its declared decoder-context window rather
/// than inheriting the shared default by accident. The current product
/// target deliberately equals the shared 30s target, while the 60s ceiling
/// remains family-owned and independently asserted below. The shape also
/// carries the three options it implies (a contiguous full-coverage planner
/// that cannot elide audio, no padding bias on in-decoder timestamps, and
/// no free-text prompt carry across a fixed fine-tuned instruction).
#[test]
fn scoped_slice_family_gets_its_declared_window_instead_of_the_shared_default() {
    let crate::arch::OpenAsrLongformSliceShape::ScopedSlices {
        target_seconds,
        max_seconds,
        ..
    } = crate::arch::longform_slice_shape_for_model_architecture(
        crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID,
    )
    else {
        panic!("moss-transcribe-diarize must declare ScopedSlices");
    };
    assert_eq!(target_seconds, 30.0);
    assert_eq!(max_seconds, 60.0);

    let resolution = resolve_native_longform_policy_for_backend(
        None,
        600.0,
        crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(resolution.options.mode, LongFormMode::Energy);
    assert_eq!(resolution.options.chunk_seconds, target_seconds);
    assert_eq!(resolution.options.max_chunk_seconds, max_seconds);
    assert_eq!(resolution.options.padding_seconds, 0.0);
    assert!(!resolution.options.carry_prompt_across_slices);
    assert_eq!(
        longform_prompt_carry_mode(
            &resolution.options,
            crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID
        ),
        LongformPromptCarryMode::Disabled,
    );
    resolution.options.validate().expect("resolved options");
}

/// Deterministic stand-in for a far-field meeting recording where most of
/// the speech sits *below* the pipeline's absolute silence floor
/// (`energy_silence_threshold_db`, -38 dBFS): a loud talker near the mic
/// at the top of each minute, then a long stretch of quiet talkers around
/// -45 dBFS, then a genuinely silent tail. This is the level profile that
/// made the auto planner elide 47% of a real 360s recording -- the energy
/// VAD read sub-floor speech as silence, and the coverage guard read the
/// same floor back and agreed it was safe to drop. The guard no longer
/// depends on that floor (see `longform::audibility`), so `Auto` keeps
/// this profile whole too; the pin below is the structural guarantee that
/// a scoped-slice family never sees an elided plan regardless.
fn quiet_speech_under_the_silence_floor(total_seconds: f32) -> Vec<f32> {
    const SAMPLE_RATE: usize = 16_000;
    const BLOCK_SECONDS: usize = 60;
    const LOUD_SECONDS: usize = 6;
    const QUIET_SECONDS: usize = 49;
    const LOUD_AMPLITUDE: f32 = 0.07;
    const QUIET_AMPLITUDE: f32 = 0.0056;
    const SILENCE_AMPLITUDE: f32 = 0.0001;

    let total_samples = (total_seconds * SAMPLE_RATE as f32) as usize;
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    (0..total_samples)
        .map(|index| {
            // xorshift64: a deterministic broadband carrier, so the test
            // depends on the level profile rather than on any waveform.
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = (state >> 40) as f32 / 8_388_608.0 - 1.0;
            let offset = (index / SAMPLE_RATE) % BLOCK_SECONDS;
            let amplitude = if offset < LOUD_SECONDS {
                LOUD_AMPLITUDE
            } else if offset < LOUD_SECONDS + QUIET_SECONDS {
                QUIET_AMPLITUDE
            } else {
                SILENCE_AMPLITUDE
            };
            noise * amplitude
        })
        .collect()
}

fn slice_plan_covers_every_sample(plan: &crate::longform::LongFormSlicePlan) -> bool {
    if plan.processed_audio.is_some() {
        return false;
    }
    let mut covered_to = 0usize;
    for slice in &plan.slices {
        if slice.content_start_sample > covered_to {
            return false;
        }
        covered_to = covered_to.max(slice.content_end_sample);
    }
    covered_to >= plan.total_samples
}

/// The invariant behind the scoped-slice mode pin: a `ScopedSlices` family
/// never gets a plan that elides audio, so no assembled segment can span
/// content the decoder was never given. Asserted on both level profiles,
/// plus the `Auto` counterfactual on the packable one -- `Auto` really
/// does elide there, so the test cannot pass on a build where the pin was
/// deleted.
#[test]
fn scoped_slice_family_never_gets_a_plan_that_elides_audio() {
    let samples = quiet_speech_under_the_silence_floor(360.0);
    let resolution = resolve_native_longform_policy_for_backend(
        None,
        samples.len() as f32 / 16_000.0,
        crate::arch::MOSS_TD_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(resolution.options.mode, LongFormMode::Energy);

    let plan = plan_longform_slices(&samples, 16_000, &resolution.options, None)
        .expect("scoped-slice options must plan");
    assert!(plan.slices.len() > 1, "360s must slice at the 180s target");
    assert!(
        slice_plan_covers_every_sample(&plan),
        "scoped slices must cover every sample on an identity timeline, got {:?}",
        plan.slices
    );

    // Counterfactual: `Auto` is free to elide, and on audio whose pauses
    // really are room tone it does. Without this half the test would pass
    // on a build where the mode pin was deleted and `Auto` merely happened
    // to keep the first fixture whole.
    let packable = loud_speech_with_room_tone_gaps(360.0);
    let auto_options = crate::LongFormOptions {
        mode: LongFormMode::Auto,
        ..resolution.options.clone()
    };
    let auto_plan = plan_longform_slices(&packable, 16_000, &auto_options, None)
        .expect("auto options must plan");
    assert!(
        !slice_plan_covers_every_sample(&auto_plan),
        "the Auto planner is expected to elide true room-tone gaps; if it no longer does, \
         this test has stopped proving that the mode pin is what protects coverage"
    );
    let pinned_plan = plan_longform_slices(&packable, 16_000, &resolution.options, None)
        .expect("scoped-slice options must plan");
    assert!(
        slice_plan_covers_every_sample(&pinned_plan),
        "the pinned scoped-slice planner must cover the same audio `Auto` elides"
    );
}

/// The other level profile a scoped-slice family must survive: normally
/// levelled speech separated by genuine room tone, which the auto planner
/// legitimately packs out. Speech blocks are 20s, gaps 25s.
fn loud_speech_with_room_tone_gaps(total_seconds: f32) -> Vec<f32> {
    const SAMPLE_RATE: usize = 16_000;
    const BLOCK_SECONDS: usize = 45;
    const SPEECH_SECONDS: usize = 20;
    const SPEECH_AMPLITUDE: f32 = 0.2;
    const ROOM_TONE_AMPLITUDE: f32 = 0.0004;

    let total_samples = (total_seconds * SAMPLE_RATE as f32) as usize;
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    (0..total_samples)
        .map(|index| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = (state >> 40) as f32 / 8_388_608.0 - 1.0;
            let offset = (index / SAMPLE_RATE) % BLOCK_SECONDS;
            let amplitude = if offset < SPEECH_SECONDS {
                SPEECH_AMPLITUDE
            } else {
                ROOM_TONE_AMPLITUDE
            };
            noise * amplitude
        })
        .collect()
}

#[test]
fn rumble_file_policy_is_conditional_on_variant_and_plain_file_source() {
    let mut request = TranscriptionRequest::new("fixture.wav", "rumble");
    let architecture = crate::QWEN3_ASR_GGML_ARCHITECTURE_ID;
    let key = crate::arch::hparams::QWEN3_AUDIO_START_TOKEN_ID_KEY.to_owned();
    for source in [
        crate::RequestSource::CliTranscribe,
        crate::RequestSource::ServerTranscribe,
    ] {
        request.source = source;
        let Some(crate::arch::DefaultFilePolicy::Conditional { matches, plan, .. }) =
            default_file_policy(&request, SpeakerPlan::Off, architecture)
        else {
            panic!("missing conditional policy")
        };
        assert!(!matches(&Default::default()));
        assert!(!matches(&[(key.clone(), "151669".to_owned())].into()));
        assert!(matches(&[(key.clone(), "99588".to_owned())].into()));
        assert!(plan(&[0.0; 16], &|| false).unwrap().is_none());
        assert!(default_file_policy(&request, SpeakerPlan::External, architecture).is_none());
    }
    request.source = crate::RequestSource::CliLive;
    assert!(default_file_policy(&request, SpeakerPlan::Off, architecture).is_none());
    request.source = crate::RequestSource::CliTranscribe;
    request.longform = Some(crate::LongFormOptions::default());
    assert!(default_file_policy(&request, SpeakerPlan::Off, architecture).is_none());
}

#[test]
fn cohere_v2_official_file_policy_keeps_live_speaker_and_explicit_paths_shared() {
    let mut request = TranscriptionRequest::new("fixture.wav", "cohere");
    let architecture = crate::arch::COHERE_V2_GGML_ARCHITECTURE_ID;
    for source in [
        crate::RequestSource::CliTranscribe,
        crate::RequestSource::ServerTranscribe,
    ] {
        request.source = source;
        let Some(crate::arch::DefaultFilePolicy::Fixed {
            provenance,
            options,
            plan,
        }) = default_file_policy(&request, SpeakerPlan::Off, architecture)
        else {
            panic!("missing fixed policy")
        };
        assert_eq!(
            provenance,
            "core.native.longform.policy:cohere-v2-official-file"
        );
        assert_eq!(options(35 * 16_000).mode, LongFormMode::Off);
        let audio = vec![0.0; 35 * 16_000 + 1];
        assert_eq!(options(audio.len()).mode, LongFormMode::Energy);
        let plan = plan(&audio, &|| false).unwrap();
        assert_eq!(plan.slices.len(), 2);
        assert_eq!(plan.slices[0].end_sample, 30 * 16_000);
    }
    for source in [
        crate::RequestSource::CliLive,
        crate::RequestSource::ServerRealtime,
        crate::RequestSource::ServerTranslate,
        crate::RequestSource::CliBenchSuite,
        crate::RequestSource::Ffi,
        crate::RequestSource::Unspecified,
    ] {
        request.source = source;
        assert!(default_file_policy(&request, SpeakerPlan::Off, architecture).is_none());
    }
    request.source = crate::RequestSource::CliTranscribe;
    for speakers in [SpeakerPlan::External, SpeakerPlan::InDecoder] {
        assert!(default_file_policy(&request, speakers, architecture).is_none());
    }
    for other in [crate::WHISPER_GGML_ARCHITECTURE_ID, "unknown"] {
        assert!(default_file_policy(&request, SpeakerPlan::Off, other).is_none());
    }
    request.longform = Some(crate::LongFormOptions::default());
    assert!(default_file_policy(&request, SpeakerPlan::Off, architecture).is_none());
    let explicit = resolve_native_longform_policy(request.longform.as_ref(), 69.0, architecture);
    assert_eq!(explicit.options.mode, LongFormMode::Auto);
    assert_eq!(explicit.options.max_chunk_seconds, 30.0);
}

/// A `SharedWindow` family is untouched by the scoped-slice rule.
#[test]
fn shared_window_family_keeps_the_generic_longform_window() {
    let defaults = crate::LongFormOptions::default();
    let resolution = resolve_native_longform_policy_for_backend(
        None,
        600.0,
        crate::QWEN3_ASR_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(resolution.options.chunk_seconds, defaults.chunk_seconds);
    assert_eq!(resolution.options.padding_seconds, defaults.padding_seconds);
    assert!(resolution.options.carry_prompt_across_slices);
}

#[test]
fn whisper_semantic_window_caps_padded_executor_inputs_at_thirty_seconds() {
    let requested = crate::LongFormOptions {
        mode: LongFormMode::Fixed,
        chunk_seconds: 30.0,
        max_chunk_seconds: 60.0,
        padding_seconds: 0.25,
        ..crate::LongFormOptions::default()
    };
    let resolution = resolve_native_longform_policy_for_backend(
        Some(&requested),
        61.0,
        crate::WHISPER_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(resolution.options.chunk_seconds, 30.0);
    assert_eq!(resolution.options.max_chunk_seconds, 30.0);
    assert!(
        resolution
            .provenance
            .iter()
            .any(|entry| entry.contains("invocation-span-cap=30"))
    );

    let samples = vec![0.05_f32; 61 * 16_000];
    let plan = plan_longform_slices(&samples, 16_000, &resolution.options, None)
        .expect("fixed Whisper slices");
    assert!(plan.slices.len() >= 3);
    assert!(
        plan.slices
            .iter()
            .all(|slice| slice.duration_samples() <= 30 * 16_000),
        "padding must shrink inside the semantic invocation cap"
    );
}

/// granite-speech is `SharedWindow` + `LocalChunked` + decode-policy
/// `Default` (not `ConservativeSeq2SeqV1`): multi-minute audio must ride the
/// generic longform window (default 30s chunk) rather than a tighter
/// conservative cap or a whole-recording integral window. This is the
/// planner-side half of the long-audio degradation gate -- the pack-backed
/// multi-slice e2e lives next to the family executor.
#[test]
fn granite_speech_shared_window_keeps_generic_longform_window() {
    let defaults = crate::LongFormOptions::default();
    assert_eq!(
        crate::arch::longform_slice_shape_for_model_architecture(
            crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
        ),
        crate::arch::OpenAsrLongformSliceShape::SharedWindow,
        "granite-speech must stay SharedWindow so multi-minute audio is sliced"
    );

    let resolution = resolve_native_longform_policy_for_backend(
        None,
        90.0,
        crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(resolution.options.mode, LongFormMode::Auto);
    assert_eq!(resolution.options.chunk_seconds, defaults.chunk_seconds);
    assert_eq!(
        resolution.options.max_chunk_seconds,
        defaults.max_chunk_seconds
    );
    assert!(
        resolution.options.carry_prompt_across_slices,
        "the generic window resolver preserves the requested carry switch"
    );
    assert_eq!(
        longform_prompt_carry_mode(
            &resolution.options,
            crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
        ),
        LongformPromptCarryMode::Disabled,
        "granite has no carry producer, so its effective policy must remain disabled"
    );
    // LocalChunked encoder + Default profile: no encoder-memory or
    // conservative-seq2seq provenance tags on the auto path.
    assert!(
        resolution.provenance.iter().all(|entry| {
            !entry.contains("conservative-seq2seq-chunk-cap")
                && !entry.contains("encoder-attention-span")
                && !entry.contains("scoped-slices")
        }),
        "unexpected longform safety provenance for granite-speech: {:?}",
        resolution.provenance
    );
}

/// Fixed-window plan for ~69s of audio under granite's resolved longform
/// options must produce multiple slices, each bounded by the default chunk
/// window (+ padding). This is the weight-free structural gate that the
/// multi-slice pack e2e depends on: if the planner ever collapsed back to a
/// single whole-recording buffer, the 256-token generation backstop would
/// silently truncate multi-minute speech inside one decode.
#[test]
fn granite_speech_longform_planner_splits_beyond_default_window() {
    const SAMPLE_RATE_HZ: u32 = 16_000;
    const AUDIO_SECONDS: f32 = 69.0;
    let total_samples = (AUDIO_SECONDS * SAMPLE_RATE_HZ as f32) as usize;
    // Non-silent samples so energy/auto fallbacks do not collapse the plan.
    let samples = vec![0.05_f32; total_samples];

    let requested = crate::LongFormOptions {
        mode: LongFormMode::Fixed,
        ..crate::LongFormOptions::default()
    };
    let resolution = resolve_native_longform_policy_for_backend(
        Some(&requested),
        AUDIO_SECONDS,
        crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(resolution.options.mode, LongFormMode::Fixed);
    assert_eq!(
        resolution.options.chunk_seconds,
        crate::LongFormOptions::default().chunk_seconds
    );

    let plan = plan_longform_slices(&samples, SAMPLE_RATE_HZ, &resolution.options, None)
        .expect("granite SharedWindow fixed plan must build");
    assert!(
        plan.stats.chunk_count >= 3,
        "69s at the default 30s window must yield >=3 slices, got {} ({:?})",
        plan.stats.chunk_count,
        plan.slices
            .iter()
            .map(|slice| {
                (
                    slice.content_start_sample,
                    slice.content_end_sample,
                    slice.duration_samples(),
                )
            })
            .collect::<Vec<_>>(),
    );

    let max_allowed_samples =
        ((resolution.options.chunk_seconds + resolution.options.padding_seconds * 2.0 + 1.0)
            * SAMPLE_RATE_HZ as f32)
            .ceil() as usize;
    for (index, slice) in plan.slices.iter().enumerate() {
        assert!(
            slice.duration_samples() <= max_allowed_samples,
            "slice {index} is {} samples (>{max_allowed_samples}); granite must not hand the \
             executor a buffer past the shared window",
            slice.duration_samples()
        );
        assert!(
            slice.content_end_sample > slice.content_start_sample,
            "slice {index} must cover content"
        );
    }
    // Content coverage: first content starts at 0, last content reaches the end.
    assert_eq!(plan.slices.first().unwrap().content_start_sample, 0);
    assert_eq!(
        plan.slices.last().unwrap().content_end_sample,
        total_samples
    );
}

#[test]
fn explicit_native_longform_request_is_preserved() {
    let requested = crate::LongFormOptions {
        mode: LongFormMode::Energy,
        ..crate::LongFormOptions::default()
    };
    let resolution = resolve_native_longform_policy_for_backend(
        Some(&requested),
        10.6,
        "",
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(resolution.options.mode, LongFormMode::Energy);
}

#[test]
fn cohere_longform_policy_caps_default_chunk_sizes() {
    let resolution = resolve_native_longform_policy_for_backend(
        None,
        120.0,
        crate::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Metal,
    );
    assert_eq!(resolution.options.mode, LongFormMode::Auto);
    assert_eq!(
        resolution.options.chunk_seconds,
        CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS
    );
    assert_eq!(
        resolution.options.max_chunk_seconds,
        CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS
    );
    assert_eq!(resolution.options.min_chunk_seconds, 1.0);
    assert_eq!(
        resolution.options.overlap_seconds,
        CONSERVATIVE_SEQ2SEQ_LONGFORM_OVERLAP_SECONDS
    );
    assert!(resolution.provenance.iter().any(|entry| {
        entry.contains("core.native.longform.policy:conservative-seq2seq-chunk-cap=")
    }));
    assert!(resolution.provenance.iter().any(|entry| {
        entry.contains("core.native.longform.policy:conservative-seq2seq-overlap=")
    }));
    assert!(resolution.provenance.iter().any(|entry| {
        entry.contains("core.native.longform.policy:conservative-seq2seq-disable-prompt-carry")
    }));
}

#[test]
fn cohere_longform_policy_clamps_explicit_large_chunk_request() {
    let requested = crate::LongFormOptions {
        mode: LongFormMode::Fixed,
        chunk_seconds: 45.0,
        max_chunk_seconds: 90.0,
        min_chunk_seconds: 30.0,
        overlap_seconds: 20.0,
        ..crate::LongFormOptions::default()
    };
    let resolution = resolve_native_longform_policy_for_backend(
        Some(&requested),
        120.0,
        crate::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(
        resolution.options.chunk_seconds,
        CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS
    );
    assert_eq!(
        resolution.options.max_chunk_seconds,
        CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS
    );
    assert_eq!(
        resolution.options.min_chunk_seconds,
        CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS
    );
    assert_eq!(
        resolution.options.overlap_seconds,
        CONSERVATIVE_SEQ2SEQ_LONGFORM_OVERLAP_SECONDS
    );
    assert!(!resolution.options.carry_prompt_across_slices);
}

#[test]
fn qwen_metal_longform_policy_keeps_default_chunk_size() {
    // qwen has no `ConservativeSeq2SeqV1` decode-side profile, so
    // `chunk_seconds` (already 30.0 by default) is untouched. But qwen's
    // audio encoder IS `GlobalQuadratic` (issue #68), so the much larger
    // `max_chunk_seconds` default (60.0) -- the true ceiling the VAD/
    // energy/auto slicer can grow a chunk to on long, pause-free audio --
    // must still be capped down to the 30s safe ceiling.
    let resolution = resolve_native_longform_policy_for_backend(
        None,
        120.0,
        crate::QWEN3_ASR_GGML_ARCHITECTURE_ID,
        GgmlCpuGraphBackend::Metal,
    );
    assert_eq!(resolution.options.chunk_seconds, 30.0);
    assert_eq!(resolution.options.max_chunk_seconds, 30.0);
    assert!(resolution.provenance.iter().any(|entry| {
        entry.contains("core.native.longform.policy:encoder-attention-span-chunk-cap=30")
    }));
}

/// Production-path regression test for the issue #68 wiring bug: the real
/// call site (`run_native_transcription`) resolves the longform safety
/// cap from the `GgmlFamilyAdapterDescriptor` the same way
/// `validate_runtime_source_and_select_adapter` builds it, and MUST key
/// off `model_architecture` -- never `adapter_id`. The two are different
/// strings for every builtin family (asserted below), so passing the
/// wrong one makes `resolve_builtin_decode_policy_for_architecture` and
/// `OpenAsrArchitectureRegistry::find_by_model_architecture` both miss,
/// silently dropping every family-specific longform safety cap -- which
/// is exactly how firered-aed/cohere/moonshine's `ConservativeSeq2SeqV1`
/// cap and every `GlobalQuadratic` family's encoder-memory cap went live
/// but never actually applied in production (chunk length stayed at the
/// unsafe 120s default) until this fix.
#[test]
fn native_longform_policy_uses_selected_family_model_architecture_not_adapter_id() {
    let selected_family = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(crate::arch::FIRERED_AED_GGML_ARCHITECTURE_ID)
        .expect("firered-aed architecture")
        .ggml_family_adapter_descriptor();
    assert_ne!(
        selected_family.adapter_id,
        selected_family.model_architecture
    );

    // Correct wiring: keying off model_architecture applies BOTH the
    // encoder-attention-span cap and the conservative seq2seq cap --
    // both now resolve to the same default (30s), so composing them
    // (taking the min) is a no-op, but both must still actually run.
    let correct = resolve_native_longform_policy_for_backend(
        None,
        120.0,
        selected_family.model_architecture,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(
        correct.options.max_chunk_seconds,
        CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS
    );
    assert!(correct.options.max_chunk_seconds < 120.0);

    // The bug class this guards against: keying off adapter_id finds no
    // matching architecture, so family safety policy silently no-ops. The
    // product-wide default is now 60s (not the old 120s), but it must still
    // be distinguishable from FireRed-AED's stricter family ceiling.
    let wrong = resolve_native_longform_policy_for_backend(
        None,
        120.0,
        selected_family.adapter_id,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(
        wrong.options.max_chunk_seconds,
        crate::LongFormOptions::default().max_chunk_seconds
    );
    assert!(
        wrong.options.max_chunk_seconds > correct.options.max_chunk_seconds,
        "the wrong identity must demonstrably miss the stricter family cap"
    );
    assert!(wrong.provenance.is_empty());
}

/// The encoder memory ceiling has to be able to say something the default
/// chunk length does not, and the only way to prove that is to give it a
/// ceiling the two do not share.
///
/// Under the old arrangement they were one symbol, so the clamp had no
/// independent content: its `chunk_seconds` arm could not fire (the value
/// under test *was* the ceiling), and the arm that did fire flattened the
/// slicer's 30-120s search band onto the default. Both arms are asserted,
/// with the old shared value restated as a local literal rather than
/// imported -- reading a production constant here would let a later edit
/// quietly turn this into a comparison of a number with itself.
#[test]
fn the_encoder_memory_ceiling_clamps_to_itself_not_to_the_default_chunk_length() {
    /// What both roles held when they were one symbol.
    const OLD_SHARED_VALUE: f32 = 30.0;
    let defaults = crate::LongFormOptions::default();

    // A ceiling above the target but below the product-wide maximum keeps
    // a non-collapsed band for cutting on a real pause.
    let mut roomy = defaults.clone();
    assert!(clamp_longform_chunks_to_encoder_memory_ceiling(
        &mut roomy, 45.0
    ));
    assert_eq!(roomy.chunk_seconds, defaults.chunk_seconds);
    assert_eq!(roomy.max_chunk_seconds, 45.0);
    assert_eq!(roomy.min_chunk_seconds, defaults.min_chunk_seconds);

    // Counterfactual: with the ceiling pinned to the default chunk length,
    // the band collapses onto it and `chunk_seconds` is never touched --
    // the clamp reports "capped" without any memory claim behind it.
    let mut shared = defaults.clone();
    assert!(clamp_longform_chunks_to_encoder_memory_ceiling(
        &mut shared,
        OLD_SHARED_VALUE
    ));
    assert_eq!(shared.chunk_seconds, defaults.chunk_seconds);
    assert_eq!(shared.max_chunk_seconds, OLD_SHARED_VALUE);

    // A host that can afford less does reach the arm the shared value made
    // unreachable.
    let mut tight = defaults.clone();
    assert!(clamp_longform_chunks_to_encoder_memory_ceiling(
        &mut tight, 12.0
    ));
    assert_eq!(tight.chunk_seconds, 12.0);
    assert_eq!(tight.max_chunk_seconds, 12.0);
    assert!(tight.chunk_seconds < defaults.chunk_seconds);
}

/// Data-driven production-path coverage over every builtin architecture
/// (issue #68): a `GlobalQuadratic` encoder must never be handed a
/// longform chunk longer than its declared safe ceiling, while
/// encoder-memory cap. An independent semantic invocation span may still
/// narrow the window (notably Whisper's 30s frontend). All nine
/// `GlobalQuadratic` builtins (including firered-aed/cohere-transcribe/
/// moonshine, which also carry the decode-side `ConservativeSeq2SeqV1`
/// cap) declare `DEFAULT_ENCODER_SAFE_CHUNK_SECONDS`, so this asserts
/// exact equality, not just an upper bound: the two caps stacked on the
/// conservative-seq2seq trio must resolve to the same 30s default, not
/// silently over-tighten to something smaller than either cap alone
/// intends.
#[test]
fn encoder_attention_span_caps_every_builtin_architecture_on_the_production_path() {
    for descriptor in OpenAsrArchitectureRegistry::with_builtins().descriptors() {
        // Long enough to be past every family's integral window, so the
        // slicing policy actually runs for `ScopedSlices` families too --
        // a shorter recording legitimately resolves to longform off for
        // them, which would say nothing about the encoder caps under test.
        let resolution = resolve_native_longform_policy_for_backend(
            None,
            600.0,
            descriptor.identity.model_architecture,
            GgmlCpuGraphBackend::Cpu,
        );
        match descriptor.longform_max_safe_chunk_seconds() {
            Some(max_safe_chunk_seconds) => {
                let expected_ceiling = if descriptor.identity.model_architecture
                    == crate::arch::COHERE_V2_GGML_ARCHITECTURE_ID
                {
                    35.0
                } else {
                    DEFAULT_ENCODER_SAFE_CHUNK_SECONDS
                };
                assert_eq!(
                    max_safe_chunk_seconds, expected_ceiling,
                    "'{}' GlobalQuadratic ceiling must match the shared default or its cited \
                     upstream override",
                    descriptor.identity.model_architecture
                );
                assert_eq!(
                    resolution.options.max_chunk_seconds,
                    expected_ceiling.min(DEFAULT_ENCODER_SAFE_CHUNK_SECONDS),
                    "'{}' must resolve max_chunk_seconds to the tighter encoder/decode ceiling, got {}",
                    descriptor.identity.model_architecture,
                    resolution.options.max_chunk_seconds
                );
                assert!(
                    resolution.options.chunk_seconds <= max_safe_chunk_seconds,
                    "'{}' must cap chunk_seconds to <= {max_safe_chunk_seconds}, got {}",
                    descriptor.identity.model_architecture,
                    resolution.options.chunk_seconds
                );
            }
            None => {
                // No encoder-memory cap applies. The product slice shape
                // supplies the base window and a semantic invocation span
                // may independently narrow it.
                let product_window = match descriptor.execution_contract.longform_slice_shape {
                    crate::arch::OpenAsrLongformSliceShape::ScopedSlices {
                        max_seconds, ..
                    } => max_seconds,
                    crate::arch::OpenAsrLongformSliceShape::SharedWindow => {
                        crate::arch::DEFAULT_ENCODER_MAX_CHUNK_SECONDS
                    }
                };
                let expected = descriptor
                    .max_single_invocation_seconds()
                    .map_or(product_window, |semantic_max| {
                        product_window.min(semantic_max)
                    });
                assert_eq!(
                    resolution.options.max_chunk_seconds, expected,
                    "'{}' must keep the min(product window, semantic invocation span)",
                    descriptor.identity.model_architecture
                );
            }
        }
    }
}

#[test]
fn longform_prompt_carry_mode_uses_whisper_token_history() {
    let options = crate::LongFormOptions::default();
    assert_eq!(
        longform_prompt_carry_mode(&options, crate::WHISPER_GGML_ARCHITECTURE_ID),
        LongformPromptCarryMode::TokenHistory,
    );
    assert_eq!(
        longform_prompt_carry_mode(&options, crate::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID),
        LongformPromptCarryMode::TokenHistory,
    );
    assert_eq!(
        longform_prompt_carry_mode(&options, crate::QWEN3_ASR_GGML_ARCHITECTURE_ID),
        LongformPromptCarryMode::Text,
    );
}

#[test]
fn longform_prompt_carry_mode_stays_disabled_when_option_is_off() {
    let options = crate::LongFormOptions {
        carry_prompt_across_slices: false,
        ..crate::LongFormOptions::default()
    };
    assert_eq!(
        longform_prompt_carry_mode(&options, crate::WHISPER_GGML_ARCHITECTURE_ID),
        LongformPromptCarryMode::Disabled,
    );
    assert_eq!(
        longform_prompt_carry_mode(&options, crate::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID),
        LongformPromptCarryMode::Disabled,
    );
    assert_eq!(
        longform_prompt_carry_mode(&options, crate::QWEN3_ASR_GGML_ARCHITECTURE_ID),
        LongformPromptCarryMode::Disabled,
    );

    let disabled_mode = crate::LongFormOptions {
        mode: LongFormMode::Off,
        carry_prompt_across_slices: true,
        ..crate::LongFormOptions::default()
    };
    assert_eq!(
        longform_prompt_carry_mode(&disabled_mode, crate::WHISPER_GGML_ARCHITECTURE_ID,),
        LongformPromptCarryMode::Disabled,
    );
}

#[test]
fn execution_longform_is_present_for_implicit_long_audio() {
    let resolution =
        resolve_native_longform_policy_for_backend(None, 120.0, "", GgmlCpuGraphBackend::Cpu);
    assert_eq!(resolution.options.mode, LongFormMode::Auto);
}

#[test]
fn execution_longform_is_absent_for_short_audio() {
    let resolution =
        resolve_native_longform_policy_for_backend(None, 10.6, "", GgmlCpuGraphBackend::Cpu);
    assert!(matches!(resolution.options.mode, LongFormMode::Off));
}

#[test]
fn native_dispatch_is_reused_within_one_service_root() {
    let services = native_execution_services_for_test();
    let first = services.offline_dispatch() as *const _;
    let second = services.offline_dispatch() as *const _;
    assert_eq!(first, second);
}

#[test]
fn normalize_synthesizes_single_segment_when_model_returns_none() {
    let transcription = normalize_transcription_segments(
        Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text: "hello world".to_string(),
            segments: Vec::new(),
            longform: None,
            language: None,
            ..Default::default()
        },
        0.0,
        2.0,
    );
    assert_eq!(transcription.segments.len(), 1);
    assert_eq!(transcription.segments[0].start, 0.0);
    assert_eq!(transcription.segments[0].end, 2.0);
    assert_eq!(transcription.segments[0].text, "hello world");
}

#[test]
fn normalize_keeps_segment_timestamps_monotonic() {
    let transcription = normalize_transcription_segments(
        Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text: "a b".to_string(),
            segments: vec![
                Segment {
                    start: 0.8,
                    end: 1.0,
                    text: "a".to_string(),
                    speaker: None,
                    speaker_label: None,
                    speaker_person_id: None,
                    speaker_snapshot_label: None,
                    words: Vec::new(),
                },
                Segment {
                    start: 0.5,
                    end: 0.7,
                    text: "b".to_string(),
                    speaker: None,
                    speaker_label: None,
                    speaker_person_id: None,
                    speaker_snapshot_label: None,
                    words: Vec::new(),
                },
            ],
            longform: None,
            language: None,
            ..Default::default()
        },
        0.0,
        2.0,
    );
    assert_eq!(transcription.segments.len(), 2);
    assert!(transcription.segments[1].start >= transcription.segments[0].end);
    assert!(transcription.segments[1].end >= transcription.segments[1].start);
}

#[test]
fn normalize_expands_single_short_segment_to_audio_duration() {
    let transcription = normalize_transcription_segments(
        Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text: "long transcript".to_string(),
            segments: vec![Segment {
                start: 0.0,
                end: 1.0,
                text: "long transcript".to_string(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            }],
            longform: None,
            language: None,
            ..Default::default()
        },
        0.0,
        120.0,
    );
    assert_eq!(transcription.segments.len(), 1);
    assert_eq!(transcription.segments[0].end, 120.0);
}

#[test]
fn normalize_keeps_single_segment_when_end_is_already_near_duration() {
    let transcription = normalize_transcription_segments(
        Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text: "near full".to_string(),
            segments: vec![Segment {
                start: 0.0,
                end: 11.5,
                text: "near full".to_string(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            }],
            longform: None,
            language: None,
            ..Default::default()
        },
        0.0,
        12.0,
    );
    assert_eq!(transcription.segments.len(), 1);
    assert_eq!(transcription.segments[0].end, 11.5);
}

/// Real-recording regression for diarization attribution granularity: the
/// X-ASR batch path emits one monolithic transcript segment, which used to
/// collapse a 2-speaker recording into a single SPEAKER_xx segment. The
/// recording is the user speaking at both ends (~1.4-3.5s and ~16.0-17.8s)
/// with a video playing in the middle (~5.8-13.9s), so verbose_json must
/// show >=3 segments with >=2 distinct speakers in an A/B/A bookend shape.
#[test]
#[ignore = "host-local: requires the X-ASR q8_0 pack, the redimnet diarize pack, and tmp/diar-real-case-1781172161.wav"]
fn real_recording_diarization_splits_monolithic_segment_into_speaker_turns() {
    let pack = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/xasr-test/out/xasr-zh-en-onnx-q8_0.oasr");
    let wav = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/diar-real-case-1781172161.wav");
    if !pack.exists() || !wav.exists() {
        eprintln!(
            "skipping: pack ({}) or wav ({}) absent",
            pack.display(),
            wav.display()
        );
        return;
    }
    if !crate::diarize::vad_diarization_available() {
        eprintln!("skipping: speaker-embedder diarize pack not installed");
        return;
    }
    let pack = pack.canonicalize().expect("pack path must canonicalize");
    let request = TranscriptionRequest::new(
        wav.canonicalize().expect("wav path must canonicalize"),
        "xasr-zh-en",
    )
    .with_model_pack_path(Some(pack))
    .with_voice_id(true);
    let transcription = run_native_transcription(request, native_execution_services_for_test())
        .expect("diarized transcription must succeed");

    let rendered = crate::format::render_transcription(
        &transcription,
        crate::format::ResponseFormat::VerboseJson,
    )
    .expect("verbose_json must render");
    let parsed: serde_json::Value =
        serde_json::from_str(&rendered).expect("verbose_json must parse");
    let segments = parsed["segments"]
        .as_array()
        .expect("segments array")
        .clone();
    assert!(
        segments.len() >= 3,
        "user/video/user bookends must yield >=3 segments, got {segments:?}"
    );

    let speakers: Vec<&str> = segments
        .iter()
        .map(|segment| segment["speaker"].as_str().expect("every segment labeled"))
        .collect();
    let distinct: std::collections::BTreeSet<&str> = speakers.iter().copied().collect();
    assert!(
        distinct.len() >= 2,
        "expected >=2 distinct speakers, got {speakers:?}"
    );

    // Bookend shape: the first and last segments are the same (user)
    // speaker, and the middle (video) speaker is someone else.
    let first = *speakers.first().expect("first segment");
    let last = *speakers.last().expect("last segment");
    assert_eq!(
        first, last,
        "the user's bookend speech must share one speaker, got {speakers:?}"
    );
    assert!(
        speakers.iter().any(|speaker| *speaker != first),
        "the video middle must be a different speaker, got {speakers:?}"
    );

    // Segments must stay ordered with no time travel and no overlap: a
    // glued punctuation word emitted late into the inter-turn gap must not
    // drag one piece's end past the next piece's start.
    let mut previous_start = f64::MIN;
    let mut previous_end = f64::MIN;
    for segment in &segments {
        let start = segment["start"].as_f64().expect("start");
        let end = segment["end"].as_f64().expect("end");
        assert!(start >= previous_start, "segments must stay ordered");
        assert!(end >= start);
        assert!(
            start >= previous_end,
            "split segments must not overlap: previous end {previous_end} > start {start}"
        );
        previous_start = start;
        previous_end = end;
    }

    // Word timestamps were forced internally for the split; the request
    // did not ask for them, so they must not leak into the output.
    for segment in &segments {
        assert!(
            segment.get("words").is_none(),
            "forced word timestamps must be stripped: {segment}"
        );
    }
}

// --- long-form VAD provider resolution (Stream-VAD is the sole engine) ---

#[test]
fn resolve_longform_vad_provider_always_resolves_stream_vad() {
    let options = crate::LongFormOptions::default();
    let (_, label) = resolve_longform_vad_provider(
        &options,
        GgmlCpuGraphBackend::Cpu,
        crate::device::execution_policy::ExecutionPlacement::CpuOnly,
    )
    .expect("Stream-VAD must resolve in tests");
    assert_eq!(label, "firered-stream-cpu");
}

// --- real-audio long-form slicing smoke test ---

fn jfk_wav_path() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav")
}

fn zh_wav_path() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/zh_sample.wav")
}

fn assert_stream_vad_slices_real_audio_without_panicking(wav_path: std::path::PathBuf) {
    let samples = load_wav_16khz_mono_f32_v0(
        &wav_path,
        "longform VAD smoke test",
        "longform VAD smoke test",
    )
    .expect("load wav fixture");

    let mut options = crate::LongFormOptions {
        mode: LongFormMode::Vad,
        ..crate::LongFormOptions::default()
    };
    // Keep the fixture (11-20s) comfortably above the min chunk size so
    // `Vad` mode actually exercises slicing rather than the `total <=
    // chunk_samples` single-slice shortcut.
    options.chunk_seconds = 2.0;
    let (provider, label) = resolve_longform_vad_provider(
        &options,
        GgmlCpuGraphBackend::Cpu,
        crate::device::execution_policy::ExecutionPlacement::CpuOnly,
    )
    .expect("Stream-VAD's vendored weights must load in tests");
    assert_eq!(
        label, "firered-stream-cpu",
        "Stream-VAD's vendored weights must load in tests"
    );

    let plan = plan_longform_slices(&samples, 16_000, &options, Some(provider.as_ref()))
        .unwrap_or_else(|error| panic!("{label} produced an invalid slice plan: {error}"));
    assert!(
        !plan.slices.is_empty(),
        "{label} must produce at least one slice for {}",
        wav_path.display()
    );
    for slice in &plan.slices {
        assert!(slice.end_sample > slice.start_sample);
        assert!(slice.end_sample <= plan.total_samples);
    }
}

#[test]
fn stream_vad_slices_real_jfk_audio_without_panicking() {
    assert_stream_vad_slices_real_audio_without_panicking(jfk_wav_path());
}

#[test]
fn stream_vad_slices_real_zh_audio_without_panicking() {
    assert_stream_vad_slices_real_audio_without_panicking(zh_wav_path());
}

fn segment(start: f32, end: f32, text: &str) -> Segment {
    Segment {
        start,
        end,
        text: text.to_string(),
        speaker: None,
        speaker_label: None,
        speaker_person_id: None,
        speaker_snapshot_label: None,
        words: vec![WordTimestamp {
            word: text.to_string(),
            start,
            end,
            confidence: Some(0.9),
        }],
    }
}

/// A single decode unit stays one scope, so its source's own numbering is
/// authoritative and nothing gets renumbered.
#[test]
fn absent_scope_provenance_is_one_scope() {
    let mut segments = vec![segment(0.0, 1.0, "a"), segment(1.0, 2.0, "b")];
    let scopes = speaker_scopes_by_provenance(&mut segments, &[], &[]).unwrap();
    assert_eq!(scopes.len(), 1);
    assert_eq!(scopes[0].segments.len(), 2);

    let mut segments = vec![segment(0.0, 1.0, "a")];
    let scopes = speaker_scopes_by_provenance(&mut segments, &[Some(0)], &[]).unwrap();
    assert_eq!(scopes.len(), 1);
}

/// Each slice's segments land in that slice's scope, and every scope is a
/// contiguous run so no segment can be assigned to two scopes.
#[test]
fn segments_are_cut_into_the_scope_that_decoded_them() {
    let mut segments = vec![
        segment(0.0, 10.0, "a"),
        segment(10.0, 20.0, "b"),
        segment(180.5, 190.0, "c"),
        segment(360.0, 370.0, "d"),
    ];
    let scopes =
        speaker_scopes_by_provenance(&mut segments, &[Some(0), Some(0), Some(1), Some(2)], &[])
            .unwrap();
    let sizes: Vec<usize> = scopes.iter().map(|scope| scope.segments.len()).collect();
    assert_eq!(sizes, vec![2, 1, 1]);
}

/// A segment retained from the earlier owner of an overlap can have a
/// midpoint after the next slice started. Exact decode provenance keeps it
/// in the earlier label namespace instead of guessing from that midpoint.
#[test]
fn overlapping_slice_midpoints_do_not_change_scope_provenance() {
    let mut segments = vec![
        segment(29.6, 29.9, "owned by the first slice"),
        segment(30.1, 30.4, "owned by the second slice"),
    ];
    let scopes = speaker_scopes_by_provenance(&mut segments, &[Some(0), Some(1)], &[]).unwrap();
    let sizes: Vec<usize> = scopes.iter().map(|scope| scope.segments.len()).collect();
    assert_eq!(sizes, vec![1, 1]);
    assert_eq!(scopes[0].segments[0].text, "owned by the first slice");
}

#[test]
fn invalid_scope_provenance_fails_closed() {
    let mut missing = vec![segment(0.0, 1.0, "a")];
    assert!(
        speaker_scopes_by_provenance(&mut missing, &[None], &[]).is_err(),
        "a local speaker label without a decode scope must not be merged"
    );

    let mut backwards = vec![segment(0.0, 1.0, "a"), segment(1.0, 2.0, "b")];
    assert!(
        speaker_scopes_by_provenance(&mut backwards, &[Some(2), Some(1)], &[]).is_err(),
        "scope provenance must remain ordered with assembled segments"
    );
}

fn item(text: &str, start_time_s: f64, end_time_s: f64) -> ForcedAlignItem {
    ForcedAlignItem {
        text: text.to_string(),
        start_time_s,
        end_time_s,
        start_log_prob: 0.0,
        end_log_prob: 0.0,
    }
}

#[test]
fn assign_aligned_words_replaces_words_within_one_segment() {
    let mut segments = vec![segment(0.0, 2.0, "hello world")];
    let items = vec![item("hello", 0.1, 0.4), item("world", 0.5, 0.9)];

    assign_aligned_words_to_segments(&mut segments, &items);

    let words = &segments[0].words;
    assert_eq!(words.len(), 2);
    assert_eq!(words[0].word, "hello");
    assert_eq!(words[0].start, 0.1);
    assert_eq!(words[0].end, 0.4);
    assert_eq!(words[0].confidence, None);
    assert_eq!(words[1].word, "world");
}

#[test]
fn assign_aligned_words_distributes_across_segments_by_start_time() {
    let mut segments = vec![segment(0.0, 1.0, "hi"), segment(1.0, 2.0, "there")];
    let items = vec![item("hi", 0.1, 0.5), item("there", 1.2, 1.6)];

    assign_aligned_words_to_segments(&mut segments, &items);

    assert_eq!(segments[0].words.len(), 1);
    assert_eq!(segments[0].words[0].word, "hi");
    assert_eq!(segments[1].words.len(), 1);
    assert_eq!(segments[1].words[0].word, "there");
}

#[test]
fn assign_aligned_words_leaves_segments_untouched_when_items_empty() {
    let mut segments = vec![segment(0.0, 1.0, "hi")];
    let original_words = segments[0].words.clone();

    assign_aligned_words_to_segments(&mut segments, &[]);

    assert_eq!(segments[0].words, original_words);
}

#[test]
fn forced_alignment_uses_each_decode_segments_bounded_pcm_view() {
    let first = segment(0.0, 30.0, "first");
    let second = segment(30.0, 59.71, "second");
    let audio_samples = 955_360;

    assert_eq!(
        forced_alignment_segment_sample_range(&first, audio_samples),
        Some(0..480_000)
    );
    assert_eq!(
        forced_alignment_segment_sample_range(&second, audio_samples),
        Some(480_000..955_360)
    );
}

#[test]
fn local_forced_alignment_is_mapped_back_to_the_recording_clock() {
    let mut target = segment(30.0, 32.0, "hello world");
    let items = vec![item("hello", 0.1, 0.4), item("world", 0.5, 2.4)];

    assign_local_aligned_words(&mut target, &items);

    assert_eq!(target.words.len(), 2);
    assert_eq!(target.words[0].start, 30.1);
    assert_eq!(target.words[0].end, 30.4);
    assert_eq!(target.words[0].confidence, Some(1.0));
    assert_eq!(target.words[1].start, 30.5);
    assert_eq!(target.words[1].end, 32.0);
    assert_eq!(target.words[1].confidence, Some(1.0));
}

#[test]
fn measured_file_plan_does_not_apply_to_other_workloads() {
    let request = || {
        crate::TranscriptionRequest::new("clip.wav", "tiny")
            .with_source(crate::RequestSource::CliTranscribe)
            .with_punctuation(true)
    };
    assert!(accepts_file_calibration(&request(), Some(true)));
    assert!(!accepts_file_calibration(&request(), Some(false)));
    assert!(accepts_file_calibration(
        &request().with_punctuation(false),
        Some(false)
    ));
    assert!(!accepts_file_calibration(
        &request().with_task(Some(crate::TranscriptionTask::Translate)),
        None
    ));
    assert!(!accepts_file_calibration(
        &request().with_language(Some("fr".to_string())),
        None
    ));
    assert!(!accepts_file_calibration(
        &request().with_inference_threads(Some(1)),
        None
    ));
    let mut with_speakers = request();
    with_speakers.anonymous_diarize = true;
    assert!(!accepts_file_calibration(&with_speakers, None));
    let maximum = (crate::NativeBackendBatch::MAX_CLIP_SECONDS * 16_000.0) as usize;
    assert!(!crate::NativeBackendBatch::short_sample_count(0));
    assert!(crate::NativeBackendBatch::short_sample_count(maximum));
    assert!(!crate::NativeBackendBatch::short_sample_count(maximum + 1));
}

#[test]
fn should_run_punctuation_stage_requires_both_opt_in_and_unpunctuated_capability() {
    // The stage only runs when the request has not opted out AND the
    // model's capability is honestly `Some(false)` -- an unknown or
    // already-punctuated model is never re-punctuated, and an explicit
    // opt-out wins even for an unpunctuated model.
    assert!(should_run_punctuation_stage(true, Some(false)));
    assert!(!should_run_punctuation_stage(false, Some(false)));
    assert!(!should_run_punctuation_stage(true, Some(true)));
    assert!(!should_run_punctuation_stage(true, None));
}

#[test]
fn punctuation_capability_is_derived_from_selected_architecture() {
    // Dolphin's cn-dialect training corpus is honestly unpunctuated.
    assert_eq!(
        emits_punctuation_for_model_architecture(crate::arch::DOLPHIN_GGML_ARCHITECTURE_ID),
        Some(false)
    );
    assert_eq!(
        emits_punctuation_for_model_architecture(crate::arch::WHISPER_GGML_ARCHITECTURE_ID),
        Some(true)
    );
    assert_eq!(
        emits_punctuation_for_model_architecture("unknown-architecture"),
        None
    );
}

#[test]
fn apply_punctuation_stage_leaves_transcription_unchanged_when_stage_does_not_run() {
    // An unknown selected architecture (`None`) means the stage never runs,
    // regardless of the FireRedPunc pack's install state on this machine --
    // fail-closed, never fabricated punctuation.
    let transcription = Transcription {
        truncated_decodes: Vec::new(),
        unnamed_speakers: Vec::new(),
        text: "hello world".to_string(),
        segments: vec![Segment {
            start: 0.0,
            end: 1.0,
            text: "hello world".to_string(),
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words: Vec::new(),
        }],
        longform: None,
        language: None,
        ..Default::default()
    };
    let unchanged = apply_punctuation_stage_if_applicable(
        transcription.clone(),
        None,
        true,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(unchanged, transcription);

    // Explicit opt-out short-circuits before any pack resolution too.
    let unchanged = apply_punctuation_stage_if_applicable(
        transcription.clone(),
        None,
        false,
        GgmlCpuGraphBackend::Cpu,
    );
    assert_eq!(unchanged, transcription);
}

fn tiny_whisper_preflight(dir: &Path) -> GgufRuntimeSourcePreflight {
    let pack_path = dir.join("whisper.oasr");
    let mut metadata = std::collections::BTreeMap::new();
    metadata.insert(
        crate::arch::GENERAL_ARCHITECTURE_KEY.to_string(),
        crate::arch::WHISPER_GGML_ARCHITECTURE_ID.to_string(),
    );
    crate::testing::write_tiny_gguf_runtime_source(
        &pack_path,
        &crate::testing::TinyGgufFixtureSpec::new(metadata),
    )
    .expect("write tiny whisper fixture");
    let runtime_source = crate::ggml_runtime::validate_ggml_runtime_source_path(&pack_path)
        .expect("validate tiny fixture path");
    load_runtime_source_metadata_and_tensor_index_from_source(&runtime_source)
        .expect("load tiny fixture preflight")
}

fn execution_policy_test_fixture(
    dir: &Path,
    executor: std::sync::Arc<dyn GgmlAsrViewExecutor>,
) -> (
    GgmlAsrExecutionDispatch,
    VerifiedPack,
    GgmlFamilyAdapterDescriptor,
) {
    let preflight = tiny_whisper_preflight(dir);
    let verified_pack = VerifiedPack::from_unverified_preflight_for_test(
        preflight,
        crate::arch::WHISPER_GGML_ARCHITECTURE_ID,
    );
    let dispatch = GgmlAsrExecutionDispatch::default()
        .with_view_executor_for_adapter(crate::WHISPER_GGML_ADAPTER_ID, executor);
    (
        dispatch,
        verified_pack,
        crate::arch::builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID),
    )
}

struct TypedCandidateFailureStubExecutor {
    calls: Mutex<Vec<GgmlAsrBackendPreference>>,
    record_typed_failure: bool,
}

impl TypedCandidateFailureStubExecutor {
    fn new(record_typed_failure: bool) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            record_typed_failure,
        }
    }

    fn calls(&self) -> Vec<GgmlAsrBackendPreference> {
        self.calls.lock().unwrap().clone()
    }
}

impl GgmlAsrViewExecutor for TypedCandidateFailureStubExecutor {
    fn executor_id(&self) -> &'static str {
        "typed-candidate-failure-stub"
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn evict_prepared_runtime_content_id(&self, _pack_content_id: &str) {}

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.calls.lock().unwrap().push(request.backend_preference);
        if request.backend_preference == GgmlAsrBackendPreference::CpuOnly {
            return Ok(GgmlAsrExecutionResult {
                transcription: Transcription {
                    truncated_decodes: Vec::new(),
                    unnamed_speakers: Vec::new(),
                    text: "cpu-success".to_string(),
                    segments: Vec::new(),
                    longform: None,
                    language: None,
                    ..Default::default()
                },
                carry_context: None,
                decode_truncation: None,
            });
        }
        if self.record_typed_failure {
            crate::models::native_execution_services::record_current_execution_candidate_failure(
                ExecutionCandidateFailure::capacity(
                    "stub-allocation",
                    "typed capacity fact independent of the returned error text",
                ),
            );
        }
        Err(GgmlAsrExecutionError::ExecutorFailed {
            executor_id: self.executor_id(),
            adapter_id: request.selected_family.adapter_id,
            reason: "opaque failure text with no allocation marker".to_string(),
        })
    }
}

fn policy_test_candidate(
    provider: crate::ExecutionProvider,
    stable_id: &str,
    placement: ExecutionPlacement,
) -> ExecutionCandidate {
    let kind = if placement == ExecutionPlacement::CpuOnly {
        crate::RouteDeviceKind::Cpu
    } else {
        crate::RouteDeviceKind::Accelerated
    };
    ExecutionCandidate {
        device: crate::device::execution_policy::ExecutionDeviceSnapshot {
            route: crate::ResolvedExecutionRoute {
                provider,
                stable_id: stable_id.to_string(),
                registry_ordinal: 0,
                kind,
                addressability: crate::DeviceAddressability::NotExactlyAddressable {
                    reason: "test candidate",
                },
            },
            ggml_kind: if placement == ExecutionPlacement::CpuOnly {
                crate::GgmlBackendKind::Cpu
            } else {
                crate::GgmlBackendKind::Gpu
            },
            memory: None,
            buffer_alignment: None,
        },
        placement,
    }
}

#[test]
fn reusable_compact_is_isolated_to_serial_qwen_cuda_and_metal() {
    use crate::models::native_execution_services::install_execution_receipt_collector;
    let mut options = GgmlAsrExecutionOptions::default();
    let qwen = crate::QWEN3_ASR_GGML_ADAPTER_ID;
    let mut cuda = policy_test_candidate(
        ExecutionProvider::Cuda,
        "CUDA0",
        ExecutionPlacement::FullDevice,
    );
    let mut metal = policy_test_candidate(
        ExecutionProvider::Metal,
        "MTL0",
        ExecutionPlacement::FullDevice,
    );
    for descriptor in crate::arch::OpenAsrArchitectureRegistry::with_builtins().descriptors() {
        let id = descriptor.identity.adapter_id;
        for candidate in [&cuda, &metal] {
            assert_eq!(
                reusable_compact_for_request(id, candidate, &options),
                id == qwen,
                "{id}"
            );
        }
    }
    for provider in [
        ExecutionProvider::Cpu,
        ExecutionProvider::Hip,
        ExecutionProvider::Vulkan,
    ] {
        let other =
            policy_test_candidate(provider, provider.as_str(), ExecutionPlacement::FullDevice);
        assert!(!reusable_compact_for_request(qwen, &other, &options));
    }
    for candidate in [&mut cuda, &mut metal] {
        candidate.placement = ExecutionPlacement::Hybrid;
        assert!(!reusable_compact_for_request(qwen, candidate, &options));
        candidate.placement = ExecutionPlacement::FullDevice;
        options.serve_batch.max_native_sessions = 2;
        assert!(!reusable_compact_for_request(qwen, candidate, &options));
        options.serve_batch.max_native_sessions = 1;
    }
    let receipt = crate::NativeExecutionReceiptCollector::new();
    receipt.enable_full_graph_trace();
    let _scope = install_execution_receipt_collector(Some(receipt.clone()));
    assert!(!reusable_compact_for_request(qwen, &cuda, &options));
    assert!(reusable_compact_for_request(qwen, &metal, &options));
    receipt.enable_full_logits_trace();
    assert!(!reusable_compact_for_request(qwen, &cuda, &options));
    assert!(!reusable_compact_for_request(qwen, &metal, &options));
}

fn typed_fallback_test_plan() -> ExecutionPlan {
    ExecutionPlan::for_test(
        ExecutionIntent::Auto,
        vec![
            policy_test_candidate(
                crate::ExecutionProvider::Vulkan,
                "VulkanTest0",
                ExecutionPlacement::Hybrid,
            ),
            policy_test_candidate(
                crate::ExecutionProvider::Cpu,
                "CPU",
                ExecutionPlacement::CpuOnly,
            ),
        ],
    )
}

fn optional_punctuation_test_transcription() -> Transcription {
    Transcription {
        truncated_decodes: Vec::new(),
        unnamed_speakers: Vec::new(),
        text: "raw transcript".to_string(),
        segments: Vec::new(),
        longform: None,
        language: None,
        ..Default::default()
    }
}

#[test]
fn optional_punctuation_preserves_asr_after_typed_candidates_are_exhausted() {
    let original = optional_punctuation_test_transcription();
    let error = PolicyResolvedAuxRuntimeError::CandidatesExhausted {
        stage: "firered-punctuation",
        failure: ExecutionCandidateFailure::capacity("test-punctuation", "full"),
        source: None,
    };

    let resolved = finish_optional_punctuation_stage(original.clone(), Err(error))
        .expect("optional punctuation exhaustion must preserve ASR");

    assert_eq!(resolved, original);
}

#[test]
fn optional_punctuation_does_not_hide_empty_plan_invariant() {
    let error = PolicyResolvedAuxRuntimeError::EmptyPlan {
        stage: "firered-punctuation",
    };

    let result =
        finish_optional_punctuation_stage(optional_punctuation_test_transcription(), Err(error));

    assert!(matches!(result, Err(BackendError::NativeFailClosed { .. })));
}

#[test]
fn optional_punctuation_never_swallows_typed_cancellation() {
    let error = PolicyResolvedAuxRuntimeError::Operation(BackendError::TranscriptionCanceled);

    let result =
        finish_optional_punctuation_stage(optional_punctuation_test_transcription(), Err(error));

    assert!(matches!(result, Err(BackendError::TranscriptionCanceled)));
}

#[test]
#[ignore = "host-local: needs OPENASR_FIRERED_PUNC_PACK and OPENASR_AUX_BENCH_TEXT"]
fn firered_punctuation_actor_fifteen_minute_and_cancel_endurance() {
    crate::testing::external_test_fixture_path(
        "OPENASR_FIRERED_PUNC_PACK",
        "FireRedPunc actor endurance pack",
    )
    .expect("OPENASR_FIRERED_PUNC_PACK");
    let text_path = crate::testing::external_test_fixture_path(
        "OPENASR_AUX_BENCH_TEXT",
        "private auxiliary-model benchmark transcript",
    )
    .expect("OPENASR_AUX_BENCH_TEXT");
    let segment_text = std::fs::read_to_string(text_path).expect("read benchmark transcript");
    let segment_text = segment_text.trim().to_string();
    assert!(!segment_text.is_empty());

    let make_transcription = || {
        let segments = (0..60)
            .map(|index| {
                segment(
                    index as f32 * 15.0,
                    (index + 1) as f32 * 15.0,
                    &segment_text,
                )
            })
            .collect::<Vec<_>>();
        Transcription {
            text: segments
                .iter()
                .map(|segment| segment.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            segments,
            ..Default::default()
        }
    };
    let progress_for = || {
        ProgressReporter::install(
            None,
            ProgressPlan::build(ProgressPlanInput {
                audio_duration_s: 900.0,
                voice_id: false,
                external_diarize: false,
                segmenter: ProgressSegmenterKind::Auto,
                punctuate: true,
                align: false,
                backend: ProgressBackendClass::AutoOrCpu,
                persist: false,
            }),
        )
    };
    let services = native_execution_services_for_test();
    let backend_label =
        std::env::var("OPENASR_AUX_BENCH_BACKEND").unwrap_or_else(|_| "cpu".to_string());
    let request_intent = execution_intent_from_backend_env(Some(&backend_label))
        .expect("OPENASR_AUX_BENCH_BACKEND must name a supported backend");
    let detached =
        crate::RequestExecutionContext::uncancellable("FireRedPunc host-local endurance run");
    let progress = progress_for();
    let execution_placement = crate::GgmlExecutionTelemetryCollector::new();
    let _execution_placement_guard = execution_placement.install();
    let started = Instant::now();
    let punctuated = apply_punctuation_stage_with_policy(
        make_transcription(),
        Some(false),
        true,
        services.as_ref(),
        &request_intent,
        &detached,
        &progress,
    )
    .expect("punctuate fifteen-minute-equivalent transcript");
    let elapsed_seconds = started.elapsed().as_secs_f64();
    let observed = execution_placement.snapshot();
    let output_sha256 = crate::testing::benchmark_sha256_bytes(
        punctuated
            .segments
            .iter()
            .map(|segment| segment.text.as_bytes()),
    );
    let memory = crate::metrics::process_memory_snapshot();
    let peak_rss_bytes = memory.peak_rss_bytes.unwrap_or(0);
    let current_rss_bytes = memory.current_rss_bytes.unwrap_or(0);
    let phys_footprint_bytes = memory.current_phys_footprint_bytes.unwrap_or(0);
    let peak_phys_footprint_bytes = memory.peak_phys_footprint_bytes.unwrap_or(0);
    eprintln!(
        "AUX_MODEL_ENDURANCE model=fireredpunc backend={backend_label} represented_audio_seconds=900.000000 elapsed_seconds={elapsed_seconds:.6} peak_rss_bytes={peak_rss_bytes} current_rss_bytes={current_rss_bytes} phys_footprint_bytes={phys_footprint_bytes} peak_phys_footprint_bytes={peak_phys_footprint_bytes} observed_compute_nodes={:?} segments={} output_sha256={output_sha256}",
        observed.observed_compute_nodes_by_backend,
        punctuated.segments.len(),
    );
    assert_eq!(punctuated.segments.len(), 60);
    if backend_label.eq_ignore_ascii_case("metal") {
        assert!(
            !observed.observed_compute_nodes_by_backend.is_empty()
                && observed
                    .observed_compute_nodes_by_backend
                    .keys()
                    .all(|backend| {
                        let backend = backend.to_ascii_lowercase();
                        backend.starts_with("mtl") || backend.contains("metal")
                    }),
            "explicit Metal FireRedPunc product route observed non-Metal compute: {:?}",
            observed.observed_compute_nodes_by_backend
        );
    }

    // Reuse the now-warm actor and cancel while its first long segment is
    // in flight. The actor republishes this request's ggml cancel flag on
    // its owner thread; the optional-stage policy must preserve the typed
    // terminal status instead of silently returning raw ASR text.
    let control = Arc::new(crate::api::backend::TranscriptionControl::new());
    let execution_context = Arc::new(crate::RequestExecutionContext::new(
        None,
        Arc::clone(&control),
    ));
    let cancel_services = Arc::clone(&services);
    let cancel_context = Arc::clone(&execution_context);
    let cancel_input = make_transcription();
    let (result_tx, result_rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let _abort_guard = cancel_context
            .control
            .arm_for_native_decode_if_cancellable();
        let progress = progress_for();
        let result = apply_punctuation_stage_with_policy(
            cancel_input,
            Some(false),
            true,
            cancel_services.as_ref(),
            &ExecutionIntent::CpuOnly,
            cancel_context.as_ref(),
            &progress,
        );
        let _ = result_tx.send(result);
    });
    std::thread::sleep(std::time::Duration::from_millis(50));
    control.request_cancel();
    let error = result_rx
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("canceled punctuation actor must not hang")
        .expect_err("canceled punctuation actor must fail closed");
    assert!(matches!(error, BackendError::TranscriptionCanceled));
}

#[test]
fn forced_alignment_graph_abort_maps_to_typed_cancellation() {
    let control = Arc::new(crate::api::backend::TranscriptionControl::new());
    let execution_context = crate::RequestExecutionContext::new(None, Arc::clone(&control));
    control.request_cancel();

    assert!(matches!(
        forced_alignment_error_to_backend(
            &execution_context,
            "segment 2: arbitrary graph failure".to_string(),
        ),
        BackendError::TranscriptionCanceled
    ));

    let detached =
        crate::RequestExecutionContext::uncancellable("cooperative-cancel reason mapping test");
    assert!(matches!(
        forced_alignment_error_to_backend(
            &detached,
            "segment 2: ggml graph compute aborted by cancel request".to_string(),
        ),
        BackendError::TranscriptionCanceled
    ));
    assert!(matches!(
        forced_alignment_error_to_backend(
            &detached,
            "segment 2: malformed timestamp head".to_string(),
        ),
        BackendError::WordTimestampAlignmentFailed { .. }
    ));
}

#[test]
fn every_required_auxiliary_stage_fails_closed_after_typed_exhaustion() {
    for stage in [
        "qwen3-forced-aligner",
        "speaker-attribution",
        "longform-vad",
        "speaker-identity",
    ] {
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let error = run_auxiliary_stage_with_policy(
            native_execution_services_for_test().as_ref(),
            &typed_fallback_test_plan(),
            stage,
            auxiliary_stage_activation_quote_for_test(stage),
            |_| {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                crate::models::native_execution_services::record_current_execution_candidate_failure(
                    ExecutionCandidateFailure::capacity("test-required-aux", "full"),
                );
                Ok::<(), BackendError>(())
            },
        )
        .expect_err("required auxiliary stage must retain typed exhaustion");
        assert!(matches!(
            error,
            PolicyResolvedAuxRuntimeError::CandidatesExhausted { .. }
        ));

        let error = required_auxiliary_stage_error(error);
        let BackendError::NativeFailClosed { reason } = error else {
            panic!("{stage} typed exhaustion must fail closed");
        };
        assert!(reason.contains(stage), "{stage}: {reason}");
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "{stage} must exhaust both approved candidates before failing"
        );
    }
}

#[test]
fn typed_candidate_failure_retries_without_parsing_error_text() {
    let dir = tempfile::tempdir().unwrap();
    let executor = Arc::new(TypedCandidateFailureStubExecutor::new(true));
    let (dispatch, verified_pack, family) =
        execution_policy_test_fixture(dir.path(), executor.clone());
    let services = native_execution_services_for_test();
    let progress = DecodeProgress::begin(ProgressReporter::install(None, test_plan(false)), 160);
    let (result, fallback) = run_dispatch_once_with_progress_and_policy(
        &dispatch,
        &services,
        &verified_pack,
        &family,
        vec![0.0; 160].into(),
        GgmlAsrExecutionOptions::default(),
        &typed_fallback_test_plan(),
        crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        &uncancellable_execution_context_for_test(),
        &progress,
        160,
        "typed-fallback-test",
    )
    .expect("typed capacity failure should advance to CPU under Auto");
    assert_eq!(result.transcription.text, "cpu-success");
    assert!(fallback.is_some());
    assert_eq!(
        executor.calls(),
        vec![
            GgmlAsrBackendPreference::Accelerated,
            GgmlAsrBackendPreference::CpuOnly,
        ]
    );
}

#[test]
fn identical_error_without_typed_failure_never_retries() {
    let dir = tempfile::tempdir().unwrap();
    let executor = Arc::new(TypedCandidateFailureStubExecutor::new(false));
    let (dispatch, verified_pack, family) =
        execution_policy_test_fixture(dir.path(), executor.clone());
    let services = native_execution_services_for_test();
    let progress = DecodeProgress::begin(ProgressReporter::install(None, test_plan(false)), 160);
    let error = run_dispatch_once_with_progress_and_policy(
        &dispatch,
        &services,
        &verified_pack,
        &family,
        vec![0.0; 160].into(),
        GgmlAsrExecutionOptions::default(),
        &typed_fallback_test_plan(),
        crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        &uncancellable_execution_context_for_test(),
        &progress,
        160,
        "untyped-failure-test",
    )
    .expect_err("ordinary executor failure must fail closed on its candidate");
    assert!(error.to_string().contains("opaque failure text"));
    assert_eq!(
        executor.calls(),
        vec![GgmlAsrBackendPreference::Accelerated]
    );
}

// ---- P1 concurrent slice pipeline ----

#[test]
fn capacity_gate_caps_by_slice_count_and_never_returns_zero() {
    // Plenty of memory: width is bounded only by the slice count.
    assert_eq!(
        offline_capped_width(4, 2, Some(64 << 30), 1 << 20, 0),
        2,
        "cannot run more workers than there are slices"
    );
    // Tight memory: only one worker fits, and the gate floors at 1 (serial),
    // never 0. Serial allocation is still subject to admission.
    assert_eq!(
        offline_capped_width(4, 8, Some(1_200 << 20), 1 << 30, 512 << 20),
        1,
        "one worker's worth of head-room -> serial, never zero"
    );
    // Enough memory for exactly three workers.
    assert_eq!(
        offline_capped_width(4, 8, Some((3 << 30) + (512 << 20)), 1 << 30, 512 << 20),
        3
    );
    // An unavailable probe or invalid estimate cannot justify more workers.
    assert_eq!(offline_capped_width(3, 8, None, 1 << 30, 512 << 20), 1);
    assert_eq!(offline_capped_width(3, 8, Some(1 << 30), 0, 0), 1);
    // A width-1 request is always serial regardless of memory.
    assert_eq!(offline_capped_width(1, 8, Some(64 << 30), 1 << 20, 0), 1);
}

#[test]
fn offline_window_matches_checkout_scope_device_and_placement() {
    use crate::models::native_execution_services::install_native_execution_scope;
    use crate::models::runtime_cache_coordinator::PackContentKey;
    let dir = tempfile::tempdir().unwrap();
    let pack = tiny_whisper_preflight(dir.path());
    let services = native_execution_services_for_test();
    let other = native_execution_services_for_test();
    let first = policy_test_candidate(
        ExecutionProvider::Vulkan,
        "gpu0",
        ExecutionPlacement::FullDevice,
    );
    let _ambient = install_native_execution_scope(other.scope_id());
    let planned = offline_weight_key(&services, &pack, &first).unwrap();
    let current = || PackContentKey::for_runtime_source(pack.runtime_source());
    assert_ne!(planned.0, current());
    assert_eq!(current().execution_scope_id, Some(other.scope_id()));
    {
        let _inside = install_native_execution_scope(services.scope_id());
        assert_eq!(planned.0, current());
        assert_ne!(planned.0, PackContentKey::new("other-content"));
    }
    for (id, placement) in [
        ("gpu1", ExecutionPlacement::FullDevice),
        ("gpu0", ExecutionPlacement::Hybrid),
    ] {
        let changed = policy_test_candidate(ExecutionProvider::Vulkan, id, placement);
        assert_ne!(
            planned,
            offline_weight_key(&services, &pack, &changed).unwrap()
        );
    }
}

#[test]
fn offline_windows_require_all_relevant_memory_domains() {
    use ExecutionProvider::*;
    for provider in [Cpu, Metal, Cuda, Vulkan, Hip] {
        assert_eq!(offline_available_bytes(provider, None, Some(8)), None);
        assert_eq!(offline_available_bytes(provider, Some(5), Some(7)), Some(5));
        assert_eq!(offline_available_bytes(provider, Some(7), Some(5)), Some(5));
    }
    for provider in [Cpu, Metal] {
        assert_eq!(offline_available_bytes(provider, Some(5), None), Some(5));
    }
    for provider in [Cuda, Vulkan, Hip, Accelerator, Unknown] {
        assert_eq!(offline_available_bytes(provider, Some(5), None), None);
    }
}

#[test]
fn offline_windows_respect_the_ownership_budget() {
    let gib = 1_u64 << 30;
    let headroom = OFFLINE_RESERVE_BYTES;
    let joint = |resident| OfflineBatching::SharedDecoder { lanes: 8, resident };
    for (mode, available, expected) in [
        (OfflineBatching::Serial, 10 * gib, 1),
        (OfflineBatching::Pooled, 2 * gib - 1, 1),
        (OfflineBatching::Pooled, 2 * gib, 2),
        (OfflineBatching::Pooled, 10 * gib, 8),
        (OfflineBatching::CapacityKeyed, 10 * gib, 8),
        (joint(false), 0, 1),
        (joint(false), 2 * gib, 4),
        (joint(false), 3 * gib, 8),
        (joint(true), 0, 1),
        (joint(true), 2 * gib, 8),
    ] {
        assert_eq!(
            bounded_offline_window(mode, 8, gib, Some(available + headroom)),
            expected,
            "{mode:?}, {available} usable bytes"
        );
    }
    assert_eq!(
        bounded_offline_window(OfflineBatching::Pooled, 8, u64::MAX, Some(0)),
        1
    );
    assert_eq!(
        bounded_offline_window(joint(false), 2, u64::MAX, Some(u64::MAX)),
        1
    );
    for mode in [
        OfflineBatching::Pooled,
        OfflineBatching::CapacityKeyed,
        joint(true),
    ] {
        for count in [9, 17, 99] {
            assert_eq!(
                bounded_offline_window(mode, count, gib, Some(u64::MAX)),
                crate::NativeBackendBatch::MAX_FILES
            );
        }
    }
    assert_eq!(bounded_offline_window(joint(true), 8, gib, None), 1);
    assert_eq!(
        bounded_offline_window(OfflineBatching::Pooled, 8, 1, Some(gib)),
        2
    );
}

#[test]
fn automatic_slice_concurrency_is_limited_to_discrete_gpu_providers() {
    for provider in [
        crate::ExecutionProvider::Cuda,
        crate::ExecutionProvider::Hip,
        crate::ExecutionProvider::Vulkan,
    ] {
        assert_eq!(slice_pipeline_default_provider_width(4, provider), 4);
    }
    for provider in [
        crate::ExecutionProvider::Cpu,
        crate::ExecutionProvider::Metal,
        crate::ExecutionProvider::Accelerator,
        crate::ExecutionProvider::Unknown,
    ] {
        assert_eq!(slice_pipeline_default_provider_width(4, provider), 1);
    }
}

#[test]
fn requested_width_default_is_gated_on_the_run_carry_state() {
    // SAFETY: nextest runs each test in its own process, so mutating this
    // process-global env var cannot race another test.
    unsafe {
        std::env::remove_var("OPENASR_SLICE_PIPELINE_WIDTH");
    }
    // Default is serial so longform peak RSS stays at one decoder+KV.
    // Concurrent width is opt-in via OPENASR_SLICE_PIPELINE_WIDTH.
    assert_eq!(
        slice_pipeline_requested_width(LongformPromptCarryMode::Disabled, None),
        1,
        "carry-disabled run defaults to serial"
    );
    assert_eq!(
        offline_capped_width(
            slice_pipeline_requested_width(LongformPromptCarryMode::Disabled, None),
            8,
            Some(64 << 30),
            1 << 20,
            0,
        ),
        1,
    );
    assert_eq!(
        offline_capped_width(
            slice_pipeline_requested_width(LongformPromptCarryMode::Disabled, None),
            8,
            Some(1_200 << 20),
            1 << 30,
            512 << 20,
        ),
        1,
    );
    // Carry active: the concurrent path would drop the carry, so the
    // default stays on the byte-identical serial + prompt-carry path.
    assert_eq!(
        slice_pipeline_requested_width(LongformPromptCarryMode::Text, None),
        1,
        "text-carry run defaults to serial"
    );
    assert_eq!(
        slice_pipeline_requested_width(LongformPromptCarryMode::TokenHistory, None),
        1,
        "token-history-carry run defaults to serial"
    );
}

#[test]
fn file_worker_never_nests_a_slice_pipeline() {
    use crate::models::native_execution_services::{
        current_file_batch_width, install_activation_reservation_context,
    };
    assert_eq!(current_file_batch_width(), None);
    let guard =
        install_activation_reservation_context(Some(crate::ActivationReservationContext::files(8)));
    assert_eq!(current_file_batch_width(), Some(8));
    for mode in [
        LongformPromptCarryMode::Disabled,
        LongformPromptCarryMode::Text,
    ] {
        assert_eq!(slice_pipeline_requested_width(mode, Some(8)), 1);
    }
    drop(guard);
    assert_eq!(current_file_batch_width(), None);
}

#[test]
fn requested_width_env_overrides_both_directions_and_clamps() {
    // Explicit widths override the carry-gated default in both directions:
    // ">=2" forces the carry-light concurrent path onto a carry-active
    // run, and "0"/"1" pin a carry-disabled run to serial.
    for (value, expected) in [("0", 1), ("1", 1), ("2", 2), ("4", 2), ("9", 2)] {
        // SAFETY: nextest runs each test in its own process, so mutating
        // this process-global env var cannot race another test.
        unsafe {
            std::env::set_var("OPENASR_SLICE_PIPELINE_WIDTH", value);
        }
        for carry_mode in [
            LongformPromptCarryMode::Disabled,
            LongformPromptCarryMode::Text,
            LongformPromptCarryMode::TokenHistory,
        ] {
            assert_eq!(
                slice_pipeline_requested_width(carry_mode, Some(8)),
                value.parse::<usize>().unwrap().clamp(1, 8),
            );
            assert_eq!(
                slice_pipeline_requested_width(carry_mode, None),
                expected,
                "OPENASR_SLICE_PIPELINE_WIDTH={value} carry={carry_mode:?}"
            );
        }
    }
    // An unparseable value is not an explicit choice: fall back to the
    // carry-gated default rather than guessing a width.
    unsafe {
        std::env::set_var("OPENASR_SLICE_PIPELINE_WIDTH", "junk");
    }
    assert_eq!(
        slice_pipeline_requested_width(LongformPromptCarryMode::Disabled, None),
        1,
    );
    assert_eq!(
        slice_pipeline_requested_width(LongformPromptCarryMode::TokenHistory, None),
        1,
    );
    unsafe {
        std::env::remove_var("OPENASR_SLICE_PIPELINE_WIDTH");
    }
}

/// Deterministic executor for the concurrent-pipeline tests: echoes the
/// slice's audio marker (the constant its region is filled with, see
/// [`concurrent_pipeline_slices`]) back as its transcript text, so a test
/// can prove each slice's result is paired with the right slice and
/// assembled in slice order. Fails on a configured set of markers to
/// exercise error routing.
struct ConcurrentPipelineStubExecutor {
    fail_markers: std::collections::BTreeSet<i32>,
    observed_views: Option<Arc<Mutex<Vec<(usize, std::ops::Range<usize>)>>>>,
}

impl ConcurrentPipelineStubExecutor {
    fn echoing() -> Self {
        Self {
            fail_markers: std::collections::BTreeSet::new(),
            observed_views: None,
        }
    }

    fn failing_on(markers: &[i32]) -> Self {
        Self {
            fail_markers: markers.iter().copied().collect(),
            observed_views: None,
        }
    }

    fn recording_views(observed_views: Arc<Mutex<Vec<(usize, std::ops::Range<usize>)>>>) -> Self {
        Self {
            fail_markers: std::collections::BTreeSet::new(),
            observed_views: Some(observed_views),
        }
    }

    fn marker_of(request: &GgmlAsrExecutionViewRequest) -> i32 {
        request
            .prepared_audio
            .samples_f32
            .first()
            .copied()
            .unwrap_or(0.0)
            .round() as i32
    }
}

impl GgmlAsrViewExecutor for ConcurrentPipelineStubExecutor {
    fn executor_id(&self) -> &'static str {
        "concurrent-pipeline-stub"
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn evict_prepared_runtime_content_id(&self, _pack_content_id: &str) {}

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        if let Some(observed) = self.observed_views.as_ref() {
            observed.lock().unwrap().push((
                request.prepared_audio.samples_f32.backing_identity(),
                request.prepared_audio.samples_f32.range(),
            ));
        }
        let marker = Self::marker_of(request);
        if self.fail_markers.contains(&marker) {
            return Err(GgmlAsrExecutionError::ExecutorFailed {
                executor_id: "concurrent-pipeline-stub",
                adapter_id: request.selected_family.adapter_id,
                reason: format!("stub failure marker={marker}"),
            });
        }
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription {
                truncated_decodes: Vec::new(),
                unnamed_speakers: Vec::new(),
                text: format!("w{marker}"),
                segments: Vec::new(),
                longform: None,
                language: None,
                ..Default::default()
            },
            carry_context: None,
            decode_truncation: None,
        })
    }
}

/// `count` back-to-back 1000-sample slices; slice `i`'s audio region is
/// filled with the constant `(i + 1)` so the stub echoes a per-slice marker.
fn concurrent_pipeline_slices(count: usize) -> (Vec<f32>, Vec<crate::longform::AudioSlice>) {
    let slice_len = 1000usize;
    let mut audio = vec![0.0f32; count * slice_len];
    let mut slices = Vec::with_capacity(count);
    for i in 0..count {
        let start = i * slice_len;
        let end = start + slice_len;
        for sample in &mut audio[start..end] {
            *sample = (i + 1) as f32;
        }
        slices.push(crate::longform::AudioSlice {
            index: i,
            kind: AudioSliceKind::Fixed,
            start_sample: start,
            end_sample: end,
            content_start_sample: start,
            content_end_sample: end,
        });
    }
    (audio, slices)
}

#[derive(Debug)]
struct ConcurrentPipelineOutcome {
    assembled: Transcription,
    ran_any_slice: bool,
    suppressed: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_concurrent_pipeline_for_test(
    width: usize,
    audio: &[f32],
    slices: Vec<crate::longform::AudioSlice>,
    executor: Arc<dyn GgmlAsrViewExecutor>,
    execution_context: &Arc<crate::RequestExecutionContext>,
    longform_options: &crate::LongFormOptions,
    progress_id: Option<String>,
) -> Result<ConcurrentPipelineOutcome, BackendError> {
    let audio = PcmBuffer::from_vec(audio.to_vec());
    let dir = tempfile::tempdir().unwrap();
    let (dispatch, verified_pack, family) = execution_policy_test_fixture(dir.path(), executor);
    let timeline = crate::longform::TimelineMap::identity();
    let mut assembler = TranscriptAssembler::new(timeline.clone(), SegmentMergePolicy::default());
    let total: u64 = slices.iter().map(|s| s.duration_samples() as u64).sum();
    let reporter = ProgressReporter::install(progress_id.clone(), test_plan(false));
    let decode_progress = DecodeProgress::begin(reporter, total);
    let request_options = GgmlAsrExecutionOptions::default();
    let mut ran_any_slice = false;
    let mut suppressed = 0usize;
    let mut degraded = Vec::new();
    let mut truncated_slices = Vec::new();
    let mut truncated_decodes = Vec::new();
    let mut speaker_scope_count = 0usize;
    let execution_services = native_execution_services_for_test();
    let execution_plan = resolve_native_execution_plan(
        execution_services.as_ref(),
        &family,
        ExecutionIntent::CpuOnly,
    )?;
    let auto_gpu_policy =
        crate::arch::family_auto_gpu_policy_for_model_architecture(family.model_architecture);
    run_concurrent_slice_pipeline(ConcurrentSlicePipeline {
        width,
        slices,
        source_timeline: &timeline,
        plan_audio: &audio,
        dispatch: &dispatch,
        execution_services: &execution_services,
        verified_pack: &verified_pack,
        selected_family: &family,
        request_options: &request_options,
        execution_plan: &execution_plan,
        auto_gpu_policy,
        execution_context,
        longform_options,
        speaker_plan: SpeakerPlan::Off,
        decode_progress: &decode_progress,
        assembler: &mut assembler,
        ran_any_slice: &mut ran_any_slice,
        suppressed_slice_count: &mut suppressed,
        degraded_slice_fallbacks: &mut degraded,
        truncated_slices: &mut truncated_slices,
        truncated_decodes: &mut truncated_decodes,
        speaker_scope_count: &mut speaker_scope_count,
    })?;
    let (assembled, _stats) = assembler.into_parts();
    Ok(ConcurrentPipelineOutcome {
        assembled,
        ran_any_slice,
        suppressed,
    })
}

#[test]
fn concurrent_pipeline_assembles_slices_in_order_and_reaches_progress_ceiling() {
    let _serial = progress_registry_test_lock();
    clear_progress_registry_for_test();
    let id = "concurrent-pipeline-ordered";
    let _handle = ProgressRegistryHandle::new(Some(id.to_string()));
    let (audio, slices) = concurrent_pipeline_slices(6);
    let outcome = run_concurrent_pipeline_for_test(
        4,
        &audio,
        slices,
        Arc::new(ConcurrentPipelineStubExecutor::echoing()),
        &uncancellable_execution_context_for_test(),
        &crate::LongFormOptions::default(),
        Some(id.to_string()),
    )
    .expect("all slices decode successfully");
    // Out-of-order worker completion, but each result is paired with its own
    // slice and integrated in slice order (property 1).
    assert_eq!(outcome.assembled.text, "w1 w2 w3 w4 w5 w6");
    assert!(outcome.ran_any_slice);
    assert_eq!(outcome.suppressed, 0);
    // Progress accumulated atomically across workers; stage_fraction of
    // decode reaches 1.0 (registry clamp keeps overall monotonic).
    let progress = native_transcription_progress_for_id(id).expect("run published progress");
    assert!(
        (progress.stage_fraction.unwrap_or(0.0) - 1.0).abs() < 1e-5,
        "decode stage_fraction should reach 1.0, got {:?}",
        progress.stage_fraction
    );
}

#[test]
fn concurrent_pipeline_dispatches_range_views_from_one_pcm_backing() {
    let (audio, slices) = concurrent_pipeline_slices(6);
    let expected_ranges: Vec<_> = slices
        .iter()
        .map(|slice| slice.start_sample..slice.end_sample)
        .collect();
    let observed = Arc::new(Mutex::new(Vec::new()));
    run_concurrent_pipeline_for_test(
        4,
        &audio,
        slices,
        Arc::new(ConcurrentPipelineStubExecutor::recording_views(Arc::clone(
            &observed,
        ))),
        &uncancellable_execution_context_for_test(),
        &crate::LongFormOptions::default(),
        None,
    )
    .expect("all slices decode successfully");

    let mut observed = observed.lock().unwrap().clone();
    let identity = observed
        .first()
        .expect("every decoded slice records a view")
        .0;
    assert!(observed.iter().all(|(candidate, _)| *candidate == identity));
    observed.sort_by_key(|(_, range)| range.start);
    assert_eq!(
        observed
            .into_iter()
            .map(|(_, range)| range)
            .collect::<Vec<_>>(),
        expected_ranges
    );
}

#[test]
fn concurrent_pipeline_returns_the_lowest_index_worker_error_and_fails_closed() {
    let (audio, slices) = concurrent_pipeline_slices(6);
    // Slices with markers 2 and 4 fail; the lowest-index failure (marker 2,
    // the second slice) is the one surfaced, matching the serial `?`.
    let error = run_concurrent_pipeline_for_test(
        4,
        &audio,
        slices,
        Arc::new(ConcurrentPipelineStubExecutor::failing_on(&[2, 4])),
        &uncancellable_execution_context_for_test(),
        &crate::LongFormOptions::default(),
        None,
    )
    .expect_err("a worker failure must fail the whole run closed");
    assert!(
        error.to_string().contains("marker=2"),
        "the earliest (lowest-index) slice error must be returned: {error}"
    );
}

#[test]
fn concurrent_pipeline_surfaces_cancel_without_decoding() {
    let control = Arc::new(crate::api::backend::TranscriptionControl::new());
    control.request_cancel();
    let execution_context = Arc::new(crate::RequestExecutionContext::new(
        None,
        Arc::clone(&control),
    ));
    let (audio, slices) = concurrent_pipeline_slices(6);
    let error = run_concurrent_pipeline_for_test(
        4,
        &audio,
        slices,
        Arc::new(ConcurrentPipelineStubExecutor::echoing()),
        &execution_context,
        &crate::LongFormOptions::default(),
        None,
    )
    .expect_err("a pre-canceled run must stop at the slice-boundary gate");
    assert!(
        matches!(error, BackendError::TranscriptionCanceled),
        "cancel must surface as the typed TranscriptionCanceled: {error}"
    );
}

/// Deterministic executor that echoes each slice's marker as BOTH its text
/// (`w{marker}`) and a single segment at a fixed slice-relative time, so a
/// test proves the concurrent path's ordered *segment* assembly and
/// per-slice time-domain remap -- not just the flat text -- matches the
/// serial path. Like [`ConcurrentPipelineStubExecutor`] it reads nothing
/// but the audio marker, so it is completely insensitive to the request
/// prompt / cross-slice carry: the ONLY variable it can react to is which
/// slice it was handed.
struct SegmentEchoStubExecutor;

impl GgmlAsrViewExecutor for SegmentEchoStubExecutor {
    fn executor_id(&self) -> &'static str {
        "segment-echo-stub"
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn evict_prepared_runtime_content_id(&self, _pack_content_id: &str) {}

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        let marker = ConcurrentPipelineStubExecutor::marker_of(request);
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription {
                truncated_decodes: Vec::new(),
                unnamed_speakers: Vec::new(),
                text: format!("w{marker}"),
                segments: vec![segment(0.10, 0.20, &format!("w{marker}"))],
                longform: None,
                language: None,
                ..Default::default()
            },
            carry_context: None,
            decode_truncation: None,
        })
    }
}

/// Concurrency-vs-serial equivalence with a carry-insensitive deterministic
/// backend (supplement 1, mock tier): running the SAME slices through the
/// real assembly code path at width 1 (a single worker pulling slices in
/// order == the serial reference) and at widths 2/3/4 (workers finishing
/// out of order) must produce a BYTE-IDENTICAL assembled transcription --
/// text AND segments AND their remapped timings. Because the stub reads
/// only the audio marker and ignores the prompt/carry entirely, the sole
/// difference between the width-1 and width-N runs is concurrency itself,
/// so equality isolates and proves that concurrency alone does not change
/// the output (the carry variable that separates the production serial and
/// carry-light paths is held constant here at "no carry").
#[test]
fn concurrent_pipeline_output_is_byte_identical_across_widths() {
    let (audio, slices) = concurrent_pipeline_slices(7);
    let run = |width: usize| {
        run_concurrent_pipeline_for_test(
            width,
            &audio,
            slices.clone(),
            Arc::new(SegmentEchoStubExecutor),
            &uncancellable_execution_context_for_test(),
            &crate::LongFormOptions::default(),
            None,
        )
        .expect("all slices decode")
    };

    // Width 1 == single worker, strictly serial slice order: the reference.
    let serial = run(1);
    assert_eq!(
        serial.assembled.text, "w1 w2 w3 w4 w5 w6 w7",
        "serial (width=1) reference text"
    );
    assert_eq!(
        serial.assembled.segments.len(),
        7,
        "one segment per decoded slice survives assembly"
    );
    assert!(serial.ran_any_slice);
    assert_eq!(serial.suppressed, 0);

    for width in [2usize, 3, 4] {
        let concurrent = run(width);
        assert_eq!(
            concurrent.assembled, serial.assembled,
            "width={width} concurrent output must be byte-identical to the \
             serial (width=1) reference: text, segments, and remapped timings"
        );
        assert_eq!(concurrent.suppressed, serial.suppressed);
        assert_eq!(concurrent.ran_any_slice, serial.ran_any_slice);
    }
}

/// Same equivalence, but with a suppressed silent slice in the middle: the
/// concurrent path decides silence once up front on the main thread and
/// leaves that position empty, then integrates in slice order. Width 1 and
/// width 4 must agree byte-for-byte on both the assembled transcript and
/// the suppressed-slice count, proving the concurrent silence bookkeeping
/// matches the serial loop's.
#[test]
fn concurrent_pipeline_silent_slice_handling_matches_across_widths() {
    let (mut audio, slices) = concurrent_pipeline_slices(6);
    // Zero slice index 2's audio region so it reads as silence (marker 0),
    // while every other slice keeps its distinct non-zero marker.
    for sample in &mut audio[2 * 1000..3 * 1000] {
        *sample = 0.0;
    }
    let longform = crate::LongFormOptions {
        suppress_silent_slices: true,
        ..crate::LongFormOptions::default()
    };
    let run = |width: usize| {
        run_concurrent_pipeline_for_test(
            width,
            &audio,
            slices.clone(),
            Arc::new(SegmentEchoStubExecutor),
            &uncancellable_execution_context_for_test(),
            &longform,
            None,
        )
        .expect("non-silent slices decode")
    };

    let serial = run(1);
    // Slice index 2 is suppressed; the rest echo their markers in order.
    assert_eq!(serial.assembled.text, "w1 w2 w4 w5 w6");
    assert_eq!(serial.suppressed, 1);

    let concurrent = run(4);
    assert_eq!(
        concurrent.assembled, serial.assembled,
        "concurrent silent-slice suppression must be byte-identical to serial"
    );
    assert_eq!(concurrent.suppressed, serial.suppressed);
}

/// Shared handshake between a blocking test executor and the test thread:
/// counts how many decodes have entered `execute` (so the test can wait
/// until a worker is genuinely mid-decode before flipping a control) and
/// lets the test release those blocked decodes. Used only to construct
/// deterministic in-flight timings for the cancel / pause tests.
struct DecodeGate {
    entered: Mutex<usize>,
    entered_cv: std::sync::Condvar,
    release: Mutex<bool>,
    release_cv: std::sync::Condvar,
}

impl DecodeGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            entered: Mutex::new(0),
            entered_cv: std::sync::Condvar::new(),
            release: Mutex::new(false),
            release_cv: std::sync::Condvar::new(),
        })
    }

    fn mark_entered(&self) {
        *self.entered.lock().unwrap() += 1;
        self.entered_cv.notify_all();
    }

    fn wait_entered_at_least(&self, count: usize) {
        let mut entered = self.entered.lock().unwrap();
        while *entered < count {
            entered = self.entered_cv.wait(entered).unwrap();
        }
    }

    fn release_all(&self) {
        *self.release.lock().unwrap() = true;
        self.release_cv.notify_all();
    }

    fn wait_for_release(&self) {
        let mut released = self.release.lock().unwrap();
        while !*released {
            released = self.release_cv.wait(released).unwrap();
        }
    }
}

/// Executor that parks inside `execute` (a worker genuinely mid-decode)
/// until the test releases it, then echoes the slice marker. Lets the
/// pause/resume test place a worker in-flight before pausing.
struct PauseGateExecutor {
    gate: Arc<DecodeGate>,
}

impl GgmlAsrViewExecutor for PauseGateExecutor {
    fn executor_id(&self) -> &'static str {
        "pause-gate-stub"
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn evict_prepared_runtime_content_id(&self, _pack_content_id: &str) {}

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        let marker = ConcurrentPipelineStubExecutor::marker_of(request);
        self.gate.mark_entered();
        self.gate.wait_for_release();
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription {
                truncated_decodes: Vec::new(),
                unnamed_speakers: Vec::new(),
                text: format!("w{marker}"),
                segments: Vec::new(),
                longform: None,
                language: None,
                ..Default::default()
            },
            carry_context: None,
            decode_truncation: None,
        })
    }
}

/// Executor that simulates a real ggml graph observing a mid-compute
/// cancel: it blocks inside `execute` (past the slice-boundary gate, i.e.
/// genuinely in-flight) and spins on the per-worker abort flag the pipeline
/// arms via `arm_for_native_decode`, exactly the flag a real ggml
/// abort_callback reads. When the cancel trips it returns an aborted error,
/// as an aborted graph would. A 30s safety valve keeps a regression from
/// hanging the suite forever.
struct CancelGateExecutor {
    gate: Arc<DecodeGate>,
}

impl GgmlAsrViewExecutor for CancelGateExecutor {
    fn executor_id(&self) -> &'static str {
        "cancel-gate-stub"
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn evict_prepared_runtime_content_id(&self, _pack_content_id: &str) {}

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.gate.mark_entered();
        let started = Instant::now();
        loop {
            if crate::ggml_runtime::thread_job_cancel_requested() {
                return Err(GgmlAsrExecutionError::ExecutorFailed {
                    executor_id: "cancel-gate-stub",
                    adapter_id: request.selected_family.adapter_id,
                    reason: "aborted mid-flight by cancel".to_string(),
                });
            }
            if started.elapsed() > std::time::Duration::from_secs(30) {
                return Err(GgmlAsrExecutionError::ExecutorFailed {
                    executor_id: "cancel-gate-stub",
                    adapter_id: request.selected_family.adapter_id,
                    reason: "cancel never observed within 30s (test safety valve)".to_string(),
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
}

/// Run the concurrent pipeline on a scratch thread and hand its result back
/// through a channel so the caller can bound the wait -- a hang (deadlock,
/// lost worker, dropped channel) surfaces as a test failure instead of a
/// frozen suite.
fn spawn_pipeline_bounded(
    width: usize,
    audio: Vec<f32>,
    slices: Vec<crate::longform::AudioSlice>,
    executor: Arc<dyn GgmlAsrViewExecutor>,
    execution_context: Arc<crate::RequestExecutionContext>,
    longform: crate::LongFormOptions,
) -> mpsc::Receiver<Result<ConcurrentPipelineOutcome, BackendError>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let outcome = run_concurrent_pipeline_for_test(
            width,
            &audio,
            slices,
            executor,
            &execution_context,
            &longform,
            None,
        );
        // Receiver may already be gone if the test timed out; ignore.
        let _ = tx.send(outcome);
    });
    rx
}

/// Supplement 2, mid-flight cancel: a cancel that arrives while workers are
/// genuinely inside a decode (past the slice-boundary gate) must abort the
/// in-flight workers promptly, converge every worker, and surface the typed
/// `TranscriptionCanceled` -- without hanging or panicking a channel. The
/// existing cancel test only covers a cancel observed *before* any decode
/// starts (at the boundary gate); this covers the in-flight/abort path.
#[test]
fn concurrent_pipeline_mid_flight_cancel_aborts_in_flight_workers() {
    let control = Arc::new(crate::api::backend::TranscriptionControl::new());
    let execution_context = Arc::new(crate::RequestExecutionContext::new(
        None,
        Arc::clone(&control),
    ));
    let gate = DecodeGate::new();
    let (audio, slices) = concurrent_pipeline_slices(4);

    let rx = spawn_pipeline_bounded(
        2,
        audio,
        slices,
        Arc::new(CancelGateExecutor {
            gate: Arc::clone(&gate),
        }),
        Arc::clone(&execution_context),
        crate::LongFormOptions::default(),
    );

    // Wait until at least one worker is genuinely mid-decode, then cancel.
    gate.wait_entered_at_least(1);
    control.request_cancel();

    let outcome = rx
        .recv_timeout(std::time::Duration::from_secs(15))
        .expect("mid-flight cancel must not hang the pipeline");
    let error = outcome.expect_err("a canceled run must fail closed");
    assert!(
        matches!(error, BackendError::TranscriptionCanceled),
        "mid-flight cancel must surface as the typed TranscriptionCanceled: {error}"
    );
}

/// Supplement 2, pause/resume: a pause requested while the pipeline is
/// running must park every worker at a slice boundary (the whole run
/// suspends, no deadlock and no further slices decoded), and a later resume
/// must let it run to completion with the correct in-order output. Pause
/// was previously uncovered.
#[test]
fn concurrent_pipeline_pause_parks_workers_then_resume_completes() {
    let control = Arc::new(crate::api::backend::TranscriptionControl::new());
    let execution_context = Arc::new(crate::RequestExecutionContext::new(
        None,
        Arc::clone(&control),
    ));
    let gate = DecodeGate::new();
    let (audio, slices) = concurrent_pipeline_slices(4);

    let rx = spawn_pipeline_bounded(
        2,
        audio,
        slices,
        Arc::new(PauseGateExecutor {
            gate: Arc::clone(&gate),
        }),
        Arc::clone(&execution_context),
        crate::LongFormOptions::default(),
    );

    // A worker is mid-decode of its first slice. Request the pause now, then
    // release the in-flight decode(s): each worker finishes its current
    // slice, loops back to the boundary, and parks on the pending pause
    // instead of pulling the remaining slices.
    gate.wait_entered_at_least(1);
    control.request_pause();
    gate.release_all();

    // The run must NOT complete while paused: with width 2 at most two
    // slices could have been in flight, so slices remain and the workers are
    // parked at the boundary.
    assert!(
        matches!(
            rx.recv_timeout(std::time::Duration::from_millis(300)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "the pipeline must stay parked while paused, not complete"
    );

    // Resume: parked workers wake, drain the remaining slices, and the run
    // completes with the byte-identical in-order transcript.
    control.request_resume();
    let outcome = rx
        .recv_timeout(std::time::Duration::from_secs(15))
        .expect("resume must let the paused pipeline finish, not hang")
        .expect("a resumed run completes successfully");
    assert_eq!(outcome.assembled.text, "w1 w2 w3 w4");
    assert!(outcome.ran_any_slice);
    assert_eq!(outcome.suppressed, 0);
}

#[test]
fn repeat_guard_recovery_checks_prefix_boundaries_and_absolute_offset() {
    let audio = vec![0.1; 16000 * 26];
    let parent = crate::longform::AudioSlice {
        index: 2,
        kind: AudioSliceKind::Energy,
        start_sample: 15000,
        end_sample: audio.len(),
        content_start_sample: 16000,
        content_end_sample: 16000 * 25,
    };
    let guard = DecodeTruncation {
        reason: DecodeTruncationReason::DegenerateRepeatGuard,
        transcript_covers_up_to_seconds: None,
    };
    let mut budget = 6;
    assert!(matches!(
        try_recover_degenerate_repeat_slice(
            &audio,
            &parent,
            "会议开头嗯",
            &guard,
            &mut budget,
            |_| Err(BackendError::TranscriptionCanceled)
        ),
        Err(BackendError::TranscriptionCanceled)
    ));
    assert_eq!(budget, 5);
    for reason in [
        DecodeTruncationReason::DegenerateRepeatGuard,
        DecodeTruncationReason::BudgetExhausted,
    ] {
        let mut budget = if reason == DecodeTruncationReason::BudgetExhausted {
            6
        } else {
            1
        };
        let skip = DecodeTruncation {
            reason,
            transcript_covers_up_to_seconds: None,
        };
        assert!(
            try_recover_degenerate_repeat_slice(
                &audio,
                &parent,
                "会议开头嗯",
                &skip,
                &mut budget,
                |_| panic!("unexpected retry")
            )
            .unwrap()
            .is_none()
        );
    }
    let mut i = 0;
    let recovered = try_recover_degenerate_repeat_slice(
        &audio,
        &parent,
        "会议开头嗯",
        &guard,
        &mut 6,
        |_| {
            i += 1;
            let text = match i {
                1 => "会议开头嗯。",
                2 => "And and",
                3 => "嗯嗯接下来蓝色大象",
                4 => "星期三的火车票",
                5 => "明天见",
                _ => "结束",
            };
            Ok(GgmlAsrExecutionResult {
                transcription: Transcription {
                    text: text.into(),
                    ..Default::default()
                },
                carry_context: None,
                decode_truncation: (i == 2).then_some(guard),
            })
        },
    )
    .unwrap()
    .unwrap();
    let missing = recovered.gap.unwrap();
    assert_eq!(missing.start_sample, recovered.parts[0].slice.end_sample);
    assert_eq!(missing.end_sample, recovered.parts[1].slice.start_sample);
    assert!(!recovered.parts.iter().any(|p| p.text.contains("And")));
    assert!(recovered.parts.iter().any(|p| p.text.contains("蓝色大象")));
    for (first, ok) in [
        ("会议开头嗯", true),
        ("温度35度", false),
        ("另一个更长的故事", false),
        ("", false),
        ("会议开头嗯接着", false),
    ] {
        let mut lines = [
            first,
            "接着讨论",
            "周三的火车票",
            "蓝色大象",
            "结束",
            "再见",
        ]
        .into_iter();
        let recovered = try_recover_degenerate_repeat_slice(
            &audio,
            &parent,
            if first == "温度35度" {
                "温度-3.5度"
            } else {
                "会议开头嗯"
            },
            &guard,
            &mut 6,
            |_| {
                Ok(GgmlAsrExecutionResult {
                    transcription: Transcription {
                        text: lines.next().unwrap().into(),
                        ..Default::default()
                    },
                    carry_context: None,
                    decode_truncation: None,
                })
            },
        )
        .unwrap();
        assert_eq!(recovered.is_some(), ok);
        if let Some(RepeatRecovery { parts, gap }) = recovered {
            assert!(gap.is_none());
            assert_eq!(parts[0].slice.start_sample, 16000);
            assert_eq!(parts.last().unwrap().slice.end_sample, 16000 * 25);
            let mut assembler =
                TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
            for p in parts {
                assembler.push_slice_result(p)
            }
            let out = assembler.into_transcription();
            assert!(out.text.contains("周三的火车票"));
            assert_eq!(out.segments[0].start, 1.0);
        }
    }
}

#[test]
fn repeat_guard_recovery_fails_closed_when_all_sub_slices_loop() {
    let sample_rate = 16_000usize;
    let audio = vec![0.1_f32; 24 * sample_rate];
    let parent_slice = crate::longform::AudioSlice {
        index: 0,
        kind: AudioSliceKind::Energy,
        start_sample: 0,
        end_sample: audio.len(),
        content_start_sample: 0,
        content_end_sample: audio.len(),
    };
    let truncation = DecodeTruncation {
        reason: DecodeTruncationReason::DegenerateRepeatGuard,
        transcript_covers_up_to_seconds: None,
    };
    let recovered = try_recover_degenerate_repeat_slice(
        &audio,
        &parent_slice,
        "咕咕咕",
        &truncation,
        &mut 12,
        |_sub_slice| {
            Ok(GgmlAsrExecutionResult {
                transcription: Transcription {
                    text: "咕".to_string(),
                    ..Default::default()
                },
                carry_context: None,
                decode_truncation: Some(DecodeTruncation {
                    reason: DecodeTruncationReason::DegenerateRepeatGuard,
                    transcript_covers_up_to_seconds: None,
                }),
            })
        },
    )
    .expect("should not error");
    assert!(
        recovered.is_none(),
        "pure loop audio must fail closed and retain the original guard truncation"
    );
}

#[test]
fn repeat_guard_recovery_skips_short_slices_and_preserves_truncation() {
    let sample_rate = 16_000usize;
    let audio = vec![0.1_f32; 8 * sample_rate];
    let parent_slice = crate::longform::AudioSlice {
        index: 0,
        kind: AudioSliceKind::Energy,
        start_sample: 0,
        end_sample: audio.len(),
        content_start_sample: 0,
        content_end_sample: audio.len(),
    };
    let truncation = DecodeTruncation {
        reason: DecodeTruncationReason::DegenerateRepeatGuard,
        transcript_covers_up_to_seconds: None,
    };
    let mut called = false;
    let recovered = try_recover_degenerate_repeat_slice(
        &audio,
        &parent_slice,
        "嗯",
        &truncation,
        &mut 12,
        |_sub_slice| {
            called = true;
            unreachable!("short slices must not be re-split");
        },
    )
    .expect("should not error");
    assert!(!called);
    assert!(recovered.is_none());
}
