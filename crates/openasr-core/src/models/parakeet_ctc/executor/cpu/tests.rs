use super::*;
use crate::models::native_execution_services::session::{SealedModelCacheError, Stage};
use crate::models::native_execution_services::{
    ActivationReservationContext, current_native_execution_memory_broker,
    install_activation_reservation_context, install_native_execution_services,
    test_native_execution_services,
};
use crate::models::pack_verifier::VerifiedPack;
use crate::models::prepared_runtime_cache::PreparedRuntimeQuoteContext;
use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
use std::{fs, path::Path};
const ARCH: &str = crate::arch::PARAKEET_CTC_GGML_ARCHITECTURE_ID;

fn fixture(path: &Path) {
    let spec = TinyGgufFixtureSpec::parakeet_ctc_oasr_v1_runtime_ready("fixture")
        // The registered greedy policy fixes blank at index 1024.
        .with_metadata("parakeet.vocab_size", "1025")
        .with_metadata("ctc.blank_token_id", "1024")
        .with_tensor_shape("ctc.head.weight", [16, 1025])
        .with_tensor_shape("ctc.head.bias", [1025])
        .with_string_array_metadata(
            "tokenizer.ggml.tokens",
            (0..1025).map(|i| format!("piece{i}")),
        );
    write_tiny_gguf_runtime_source(path, &spec).unwrap();
}
fn pack(path: &Path) -> VerifiedPack {
    crate::models::pack_verifier::PackVerifier
        .verify_runtime_source(crate::validate_ggml_runtime_source_path(path).unwrap())
        .unwrap()
}

// Run in a child so the store root never races other tests or points at a real home.
#[test]
fn sealed_sessions_reject_loose_and_replaced_files_and_isolate_cancellation() {
    if std::env::var_os("OPENASR_TEST_PARAKEET_CTC_STORE").is_none() {
        let home = tempfile::tempdir().unwrap();
        let test = std::thread::current();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                test.name().unwrap(),
                "--nocapture",
                "--test-threads",
                "4",
            ])
            .env("OPENASR_HOME", home.path())
            .env_remove("OPENASR_MODELS_DIR")
            .env("OPENASR_TEST_PARAKEET_CTC_STORE", "1")
            .status()
            .unwrap();
        assert!(status.success() && home.path().join("models").is_dir());
        return;
    }
    let services = test_native_execution_services();
    let _guard = install_native_execution_services(&services);
    let cohort = ActivationReservationContext::mint();
    let _cohort = install_activation_reservation_context(Some(cohort));
    let broker = current_native_execution_memory_broker().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let direct = dir.path().join("direct.oasr");
    fixture(&direct);
    crate::content_store::seal_object(&direct).unwrap();
    let live = crate::TranscriptionControl::new();
    let held = pack(&direct);
    let id = held.content_id().to_owned();
    let executor = ParakeetCtcGgmlExecutor::default();
    let cache = &executor.cpu;
    let prepare_model = |pack: &VerifiedPack| {
        cache.with_qualified_ticket(pack, &live, |ticket| {
            cache.model(pack.preflight(), ticket, || live.is_canceled())
        })
    };
    assert!(prepare_model(&held).unwrap().is_none());
    assert_eq!(broker.pack_weight_residency_live_count(), 0);
    let root = crate::content_store::default_models_root().unwrap();
    assert!(!root.exists());
    let wrong = crate::content_store::object_path(&root, &"0".repeat(64)).unwrap();
    fs::create_dir_all(wrong.parent().unwrap()).unwrap();
    fs::copy(&direct, &wrong).unwrap();
    crate::content_store::seal_object(&wrong).unwrap();
    assert_eq!(
        prepare_model(&pack(&wrong)).err().as_deref(),
        Some("sealed pack digest mismatch")
    );
    assert_eq!(broker.pack_weight_residency_live_count(), 0);
    let object =
        crate::content_store::object_path(&root, id.strip_prefix("sha256:").unwrap()).unwrap();
    fs::create_dir_all(object.parent().unwrap()).unwrap();
    fs::copy(&direct, &object).unwrap();
    crate::content_store::seal_object(&object).unwrap();
    let stale = pack(&object);
    fs::rename(&object, object.with_extension("previous")).unwrap();
    fs::copy(&direct, &object).unwrap();
    crate::content_store::seal_object(&object).unwrap();
    assert_eq!(
        stale
            .preflight()
            .runtime_source
            .trusted_store_content_id()
            .as_deref(),
        Some(id.as_str())
    );
    assert!(prepare_model(&stale).unwrap().is_none());
    let current = pack(&object);
    for action in [WaitAction::Cancel, WaitAction::Evict, WaitAction::Clear] {
        check_cold_waiter(cache, &current, action);
        assert_eq!(broker.pack_weight_residency_live_count(), 0);
    }
    let model = prepare_model(&current).unwrap().unwrap();
    assert!(Arc::ptr_eq(
        &model,
        &prepare_model(&current).unwrap().unwrap()
    ));
    assert_eq!(broker.pack_weight_residency_live_count(), 1);
    assert!(prepare_model(&stale).unwrap().is_none());
    use crate::models::ggml_asr_executor::{
        GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrExecutionRequest,
        GgmlAsrPreparedAudio,
    };
    let request = || GgmlAsrExecutionRequest {
        execution_services: Arc::clone(&services),
        decoder_state: GgmlAsrDecoderState::NoPersistentState,
        verified_pack: current.clone(),
        selected_family: crate::arch::builtin_adapter_descriptor(ARCH),
        prepared_audio: GgmlAsrPreparedAudio::mono_16khz(vec![0.; 1600]),
        request_options: Default::default(),
        backend_preference: GgmlAsrBackendPreference::CpuOnly,
        resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
            GgmlAsrBackendPreference::CpuOnly.request_backend_override(),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        ),
        execution_context: Arc::new(crate::RequestExecutionContext::new(
            None,
            Arc::new(crate::TranscriptionControl::new()),
        )),
    };
    let canceled = request();
    canceled.execution_context.control.request_cancel();
    assert!(checkout(cache, &canceled.as_view()).is_err());
    let run = |n| {
        let _guard = install_native_execution_services(&services);
        // Concurrent slices inherit their parent request's memory cohort.
        let _slice = install_activation_reservation_context(Some(cohort));
        let mut req = request();
        req.prepared_audio = GgmlAsrPreparedAudio::mono_16khz(vec![0.; n]);
        executor.execute_view(&req.as_view()).unwrap().transcription
    };
    let mut direct_request = request();
    direct_request.verified_pack = held;
    let baseline = executor
        .execute_view(&direct_request.as_view())
        .unwrap()
        .transcription;
    assert_eq!(broker.pack_weight_residency_live_count(), 1);
    let expected = run(1600);
    assert_eq!(expected, baseline);
    std::thread::scope(|scope| {
        let a = scope.spawn(|| run(1600));
        let b = scope.spawn(|| run(3200));
        assert_eq!(a.join().unwrap(), expected);
        assert_eq!(b.join().unwrap(), run(3200));
    });
    let req = request();
    assert!(
        checkout(cache, &req.as_view())
            .unwrap()
            .unwrap()
            .run(Stage::Encoder, |_| Err::<(), _>("canceled"))
            .unwrap()
            .is_err()
    );
    assert_eq!(run(1600), expected);
    let source = current.preflight().runtime_source();
    let first = cache.models().ticket(source, ()).unwrap();
    first.check().unwrap();
    cache.evict(&id);
    assert_eq!(first.check(), Err(SealedModelCacheError::Evicted));
    let fresh = cache.models().ticket(source, ()).unwrap();
    let reloaded = prepare_model(&current).unwrap().unwrap();
    assert!(!Arc::ptr_eq(&model, &reloaded));
    fresh.check().unwrap();
    assert_eq!(first.check(), Err(SealedModelCacheError::Evicted));
    cache.clear();
    assert_eq!(fresh.check(), Err(SealedModelCacheError::Evicted));
    drop(reloaded);
    assert_eq!(broker.pack_weight_residency_live_count(), 1);
    drop(model);
    assert_eq!(broker.pack_weight_residency_live_count(), 0);
    #[cfg(unix)]
    {
        fs::rename(&object, object.with_extension("replaced")).unwrap();
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&object)
                .status()
                .unwrap()
                .success()
        );
        assert!(prepare_model(&current).unwrap().is_none());
    }
}

enum WaitAction {
    Cancel,
    Evict,
    Clear,
}

fn check_cold_waiter(cache: &CpuCache, pack: &VerifiedPack, action: WaitAction) {
    use std::sync::mpsc;
    use std::time::Duration;
    let proof = pack.preflight();
    let source = proof.runtime_source();
    let second = crate::TranscriptionControl::new();
    let context = PreparedRuntimeQuoteContext {
        model_architecture: ARCH,
        metadata: proof.metadata(),
        tensor_index: proof.tensor_index(),
        backend: GgmlCpuGraphBackend::Cpu,
    };
    let (waiting, waiting_rx) = mpsc::sync_channel(1);
    let (done, result) = mpsc::channel();
    let first = cache.models().ticket(source, ()).unwrap();
    std::thread::scope(|scope| {
        let built = cache.models().get_or_try_insert_with(
            &first,
            || false,
            context,
            || {
                scope.spawn(|| {
                    let outcome = cache.with_qualified_ticket(pack, &second, |ticket| {
                        cache.model(proof, ticket, || {
                            let _ = waiting.try_send(());
                            second.is_canceled()
                        })
                    });
                    done.send(outcome.map(|model| model.is_some())).unwrap();
                });
                waiting_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                match action {
                    WaitAction::Cancel => second.request_cancel(),
                    WaitAction::Evict => cache.evict(source.content_id()),
                    WaitAction::Clear => cache.clear(),
                }
                let outcome = result.recv_timeout(Duration::from_secs(5)).unwrap();
                match action {
                    WaitAction::Cancel => assert!(outcome.unwrap_err().contains("canceled")),
                    _ => assert!(!outcome.unwrap()),
                }
                Err("fixture build finished".to_string())
            },
            |e| e.to_string(),
            |e| e.to_string(),
        );
        assert_eq!(built.err().as_deref(), Some("fixture build finished"));
        assert_eq!(first.check().is_ok(), matches!(action, WaitAction::Cancel));
    });
}
