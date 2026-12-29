use super::*;
use crate::models::native_execution_services::session::Stage;
use crate::models::native_execution_services::{
    ActivationReservationContext, install_activation_reservation_context,
    install_native_execution_services, test_native_execution_services,
};
use crate::models::pack_verifier::VerifiedPack;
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
    assert!(cache.model(&held, &live).unwrap().is_none());
    assert_eq!(broker.pack_weight_residency_live_count(), 0);
    let root = crate::content_store::default_models_root().unwrap();
    assert!(!root.exists());
    let wrong = crate::content_store::object_path(&root, &"0".repeat(64)).unwrap();
    fs::create_dir_all(wrong.parent().unwrap()).unwrap();
    fs::copy(&direct, &wrong).unwrap();
    crate::content_store::seal_object(&wrong).unwrap();
    assert!(cache.model(&pack(&wrong), &live).is_err());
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
    assert!(cache.model(&stale, &live).unwrap().is_none());
    let current = pack(&object);
    for action in [WaitAction::Cancel, WaitAction::Evict, WaitAction::Clear] {
        check_cold_waiter(cache, &current, action);
        assert_eq!(broker.pack_weight_residency_live_count(), 0);
    }
    let model = cache.model(&current, &live).unwrap().unwrap();
    assert!(Arc::ptr_eq(
        &model,
        &cache.model(&current, &live).unwrap().unwrap()
    ));
    assert_eq!(broker.pack_weight_residency_live_count(), 1);
    assert!(cache.model(&stale, &live).unwrap().is_none());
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
    assert!(cache.checkout(&canceled.as_view()).is_err());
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
        cache
            .checkout(&req.as_view())
            .unwrap()
            .unwrap()
            .run(Stage::Encoder, |_| Err::<(), _>("canceled"))
            .unwrap()
            .is_err()
    );
    assert_eq!(run(1600), expected);
    assert!(cache.current(&model));
    cache.evict(&id);
    assert!(!cache.current(&model));
    let reloaded = cache.model(&current, &live).unwrap().unwrap();
    assert!(cache.current(&reloaded));
    assert!(!cache.current(&model));
    cache.clear();
    assert!(!cache.current(&reloaded));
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
        assert!(cache.model(&current, &live).unwrap().is_none());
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
    let source = &pack.preflight().runtime_source;
    let first = crate::TranscriptionControl::new();
    let second = crate::TranscriptionControl::new();
    let key = (
        source.content_id().to_owned(),
        source.strong_file_identity(),
    );
    let (done, result) = mpsc::channel();
    let ticket = cache.cold.ticket(source.content_id());
    std::thread::scope(|scope| {
        let built = cache
            .cold
            .prepare(source, &first, &ticket, || {
                scope.spawn(|| {
                    done.send(cache.model(pack, &second).map(|model| model.is_some()))
                        .unwrap();
                });
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while Arc::strong_count(&cache.cold.active.lock().unwrap()[&key]) == 1 {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::yield_now();
                }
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
                Ok(())
            })
            .unwrap();
        assert_eq!(built.is_some(), matches!(action, WaitAction::Cancel));
        assert!(cache.cold.active.lock().unwrap().is_empty());
        assert!(cache.models.ready(source).is_none());
    });
}
