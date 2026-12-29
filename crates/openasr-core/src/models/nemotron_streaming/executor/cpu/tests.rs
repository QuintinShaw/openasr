use super::*;
use crate::models::native_execution_services::session::Stage;
use crate::models::native_execution_services::{
    ActivationReservationContext, install_activation_reservation_context,
    install_native_execution_services, test_native_execution_services,
};
use crate::models::pack_verifier::VerifiedPack;
use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
use std::{fs, path::Path};
const ARCH: &str = crate::arch::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID;

fn fixture(path: &Path) {
    let spec = TinyGgufFixtureSpec::new(Default::default()).with_tensor_shape("test", vec![8]);
    write_tiny_gguf_runtime_source(path, &spec).unwrap();
}
fn pack(path: &Path) -> VerifiedPack {
    // The fixed production geometry is too large for a weight-free actor test.
    let source = crate::validate_ggml_runtime_source_path(path).unwrap();
    VerifiedPack::from_unverified_preflight_for_test(
        GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap(),
        ARCH,
    )
}

// Run in a child so the store root never races other tests or points at a real home.
#[test]
fn sealed_sessions_reject_loose_and_replaced_files_and_isolate_cancellation() {
    if std::env::var_os("OPENASR_TEST_NEMOTRON_STREAMING_STORE").is_none() {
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
            .env("OPENASR_TEST_NEMOTRON_STREAMING_STORE", "1")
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
    let limits = AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(4, u64::MAX, 4);
    let cache = CpuCache::new(limits);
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
        check_cold_waiter(&cache, &current, action);
        assert_eq!(broker.pack_weight_residency_live_count(), 0);
    }
    let model = cache.model(&current, &live).unwrap().unwrap();
    assert!(Arc::ptr_eq(
        &model,
        &cache.model(&current, &live).unwrap().unwrap()
    ));
    assert_eq!(broker.pack_weight_residency_live_count(), 1);
    assert!(cache.model(&stale, &live).unwrap().is_none());
    // Use a real per-utterance stream with the admitted synthetic binding,
    // not the multi-gigabyte encoder. Exercise the same budget and actor pool.
    let pool = SessionPool::new("nemotron-test", limits);
    let borrow = |control: &crate::TranscriptionControl| {
        let binding = Arc::clone(&model);
        pool.checkout_session(
            0usize,
            SessionRequest {
                content_id: &id,
                control,
                cpu: Some([GgmlCpuGraphConfig::conservative_default(); 2]),
                max_sessions: MAX_SESSIONS,
            },
            || {
                Ok(
                    crate::models::system_memory_owner::SystemMemoryAllocationQuote::new(
                        "test", 0, 0,
                    )
                    .unwrap(),
                )
            },
            move || Ok((binding, Stream::new(None)?)),
            |_| Ok(0),
            |e| e.to_string(),
        )
    };
    let control = crate::TranscriptionControl::new();
    let canceled = crate::TranscriptionControl::new();
    canceled.request_cancel();
    assert!(borrow(&canceled).is_err());
    let run = |token| {
        let _guard = install_native_execution_services(&services);
        let _slice = install_activation_reservation_context(Some(cohort));
        let session = borrow(&control).unwrap();
        session
            .run(Stage::Encoder, move |(_, stream)| {
                stream.ids.push(token);
                Ok::<_, String>(std::mem::take(&mut stream.ids))
            })
            .unwrap()
            .unwrap()
    };
    std::thread::scope(|scope| {
        let a = scope.spawn(|| run(1));
        let b = scope.spawn(|| run(2));
        assert_eq!(a.join().unwrap(), [1]);
        assert_eq!(b.join().unwrap(), [2]);
    });
    assert!(
        borrow(&control)
            .unwrap()
            .run(Stage::Encoder, |(_, stream)| {
                stream.ids.push(3);
                Err::<(), _>("canceled")
            })
            .unwrap()
            .is_err()
    );
    assert!(
        borrow(&control)
            .unwrap()
            .run(Stage::Encoder, |(_, stream)| Ok::<_, ()>(
                stream.ids.is_empty()
            ))
            .unwrap()
            .unwrap()
    );
    pool.clear();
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
