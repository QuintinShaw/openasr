use super::*;
use std::fs;

#[test]
fn cold_waiter_cancels_while_the_first_request_is_still_loading() {
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.oasr");
    fs::write(&path, b"GGUFcold").unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    let cache = CpuCache::new(runtime_limits());
    let generation = cache.generation(&source);
    let first = crate::TranscriptionControl::new();
    let second = crate::TranscriptionControl::new();
    std::thread::scope(|scope| {
        let result = cache.model(&source, &generation, &first, || {
            let (started, start) = mpsc::channel();
            let (finished, finish) = mpsc::channel();
            let waiter = || {
                cache.model(&source, &cache.generation(&source), &second, || {
                    panic!("second builder entered")
                })
            };
            scope.spawn(move || {
                started.send(()).unwrap();
                finished.send(waiter().err()).unwrap();
            });
            start.recv().unwrap();
            assert!(matches!(
                finish.recv_timeout(Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ));
            second.request_cancel();
            let error = finish.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(matches!(
                error,
                Some(MimoAsrExecutorError::RuntimeOwnershipFailed { reason, .. })
                    if reason.contains("canceled")
            ));
            assert!(!first.is_canceled());
            Err(capacity_error("fixture load finished"))
        });
        assert!(result.is_err());
    });
    let mut retried = false;
    let _ = cache.model(&source, &generation, &first, || {
        retried = true;
        Err(capacity_error("fixture retry"))
    });
    assert!(retried);
}

#[test]
fn eviction_invalidates_queued_builds_but_not_replacement_or_other_packs() {
    let dir = tempfile::tempdir().unwrap();
    let open = |name: &str| {
        let path = dir.path().join(name);
        fs::write(&path, format!("GGUF{name}")).unwrap();
        crate::validate_ggml_runtime_source_path(&path).unwrap()
    };
    let source = open("one.oasr");
    let other = open("two.oasr");
    let cache = CpuCache::new(runtime_limits());
    let queued = cache.generation(&source);
    let unrelated = cache.generation(&other);
    let loading = queued.begin(&crate::TranscriptionControl::new()).unwrap();
    cache.evict(source.content_id());
    let fresh = cache.generation(&source);
    assert!(Arc::ptr_eq(&queued.gate, &fresh.gate));
    assert!(queued.check().is_err());
    drop(loading);
    assert!(queued.begin(&crate::TranscriptionControl::new()).is_err());
    fresh.check().unwrap();
    unrelated.check().unwrap();
    cache.clear();
    assert!(fresh.check().is_err());
    assert!(unrelated.check().is_err());
}

#[test]
fn direct_pack_is_not_a_store_object() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("external.oasr");
    fs::write(&path, b"GGUFexternal").unwrap();
    crate::content_store::seal_object(&path).unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    assert!(source.trusted_store_content_id().is_none());
    assert!(qualified(&source).is_none());
}

#[cfg(unix)]
#[test]
fn sealed_catalog_object_and_replaced_generation() {
    // Run with an isolated store without mutating the test runner's environment.
    if std::env::var_os("MIMO_STORE_FIXTURE_CHILD").is_none() {
        let dir = tempfile::tempdir().unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::sealed_catalog_object_and_replaced_generation",
                    module_path!().split_once("::").unwrap().1
                ),
            ])
            .env("MIMO_STORE_FIXTURE_CHILD", dir.path())
            .env("OPENASR_HOME", dir.path())
            .env("OPENASR_MODELS_DIR", dir.path().join("models"))
            .status()
            .unwrap();
        assert!(status.success());
        assert!(dir.path().join("verified").exists());
        return;
    }
    use sha2::{Digest, Sha256};
    let bytes = b"GGUFsame bytes";
    let digest = hex::encode(Sha256::digest(bytes));
    let root = crate::content_store::default_models_root().unwrap();
    let home = std::path::PathBuf::from(std::env::var_os("MIMO_STORE_FIXTURE_CHILD").unwrap());
    assert_eq!(root, home.join("models"));
    fs::create_dir(&root).unwrap();
    let object = crate::content_store::object_path(&root, &digest).unwrap();
    fs::create_dir_all(object.parent().unwrap()).unwrap();
    // Model the store's post-admission layout; this tests dispatch, not pack verification.
    let create = || {
        fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&object)
            .unwrap();
        fs::write(&object, bytes).unwrap();
        crate::content_store::seal_object(&object).unwrap();
        crate::validate_ggml_runtime_source_path(&object).unwrap()
    };
    let held = create();
    assert!(qualified(&held).is_some());
    let cache = CpuCache::new(runtime_limits());
    let stale = cache.with_qualified_generation(&held, |generation| {
        fs::rename(&object, root.join("old")).unwrap();
        cache.evict(held.content_id());
        // No cold build can start; even a hot hit must not escape.
        assert!(
            generation
                .begin(&crate::TranscriptionControl::new())
                .is_err()
        );
        Ok(())
    });
    assert!(matches!(
        stale,
        Err(MimoAsrExecutorError::RuntimeOwnershipFailed { reason, .. })
            if reason.contains("evicted")
    ));
    let current = create();
    assert_eq!(held.content_id(), current.content_id());
    assert!(qualified(&current).is_some());
    assert!(qualified(&held).is_none());
    assert!(matches_sealed_generation(&root, &held).is_none());
    assert_eq!(
        cache
            .with_qualified_generation(&current, |_| Ok(()))
            .unwrap(),
        Some(())
    );
    let checking = cache.generation(&current);
    fs::rename(&object, root.join("replaced")).unwrap();
    cache.evict(current.content_id());
    assert!(
        std::process::Command::new("mkfifo")
            .arg(&object)
            .status()
            .unwrap()
            .success()
    );
    assert!(current.trusted_store_content_id().is_some());
    let miss = qualified(&current);
    assert!(miss.is_none());
    assert!(checking.checked_qualification(miss).is_err());
    assert!(
        !cache
            .generation(&current)
            .checked_qualification(miss)
            .unwrap()
    );
    fs::write(root.parent().unwrap().join("verified"), b"ok").unwrap();
}
