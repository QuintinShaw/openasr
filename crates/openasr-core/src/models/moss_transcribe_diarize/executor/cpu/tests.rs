use super::*;
use std::fs;

#[test]
fn only_catalog_fp16_and_q8_have_prompt_slots() {
    let catalog: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../model-registry/catalog.public.json"
    )))
    .unwrap();
    let mut accepted = Vec::new();
    for model in catalog["models"].as_array().unwrap() {
        for pack in model["quants"].as_array().unwrap() {
            if prompt_slot(&format!("sha256:{}", pack["sha256"].as_str().unwrap())).is_some() {
                assert_eq!(model["id"], "moss-transcribe-diarize");
                accepted.push(pack["quant"].as_str().unwrap());
            }
        }
    }
    accepted.sort_unstable();
    assert_eq!(accepted, ["fp16", "q8_0"]);
}

#[test]
fn only_the_sealed_store_generation_qualifies() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models");
    let _env = crate::test_process_env::TestProcessEnvGuard::new([(
        "OPENASR_MODELS_DIR",
        Some(root.clone().into_os_string()),
    )]);
    // Model the store's post-admission digest claim without shipping weights.
    let digest = "648fe154f4dc536d3b11b3561a0bd92fc54be5031da71150f32e451503ff8891";
    let object = crate::content_store::object_path(&root, digest).unwrap();
    fs::create_dir_all(object.parent().unwrap()).unwrap();
    fs::write(&object, b"GGUFfixture").unwrap();
    let writable = crate::validate_ggml_runtime_source_path(&object).unwrap();
    assert!(qualified_source(&writable).is_none());
    crate::content_store::seal_object(&object).unwrap();
    let sealed = crate::validate_ggml_runtime_source_path(&object).unwrap();
    assert!(qualified_source(&sealed).is_some());
    assert!(qualified_source(&writable).is_none());
}

#[test]
fn second_cold_request_can_cancel_before_the_first_publishes() {
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models");
    let _env = crate::test_process_env::TestProcessEnvGuard::new([(
        "OPENASR_MODELS_DIR",
        Some(root.clone().into_os_string()),
    )]);
    let digest = "648fe154f4dc536d3b11b3561a0bd92fc54be5031da71150f32e451503ff8891";
    let path = crate::content_store::object_path(&root, digest).unwrap();
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"GGUFfixture").unwrap();
    crate::content_store::seal_object(&path).unwrap();
    let first = crate::validate_ggml_runtime_source_path(&path).unwrap();
    let second = crate::validate_ggml_runtime_source_path(&path).unwrap();
    assert!(qualified_source(&second).is_some());
    let loads = ModelLoads::default();
    let leader = crate::TranscriptionControl::new();
    let follower = crate::TranscriptionControl::new();
    let (started, ready) = mpsc::channel();
    let (done, result) = mpsc::channel();
    std::thread::scope(|scope| {
        let held = loads.enter(&first, &leader).unwrap();
        scope.spawn(|| {
            started.send(()).unwrap();
            done.send(loads.enter(&second, &follower).map(drop))
                .unwrap();
        });
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(
            result.recv_timeout(Duration::from_millis(75)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        follower.request_cancel();
        assert!(matches!(
            result.recv_timeout(Duration::from_secs(2)).unwrap(),
            Err(Error::RuntimeOwnershipFailed { stage: "cpu-model", reason }) if reason.contains("canceled")
        ));
        assert!(!leader.is_canceled());
        drop(held);
    });
    drop(loads.enter(&second, &leader).unwrap());
}

#[cfg(unix)]
#[test]
fn queued_load_rechecks_the_seal_without_local_eviction() {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::mpsc;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models");
    let _env = crate::test_process_env::TestProcessEnvGuard::new([(
        "OPENASR_MODELS_DIR",
        Some(root.clone().into_os_string()),
    )]);
    let digest = "648fe154f4dc536d3b11b3561a0bd92fc54be5031da71150f32e451503ff8891";
    let object = crate::content_store::object_path(&root, digest).unwrap();
    fs::create_dir_all(object.parent().unwrap()).unwrap();
    fs::write(&object, b"GGUFfixture").unwrap();
    crate::content_store::seal_object(&object).unwrap();
    let source = crate::validate_ggml_runtime_source_path(&object).unwrap();
    let generation = Generation::default();
    let loads = ModelLoads::default();
    let control = crate::TranscriptionControl::new();
    let held = loads.enter(&source, &control).unwrap();
    let (ready, waiting) = mpsc::channel();
    std::thread::scope(|scope| {
        let follower = scope.spawn(|| {
            assert!(qualified_source(&source).is_some());
            generation.recheck(&source).unwrap();
            ready.send(()).unwrap();
            let _loading = loads.enter(&source, &control).unwrap();
            generation.recheck(&source)
        });
        waiting
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        fs::set_permissions(&object, fs::Permissions::from_mode(0o600)).unwrap();
        drop(held);
        assert!(follower.join().unwrap().is_err());
    });
    generation.check().unwrap();

    fs::rename(&object, dir.path().join("moved")).unwrap();
    assert!(
        std::process::Command::new("mkfifo")
            .arg(&object)
            .status()
            .unwrap()
            .success()
    );
    assert!(generation.recheck(&source).is_err());
}

#[test]
fn queued_model_cannot_repopulate_sessions_after_eviction() {
    let executor = MossTdGgmlExecutor::default();
    let cache = &executor.cpu;
    let queued = cache.generation("old").unwrap();
    let other = cache.generation("other").unwrap();
    assert!(Arc::ptr_eq(&queued, &cache.generation("old").unwrap()));
    cache.evict("old");
    let replacement = cache.generation("old").unwrap();
    assert!(queued.check().is_err());
    replacement.check().unwrap();
    other.check().unwrap();
    cache.clear();
    assert!(replacement.check().is_err());
    assert!(other.check().is_err());
    cache.generation("old").unwrap().check().unwrap();
}

#[test]
fn loose_read_only_pack_is_not_a_sealed_model() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("direct.oasr");
    fs::write(&path, b"GGUFsame bytes").unwrap();
    crate::content_store::seal_object(&path).unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    assert!(source.trusted_store_content_id().is_none());
    assert!(qualified_source(&source).is_none());
}

#[cfg(unix)]
#[test]
fn sealed_copy_does_not_authorize_an_old_mapping() {
    let dir = tempfile::tempdir().unwrap();
    let loose = dir.path().join("external.oasr");
    fs::write(&loose, b"GGUFsame bytes").unwrap();
    crate::content_store::seal_object(&loose).unwrap();
    let held = crate::validate_ggml_runtime_source_path(&loose).unwrap();
    let root = dir.path().join("models");
    let object = crate::content_store::object_path(
        &root,
        held.content_id().strip_prefix("sha256:").unwrap(),
    )
    .unwrap();
    fs::create_dir_all(object.parent().unwrap()).unwrap();
    fs::copy(&loose, &object).unwrap();
    crate::content_store::seal_object(&object).unwrap();
    fs::rename(&loose, dir.path().join("original")).unwrap();
    std::os::unix::fs::symlink(&object, &loose).unwrap();
    let current = crate::validate_ggml_runtime_source_path(&loose).unwrap();
    assert_eq!(current.content_id(), held.content_id());
    assert!(matches_sealed_generation(&root, &current).is_some());
    assert!(matches_sealed_generation(&root, &held).is_none());

    // Even a link back to the same sealed inode is not a store object.
    let moved = dir.path().join("moved");
    fs::rename(&object, &moved).unwrap();
    let alias = crate::validate_ggml_runtime_source_path(&moved).unwrap();
    std::os::unix::fs::symlink(&moved, &object).unwrap();
    assert_eq!(alias.content_id(), held.content_id());
    assert!(matches_sealed_generation(&root, &alias).is_none());
}

#[test]
#[ignore = "requires both installed public packs and their loose copies"]
fn installed_catalog_generations_only() {
    let root = crate::content_store::default_models_root().unwrap();
    let copies = std::path::PathBuf::from(std::env::var_os("MOSS_TEST_PACKS").unwrap());
    for quant in ["fp16", "q8_0"] {
        let loose = crate::validate_ggml_runtime_source_path(
            copies.join(format!("moss-transcribe-diarize-{quant}.oasr")),
        )
        .unwrap();
        assert!(qualified_source(&loose).is_none());
        let object = crate::content_store::object_path(
            &root,
            loose.content_id().strip_prefix("sha256:").unwrap(),
        )
        .unwrap();
        let installed = crate::validate_ggml_runtime_source_path(object).unwrap();
        assert_eq!(installed.content_id(), loose.content_id());
        assert!(qualified_source(&installed).is_some());
    }
}
