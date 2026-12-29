use super::*;
use std::fs;

#[test]
fn direct_pack_is_not_a_store_object() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("external.oasr");
    fs::write(&path, b"GGUFexternal").unwrap();
    crate::content_store::seal_object(&path).unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    assert!(source.trusted_store_content_id().is_none());
    assert!(!is_sealed_store_source(&source));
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
    assert!(is_sealed_store_source(&held));
    let cache = CpuCache::new(runtime_limits());
    let stale = cache.with_qualified_generation(&held, |generation| {
        fs::rename(&object, root.join("old")).unwrap();
        cache.evict(held.content_id());
        // No cold build can start; even a hot hit must not escape.
        assert!(generation.check().is_err());
        Ok(())
    });
    assert!(matches!(
        stale,
        Err(MimoAsrExecutorError::RuntimeOwnershipFailed { reason, .. })
            if reason.contains("evicted")
    ));
    let current = create();
    assert_eq!(held.content_id(), current.content_id());
    assert!(is_sealed_store_source(&current));
    assert!(!is_sealed_store_source(&held));
    assert!(!Arc::ptr_eq(&held.backing_mmap(), &current.backing_mmap()));
    assert_eq!(
        cache
            .with_qualified_generation(&current, |_| Ok(()))
            .unwrap(),
        Some(())
    );
    let checking = cache.models.ticket(&current, ()).unwrap();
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
    assert!(!is_sealed_store_source(&current));
    assert!(checking.check().is_err());
    cache.models.ticket(&current, ()).unwrap().check().unwrap();
    fs::write(root.parent().unwrap().join("verified"), b"ok").unwrap();
}
