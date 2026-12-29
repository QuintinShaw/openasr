use super::*;
use crate::models::native_execution_services::session::matches_sealed_generation;
use std::fs;

#[test]
fn direct_readonly_pack_is_not_a_store_object() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("direct.oasr");
    fs::write(&path, b"GGUFsame bytes").unwrap();
    crate::content_store::seal_object(&path).unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    assert!(source.trusted_store_content_id().is_none());
    assert!(!is_sealed_store_source(&source));
    assert!(
        Cache::default()
            .qualified_ticket(&source)
            .unwrap()
            .is_none()
    );
}

#[cfg(unix)]
#[test]
fn identical_replacement_cannot_authorize_an_old_mapping() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models");
    let direct = dir.path().join("direct.oasr");
    fs::write(&direct, b"GGUFsame bytes").unwrap();
    crate::content_store::seal_object(&direct).unwrap();
    let held = crate::validate_ggml_runtime_source_path(&direct).unwrap();
    let digest = held.content_id().strip_prefix("sha256:").unwrap();
    let object = crate::content_store::object_path(&root, digest).unwrap();
    fs::create_dir_all(object.parent().unwrap()).unwrap();
    fs::copy(&direct, &object).unwrap();
    crate::content_store::seal_object(&object).unwrap();
    fs::rename(&direct, dir.path().join("original")).unwrap();
    std::os::unix::fs::symlink(&object, &direct).unwrap();
    let current = crate::validate_ggml_runtime_source_path(&direct).unwrap();
    assert_eq!(current.content_id(), held.content_id());
    assert_eq!(
        held.current_strong_file_identity(),
        Some(held.strong_file_identity())
    );
    assert!(matches_sealed_generation(
        &root,
        &current,
        held.content_id()
    ));
    assert!(!matches_sealed_generation(&root, &held, held.content_id()));
}

#[test]
fn only_qualified_sealed_catalog_objects_use_sessions() {
    let catalog: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../model-registry/catalog.public.json"
    )))
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models");
    crate::test_process_env::with_test_process_env(
        [
            ("OPENASR_HOME", Some(dir.path().into())),
            ("OPENASR_MODELS_DIR", Some(root.clone().into_os_string())),
        ],
        || {
            let cache = Cache::default();
            let mut accepted = 0;
            for model in catalog["models"].as_array().unwrap() {
                for pack in model["quants"].as_array().unwrap() {
                    let hash = pack["sha256"].as_str().unwrap();
                    let id = format!("sha256:{hash}");
                    assert!(!qualified_content_id(hash));
                    let expected = matches!(
                        model["id"].as_str(),
                        Some("cohere-transcribe-2.0" | "cohere-transcribe-2.0-nano")
                    ) && matches!(pack["quant"].as_str(), Some("fp16" | "q8_0"));
                    assert_eq!(qualified_content_id(&id), expected);
                    if expected {
                        // Exercise the post-admission identity gate, not pack parsing.
                        let object = crate::content_store::object_path(&root, hash).unwrap();
                        fs::create_dir_all(object.parent().unwrap()).unwrap();
                        fs::write(&object, b"GGUFfixture").unwrap();
                        crate::content_store::seal_object(&object).unwrap();
                        let source = crate::validate_ggml_runtime_source_path(&object).unwrap();
                        let ticket = cache.qualified_ticket(&source).unwrap().unwrap();
                        cache.evict(&id);
                        assert!(ticket.check().is_err());
                        accepted += 1;
                    }
                }
            }
            assert_eq!(accepted, 4);
        },
    );
}
