use super::*;
use crate::models::native_execution_services::{
    ActivationReservationContext, current_native_execution_memory_broker,
    install_activation_reservation_context, install_native_execution_services,
    test_native_execution_services,
};
use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

#[test]
fn only_qualified_catalog_packs_use_cpu_sessions() {
    let catalog: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../model-registry/catalog.public.json"
    )))
    .unwrap();
    let mut count = 0;
    for model in catalog["models"].as_array().unwrap() {
        for pack in model["quants"].as_array().unwrap() {
            let hash = pack["sha256"].as_str().unwrap();
            let expected = matches!(
                (model["id"].as_str(), pack["quant"].as_str()),
                (Some("whisper-tiny" | "whisper-base"), Some("fp16"))
                    | (Some("whisper-tiny"), Some("q8_0"))
            );
            let id = format!("sha256:{hash}");
            assert!(!supported(hash));
            assert_eq!(supported(&id), expected);
            count += usize::from(expected);
        }
    }
    assert_eq!(count, 3);
}

#[test]
fn direct_pack_cannot_back_persistent_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let direct = dir.path().join("direct.oasr");
    std::fs::write(&direct, b"GGUFsame bytes").unwrap();
    crate::content_store::seal_object(&direct).unwrap();
    let source = crate::validate_ggml_runtime_source_path(&direct).unwrap();
    assert!(source.trusted_store_content_id().is_none());
    assert!(!eligible_source(&source));
}

#[cfg(unix)]
#[test]
fn replacing_a_path_with_identical_sealed_bytes_rejects_the_old_mapping() {
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let direct = dir.path().join("direct.oasr");
    fs::write(&direct, b"GGUFsame bytes").unwrap();
    crate::content_store::seal_object(&direct).unwrap();
    let held = crate::validate_ggml_runtime_source_path(&direct).unwrap();
    let root = dir.path().join("models");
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
    use crate::models::native_execution_services::session::matches_sealed_generation;
    assert!(matches_sealed_generation(
        &root,
        &current,
        current.content_id()
    ));
    assert!(!matches_sealed_generation(&root, &held, held.content_id()));
}

#[test]
fn cpu_sessions_share_one_admitted_proof_and_retire_failed_graphs() {
    let services = test_native_execution_services();
    let _scope = install_native_execution_services(&services);
    let _cohort =
        install_activation_reservation_context(Some(ActivationReservationContext::mint()));
    let broker = current_native_execution_memory_broker().unwrap();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("fixture.oasr");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture")
        .with_whisper_minimal_tokenizer();
    write_tiny_gguf_runtime_source(&path, &spec).unwrap();
    let cache = Cache::new(SessionPoolLimits::new(8, u64::MAX, 2));
    let prepare = || {
        let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
        let ticket = cache.models.ticket(&source, ()).unwrap();
        let p = GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap();
        let context = PreparedRuntimeQuoteContext {
            model_architecture: crate::WHISPER_GGML_ARCHITECTURE_ID,
            metadata: &p.metadata,
            tensor_index: &p.tensor_index,
            backend: GgmlCpuGraphBackend::Cpu,
        };
        let proof =
            Binding::binding_bytes(context.metadata, context.tensor_index, source.content_id())
                .unwrap();
        let host =
            WhisperPreparedRuntime::system_memory_quote(context, source.content_id()).unwrap();
        let total = Model::system_memory_quote(context, source.content_id()).unwrap();
        assert_eq!(total.retained_bytes, host.retained_bytes + proof);
        let model = cache
            .models
            .get_or_try_insert_with(
                &ticket,
                || false,
                context,
                || load(&p),
                ownership,
                ownership,
            )
            .unwrap();
        let measured = model.prepared.retained_system_memory_bytes().unwrap() + proof;
        assert_eq!(model.retained_system_memory_bytes().unwrap(), measured);
        assert_eq!(
            model.committed_requested_bytes(),
            total.retained_bytes.max(measured)
        );
        (ticket, model)
    };
    let (ticket, model) = prepare();
    assert!(Arc::ptr_eq(&model, &prepare().1));
    assert_eq!(broker.pack_weight_residency_live_count(), 1);
    let checkout = |output, reuse| {
        let (ticket, model) = prepare();
        let decoder_state = whisper_decoder_state_for_execution(&model.prepared.execution);
        Pending {
            cache: &cache,
            ticket,
            model,
            output,
            _demand: CpuSessionDemand::preparing(),
        }
        .checkout(
            &crate::TranscriptionControl::new(),
            Arc::new(WhisperCpuEncoderGraphComputeRunnerV0),
            decoder_state,
            GgmlCpuGraphConfig::conservative_default(),
            WhisperLoadedF16WeightMode::ArenaCopy,
            reuse,
        )
        .unwrap()
    };
    let owner = |lease: &Lease| {
        lease
            .run(Stage::Encoder, |_| Ok::<_, ()>(std::thread::current().id()))
            .unwrap()
            .unwrap()
    };
    let full = || {
        checkout(
            GgmlDecodeOutputPlan::FullLogits,
            GgmlDecodeReuseMode::FreshGraph,
        )
    };
    let first = owner(&full());
    assert_eq!(first, owner(&full()));
    assert_ne!(
        first,
        owner(&checkout(
            GgmlDecodeOutputPlan::NativeFirstMaxToken,
            GgmlDecodeReuseMode::FreshGraph
        ))
    );
    assert_ne!(
        first,
        owner(&checkout(
            GgmlDecodeOutputPlan::FullLogits,
            GgmlDecodeReuseMode::ReusableGraph
        ))
    );
    assert!(
        full()
            .run(Stage::Decoder, |_| Err::<(), _>("canceled"))
            .unwrap()
            .is_err()
    );
    assert_ne!(first, owner(&full()));
    assert_eq!(broker.pack_weight_residency_live_count(), 1);
    cache.evict(model.binding.preflight.runtime_source.content_id());
    assert!(ticket.check().is_err());
    drop(model);
    assert_eq!(broker.pack_weight_residency_live_count(), 0);
}
