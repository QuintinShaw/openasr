use super::*;
use crate::models::native_execution_services::session::{
    acquire_sealed_pack_weight_residency, is_sealed_store_source,
};
use crate::models::runtime_memory::bind_resident_pack;
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};

// Only the qualified Tiny and Base FP16 and Q8_0 objects may back
// persistent graph views. A matching digest alone does not seal a direct file.
fn supported(id: &str) -> bool {
    matches!(
        id,
        "sha256:2f024ab25f82fd06c6c213df0a2db6ec542e6463acd8bb5e799ed158468d6258"
            | "sha256:80ec6caed0a99abb27aa6775c9616c94a397417b6696466dfe59ae43c16f3e77"
            | "sha256:1744c3ff114040f6f1001c7e38429863eee833bbaa873e29f4ab34898477ada9"
            | "sha256:cfda8a6dcc5f18f2294b1f983a219305dbd8fa947aaf44c31b101e3de897669b"
    )
}

pub(in super::super) fn eligible(source: &crate::GgmlRuntimeSource) -> bool {
    supported(source.content_id()) && is_sealed_store_source(source)
}

pub(super) fn cache_error(error: SealedModelCacheError) -> MoonshineGgmlExecutorError {
    MoonshineGgmlExecutorError::RuntimeOwnershipFailed {
        stage: "cpu-model",
        reason: error.to_string(),
    }
}

// Cache selection also selects the allocation oracle: a CPU session binds
// Q8 embeddings directly, while a direct owner still needs the F32 copy.
#[derive(Clone)]
pub(super) struct Model(pub(super) MoonshinePreparedRuntime);

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        self.0.retained_system_memory_bytes()
    }
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        MoonshinePreparedRuntime::system_memory_quote(
            context.metadata,
            context.tensor_index,
            id,
            true,
        )
    }
}

// Only the session cache owns a permanent pack charge. Direct owners keep
// their existing placement-specific admission and retirement behavior.
pub(in super::super) fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<CpuSource, String> {
    let weights =
        acquire_sealed_pack_weight_residency(&preflight.runtime_source, "moonshine_residency")?;
    Ok(CpuSource::Shared(bind_resident_pack(preflight, weights)))
}

// The graph runners and static arenas admit their own storage. Charge the
// family-owned descriptor vectors here, not the shared tokenizer or weights.
fn descriptor_bytes(encoder: usize, decoder: usize, cross: usize) -> Result<u64, String> {
    let mut total = crate::models::system_memory_owner::SystemMemoryCapacity::default();
    for (count, size) in [
        (encoder, MoonshineEncoderGraphRuntime::LAYER_BYTES),
        (decoder, MoonshineDecoderGraphRuntime::LAYER_BYTES),
        (cross, MoonshineDecoderGraphRuntime::CROSS_LAYER_BYTES),
    ] {
        total.add_usize(
            count
                .checked_mul(size)
                .ok_or("moonshine session descriptor overflow")?,
            "moonshine session layers",
        )?;
    }
    Ok(total.finish())
}

pub(super) fn quote(
    metadata: super::super::runtime_contract::MoonshineExecutionMetadata,
    id: &str,
) -> Result<SystemMemoryAllocationQuote, MoonshineGgmlExecutorError> {
    let failure = |reason| MoonshineGgmlExecutorError::RuntimeOwnershipFailed {
        stage: "cpu-session",
        reason,
    };
    let bytes = descriptor_bytes(
        metadata.encoder_layers,
        metadata.decoder_layers,
        metadata.decoder_layers,
    )
    .map_err(failure)?;
    SystemMemoryAllocationQuote::new(format!("moonshine-cpu-session:{id}"), bytes, bytes)
        .map_err(|e| failure(e.to_string()))
}

pub(super) fn measure(state: &MoonshineUnifiedActorState) -> Result<u64, String> {
    let (decoder, cross) = state.decoder.layer_capacities();
    descriptor_bytes(state.encoder.layer_capacity(), decoder, cross)
}

#[cfg(test)]
#[test]
fn only_sealed_tiny_and_base_fp16_and_q8_use_sessions() {
    let catalog: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../model-registry/catalog.public.json"
    )))
    .unwrap();
    let mut accepted = Vec::new();
    for model in catalog["models"].as_array().unwrap() {
        for pack in model["quants"].as_array().unwrap() {
            let id = format!("sha256:{}", pack["sha256"].as_str().unwrap());
            assert!(!supported(pack["sha256"].as_str().unwrap()));
            if supported(&id) {
                assert_eq!(model["id"], "moonshine-tiny");
                accepted.push(pack["quant"].as_str().unwrap());
            }
        }
    }
    accepted.sort_unstable();
    assert_eq!(accepted, ["fp16", "q8_0"]);
    // Base is not in the public catalog.
    let fp16 = "sha256:1744c3ff114040f6f1001c7e38429863eee833bbaa873e29f4ab34898477ada9";
    let q8 = "sha256:cfda8a6dcc5f18f2294b1f983a219305dbd8fa947aaf44c31b101e3de897669b";
    assert!(supported(fp16));
    assert!(supported(q8));
}

#[cfg(test)]
#[test]
fn cold_model_waiters_cancel_or_retire_without_republishing_the_mapping() {
    use std::sync::mpsc;
    use std::time::Duration;
    const DEADLINE: Duration = Duration::from_secs(5);
    struct Stub;
    impl SystemMemoryMaterialization for Stub {
        fn retained_system_memory_bytes(&self) -> Result<u64, String> {
            Ok(0)
        }
    }
    impl HostNeutralPreparedRuntime for Stub {
        const RETAINS_SOURCE_MAPPING: bool = true;
        fn system_memory_quote(
            _: PreparedRuntimeQuoteContext<'_>,
            id: &str,
        ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
            SystemMemoryAllocationQuote::new(format!("moonshine-test:{id}"), 64, 64)
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.oasr");
    std::fs::write(&path, b"GGUFsame bytes").unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    let context = PreparedRuntimeQuoteContext {
        model_architecture: crate::MOONSHINE_GGML_ARCHITECTURE_ID,
        metadata: &crate::GgufMetadata::default(),
        tensor_index: &crate::GgufTensorIndex::empty_for_test(path),
        backend: GgmlCpuGraphBackend::Cpu,
    };
    let cache = SealedModelCache::<Stub>::default();
    let id = source.content_id();
    let admitted = cache.ticket(&source, ()).unwrap();
    drop(cache.evict(id));
    assert_eq!(admitted.check(), Err(SealedModelCacheError::Evicted));
    let ticket = cache.ticket(&source, ()).unwrap();
    let (started, building) = mpsc::channel();
    let (finish, release) = mpsc::channel();
    std::thread::scope(|scope| {
        let (cache, ticket) = (&cache, &ticket);
        let builder = scope.spawn(move || {
            cache
                .get_or_try_insert_with(
                    ticket,
                    || false,
                    context,
                    || {
                        started.send(()).unwrap();
                        release.recv_timeout(DEADLINE).unwrap();
                        Ok(Stub)
                    },
                    |error| error,
                    |error| panic!("{error}"),
                )
                .err()
        });
        building.recv_timeout(DEADLINE).unwrap();
        for cancel in [true, false] {
            let control = Arc::new(crate::TranscriptionControl::new());
            let waiter = Arc::clone(&control);
            let (ready, waiting) = mpsc::sync_channel(1);
            let (done, result) = mpsc::channel();
            scope.spawn(move || {
                let error = cache
                    .get_or_try_insert_with(
                        ticket,
                        || {
                            let canceled = waiter.is_canceled();
                            let _ = ready.try_send(());
                            canceled
                        },
                        context,
                        || panic!("waiter must not republish the model"),
                        |error| error,
                        |error| panic!("{error}"),
                    )
                    .err();
                done.send(error).unwrap();
            });
            waiting.recv_timeout(DEADLINE).unwrap();
            let expected = if cancel {
                control.request_cancel();
                SealedModelCacheError::Canceled
            } else {
                drop(cache.evict(id));
                SealedModelCacheError::Evicted
            };
            assert_eq!(result.recv_timeout(DEADLINE).unwrap(), Some(expected));
        }
        finish.send(()).unwrap();
        assert_eq!(
            builder.join().unwrap(),
            Some(SealedModelCacheError::Evicted)
        );
    });
    let fresh = cache.ticket(&source, ()).unwrap();
    let load = || {
        cache
            .get_or_try_insert_with(
                &fresh,
                || false,
                context,
                || Ok(Stub),
                cache_error,
                |error| panic!("{error}"),
            )
            .unwrap()
    };
    let model = load();
    drop(cache.evict("unrelated"));
    assert!(Arc::ptr_eq(&model, &load()));
    drop(cache.clear());
    assert_eq!(fresh.check(), Err(SealedModelCacheError::Evicted));
}

#[cfg(all(test, unix))]
#[test]
fn replacing_direct_path_with_identical_store_object_rejects_old_mapping() {
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let direct = dir.path().join("direct.oasr");
    fs::write(&direct, b"GGUFsame bytes").unwrap();
    crate::content_store::seal_object(&direct).unwrap();
    let held = crate::validate_ggml_runtime_source_path(&direct).unwrap();
    assert!(!eligible(&held));
    let id = held.content_id();
    let root = dir.path().join("models");
    let object =
        crate::content_store::object_path(&root, id.strip_prefix("sha256:").unwrap()).unwrap();
    fs::create_dir_all(object.parent().unwrap()).unwrap();
    fs::copy(&direct, &object).unwrap();
    crate::content_store::seal_object(&object).unwrap();
    fs::rename(&direct, dir.path().join("original")).unwrap();
    std::os::unix::fs::symlink(&object, &direct).unwrap();
    let current = crate::validate_ggml_runtime_source_path(&direct).unwrap();
    assert_eq!(current.content_id(), id);
    use crate::models::native_execution_services::session::matches_sealed_generation;
    assert!(matches_sealed_generation(
        &root,
        &current,
        current.content_id()
    ));
    assert!(!matches_sealed_generation(&root, &held, held.content_id()));
}

#[cfg(test)]
#[test]
fn session_descriptors_include_both_decoder_tables_and_reject_overflow() {
    let bytes = descriptor_bytes(1, 2, 2).unwrap();
    assert_eq!(
        bytes,
        (MoonshineEncoderGraphRuntime::LAYER_BYTES
            + 2 * (MoonshineDecoderGraphRuntime::LAYER_BYTES
                + MoonshineDecoderGraphRuntime::CROSS_LAYER_BYTES)) as u64
    );
    assert!(descriptor_bytes(1, 2, usize::MAX).is_err());
}
