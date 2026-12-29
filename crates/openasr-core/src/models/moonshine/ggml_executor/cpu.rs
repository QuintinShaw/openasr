use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::models::native_execution_services::session::LoadedModel;
use crate::models::native_execution_services::{
    current_memory_reservation_cohort_id, current_native_execution_memory_broker,
};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryOwnerError, reserve_host_activation,
};

// Only the qualified Tiny and Base FP16 and Q8_0 objects may back
// persistent graph views. A matching digest alone does not seal a direct file.
fn qualified(id: &str, sealed: Option<&str>) -> bool {
    sealed == Some(id) && supported(id)
}

fn supported(id: &str) -> bool {
    matches!(
        id,
        "sha256:2f024ab25f82fd06c6c213df0a2db6ec542e6463acd8bb5e799ed158468d6258"
            | "sha256:80ec6caed0a99abb27aa6775c9616c94a397417b6696466dfe59ae43c16f3e77"
            | "sha256:1744c3ff114040f6f1001c7e38429863eee833bbaa873e29f4ab34898477ada9"
            | "sha256:cfda8a6dcc5f18f2294b1f983a219305dbd8fa947aaf44c31b101e3de897669b"
    )
}

// The caller's path may now point to the store even though the held mapping
// still belongs to a different file. Check the store's own file descriptor.
fn matches_sealed_generation(
    root: &std::path::Path,
    source: &crate::GgmlRuntimeSource,
) -> Option<()> {
    let path =
        crate::content_store::object_path(root, source.content_id().strip_prefix("sha256:")?)
            .ok()?;
    let file = std::fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || !metadata.permissions().readonly() {
        return None;
    }
    (crate::StrongFileIdentity::of_file(&file, &metadata)? == source.strong_file_identity())
        .then_some(())
}

pub(in super::super) fn eligible(source: &crate::GgmlRuntimeSource) -> bool {
    qualified(
        source.content_id(),
        source.trusted_store_content_id().as_deref(),
    ) && crate::content_store::default_models_root()
        .and_then(|root| matches_sealed_generation(&root, source))
        .is_some()
}

// PreparedRuntimeCache publishes synchronously, but its single-flight wait
// cannot observe cancellation. Serialize only that call, never inference or
// the enclosing candidate transaction. Independent mappings can load together.
#[derive(Default)]
pub(super) struct Loads {
    state: std::sync::Mutex<LoadState>,
    finished: std::sync::Condvar,
}

#[derive(Default)]
struct LoadState {
    active: std::collections::HashSet<(String, crate::StrongFileIdentity)>,
    // Only the four qualified content IDs enter this map, not arbitrary paths.
    generations: std::collections::HashMap<String, u64>,
}

struct Loading<'a> {
    loads: &'a Loads,
    key: (String, crate::StrongFileIdentity),
}

impl Loads {
    fn lock(&self) -> std::sync::MutexGuard<'_, LoadState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn generation(&self, id: &str) -> u64 {
        *self.lock().generations.entry(id.to_owned()).or_default()
    }

    pub(super) fn admit(&self, source: &crate::GgmlRuntimeSource) -> Option<u64> {
        let id = source.content_id();
        if !supported(id) {
            return None;
        }
        // Capture the epoch before checking the store, not after admission:
        // an uninstall can detach this mapping during the file checks.
        let generation = self.generation(id);
        eligible(source).then_some(generation)
    }

    pub(super) fn prepare<T: HostNeutralPreparedRuntime>(
        &self,
        cache: &PreparedRuntimeCache<T>,
        generation: u64,
        source: &crate::GgmlRuntimeSource,
        context: PreparedRuntimeQuoteContext<'_>,
        canceled: impl Fn() -> bool,
        build: impl Fn() -> Result<T, MoonshineGgmlExecutorError>,
    ) -> Result<(PreparedRuntimeHandle<T>, u64), MoonshineGgmlExecutorError> {
        let id = source.content_id();
        if let Some(model) = cache.ready(source) {
            return Ok((model, generation));
        }
        let _load = self.acquire(source, canceled)?;
        let unavailable = || MoonshineGgmlExecutorError::PreparedRuntimeFailed {
            reason: "moonshine model cache unavailable; retry".into(),
        };
        let capacity =
            |error: SystemMemoryOwnerError| MoonshineGgmlExecutorError::PreparedRuntimeFailed {
                reason: error.to_string(),
            };
        // The shared slot is now reserved when the closure runs. Only an
        // eviction before reservation needs a detached build (None); never
        // retry a real allocation or model error.
        let model = match cache.get_or_try_insert_with(
            source,
            context,
            || {
                if !self.current(id, generation) {
                    return Err(None);
                }
                build().map_err(Some)
            },
            || Some(unavailable()),
            |error| Some(capacity(error)),
        ) {
            Ok(model) => model,
            Err(Some(error)) => return Err(error),
            Err(None) => PreparedRuntimeCache::default().get_or_try_insert_with(
                source,
                context,
                build,
                unavailable,
                capacity,
            )?,
        };
        Ok((model, generation))
    }

    fn acquire(
        &self,
        source: &crate::GgmlRuntimeSource,
        canceled: impl Fn() -> bool,
    ) -> Result<Loading<'_>, MoonshineGgmlExecutorError> {
        let key = (
            source.content_id().to_owned(),
            source.strong_file_identity(),
        );
        let mut state = self.lock();
        loop {
            if canceled() {
                return Err(MoonshineGgmlExecutorError::RuntimeOwnershipFailed {
                    stage: "cpu-model",
                    reason: "transcription canceled waiting for Moonshine model".into(),
                });
            }
            if state.active.insert(key.clone()) {
                return Ok(Loading { loads: self, key });
            }
            state = self
                .finished
                .wait_timeout(state, std::time::Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    pub(super) fn invalidate(&self, id: Option<&str>, detach: impl FnOnce()) {
        // No new epoch can observe an old cache slot. Conversely a builder
        // checks its epoch only after reserving a slot, so it is either
        // detached here or cannot publish into the shared cache.
        let mut state = self.lock();
        detach();
        for (content, generation) in &mut state.generations {
            if id.is_none_or(|id| id == content) {
                *generation = generation.wrapping_add(1);
            }
        }
    }

    pub(super) fn current(&self, id: &str, generation: u64) -> bool {
        self.lock().generations.get(id) == Some(&generation)
    }
}

impl Drop for Loading<'_> {
    fn drop(&mut self) {
        self.loads.lock().active.remove(&self.key);
        self.loads.finished.notify_all();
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
    let capacity = |reason| {
        SystemMemoryOwnerError::capacity_failure("moonshine_residency", reason).to_string()
    };
    let broker = current_native_execution_memory_broker()
        .ok_or_else(|| capacity("no injected memory broker"))?;
    let snapshot = DeviceMemorySnapshot {
        free_bytes: crate::host::host_available_memory_bytes()
            .ok_or_else(|| capacity("host available memory unavailable"))?,
        total_bytes: crate::host::host_total_memory_bytes()
            .ok_or_else(|| capacity("host total memory unavailable"))?,
        confidence: MemoryObservationConfidence::DeviceSnapshot,
    };
    let mapping = preflight.runtime_source.backing_mmap();
    let cohort = current_memory_reservation_cohort_id();
    let (weights, _) = reserve_host_activation(snapshot, |snapshot| {
        broker.acquire_open_pack_weight_residency(
            MemoryDomainKey::SystemMemory,
            Arc::clone(&mapping),
            snapshot,
            cohort,
        )
    })?;
    Ok(CpuSource::Shared(LoadedModel {
        preflight: preflight.clone(),
        weights,
    }))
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
            assert!(!qualified(&id, None));
            if qualified(&id, Some(&id)) {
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
    assert!(qualified(fp16, Some(fp16)));
    assert!(!qualified(fp16, None));
    assert!(!qualified(fp16, Some(q8)));
    assert!(!qualified(q8, None));
    assert!(!qualified(q8, Some(fp16)));
    assert!(qualified(q8, Some(q8)));
}

#[cfg(test)]
#[test]
fn cold_model_waiter_cancels_before_first_request_finishes_loading() {
    use std::sync::mpsc;
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.oasr");
    std::fs::write(&path, b"GGUFsame bytes").unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    let loads = Loads::default();
    let first = loads.acquire(&source, || false).unwrap();
    let control = crate::TranscriptionControl::new();
    let (started, waiting) = mpsc::sync_channel(1);
    let (done, result) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let second = loads.acquire(&source, || {
                let canceled = control.is_canceled();
                let _ = started.try_send(());
                canceled
            });
            done.send(matches!(
                second,
                Err(MoonshineGgmlExecutorError::RuntimeOwnershipFailed {
                    stage: "cpu-model",
                    ..
                })
            ))
            .unwrap();
        });
        waiting.recv_timeout(Duration::from_secs(2)).unwrap();
        control.request_cancel();
        let canceled = result.recv_timeout(Duration::from_secs(2));
        drop(first);
        assert!(canceled.unwrap());
    });
    assert!(loads.acquire(&source, || false).is_ok());
}

#[cfg(test)]
#[test]
fn evicted_cold_waiter_finishes_without_republishing_the_mapping() {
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
    let loads = Loads::default();
    let cache = PreparedRuntimeCache::default();
    let id = source.content_id();
    // Eviction between successful admission and the first cache lookup.
    let admitted = loads.generation(id);
    loads.invalidate(Some(id), || cache.evict_content_id(id));
    let (_held, old) = loads
        .prepare(&cache, admitted, &source, context, || false, || Ok(Stub))
        .unwrap();
    assert!(!loads.current(id, old));
    assert!(cache.ready(&source).is_none());

    let first = loads.acquire(&source, || false).unwrap();
    let (started, waiting) = std::sync::mpsc::sync_channel(1);
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            loads
                .prepare(
                    &cache,
                    loads.generation(id),
                    &source,
                    context,
                    || {
                        let _ = started.try_send(());
                        false
                    },
                    || Ok(Stub),
                )
                .unwrap()
        });
        let entered = waiting.recv_timeout(std::time::Duration::from_secs(2));
        loads.invalidate(Some(id), || cache.evict_content_id(id));
        drop(first);
        entered.unwrap();
        let (_held, old) = waiter.join().unwrap();
        assert!(!loads.current(id, old));
        assert!(cache.ready(&source).is_none());
        let (model, fresh) = loads
            .prepare(
                &cache,
                loads.generation(id),
                &source,
                context,
                || false,
                || Ok(Stub),
            )
            .unwrap();
        loads.invalidate(Some("unrelated"), || cache.evict_content_id("unrelated"));
        assert!(loads.current(id, fresh));
        assert!(Arc::ptr_eq(&model, &cache.ready(&source).unwrap()));
        loads.invalidate(None, || cache.clear());
        assert!(!loads.current(id, fresh));
        assert!(cache.ready(&source).is_none());
    });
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
    assert!(matches_sealed_generation(&root, &current).is_some());
    assert!(matches_sealed_generation(&root, &held).is_none());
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
