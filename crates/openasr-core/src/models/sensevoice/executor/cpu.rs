use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::GgmlCpuGraphConfig;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SessionPool, SessionRequest, Stage,
};
use crate::models::native_execution_services::{
    current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::reserve_host_activation;
use std::collections::HashMap;
use std::sync::{Condvar, Mutex};

const SESSIONS: usize = 2;
type Binding = LoadedModel<PackWeightResidencyHandle>;
struct Model(Binding);

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let bytes = Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(
            |reason| SystemMemoryOwnerError::capacity_failure("sensevoice_model", reason),
        )?;
        SystemMemoryAllocationQuote::new(format!("sensevoice-model:{id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let p = &self.0.preflight;
        Binding::binding_bytes(&p.metadata, &p.tensor_index, p.runtime_source.content_id())
    }
}

fn load(preflight: &crate::GgufRuntimeSourcePreflight) -> Result<Model, String> {
    let capacity = |reason| {
        SystemMemoryOwnerError::capacity_failure("sensevoice_residency", reason).to_string()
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
    Ok(Model(LoadedModel {
        preflight: preflight.clone(),
        weights,
    }))
}

const FP16: &str = "sha256:97a59d7cd080731a1972fc87fd089b3cccfd20ca77ce5bc3e90d54a8d0802ea7";
const Q8: &str = "sha256:785a1d45ac22289a5c67927f16f2fc40fd5dae11a630c6c4484092f321517f82";

fn qualified(id: &str, trusted: Option<&str>) -> bool {
    matches!(id, FP16 | Q8) && trusted == Some(id)
}

// A display path may now point to a different generation with identical bytes.
// Compare the held mapping only with the store's own read-only file handle.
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

pub(super) fn config(request: &GgmlAsrExecutionViewRequest) -> Option<GgmlCpuGraphConfig> {
    let runtime = request.resolved_runtime;
    let backend = runtime.backend();
    let options = &request.request_options;
    if backend != GgmlCpuGraphBackend::Cpu
        || options.serve_batch.enabled()
        || options.adapter_path.is_some()
        || options.phrase_bias.is_some()
        || selection_evidence_requested()
    {
        return None;
    }
    let source = &request.runtime_source_preflight().runtime_source;
    if !qualified(
        source.content_id(),
        source.trusted_store_content_id().as_deref(),
    ) {
        return None;
    }
    matches_sealed_generation(&crate::content_store::default_models_root()?, source)?;
    let encoder = sensevoice_encoder_graph_config(backend);
    crate::models::graph_runtime_config::prefer_shared_cpu_owner(
        backend,
        encoder,
        encoder,
        runtime.reuse_mode(),
    )
    .then_some(encoder)
}

struct State {
    runtime: SenseVoicePreparedRuntime,
    // Keep the mapping and its admission alive until after graph teardown.
    _model: PreparedRuntimeHandle<Model>,
}

// Unlike runtime checkouts, a model build must wake its waiters immediately,
// not when the enclosing candidate commits after inference. The host cache
// owns publication; this only bounds cancellation latency on a cold miss.
type Generation = (String, crate::StrongFileIdentity);
#[derive(Default)]
struct ColdBuilds {
    active: Mutex<HashMap<Generation, Arc<Condvar>>>,
}

struct Building<'a>(&'a ColdBuilds, Generation);

impl Drop for Building<'_> {
    fn drop(&mut self) {
        let mut builds = self
            .0
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(wake) = builds.remove(&self.1) {
            wake.notify_all();
        }
    }
}

impl ColdBuilds {
    fn prepare<T>(
        &self,
        source: &crate::GgmlRuntimeSource,
        control: &crate::TranscriptionControl,
        build: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let key = (
            source.content_id().to_owned(),
            source.strong_file_identity(),
        );
        let mut builds = self
            .active
            .lock()
            .map_err(|_| "sensevoice build lock poisoned".to_string())?;
        loop {
            if control.is_canceled() {
                return Err("transcription canceled waiting for SenseVoice model".into());
            }
            let Some(wake) = builds.get(&key).cloned() else {
                builds.insert(key.clone(), Arc::new(Condvar::new()));
                drop(builds);
                let _building = Building(self, key);
                return build();
            };
            // Cancellation does not signal this condition variable. Use the
            // same cancellation check interval as the exclusive owner pool.
            builds = wake
                .wait_timeout(builds, std::time::Duration::from_millis(25))
                .map_err(|_| "sensevoice build lock poisoned".to_string())?
                .0;
        }
    }
}

pub(super) struct Cache {
    sessions: SessionPool<(SenseVoiceRuntimeCacheKey, crate::StrongFileIdentity), State>,
    models: PreparedRuntimeCache<Model>,
    cold: ColdBuilds,
}

impl Cache {
    pub(super) fn new() -> Self {
        let limits = AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
            SENSEVOICE_RUNTIME_MAX_IDLE_ENTRIES,
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
            SESSIONS,
        );
        Self {
            sessions: SessionPool::new("openasr-sv-cpu", limits),
            models: PreparedRuntimeCache::default(),
            cold: ColdBuilds::default(),
        }
    }
    pub(super) fn clear(&self) {
        self.sessions.clear();
        self.models.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        self.sessions
            .evict_where(|((key, ..), _)| key.pack_content_id == id);
        self.models.evict_content_id(id);
    }
    fn model(
        &self,
        source: &crate::GgmlRuntimeSource,
        control: &crate::TranscriptionControl,
        prepare: impl FnOnce() -> Result<PreparedRuntimeHandle<Model>, String>,
    ) -> Result<PreparedRuntimeHandle<Model>, String> {
        if let Some(model) = self.models.ready(source) {
            return Ok(model);
        }
        // The host cache's single-flight wait cannot observe cancellation. Only
        // misses take this cancellable build permit, keyed like the host cache.
        // It owns no payload or idle state; prepare rechecks the cache itself.
        self.cold.prepare(source, control, prepare)
    }

    pub(super) fn transcribe(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        config: GgmlCpuGraphConfig,
    ) -> Result<SenseVoiceTranscription, String> {
        let demand = CpuSessionDemand::preparing();
        let p = request.runtime_source_preflight();
        let source = &p.runtime_source;
        let runtime = request.resolved_runtime;
        let backend = runtime.backend();
        let model = self.model(source, &request.execution_context.control, || {
            self.models.get_or_try_insert_with(
                source,
                PreparedRuntimeQuoteContext {
                    model_architecture: request.selected_family.model_architecture,
                    metadata: &p.metadata,
                    tensor_index: &p.tensor_index,
                    backend,
                },
                || load(p),
                || "sensevoice model cache poisoned".to_string(),
                |e| e.to_string(),
            )
        })?;
        let id = source.content_id();
        let key = (
            PackContentKey::for_runtime_source(source),
            current_execution_lane_key(backend),
            runtime.output_contract(),
            runtime.output_plan(),
            runtime.reuse_mode(),
        );
        let metadata =
            parse_sensevoice_execution_metadata(&p.metadata).map_err(|e| e.to_string())?;
        let session = self.sessions.checkout_session(
            (key, source.strong_file_identity()),
            SessionRequest {
                content_id: id,
                control: &request.execution_context.control,
                cpu: Some([config, config]),
                max_sessions: SESSIONS,
            },
            || {
                sensevoice_runtime_system_memory_quote(&p.metadata, &p.tensor_index, metadata, id)
                    .map_err(|e| e.to_string())
            },
            move || {
                let proof = &model.0.preflight;
                let reader =
                    build_runtime_tensor_reader_from_preflight(proof).map_err(|e| e.to_string())?;
                let runtime = materialize_sensevoice_prepared_runtime(
                    proof,
                    &reader,
                    &proof.metadata,
                    metadata,
                    backend,
                    runtime.output_plan(),
                    runtime.reuse_mode(),
                )?;
                Ok(State {
                    runtime,
                    _model: model,
                })
            },
            |state| state.runtime.retained_system_memory_bytes(),
            |e| e.to_string(),
        )?;
        drop(demand);
        let samples = request.prepared_audio.samples_f32.to_owned_pcm_slice();
        let language = request.request_options.language.clone();
        let progress = request
            .execution_context
            .decode_work_progress_observer()
            .cloned();
        session
            .run(Stage::Encoder, move |state| {
                state
                    .runtime
                    .transcribe(&samples, language.as_deref(), None, progress.as_ref())
            })
            .map_err(|e| e.to_string())?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn only_trusted_small_fp16_and_q8_are_qualified() {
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
                    assert_eq!(model["id"], "sensevoice-small");
                    accepted.push(pack["quant"].as_str().unwrap());
                }
            }
        }
        assert!(!qualified(FP16, Some(Q8)));
        accepted.sort_unstable();
        assert_eq!(accepted, ["fp16", "q8_0"]);
    }

    #[test]
    fn cold_waiter_cancels_before_the_first_model_build_finishes() {
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cold.oasr");
        fs::write(&path, b"GGUFcold").unwrap();
        let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
        let cache = Cache::new();
        let control = crate::TranscriptionControl::new();
        let key = (
            source.content_id().to_owned(),
            source.strong_file_identity(),
        );
        let (done, result) = mpsc::channel();
        std::thread::scope(|scope| {
            let first = cache.model(&source, &crate::TranscriptionControl::new(), || {
                scope.spawn(|| {
                    let second = cache.model(&source, &control, || panic!("duplicate build"));
                    done.send(second.err()).unwrap();
                });
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while Arc::strong_count(&cache.cold.active.lock().unwrap()[&key]) == 1 {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::yield_now();
                }
                control.request_cancel();
                let error = result
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap()
                    .unwrap();
                assert!(error.contains("canceled"));
                Err("first build finished".into())
            });
            assert_eq!(first.err().as_deref(), Some("first build finished"));
        });
        let retry = cache.model(&source, &crate::TranscriptionControl::new(), || {
            Err("retry".into())
        });
        assert_eq!(retry.err().as_deref(), Some("retry"));
    }

    #[test]
    fn cold_build_releases_before_candidate_commit() {
        use crate::device::execution_policy::{
            ExecutionCandidate, ExecutionDeviceSnapshot, ExecutionPlacement,
        };
        use crate::models::native_execution_services::{
            CandidateActivationQuoteSource, install_candidate_activation_quote,
            run_execution_candidate_attempt, test_native_execution_services,
        };
        let services = test_native_execution_services();
        let candidate = ExecutionCandidate {
            device: ExecutionDeviceSnapshot {
                route: crate::device::execution_route::ResolvedExecutionRoute::cpu(),
                ggml_kind: crate::ggml_runtime::GgmlBackendKind::Cpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: ExecutionPlacement::CpuOnly,
        };
        let _quote = install_candidate_activation_quote(CandidateActivationQuoteSource::Declared(
            SystemMemoryAllocationQuote::new("sensevoice-fixture", 65536, 65536).unwrap(),
        ));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cold.oasr");
        fs::write(&path, b"GGUFcold").unwrap();
        let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
        let cache = Cache::new();
        let key = (
            source.content_id().to_owned(),
            source.strong_file_identity(),
        );
        let (done, result) = std::sync::mpsc::channel();
        let published = std::sync::OnceLock::new();
        std::thread::scope(|scope| {
            let attempt = run_execution_candidate_attempt(&services, &candidate, || {
                let first = cache
                    .cold
                    .prepare(&source, &crate::TranscriptionControl::new(), || {
                        scope.spawn(|| {
                            let second = cache
                                .cold
                                .prepare(&source, &crate::TranscriptionControl::new(), || {
                                    Ok(Arc::clone(published.get().unwrap()))
                                })
                                .unwrap();
                            done.send(second).unwrap();
                        });
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_secs(2);
                        while Arc::strong_count(&cache.cold.active.lock().unwrap()[&key]) == 1 {
                            assert!(std::time::Instant::now() < deadline);
                            std::thread::yield_now();
                        }
                        Ok(Arc::clone(published.get_or_init(|| Arc::new(()))))
                    })
                    .unwrap();
                result
                    .recv_timeout(std::time::Duration::from_secs(2))
                    .map(|second| assert!(Arc::ptr_eq(&first, &second)))
            });
            attempt.result.unwrap();
        });
    }

    #[test]
    fn direct_read_only_pack_is_not_the_admitted_object() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("models");
        let path = dir.path().join("external.oasr");
        fs::write(&path, b"GGUFsame bytes").unwrap();
        crate::content_store::seal_object(&path).unwrap();
        let direct = crate::validate_ggml_runtime_source_path(&path).unwrap();
        let admitted = crate::content_store::admit_file(&path, &root, |_| Ok(())).unwrap();
        let sealed = crate::validate_ggml_runtime_source_path(&admitted.object_path).unwrap();
        assert_eq!(direct.content_id(), sealed.content_id());
        assert_eq!(direct.trusted_store_content_id(), None);
        assert!(matches_sealed_generation(&root, &direct).is_none());
        assert!(matches_sealed_generation(&root, &sealed).is_some());
    }

    #[cfg(unix)]
    #[test]
    fn replacing_display_path_with_sealed_object_rejects_old_mapping() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("models");
        let path = dir.path().join("direct.oasr");
        fs::write(&path, b"GGUFsame bytes").unwrap();
        crate::content_store::seal_object(&path).unwrap();
        let held = crate::validate_ggml_runtime_source_path(&path).unwrap();
        let admitted = crate::content_store::admit_file(&path, &root, |_| Ok(())).unwrap();
        fs::rename(&path, dir.path().join("old")).unwrap();
        std::os::unix::fs::symlink(&admitted.object_path, &path).unwrap();
        let current = crate::validate_ggml_runtime_source_path(&path).unwrap();
        assert_eq!(held.content_id(), current.content_id());
        assert!(matches_sealed_generation(&root, &current).is_some());
        assert!(matches_sealed_generation(&root, &held).is_none());
    }
}
