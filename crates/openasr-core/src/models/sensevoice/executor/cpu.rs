use super::*;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::GgmlCpuGraphConfig;
use crate::models::native_execution_services::selection_evidence_requested;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SessionPool, SessionRequest, Stage,
};
use crate::models::native_execution_services::session::{
    SealedModelCache, acquire_sealed_pack_weight_residency, is_sealed_store_source,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};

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
    let weights =
        acquire_sealed_pack_weight_residency(preflight.runtime_source(), "sensevoice_residency")?;
    Ok(Model(LoadedModel {
        preflight: preflight.clone(),
        weights,
    }))
}

const FP16: &str = "sha256:97a59d7cd080731a1972fc87fd089b3cccfd20ca77ce5bc3e90d54a8d0802ea7";
const Q8: &str = "sha256:785a1d45ac22289a5c67927f16f2fc40fd5dae11a630c6c4484092f321517f82";

fn qualified_content_id(id: &str) -> bool {
    matches!(id, FP16 | Q8)
}

fn config(request: &GgmlAsrExecutionViewRequest) -> Option<GgmlCpuGraphConfig> {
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
    let encoder = sensevoice_encoder_graph_config(backend);
    crate::models::native_execution_services::session::SessionRequest::cpu_stages(
        backend,
        encoder,
        encoder,
        runtime.reuse_mode(),
    )
    .map(|[encoder, _]| encoder)
}

struct State {
    runtime: SenseVoicePreparedRuntime,
    // Keep the mapping and its admission alive until after graph teardown.
    _model: PreparedRuntimeHandle<Model>,
}

pub(super) struct Cache {
    sessions: SessionPool<(SenseVoiceRuntimeCacheKey, crate::StrongFileIdentity), State>,
    models: SealedModelCache<Model>,
}

impl Cache {
    pub(super) fn new() -> Self {
        let limits = SessionPoolLimits::new(
            SENSEVOICE_RUNTIME_MAX_IDLE_ENTRIES,
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
            SESSIONS,
        );
        Self {
            sessions: SessionPool::new("openasr-sv-cpu", limits),
            models: SealedModelCache::default(),
        }
    }
    pub(super) fn clear(&self) {
        let _fence = self.models.clear();
        self.sessions.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        let _fence = self.models.evict(id);
        self.sessions
            .evict_where(|((key, ..), _)| key.pack_content_id == id);
    }

    pub(super) fn transcribe(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Option<SenseVoiceTranscription>, String> {
        let Some(config) = config(request) else {
            return Ok(None);
        };
        let p = request.runtime_source_preflight();
        let source = p.runtime_source();
        let ticket = self.models.ticket(source, ()).map_err(|e| e.to_string())?;
        let qualified = qualified_content_id(source.content_id()) && is_sealed_store_source(source);
        ticket.check().map_err(|e| e.to_string())?;
        if !qualified {
            return Ok(None);
        }
        let demand = CpuSessionDemand::preparing();
        let runtime = request.resolved_runtime;
        let backend = runtime.backend();
        let model = self.models.get_or_try_insert_with(
            &ticket,
            || request.execution_context.control.is_canceled(),
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: &p.metadata,
                tensor_index: &p.tensor_index,
                backend,
            },
            || load(p),
            |e| e.to_string(),
            |e| e.to_string(),
        )?;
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
                ticket.check().map_err(|e| e.to_string())?;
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
        ticket.check().map_err(|e| e.to_string())?;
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
            .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::native_execution_services::session::{
        SealedModelTicket, matches_sealed_generation,
    };
    use std::fs;
    use std::sync::mpsc;
    use std::time::Duration;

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
                if qualified_content_id(&id) {
                    assert_eq!(model["id"], "sensevoice-small");
                    accepted.push(pack["quant"].as_str().unwrap());
                }
            }
        }
        accepted.sort_unstable();
        assert_eq!(accepted, ["fp16", "q8_0"]);
    }

    fn with_sealed_fixture(test: impl FnOnce(&crate::GgufRuntimeSourcePreflight)) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("models");
        let path = dir.path().join("cold.oasr");
        let spec = crate::testing::TinyGgufFixtureSpec::sensevoice_oasr_v1_runtime_ready(
            "sensevoice-small",
        );
        crate::testing::write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let _env = crate::test_process_env::TestProcessEnvGuard::new([
            ("OPENASR_HOME", Some(dir.path().into())),
            ("OPENASR_MODELS_DIR", Some(root.clone().into_os_string())),
        ]);
        let pack = crate::content_store::admit_file(&path, &root, |_| Ok(())).unwrap();
        let proof =
            crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&pack.object_path)
                .unwrap();
        assert!(is_sealed_store_source(proof.runtime_source()));
        test(&proof);
    }

    fn cached_model(
        cache: &Cache,
        ticket: &SealedModelTicket,
        p: &crate::GgufRuntimeSourcePreflight,
        canceled: impl Fn() -> bool,
        build: impl FnOnce() -> Result<Model, String>,
    ) -> Result<PreparedRuntimeHandle<Model>, String> {
        cache.models.get_or_try_insert_with(
            ticket,
            canceled,
            PreparedRuntimeQuoteContext {
                model_architecture: SENSEVOICE_GGML_ARCHITECTURE_ID,
                metadata: p.metadata(),
                tensor_index: p.tensor_index(),
                backend: GgmlCpuGraphBackend::Cpu,
            },
            build,
            |e| e.to_string(),
            |e| e.to_string(),
        )
    }

    #[test]
    fn cold_waiter_cancels_before_the_first_model_build_finishes() {
        with_sealed_fixture(|p| {
            let cache = Cache::new();
            let ticket = cache.models.ticket(p.runtime_source(), ()).unwrap();
            let control = crate::TranscriptionControl::new();
            let (waiting, started) = mpsc::sync_channel(1);
            let (done, result) = mpsc::channel();
            std::thread::scope(|scope| {
                let first = cached_model(
                    &cache,
                    &ticket,
                    p,
                    || false,
                    || {
                        scope.spawn(|| {
                            let second = cached_model(
                                &cache,
                                &ticket,
                                p,
                                || {
                                    let canceled = control.is_canceled();
                                    let _ = waiting.try_send(());
                                    canceled
                                },
                                || panic!("canceled waiter started a build"),
                            );
                            done.send(second.err()).unwrap();
                        });
                        started.recv_timeout(Duration::from_secs(2)).unwrap();
                        control.request_cancel();
                        let error = result
                            .recv_timeout(Duration::from_secs(2))
                            .unwrap()
                            .unwrap();
                        assert!(error.contains("canceled"));
                        Err("first build finished".into())
                    },
                );
                assert_eq!(first.err().as_deref(), Some("first build finished"));
            });
            let retry = cached_model(&cache, &ticket, p, || false, || Err("retry".into()));
            assert_eq!(retry.err().as_deref(), Some("retry"));
        });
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
            SystemMemoryAllocationQuote::new("sensevoice-fixture", 1048576, 1048576).unwrap(),
        ));
        with_sealed_fixture(|p| {
            let cache = Cache::new();
            let ticket = cache.models.ticket(p.runtime_source(), ()).unwrap();
            let (waiting, started) = mpsc::sync_channel(1);
            let (done, result) = mpsc::channel();
            std::thread::scope(|scope| {
                let attempt = run_execution_candidate_attempt(&services, &candidate, || {
                    let first = cached_model(
                        &cache,
                        &ticket,
                        p,
                        || false,
                        || {
                            scope.spawn(|| {
                                let second = cached_model(
                                    &cache,
                                    &ticket,
                                    p,
                                    || {
                                        let _ = waiting.try_send(());
                                        false
                                    },
                                    || panic!("same-key waiter started a build"),
                                );
                                done.send(second).unwrap();
                            });
                            started.recv_timeout(Duration::from_secs(2)).unwrap();
                            load(p)
                        },
                    )?;
                    let second = result
                        .recv_timeout(Duration::from_secs(2))
                        .map_err(|e| e.to_string())??;
                    assert!(Arc::ptr_eq(&first, &second));
                    Ok::<_, String>(())
                });
                assert!(attempt.candidate_failure.is_none());
                attempt.result.unwrap();
            });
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
        assert!(!matches_sealed_generation(
            &root,
            &direct,
            direct.content_id()
        ));
        assert!(matches_sealed_generation(
            &root,
            &sealed,
            sealed.content_id()
        ));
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
        assert!(matches_sealed_generation(
            &root,
            &current,
            current.content_id()
        ));
        assert!(!matches_sealed_generation(&root, &held, held.content_id()));
    }
}
