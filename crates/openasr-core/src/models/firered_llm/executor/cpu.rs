use super::*;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::models::firered_aed::graph_config::firered_encoder_graph_config;
use crate::models::native_execution_services::selection_evidence_requested;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, Session, SessionPool, SessionRequest,
};
use crate::models::native_execution_services::session::{
    SealedModelCache, SealedModelCacheError, SealedModelTicket,
    acquire_sealed_pack_weight_residency, is_sealed_store_source,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteBuilder,
    PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::SystemMemoryOwnerError;
use crate::nn::causal_lm::qwen_decoder_graph_config;

// Keep the BPE table under the same admission as the immutable source proof.
// The broker accounts mapped tensor pages separately from these owned bytes.
pub(super) struct Model {
    binding: LoadedModel<PackWeightResidencyHandle>,
    pub(super) tokenizer: Arc<FireRedLlmTokenizer>,
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let mut quote = PreparedRuntimeQuoteBuilder::new::<Self>(id);
        quote.add_owned_bytes(
            LoadedModel::<PackWeightResidencyHandle>::binding_bytes(
                context.metadata,
                context.tensor_index,
                id,
            )
            .map_err(|e| SystemMemoryOwnerError::capacity_failure("model binding", e))?,
            "model binding",
        )?;
        quote.add_tokenizer_metadata(context.metadata, true)?;
        quote.finish()
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let preflight = &self.binding.preflight;
        LoadedModel::<PackWeightResidencyHandle>::binding_bytes(
            &preflight.metadata,
            &preflight.tensor_index,
            preflight.runtime_source.content_id(),
        )?
        .checked_add(self.tokenizer.retained_system_memory_bytes()?)
        .ok_or_else(|| "model binding and tokenizer capacity overflow".into())
    }
}

pub(super) fn tokenizer(
    preflight: &crate::GgufRuntimeSourcePreflight,
) -> Result<Arc<FireRedLlmTokenizer>, FireRedLlmExecutorError> {
    FireRedLlmTokenizer::from_gguf_metadata(&preflight.metadata)
        .map(Arc::new)
        .map_err(
            |error: NativeAsrError| FireRedLlmExecutorError::TokenizerBuildFailed {
                reason: error.to_string(),
            },
        )
}

fn ownership(reason: String) -> FireRedLlmExecutorError {
    FireRedLlmExecutorError::RuntimeOwnershipFailed {
        stage: "cpu-model",
        reason,
    }
}

fn cache_error(error: SealedModelCacheError) -> FireRedLlmExecutorError {
    ownership(error.to_string())
}

fn load(preflight: &crate::GgufRuntimeSourcePreflight) -> Result<Model, FireRedLlmExecutorError> {
    let weights =
        acquire_sealed_pack_weight_residency(preflight.runtime_source(), "firered_llm_residency")
            .map_err(ownership)?;
    Ok(Model {
        binding: LoadedModel {
            preflight: preflight.clone(),
            weights,
        },
        tokenizer: tokenizer(preflight)?,
    })
}

const QUALIFIED_Q4_K: &str =
    "sha256:8f42a5895c778f58c9bc9d4a03c9f3776c763b7295690f7e272f39328f8e1e93";

fn qualified(source: &crate::GgmlRuntimeSource) -> bool {
    source.content_id() == QUALIFIED_Q4_K && is_sealed_store_source(source)
}

fn session_eligible(request: &GgmlAsrExecutionViewRequest) -> bool {
    let runtime = request.resolved_runtime;
    let backend = runtime.backend();
    let options = &request.request_options;
    backend == GgmlCpuGraphBackend::Cpu
        && !options.serve_batch.enabled()
        && options.prompt.is_none()
        && options.prompt_token_ids.is_none()
        && crate::adapter_pack::active_adapter_path(options.adapter_path.as_deref()).is_none()
        && !selection_evidence_requested()
        && crate::models::native_execution_services::session::SessionRequest::cpu_stages(
            backend,
            firered_encoder_graph_config(backend),
            qwen_decoder_graph_config(backend),
            runtime.reuse_mode(),
        )
        .is_some()
}

// Capacity partitions mutable KV storage, never the process-wide pack permit.
type Key = (
    FireRedLlmUnifiedRuntimeCacheKey,
    crate::StrongFileIdentity,
    crate::ggml_runtime::GgmlDecodeReuseMode,
    usize,
);

pub(super) struct State {
    graphs: FireRedLlmUnifiedRuntimeState,
    _model: PreparedRuntimeHandle<Model>,
}

pub(super) enum Owner {
    Cpu(Session<Key, State>),
    Gpu(FireRedLlmUnifiedRuntimeActor),
}

impl Owner {
    pub(super) fn run<O: Send + 'static, E: Send + 'static>(
        &self,
        stage: Stage,
        job: impl FnOnce(&mut FireRedLlmUnifiedRuntimeState) -> Result<O, E> + Send + 'static,
    ) -> Result<Result<O, E>, SessionError> {
        match self {
            Self::Cpu(session) => session.run(stage, move |state| job(&mut state.graphs)),
            Self::Gpu(actor) => actor.call_mut_fallible(job),
        }
    }
}

pub(super) struct Cache {
    sessions: SessionPool<Key, State>,
    models: SealedModelCache<Model>,
}

impl Cache {
    pub(super) fn new(limits: SessionPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new("openasr-firered-llm-cpu", limits),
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
            .evict_where(|(key, ..)| key.content.pack_content_id == id);
    }
    pub(super) fn demand(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Option<(CpuSessionDemand, SealedModelTicket)>, FireRedLlmExecutorError> {
        if !session_eligible(request) {
            return Ok(None);
        }
        let source = request.runtime_source_preflight().runtime_source();
        let ticket = self.models.ticket(source, ()).map_err(cache_error)?;
        let qualified = qualified(source);
        ticket.check().map_err(cache_error)?;
        Ok(qualified.then(|| (CpuSessionDemand::preparing(), ticket)))
    }

    pub(super) fn model(
        &self,
        preflight: &crate::GgufRuntimeSourcePreflight,
        ticket: &SealedModelTicket,
        control: &crate::TranscriptionControl,
    ) -> Result<PreparedRuntimeHandle<Model>, FireRedLlmExecutorError> {
        self.models.get_or_try_insert_with(
            ticket,
            || control.is_canceled(),
            PreparedRuntimeQuoteContext {
                model_architecture: crate::arch::FIRERED_LLM_GGML_ARCHITECTURE_ID,
                metadata: &preflight.metadata,
                tensor_index: &preflight.tensor_index,
                backend: GgmlCpuGraphBackend::Cpu,
            },
            || load(preflight),
            cache_error,
            |e| ownership(e.to_string()),
        )
    }
    pub(super) fn checkout(
        &self,
        control: &crate::TranscriptionControl,
        runtime: ResolvedFamilyRuntimeInput,
        capacity: Qwen3AsrKvCacheCapacity,
        model: (&PreparedRuntimeHandle<Model>, &SealedModelTicket),
        encoder: FireRedAedExecutionMetadata,
        decoder: FireRedLlmDecoderMetadata,
    ) -> Result<Owner, FireRedLlmExecutorError> {
        let (model, ticket) = model;
        let preflight = &model.binding.preflight;
        let source = &preflight.runtime_source;
        let backend = runtime.backend();
        let key = FireRedLlmUnifiedRuntimeCacheKey {
            content: PackContentKey::for_runtime_source(source),
            lane: current_execution_lane_key(backend),
            native_gqa: runtime.native_gqa_capability(),
            output_plan: runtime.output_plan(),
        };
        let owner = Arc::clone(model);
        let session = self.sessions.checkout_session(
            (
                key,
                source.strong_file_identity(),
                runtime.reuse_mode(),
                capacity.resident_positions(),
            ),
            SessionRequest {
                content_id: source.content_id(),
                control,
                cpu: Some([
                    firered_encoder_graph_config(backend),
                    qwen_decoder_graph_config(backend),
                ]),
                max_sessions: FIRERED_LLM_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
            },
            || {
                ticket.check().map_err(cache_error)?;
                FireRedLlmUnifiedRuntimeState::system_memory_quote(
                    preflight, encoder, decoder, backend,
                )
                .map_err(|reason| {
                    FireRedLlmExecutorError::RuntimeOwnershipFailed {
                        stage: "cpu-session",
                        reason,
                    }
                })
            },
            move || {
                Ok(State {
                    graphs: FireRedLlmUnifiedRuntimeState::build(
                        &owner.binding.preflight,
                        encoder,
                        decoder,
                        runtime,
                    )?,
                    _model: owner,
                })
            },
            |state| state.graphs.retained_system_memory_bytes(),
            |error| FireRedLlmGgmlExecutor::map_actor_error("cpu-session", error),
        )?;
        ticket.check().map_err(cache_error)?;
        Ok(Owner::Cpu(session))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::models::native_execution_services::session::matches_sealed_generation;
    use crate::models::native_execution_services::{
        CandidateActivationQuoteSource, install_candidate_activation_quote,
        install_native_execution_services, run_execution_candidate_attempt,
        test_native_execution_services,
    };

    fn write_fixture(dir: &std::path::Path, extra: usize) -> std::path::PathBuf {
        let path = dir.join(format!("llm-{extra}.oasr"));
        let spec =
            crate::testing::TinyGgufFixtureSpec::firered_llm_oasr_v1_runtime_ready("firered2-llm")
                .with_metadata("tokenizer.ggml.model", "gpt2")
                .with_string_array_metadata(
                    "tokenizer.ggml.tokens",
                    (0..64).map(|i| format!("t{i}")),
                )
                .with_string_array_metadata("tokenizer.ggml.merges", ["t 1"])
                .with_string_array_metadata("fixture.unused", ["x".repeat(extra)]);
        crate::testing::write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        path
    }

    fn store_env(dir: &std::path::Path) -> crate::test_process_env::TestProcessEnvGuard {
        crate::test_process_env::TestProcessEnvGuard::new([
            ("OPENASR_HOME", Some(dir.into())),
            (
                "OPENASR_MODELS_DIR",
                Some(dir.join("models").into_os_string()),
            ),
        ])
    }

    fn sealed_fixture(dir: &std::path::Path, extra: usize) -> crate::GgufRuntimeSourcePreflight {
        let loose = write_fixture(dir, extra);
        let pack =
            crate::content_store::admit_file(&loose, &dir.join("models"), |_| Ok(())).unwrap();
        let p =
            crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&pack.object_path)
                .unwrap();
        assert!(is_sealed_store_source(p.runtime_source()));
        p
    }

    fn cpu_candidate() -> crate::device::execution_policy::ExecutionCandidate {
        crate::device::execution_policy::ExecutionCandidate {
            device: crate::device::execution_policy::ExecutionDeviceSnapshot {
                route: crate::device::execution_route::ResolvedExecutionRoute::cpu(),
                ggml_kind: crate::ggml_runtime::GgmlBackendKind::Cpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: ExecutionPlacement::CpuOnly,
        }
    }

    fn admitted(
        services: &crate::models::native_execution_services::NativeExecutionServices,
        cache: &Cache,
        p: &crate::GgufRuntimeSourcePreflight,
        ticket: &SealedModelTicket,
    ) -> PreparedRuntimeHandle<Model> {
        let _quote = install_candidate_activation_quote(CandidateActivationQuoteSource::Declared(
            SystemMemoryAllocationQuote::new("llm-model", 1048576, 1048576).unwrap(),
        ));
        let attempt = run_execution_candidate_attempt(services, &cpu_candidate(), || {
            cache.model(p, ticket, &crate::TranscriptionControl::new())
        });
        assert!(attempt.candidate_failure.is_none());
        attempt.result.unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn replacing_a_direct_path_with_identical_sealed_bytes_rejects_the_old_mapping() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let direct = dir.path().join("direct.oasr");
        fs::write(&direct, b"GGUFsame bytes").unwrap();
        crate::content_store::seal_object(&direct).unwrap();
        let held = crate::validate_ggml_runtime_source_path(&direct).unwrap();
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
        assert_eq!(
            held.current_strong_file_identity(),
            Some(held.strong_file_identity())
        );
        assert!(matches_sealed_generation(&root, &current, id));
        assert!(!matches_sealed_generation(&root, &held, id));
    }

    #[test]
    fn only_sealed_catalog_q4_is_eligible() {
        let catalog: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../model-registry/catalog.public.json"
        )))
        .unwrap();
        let family = catalog["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == "firered2-llm")
            .unwrap();
        let q4 = family["quants"]
            .as_array()
            .unwrap()
            .iter()
            .find(|q| q["quant"] == "q4_k")
            .unwrap();
        assert_eq!(
            QUALIFIED_Q4_K,
            format!("sha256:{}", q4["sha256"].as_str().unwrap())
        );
        let tmp = tempfile::tempdir().unwrap();
        let path = write_fixture(tmp.path(), 1);
        let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
        assert!(!qualified(&source));
    }

    #[test]
    fn shared_binding_charges_nested_metadata_and_tokenizer_until_last_lease() {
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let executor = FireRedLlmGgmlExecutor::default();
        let tmp = tempfile::tempdir().unwrap();
        let _env = store_env(tmp.path());
        let broker = services.memory_broker();
        let charged = |extra| {
            let p = sealed_fixture(tmp.path(), extra);
            let ticket = executor.cpu.models.ticket(p.runtime_source(), ()).unwrap();
            let control = crate::TranscriptionControl::new();
            let id = p.runtime_source.content_id();
            let quote = Model::system_memory_quote(
                PreparedRuntimeQuoteContext {
                    model_architecture: crate::arch::FIRERED_LLM_GGML_ARCHITECTURE_ID,
                    metadata: p.metadata(),
                    tensor_index: p.tensor_index(),
                    backend: GgmlCpuGraphBackend::Cpu,
                },
                id,
            )
            .unwrap();
            let model = admitted(&services, &executor.cpu, &p, &ticket);
            assert!(Arc::ptr_eq(
                &model,
                &executor.cpu.model(&p, &ticket, &control).unwrap()
            ));
            let measured = model.retained_system_memory_bytes().unwrap();
            let binding = LoadedModel::<PackWeightResidencyHandle>::binding_bytes(
                p.metadata(),
                p.tensor_index(),
                id,
            )
            .unwrap();
            assert!(quote.retained_bytes > binding && measured > binding);
            assert_eq!(
                model.committed_requested_bytes(),
                quote.retained_bytes.max(measured)
            );
            executor.evict_prepared_runtime_content_id(id);
            assert!(matches!(
                ticket.check(),
                Err(SealedModelCacheError::Evicted)
            ));
            assert_eq!(broker.pack_weight_residency_live_count(), 1);
            drop(model);
            assert_eq!(broker.pack_weight_residency_live_count(), 0);
            (quote.retained_bytes, measured)
        };
        let small = charged(1);
        let large = charged(262144);
        assert!(large.0 >= small.0 + 262143 && large.1 >= small.1 + 262143);
    }

    #[test]
    fn failed_owner_joins_before_release_and_recovery_reuses_model() {
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let tmp = tempfile::tempdir().unwrap();
        let _env = store_env(tmp.path());
        let p = sealed_fixture(tmp.path(), 1);
        let executor = FireRedLlmGgmlExecutor::default();
        let ticket = executor.cpu.models.ticket(p.runtime_source(), ()).unwrap();
        let model = admitted(&services, &executor.cpu, &p, &ticket);
        let control = crate::TranscriptionControl::new();
        let runtime = ResolvedFamilyRuntimeInput::resolve(
            Some(RequestBackendPreference::CpuOnly),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        let checkout = |control: &crate::TranscriptionControl| {
            executor.cpu.checkout(
                control,
                runtime,
                Qwen3AsrKvCacheCapacity::new(64, 128).unwrap(),
                (&model, &ticket),
                parse_firered_llm_encoder_metadata(p.metadata()).unwrap(),
                parse_firered_llm_decoder_metadata(p.metadata()).unwrap(),
            )
        };
        let candidate = cpu_candidate();
        let _quote = install_candidate_activation_quote(CandidateActivationQuoteSource::Declared(
            SystemMemoryAllocationQuote::new("llm-fixture", 65536, 65536).unwrap(),
        ));
        let before = Arc::strong_count(&model);
        let canceled = crate::TranscriptionControl::new();
        canceled.request_cancel();
        assert!(checkout(&canceled).is_err());
        assert_eq!(Arc::strong_count(&model), before);
        let failed = run_execution_candidate_attempt(&services, &candidate, || {
            let session = checkout(&control).unwrap();
            assert_eq!(Arc::strong_count(&model), before + 1);
            let owner = || {
                assert!(
                    crate::models::graph_runtime_config::request_inference_threads_override()
                        .is_some_and(|n| n > 0)
                );
                std::thread::current().id()
            };
            let encoder = session
                .run(Stage::Encoder, move |_| Ok::<_, ()>(owner()))
                .unwrap()
                .unwrap();
            assert_eq!(
                session
                    .run(Stage::Decoder, move |_| Err::<(), _>(owner()))
                    .unwrap(),
                Err(encoder)
            );
            assert_eq!(Arc::strong_count(&model), before);
            Err::<(), _>(encoder)
        });
        assert!(failed.candidate_failure.is_none());
        let encoder = failed.result.unwrap_err();
        let recovered = run_execution_candidate_attempt(&services, &candidate, || {
            checkout(&control)
                .unwrap()
                .run(Stage::Decoder, |_| Ok::<_, ()>(std::thread::current().id()))
                .unwrap()
        });
        assert!(recovered.candidate_failure.is_none());
        assert_ne!(recovered.result.unwrap(), encoder);
        assert!(Arc::ptr_eq(
            &model,
            &executor.cpu.model(&p, &ticket, &control).unwrap()
        ));
    }
}
