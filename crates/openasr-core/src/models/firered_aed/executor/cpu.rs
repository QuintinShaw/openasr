use super::super::firered_encoder_support::graph_config::firered_encoder_graph_config;
use super::super::graph_config::firered_decoder_graph_config;
use super::*;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::models::native_execution_services::selection_evidence_requested;
use crate::models::native_execution_services::session::{
    LoadedModel, SealedModelCache, SealedModelCacheError, SealedModelTicket, Session, SessionPool,
    SessionRequest, acquire_sealed_pack_weight_residency,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::seq2seq_decoder_state::Seq2SeqDecoderState;
use crate::models::system_memory_owner::SystemMemoryOwnerError;

// The model holds the verified mapping and its broker charge independently of
// disposable graphs. Tokenization and CMVN remain request-local.
type Model = LoadedModel<PackWeightResidencyHandle>;
type Key = (FireRedAedRuntimeOwnerCacheKey, crate::StrongFileIdentity);
pub(super) type Lease = Session<Key, CpuState>;

pub(super) struct CpuState {
    pub(super) graphs: FireRedAedRuntimeOwnerState,
    _model: PreparedRuntimeHandle<Model>,
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        content_id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let bytes = Self::binding_bytes(context.metadata, context.tensor_index, content_id)
            .map_err(|reason| {
                SystemMemoryOwnerError::capacity_failure("firered_aed_model", reason)
            })?;
        SystemMemoryAllocationQuote::new(format!("firered-aed-model:{content_id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        Self::binding_bytes(
            &self.preflight.metadata,
            &self.preflight.tensor_index,
            self.preflight.runtime_source.content_id(),
        )
    }
}

fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Model, String> {
    let weights =
        acquire_sealed_pack_weight_residency(&preflight.runtime_source, "firered_aed_residency")?;
    Ok(LoadedModel {
        preflight: preflight.clone(),
        weights,
    })
}

fn qualified(content_id: &str) -> bool {
    matches!(
        content_id,
        "sha256:da280b2280c52c4f5034a91f7e21c93731e4a26d060d04d6bc7421f396787306"
            | "sha256:aab62beffd6e64ce7d1d946e1c0275abc67f200d3476393af8ba8fa9d9c1f9a7"
    )
}

fn cache_error(error: SealedModelCacheError) -> FireRedAedExecutorError {
    FireRedAedGgmlExecutor::map_runtime_ownership_error("cpu-model", error.to_string())
}

pub(super) struct CpuCache {
    sessions: SessionPool<Key, CpuState>,
    models: SealedModelCache<Model>,
}

impl CpuCache {
    pub(super) fn new(limits: SessionPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new("openasr-firered-aed-cpu", limits),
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
            .evict_where(|(key, _)| key.content.pack_content_id == id);
    }
    pub(super) fn ticket(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Option<SealedModelTicket>, FireRedAedExecutorError> {
        let runtime = request.resolved_runtime;
        let backend = runtime.backend();
        if backend != GgmlCpuGraphBackend::Cpu
            || request.request_options.serve_batch.enabled()
            || request.request_options.adapter_path.is_some()
            || selection_evidence_requested()
        {
            return Ok(None);
        }
        let source = &request.runtime_source_preflight().runtime_source;
        let ticket = self.models.ticket(source, ()).map_err(cache_error)?;
        // Direct packs qualify by the same two catalog digests as store packs.
        let eligible = qualified(source.content_id())
            && crate::models::native_execution_services::session::SessionRequest::cpu_stages(
                backend,
                firered_encoder_graph_config(backend),
                firered_decoder_graph_config(backend),
                runtime.reuse_mode(),
            )
            .is_some();
        ticket.check().map_err(cache_error)?;
        Ok(eligible.then_some(ticket))
    }
    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        ticket: &SealedModelTicket,
        metadata: FireRedAedExecutionMetadata,
        decoder_state: Seq2SeqDecoderState,
    ) -> Result<Lease, FireRedAedExecutorError> {
        let preflight = request.runtime_source_preflight();
        let source = &preflight.runtime_source;
        let runtime = request.resolved_runtime;
        let backend = runtime.backend();
        let model = self
            .models
            .get_or_try_insert_with(
                ticket,
                || request.execution_context.control.is_canceled(),
                PreparedRuntimeQuoteContext {
                    model_architecture: request.selected_family.model_architecture,
                    metadata: &preflight.metadata,
                    tensor_index: &preflight.tensor_index,
                    backend,
                },
                || load(preflight),
                |error| error.to_string(),
                |error| error.to_string(),
            )
            .map_err(|reason| {
                FireRedAedGgmlExecutor::map_runtime_ownership_error("cpu-model", reason)
            })?;
        let content_id = source.content_id();
        let mode = device_greedy_step_output_mode_for_resolved_runtime(runtime);
        // Capacity and output policy partition mutable state, not admission.
        let session = self.sessions.checkout_session(
            (
                FireRedAedRuntimeOwnerCacheKey::new(preflight, decoder_state, runtime),
                source.strong_file_identity(),
            ),
            SessionRequest {
                content_id,
                control: &request.execution_context.control,
                cpu: Some([
                    firered_encoder_graph_config(backend),
                    firered_decoder_graph_config(backend),
                ]),
                max_sessions: FIRERED_AED_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
            },
            || {
                ticket.check().map_err(cache_error)?;
                FireRedAedRuntimeOwnerState::system_memory_quote(
                    metadata,
                    decoder_state,
                    runtime,
                    mode,
                    content_id,
                )
                .map_err(|reason| {
                    FireRedAedGgmlExecutor::map_runtime_ownership_error("cpu-session", reason)
                })
            },
            move || {
                let graphs = FireRedAedRuntimeOwnerState::build(
                    &model.preflight,
                    metadata,
                    decoder_state,
                    backend,
                    mode,
                    runtime.reuse_mode(),
                )?;
                Ok(CpuState {
                    graphs,
                    _model: model,
                })
            },
            |state| state.graphs.retained_system_memory_bytes(),
            |error| FireRedAedGgmlExecutor::map_actor_error("cpu-session", error),
        )?;
        ticket.check().map_err(cache_error)?;
        Ok(session)
    }
}

#[cfg(test)]
#[test]
fn qualified_only_for_catalog_l_v2_fp16_and_q8() {
    let catalog: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../model-registry/catalog.public.json"
    )))
    .unwrap();
    let mut accepted = Vec::new();
    for model in catalog["models"].as_array().unwrap() {
        for pack in model["quants"].as_array().unwrap() {
            let hash = pack["sha256"].as_str().unwrap();
            assert!(!qualified(hash));
            if qualified(&format!("sha256:{hash}")) {
                assert_eq!(model["id"], "firered-aed-l-v2");
                accepted.push(pack["quant"].as_str().unwrap());
            }
        }
    }
    accepted.sort_unstable();
    assert_eq!(accepted, ["fp16", "q8_0"]);
}
