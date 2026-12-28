use super::super::graph_config::{firered_decoder_graph_config, firered_encoder_graph_config};
use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, Session, SessionPool, SessionRequest,
};
use crate::models::native_execution_services::{
    current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::seq2seq_decoder_state::Seq2SeqDecoderState;
use crate::models::system_memory_owner::{SystemMemoryOwnerError, reserve_host_activation};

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
    let capacity = |reason| {
        SystemMemoryOwnerError::capacity_failure("firered_aed_residency", reason).to_string()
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

pub(super) fn demand(request: &GgmlAsrExecutionViewRequest) -> Option<CpuSessionDemand> {
    let runtime = request.resolved_runtime;
    let backend = runtime.backend();
    (backend == GgmlCpuGraphBackend::Cpu
        && !request.request_options.serve_batch.enabled()
        && request.request_options.adapter_path.is_none()
        && !selection_evidence_requested()
        && qualified(
            request
                .runtime_source_preflight()
                .runtime_source
                .content_id(),
        )
        && crate::models::graph_runtime_config::prefer_shared_cpu_owner(
            backend,
            firered_encoder_graph_config(backend),
            firered_decoder_graph_config(backend),
            runtime.reuse_mode(),
        ))
    .then(CpuSessionDemand::preparing)
}

pub(super) struct CpuCache {
    sessions: SessionPool<Key, CpuState>,
    models: PreparedRuntimeCache<Model>,
}

impl CpuCache {
    pub(super) fn new(limits: AdmittedPinnedRuntimeActorCheckoutPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new("openasr-firered-aed-cpu", limits),
            models: PreparedRuntimeCache::default(),
        }
    }
    pub(super) fn clear(&self) {
        self.sessions.clear();
        self.models.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        self.sessions
            .evict_where(|(key, _)| key.content.pack_content_id == id);
        self.models.evict_content_id(id);
    }
    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest,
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
                source,
                PreparedRuntimeQuoteContext {
                    model_architecture: request.selected_family.model_architecture,
                    metadata: &preflight.metadata,
                    tensor_index: &preflight.tensor_index,
                    backend,
                },
                || load(preflight),
                || "firered-aed model cache poisoned".to_string(),
                |error| error.to_string(),
            )
            .map_err(|reason| {
                FireRedAedGgmlExecutor::map_runtime_ownership_error("cpu-model", reason)
            })?;
        let content_id = source.content_id();
        let mode = device_greedy_step_output_mode_for_resolved_runtime(runtime);
        // Capacity and output policy partition mutable state, not admission.
        self.sessions.checkout_session(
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
        )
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
