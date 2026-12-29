use super::*;
use crate::StrongFileIdentity;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::GgmlDecodeReuseMode;
use crate::models::native_execution_services::selection_evidence_requested;
use crate::models::native_execution_services::session::{
    LoadedModel, SealedModelCache, SealedModelTicket, SessionRequest,
    acquire_sealed_pack_weight_residency, pool::Session,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::SystemMemoryOwnerError;

type Binding = LoadedModel<PackWeightResidencyHandle>;
type Key = (
    PackContentKey,
    StrongFileIdentity,
    ExecutionLaneKey,
    Seq2SeqResidentCapacity,
    GgmlDecodeReuseMode,
);
const CPU_SESSIONS: usize = 2;

pub(super) struct Model {
    binding: Binding,
    pub(super) tokenizer: S2tTokenizer,
}

fn capacity(reason: impl Into<String>) -> SystemMemoryOwnerError {
    SystemMemoryOwnerError::capacity_failure("s2t-cpu-model", reason)
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let tokenizer = tokenizer_btree_quote_bytes(context.metadata, FAMILY)?;
        let binding =
            Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        let bytes = binding
            .checked_add(tokenizer)
            .ok_or_else(|| capacity("model byte count overflowed"))?;
        SystemMemoryAllocationQuote::new(format!("s2t-cpu-model:{id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let p = &self.binding.preflight;
        Binding::binding_bytes(
            p.metadata(),
            p.tensor_index(),
            p.runtime_source().content_id(),
        )?
        .checked_add(self.tokenizer.retained_system_memory_bytes()?)
        .ok_or_else(|| "s2t model byte count overflowed".to_string())
    }
}

impl Model {
    fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, S2tExecutorError> {
        let weights =
            acquire_sealed_pack_weight_residency(preflight.runtime_source(), "s2t-cpu-model")
                .map_err(S2tExecutorError::Prepare)?;
        Ok(Self {
            binding: LoadedModel {
                preflight: preflight.clone(),
                weights,
            },
            tokenizer: S2tTokenizer::from_metadata(preflight.metadata())
                .map_err(|e| S2tExecutorError::Prepare(e.to_string()))?,
        })
    }
}

pub(super) fn eligible(request: &GgmlAsrExecutionViewRequest<'_>, sealed: bool) -> bool {
    sealed
        && request.resolved_runtime.backend() == GgmlCpuGraphBackend::Cpu
        && !request.request_options.serve_batch.enabled()
        && request.request_options.adapter_path.is_none()
        && !selection_evidence_requested()
        && request.verified_pack.model_architecture() == S2T_GGML_ARCHITECTURE_ID
}

pub(super) struct State {
    pub(super) graphs: S2tGraphs,
    pub(super) model: PreparedRuntimeHandle<Model>,
}

pub(super) struct CpuSessions {
    pub(super) models: SealedModelCache<Model>,
    sessions: SessionPool<Key, State>,
}

impl Default for CpuSessions {
    fn default() -> Self {
        Self {
            models: SealedModelCache::default(),
            sessions: SessionPool::new(
                "openasr-s2t-cpu-session",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                    4,
                    crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
                    CPU_SESSIONS,
                ),
            ),
        }
    }
}

impl CpuSessions {
    pub(super) fn clear(&self) {
        let _fence = self.models.clear();
        self.sessions.clear();
    }

    pub(super) fn evict(&self, id: &str) {
        let _fence = self.models.evict(id);
        self.sessions
            .evict_where(|(content, ..)| content.pack_content_id == id);
    }

    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        metadata: S2tExecutionMetadata,
        state: Seq2SeqDecoderState,
        ticket: &SealedModelTicket,
    ) -> Result<Session<Key, State>, S2tExecutorError> {
        let backend = request.resolved_runtime.backend();
        let configs = [
            super::super::graph_config::s2t_encoder_graph_config(backend),
            super::super::graph_config::s2t_decoder_graph_config(backend),
        ];
        let p = request.runtime_source_preflight();
        let source = p.runtime_source();
        let model = self.models.get_or_try_insert_with(
            ticket,
            || request.execution_context.control.is_canceled(),
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: p.metadata(),
                tensor_index: p.tensor_index(),
                backend,
            },
            || Model::load(p),
            cache_error,
            |e| S2tExecutorError::Prepare(e.to_string()),
        )?;
        let session = self.sessions.checkout_session(
            (
                PackContentKey::for_runtime_source(source),
                source.strong_file_identity(),
                current_execution_lane_key(backend),
                state.resident_capacity(),
                request.resolved_runtime.reuse_mode(),
            ),
            SessionRequest {
                content_id: source.content_id(),
                control: &request.execution_context.control,
                cpu: Some(configs),
                max_sessions: CPU_SESSIONS,
            },
            || {
                ticket.check().map_err(cache_error)?;
                Ok(runtime_system_memory_quote(p, metadata, 0)?.allocation)
            },
            move || {
                let graphs = S2tGraphs::load(&model.binding.preflight, metadata, state, backend)?;
                Ok(State { graphs, model })
            },
            |state| state.graphs.retained_system_memory_bytes(),
            S2tExecutorError::Actor,
        )?;
        ticket.check().map_err(cache_error)?;
        Ok(session)
    }
}

#[cfg(test)]
#[path = "cpu_session_tests.rs"]
mod tests;
