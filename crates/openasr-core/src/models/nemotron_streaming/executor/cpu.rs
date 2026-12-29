#[cfg(test)]
mod tests;

use super::*;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlDecodeReuseMode};
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SealedModelCache, SealedModelCacheError, SealedModelTicket,
    Session, SessionPool, SessionRequest, acquire_sealed_pack_weight_residency,
    is_sealed_store_source,
};
use crate::models::native_execution_services::{
    current_execution_lane_key, selection_evidence_requested,
};
use crate::models::pack_verifier::VerifiedPack;
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use std::sync::Arc;

type Binding = LoadedModel<PackWeightResidencyHandle>;
type Key = (
    PackContentKey,
    ExecutionLaneKey,
    crate::StrongFileIdentity,
    GgmlDecodeReuseMode,
);
pub(super) struct State {
    pub(super) runtime: Runtime,
    // Drop the graph before releasing its immutable binding and residency charge.
    _model: PreparedRuntimeHandle<Model>,
}

struct Model {
    binding: Binding,
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let bytes = Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(
            |reason| SystemMemoryOwnerError::capacity_failure("nemotron-streaming-model", reason),
        )?;
        SystemMemoryAllocationQuote::new(format!("nemotron-streaming-model:{id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let proof = &self.binding.preflight;
        Binding::binding_bytes(
            &proof.metadata,
            &proof.tensor_index,
            proof.runtime_source.content_id(),
        )
    }
}

impl Model {
    fn load(proof: &GgufRuntimeSourcePreflight) -> Result<Self, String> {
        let source = &proof.runtime_source;
        // No catalog allowlist: authenticate the held bytes once per cold binding.
        if source.freshly_hashed_content_id() != source.content_id() {
            return Err("sealed pack digest mismatch".into());
        }
        let weights = acquire_sealed_pack_weight_residency(source, "nemotron_streaming_residency")?;
        Ok(Self {
            binding: LoadedModel {
                preflight: proof.clone(),
                weights,
            },
        })
    }
}

pub(super) struct CpuCache {
    sessions: SessionPool<Key, State>,
    models: SealedModelCache<Model>,
}

impl CpuCache {
    pub(super) fn new(limits: SessionPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new("openasr-nemotron-streaming-cpu", limits),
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
            .evict_where(|(key, ..)| key.pack_content_id == id);
    }

    fn with_qualified_ticket<T>(
        &self,
        pack: &VerifiedPack,
        control: &crate::TranscriptionControl,
        checkout: impl FnOnce(&SealedModelTicket) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        let source = &pack.preflight().runtime_source;
        let ticket = self.models.ticket(source, ()).map_err(|e| e.to_string())?;
        let qualified = pack.model_architecture()
            == crate::arch::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID
            && source.package_probe().format == crate::GgmlPackageFormat::GgufCompatible
            && is_sealed_store_source(source);
        let result = ticket.check().map_err(|e| e.to_string()).and_then(|()| {
            if qualified {
                checkout(&ticket).map(Some)
            } else {
                Ok(None)
            }
        });
        // A queued hot checkout skips the cold quote. Fall back locally if
        // eviction invalidated the ticket without canceling the request.
        let checked = ticket.check();
        if checked == Err(SealedModelCacheError::Evicted) && !control.is_canceled() {
            return Ok(None);
        }
        let value = result?;
        checked.map_err(|e| e.to_string())?;
        Ok(value)
    }

    fn model(
        &self,
        proof: &GgufRuntimeSourcePreflight,
        ticket: &SealedModelTicket,
        canceled: impl Fn() -> bool,
    ) -> Result<PreparedRuntimeHandle<Model>, String> {
        self.models.get_or_try_insert_with(
            ticket,
            canceled,
            PreparedRuntimeQuoteContext {
                model_architecture: crate::arch::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID,
                metadata: &proof.metadata,
                tensor_index: &proof.tensor_index,
                backend: GgmlCpuGraphBackend::Cpu,
            },
            || Model::load(proof),
            |e| e.to_string(),
            |e| e.to_string(),
        )
    }

    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Option<Session<Key, State>>, String> {
        let backend = request.resolved_runtime.backend();
        if backend != GgmlCpuGraphBackend::Cpu
            || request.request_options.serve_batch.enabled()
            || request.request_options.adapter_path.is_some()
            || selection_evidence_requested()
        {
            return Ok(None);
        }
        let control = &request.execution_context.control;
        if control.is_canceled() {
            return Err("transcription canceled".into());
        }
        let _demand = CpuSessionDemand::preparing();
        self.with_qualified_ticket(&request.verified_pack, control, |ticket| {
            self.checkout_qualified(request, ticket)
        })
    }

    fn checkout_qualified(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        ticket: &SealedModelTicket,
    ) -> Result<Session<Key, State>, String> {
        let backend = request.resolved_runtime.backend();
        let control = &request.execution_context.control;
        let model = self.model(request.runtime_source_preflight(), ticket, || {
            control.is_canceled()
        })?;
        let proof = &model.binding.preflight;
        let source = &proof.runtime_source;
        let content_id = source.content_id();
        let key = (
            PackContentKey::for_runtime_source(source),
            current_execution_lane_key(backend),
            source.strong_file_identity(),
            request.resolved_runtime.reuse_mode(),
        );
        // One graph configuration covers the whole utterance.
        let config = GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend);
        let owner = Arc::clone(&model);

        self.sessions.checkout_session(
            key,
            SessionRequest {
                content_id,
                control,
                cpu: Some([config; 2]),
                max_sessions: MAX_SESSIONS,
            },
            || {
                ticket.check().map_err(|e| e.to_string())?;
                Runtime::memory_quote(proof)
            },
            move || {
                let runtime = Runtime::new(&owner.binding.preflight, backend, None)?;
                Ok(State {
                    runtime,
                    _model: owner,
                })
            },
            |state| state.runtime.retained_system_memory_bytes(),
            |e| e.to_string(),
        )
    }
}
