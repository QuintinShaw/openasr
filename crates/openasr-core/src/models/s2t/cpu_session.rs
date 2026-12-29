use std::path::Path;

use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::GgmlDecodeReuseMode;
use crate::models::admitted_exclusive_object_pool::{
    AdmittedExclusiveObjectPool, AdmittedExclusiveObjectPoolLimits, AdmittedExclusivePoolOwner,
};
use crate::models::native_execution_services::drop_execution_candidate_value_without_cache_publication;
use crate::models::native_execution_services::session::{
    LoadedModel, Session, SessionPool, SessionRequest,
};
use crate::models::native_execution_services::{
    current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{SystemMemoryOwnerError, reserve_host_activation};
use crate::{GgmlRuntimeSource, StrongFileIdentity};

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
        let missing = |reason: &str| S2tExecutorError::Prepare(reason.to_string());
        let broker = current_native_execution_memory_broker()
            .ok_or_else(|| missing("no injected memory broker"))?;
        let snapshot = DeviceMemorySnapshot {
            free_bytes: crate::host::host_available_memory_bytes()
                .ok_or_else(|| missing("host available memory unavailable"))?,
            total_bytes: crate::host::host_total_memory_bytes()
                .ok_or_else(|| missing("host total memory unavailable"))?,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let mapping = preflight.runtime_source().backing_mmap();
        let cohort = current_memory_reservation_cohort_id();
        let (weights, _) = reserve_host_activation(snapshot, |snapshot| {
            broker.acquire_open_pack_weight_residency(
                MemoryDomainKey::SystemMemory,
                Arc::clone(&mapping),
                snapshot,
                cohort,
            )
        })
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

// A trusted store digest and a verified pack are separate admission proofs.
// The former cannot be substituted by the digest memo for a loose file.
pub(super) fn is_sealed(source: &GgmlRuntimeSource) -> bool {
    let Some(id) = source.trusted_store_content_id() else {
        return false;
    };
    id == source.content_id()
        && crate::content_store::default_models_root()
            .is_some_and(|root| matches_sealed_generation(&root, source, &id))
}

fn matches_sealed_generation(root: &Path, source: &GgmlRuntimeSource, id: &str) -> bool {
    // Compare the store object's open descriptor with the held generation,
    // not with another open of a caller-controlled display path.
    let Some(file) = id
        .strip_prefix("sha256:")
        .and_then(|digest| crate::content_store::object_path(root, digest).ok())
        .and_then(|path| std::fs::File::open(path).ok())
    else {
        return false;
    };
    file.metadata().ok().is_some_and(|metadata| {
        metadata.is_file()
            && metadata.permissions().readonly()
            && StrongFileIdentity::of_file(&file, &metadata) == Some(source.strong_file_identity())
    })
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

// A synchronization permit only; the prepared cache owns all model bytes.
struct LoadPermit;

impl AdmittedExclusivePoolOwner for LoadPermit {
    fn committed_requested_bytes(&self) -> u64 {
        0
    }
}

pub(super) struct CpuSessions {
    loads: AdmittedExclusiveObjectPool<(String, StrongFileIdentity), LoadPermit>,
    models: PreparedRuntimeCache<Model>,
    sessions: SessionPool<Key, State>,
}

impl Default for CpuSessions {
    fn default() -> Self {
        Self {
            loads: AdmittedExclusiveObjectPool::new(AdmittedExclusiveObjectPoolLimits::new(
                0, 0, 1,
            )),
            models: PreparedRuntimeCache::default(),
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
        self.sessions.clear();
        self.models.clear();
    }

    pub(super) fn evict(&self, id: &str) {
        self.sessions
            .evict_where(|(content, ..)| content.pack_content_id == id);
        self.models.evict_content_id(id);
    }

    fn model(
        &self,
        source: &GgmlRuntimeSource,
        control: &crate::TranscriptionControl,
        quote: PreparedRuntimeQuoteContext<'_>,
        build: impl FnOnce() -> Result<Model, S2tExecutorError>,
    ) -> Result<PreparedRuntimeHandle<Model>, S2tExecutorError> {
        if let Some(model) = self.models.ready(source) {
            return Ok(model);
        }
        // Only one caller may enter the cache's non-cancelable cold lookup.
        let permit = self.loads.checkout_or_try_build(
            (
                source.content_id().to_owned(),
                source.strong_file_identity(),
            ),
            Some(&control.cancel_flag()),
            || Ok((0, ())),
            |()| Ok(LoadPermit),
            S2tExecutorError::Prepare,
        )?;
        let model = self.models.get_or_try_insert_with(
            source,
            quote,
            build,
            || S2tExecutorError::Prepare("s2t CPU model cache poisoned".to_string()),
            |e| S2tExecutorError::Prepare(e.to_string()),
        );
        // Release before session admission, not at candidate commit.
        drop_execution_candidate_value_without_cache_publication(permit);
        model
    }

    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        metadata: S2tExecutionMetadata,
        state: Seq2SeqDecoderState,
    ) -> Result<Session<Key, State>, S2tExecutorError> {
        let backend = request.resolved_runtime.backend();
        let configs = [
            super::super::graph_config::s2t_encoder_graph_config(backend),
            super::super::graph_config::s2t_decoder_graph_config(backend),
        ];
        let p = request.runtime_source_preflight();
        let source = p.runtime_source();
        let model = self.model(
            source,
            &request.execution_context.control,
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: p.metadata(),
                tensor_index: p.tensor_index(),
                backend,
            },
            || Model::load(p),
        )?;
        self.sessions.checkout_session(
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
            || Ok(runtime_system_memory_quote(p, metadata, 0)?.allocation),
            move || {
                let graphs = S2tGraphs::load(&model.binding.preflight, metadata, state, backend)?;
                Ok(State { graphs, model })
            },
            |state| state.graphs.retained_system_memory_bytes(),
            S2tExecutorError::Actor,
        )
    }
}

#[cfg(test)]
#[path = "cpu_session_tests.rs"]
mod tests;
