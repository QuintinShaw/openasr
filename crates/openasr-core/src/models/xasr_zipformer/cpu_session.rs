use std::sync::Arc;

use super::executor::{
    XasrZipformerTranscription, pcm_duration_seconds, transcription_from_decode,
};
use super::graph_config::xasr_zipformer_encoder_graph_config;
use super::greedy::DecodeError;
use super::runtime::{
    XasrCpuWeights, XasrHeadPlan, XasrZipformerPreparedRuntime, xasr_runtime_system_memory_quote,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight};
use crate::models::ggml_asr_executor::GgmlAsrExecutionViewRequest;
use crate::models::native_execution_services::session::SessionPoolLimits;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SealedModelCache, SealedModelCacheError, SealedModelTicket,
    SessionPool, SessionRequest, Stage, acquire_sealed_pack_weight_residency,
    is_sealed_store_source,
};
use crate::models::native_execution_services::{
    ExecutionLaneKey, install_resolved_execution_lane, selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::{GgmlRuntimeSource, StrongFileIdentity};

type Binding = LoadedModel<PackWeightResidencyHandle>;
type Key = (
    PackContentKey,
    StrongFileIdentity,
    ExecutionLaneKey,
    GgmlDecodeReuseMode,
);
const CPU_SESSIONS: usize = 2;

struct Model {
    binding: Binding,
    weights: XasrCpuWeights,
}

fn capacity(reason: impl Into<String>) -> SystemMemoryOwnerError {
    SystemMemoryOwnerError::capacity_failure("xasr-cpu-model", reason)
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let weights = xasr_runtime_system_memory_quote(
            context.metadata,
            context.tensor_index,
            id,
            XasrHeadPlan::Host,
        )?;
        let binding =
            Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        let total = |bytes: u64| {
            binding
                .checked_add(bytes)
                .ok_or_else(|| capacity("model byte count overflowed"))
        };
        SystemMemoryAllocationQuote::new(
            format!("xasr-cpu-model:{id}"),
            total(weights.peak_bytes)?,
            total(weights.retained_bytes)?,
        )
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
        .checked_add(self.weights.retained_system_memory_bytes)
        .ok_or_else(|| "xasr model byte count overflowed".to_string())
    }
}

impl Model {
    fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, String> {
        let weights =
            acquire_sealed_pack_weight_residency(preflight.runtime_source(), "xasr-cpu-model")?;
        Ok(Self {
            binding: LoadedModel {
                preflight: preflight.clone(),
                weights,
            },
            weights: XasrCpuWeights::load(preflight)?,
        })
    }
}

struct State {
    runtime: XasrZipformerPreparedRuntime,
    _model: PreparedRuntimeHandle<Model>,
}

pub(super) struct CpuSessions {
    models: SealedModelCache<Model>,
    sessions: SessionPool<Key, State>,
}

impl std::fmt::Debug for CpuSessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuSessions").finish_non_exhaustive()
    }
}

impl Default for CpuSessions {
    fn default() -> Self {
        Self {
            models: SealedModelCache::default(),
            sessions: SessionPool::new(
                "openasr-xasr-cpu-session",
                SessionPoolLimits::new(
                    4,
                    crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
                    CPU_SESSIONS,
                ),
            ),
        }
    }
}

impl CpuSessions {
    pub(super) fn qualify(
        &self,
        source: &GgmlRuntimeSource,
    ) -> Result<(bool, SealedModelTicket), String> {
        let ticket = self.models.ticket(source, ()).map_err(|e| e.to_string())?;
        let sealed = is_sealed_store_source(source);
        ticket.check().map_err(|e| e.to_string())?;
        Ok((sealed, ticket))
    }

    pub(super) fn invalidate(&self, id: Option<&str>) {
        if let Some(id) = id {
            let _fence = self.models.evict(id);
            self.sessions
                .evict_where(|(content, ..)| content.pack_content_id == id);
        } else {
            let _fence = self.models.clear();
            self.sessions.clear();
        }
    }

    pub(super) fn transcribe(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        lane: &ExecutionLaneKey,
        sealed: bool,
        ticket: &SealedModelTicket,
    ) -> Result<Option<XasrZipformerTranscription>, String> {
        let backend = request.resolved_runtime.backend();
        let options = &request.request_options;
        if !sealed
            || backend != GgmlCpuGraphBackend::Cpu
            || options.serve_batch.enabled()
            || options.adapter_path.is_some()
            || options.phrase_bias.is_some()
            || selection_evidence_requested()
            || request.verified_pack.model_architecture()
                != crate::arch::XASR_ZIPFORMER_GGML_ARCHITECTURE_ID
        {
            return Ok(None);
        }
        if lane.backend() != backend {
            return Err("xasr runtime lane disagrees with the resolved backend".to_string());
        }
        let _lane = install_resolved_execution_lane(lane.clone());
        let config = xasr_zipformer_encoder_graph_config(backend);
        if config.backend != backend {
            return Err(
                "xasr graph configuration changed the candidate-resolved backend".to_string(),
            );
        }
        let demand = CpuSessionDemand::preparing();
        let context = Arc::clone(&request.execution_context);
        if context.is_canceled() {
            return Err("xasr transcription canceled".to_string());
        }
        let samples = &request.prepared_audio.samples_f32;
        let duration = pcm_duration_seconds(samples);
        let features = XasrZipformerPreparedRuntime::prepare_features(samples)?;
        if context.is_canceled() {
            return Err("xasr transcription canceled".to_string());
        }
        let p = request.runtime_source_preflight();
        let source = p.runtime_source();
        let id = source.content_id();
        #[cfg(test)]
        tests::before_model_lookup();
        let model = self.models.get_or_try_insert_with(
            ticket,
            || context.is_canceled(),
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: p.metadata(),
                tensor_index: p.tensor_index(),
                backend,
            },
            || Model::load(p),
            |e| match e {
                SealedModelCacheError::Canceled => DecodeError::Canceled.to_string(),
                _ => e.to_string(),
            },
            |e| e.to_string(),
        )?;
        let bytes = size_of::<State>() as u64;
        #[cfg(test)]
        let fault = tests::before_checkout();
        let lease = self.sessions.checkout_session(
            (
                PackContentKey::for_runtime_source(source),
                source.strong_file_identity(),
                lane.clone(),
                request.resolved_runtime.reuse_mode(),
            ),
            SessionRequest {
                content_id: id,
                control: &context.control,
                cpu: Some([config; 2]),
                max_sessions: CPU_SESSIONS,
            },
            || {
                ticket.check().map_err(|e| e.to_string())?;
                SystemMemoryAllocationQuote::new(format!("xasr-cpu-session:{id}"), bytes, bytes)
                    .map_err(|e| e.to_string())
            },
            move || {
                let runtime =
                    XasrZipformerPreparedRuntime::from_cpu_weights(&model.weights, config)?;
                Ok(State {
                    runtime,
                    _model: model,
                })
            },
            |_| Ok(size_of::<State>() as u64),
            |e| e.to_string(),
        )?;
        ticket.check().map_err(|e| e.to_string())?;
        drop(demand);
        let timestamps = options.word_timestamps;
        // The CPU host head alternates with the encoder once per hop; it
        // performs no GGML work and uses the same permit for the whole job.
        lease
            .run(Stage::Encoder, move |state| {
                #[cfg(test)]
                let (features, _abort) = fault.apply(features);
                let runtime = &mut state.runtime;
                let decoded = runtime
                    .transcribe_features(
                        &features,
                        &|| context.is_canceled(),
                        context.decode_work_progress_observer(),
                    )
                    .map_err(|e| e.to_string())?;
                if context.is_canceled() {
                    return Err(DecodeError::Canceled.to_string());
                }
                transcription_from_decode(runtime, decoded, timestamps, duration)
            })
            .map_err(|e| e.to_string())?
            .map(Some)
    }
}

#[cfg(test)]
#[path = "cpu_session_tests.rs"]
mod tests;
