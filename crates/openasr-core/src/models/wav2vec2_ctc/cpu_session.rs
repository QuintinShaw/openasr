use std::sync::Arc;

use super::encoder_graph::Wav2Vec2CtcEncoderGraph;
use super::encoder_weights::load_wav2vec2_ctc_encoder_weights;
use super::executor::{
    Wav2Vec2CtcTranscription, decode_wav2vec2_ctc_result_with_progress,
    validate_wav2vec2_block_stack, wav2vec2_ctc_result_to_transcription,
    wav2vec2_runtime_system_memory_quote,
};
use super::frontend::Wav2Vec2Frontend;
use super::graph_config::wav2vec2_ctc_encoder_graph_config;
use super::runtime_contract::parse_wav2vec2_ctc_execution_metadata;
use super::tokenizer::Wav2Vec2Tokenizer;
use crate::StrongFileIdentity;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight};
use crate::models::ggml_asr_executor::GgmlAsrExecutionViewRequest;
use crate::models::native_execution_services::session::SessionPoolLimits;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SealedModelCache, SessionPool, SessionRequest, Stage,
    acquire_sealed_pack_weight_residency, is_sealed_store_source,
};
use crate::models::native_execution_services::{
    ExecutionLaneKey, current_execution_lane_key, selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::runtime_memory::tokenizer_btree_quote_bytes;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};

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
    tokenizer: Wav2Vec2Tokenizer,
}

fn capacity(reason: impl Into<String>) -> SystemMemoryOwnerError {
    SystemMemoryOwnerError::capacity_failure("wav2vec2-ctc-cpu-model", reason)
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let tokenizer = tokenizer_btree_quote_bytes(context.metadata, "wav2vec2-ctc")?;
        let binding =
            Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        let bytes = binding
            .checked_add(tokenizer)
            .ok_or_else(|| capacity("model byte count overflowed"))?;
        SystemMemoryAllocationQuote::new(format!("wav2vec2-ctc-cpu-model:{id}"), bytes, bytes)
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
        .ok_or_else(|| "wav2vec2-ctc model byte count overflowed".to_string())
    }
}

impl Model {
    fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, String> {
        let weights = acquire_sealed_pack_weight_residency(
            preflight.runtime_source(),
            "wav2vec2-ctc-cpu-model",
        )?;
        Ok(Self {
            binding: LoadedModel {
                preflight: preflight.clone(),
                weights,
            },
            tokenizer: Wav2Vec2Tokenizer::from_metadata(preflight.metadata())?,
        })
    }
}

struct State {
    graph: Wav2Vec2CtcEncoderGraph,
    model: PreparedRuntimeHandle<Model>,
}

pub(super) struct CpuSessions {
    models: SealedModelCache<Model>,
    sessions: SessionPool<Key, State>,
}

impl Default for CpuSessions {
    fn default() -> Self {
        Self {
            models: SealedModelCache::default(),
            sessions: SessionPool::new(
                "openasr-wav2vec2-ctc-cpu-session",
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
    pub(super) fn clear(&self) {
        let _fence = self.models.clear();
        self.sessions.clear();
    }

    pub(super) fn evict(&self, id: &str) {
        let _fence = self.models.evict(id);
        self.sessions
            .evict_where(|(content, ..)| content.pack_content_id == id);
    }

    pub(super) fn transcribe(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<Option<Wav2Vec2CtcTranscription>, String> {
        let backend = request.resolved_runtime.backend();
        let options = &request.request_options;
        let p = request.runtime_source_preflight();
        let source = p.runtime_source();
        if backend != GgmlCpuGraphBackend::Cpu
            || options.serve_batch.enabled()
            || options.adapter_path.is_some()
            || selection_evidence_requested()
            || request.verified_pack.model_architecture()
                != crate::arch::WAV2VEC2_CTC_GGML_ARCHITECTURE_ID
        {
            return Ok(None);
        }
        let ticket = self.models.ticket(source, ()).map_err(|e| e.to_string())?;
        let sealed = is_sealed_store_source(source);
        ticket.check().map_err(|e| e.to_string())?;
        if !sealed {
            return Ok(None);
        }
        let demand = CpuSessionDemand::preparing();
        let context = Arc::clone(&request.execution_context);
        check_cancel(&context)?;
        let samples = &request.prepared_audio.samples_f32;
        let duration = samples.len() as f32 / 16_000.0;
        let audio = Wav2Vec2Frontend::new()
            .features_from_samples(samples)
            .map_err(|error| error.to_string())?;
        check_cancel(&context)?;
        let metadata = parse_wav2vec2_ctc_execution_metadata(p.metadata())
            .map_err(|error| error.to_string())?;
        let config = wav2vec2_ctc_encoder_graph_config(backend);
        let model = self.models.get_or_try_insert_with(
            &ticket,
            || context.control.is_canceled(),
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: p.metadata(),
                tensor_index: p.tensor_index(),
                backend,
            },
            || Model::load(p),
            |e| e.to_string(),
            |e| e.to_string(),
        )?;
        let id = source.content_id();
        let lease = self.sessions.checkout_session(
            (
                PackContentKey::for_runtime_source(source),
                source.strong_file_identity(),
                current_execution_lane_key(backend),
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
                wav2vec2_runtime_system_memory_quote(p.tensor_index(), metadata, id, 0)
                    .map_err(|e| e.to_string())
            },
            move || {
                let p = &model.binding.preflight;
                let reader =
                    build_runtime_tensor_reader_from_preflight(p).map_err(|e| e.to_string())?;
                let weights = load_wav2vec2_ctc_encoder_weights(&reader, &metadata)
                    .map_err(|e| e.to_string())?;
                validate_wav2vec2_block_stack(metadata, &weights)?;
                let graph = Wav2Vec2CtcEncoderGraph::new(&weights, metadata, p, backend)
                    .map_err(|e| e.to_string())?;
                Ok(State { graph, model })
            },
            |state| state.graph.retained_system_memory_bytes(),
            |e| e.to_string(),
        )?;
        ticket.check().map_err(|e| e.to_string())?;
        drop(demand);
        let phrase_bias = options.phrase_bias.clone();
        let timestamps = options.word_timestamps;
        lease
            .run(Stage::Encoder, move |state| {
                check_cancel(&context)?;
                let output = state
                    .graph
                    .encode(&audio.samples)
                    .map_err(|e| e.to_string())?;
                check_cancel(&context)?;
                let tokenizer = &state.model.tokenizer;
                let decoded = decode_wav2vec2_ctc_result_with_progress(
                    &output,
                    tokenizer,
                    phrase_bias.as_ref(),
                    context.decode_work_progress_observer(),
                )?;
                check_cancel(&context)?;
                wav2vec2_ctc_result_to_transcription(decoded, tokenizer, timestamps, duration)
            })
            .map_err(|e| e.to_string())?
            .map(Some)
    }
}

fn check_cancel(context: &crate::RequestExecutionContext) -> Result<(), String> {
    if context.is_canceled() {
        return Err("wav2vec2-ctc transcription canceled".to_string());
    }
    Ok(())
}

#[cfg(test)]
#[path = "cpu_session_tests.rs"]
pub(super) mod tests;
