use std::path::Path;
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
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight};
use crate::models::admitted_exclusive_object_pool::{
    AdmittedExclusiveObjectPool, AdmittedExclusiveObjectPoolLimits, AdmittedExclusivePoolOwner,
};
use crate::models::admitted_pinned_runtime_actor_pool::AdmittedPinnedRuntimeActorCheckoutPoolLimits;
use crate::models::ggml_asr_executor::GgmlAsrExecutionViewRequest;
use crate::models::native_execution_services::drop_execution_candidate_value_without_cache_publication;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SessionPool, SessionRequest, Stage,
};
use crate::models::native_execution_services::{
    ExecutionLaneKey, current_execution_lane_key, current_memory_reservation_cohort_id,
    current_native_execution_memory_broker, selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::runtime_memory::tokenizer_btree_quote_bytes;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryOwnerError, reserve_host_activation,
};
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
        let broker = current_native_execution_memory_broker().ok_or("no injected memory broker")?;
        let snapshot = DeviceMemorySnapshot {
            free_bytes: crate::host::host_available_memory_bytes()
                .ok_or("host available memory unavailable")?,
            total_bytes: crate::host::host_total_memory_bytes()
                .ok_or("host total memory unavailable")?,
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
        })?;
        Ok(Self {
            binding: LoadedModel {
                preflight: preflight.clone(),
                weights,
            },
            tokenizer: Wav2Vec2Tokenizer::from_metadata(preflight.metadata())?,
        })
    }
}

// Trust the admitted content ID, not a loose file's memoized hash. The pack
// verifier supplies the separate format/shape proof on the execution request.
pub(super) fn is_sealed(source: &GgmlRuntimeSource) -> bool {
    let Some(id) = source.trusted_store_content_id() else {
        return false;
    };
    id == source.content_id()
        && crate::content_store::default_models_root()
            .is_some_and(|root| matches_sealed_generation(&root, source, &id))
}

fn matches_sealed_generation(root: &Path, source: &GgmlRuntimeSource, id: &str) -> bool {
    // Never reopen the caller-controlled display path as an identity proof.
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

struct State {
    graph: Wav2Vec2CtcEncoderGraph,
    model: PreparedRuntimeHandle<Model>,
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
                "openasr-wav2vec2-ctc-cpu-session",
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
        build: impl FnOnce() -> Result<Model, String>,
    ) -> Result<PreparedRuntimeHandle<Model>, String> {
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
            std::convert::identity,
        )?;
        let model = self.models.get_or_try_insert_with(
            source,
            quote,
            build,
            || "wav2vec2-ctc CPU model cache poisoned".to_string(),
            |e| e.to_string(),
        );
        // Release before session admission, not at candidate commit.
        drop_execution_candidate_value_without_cache_publication(permit);
        model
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
            || !is_sealed(source)
        {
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
        let model = self.model(
            source,
            &context.control,
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: p.metadata(),
                tensor_index: p.tensor_index(),
                backend,
            },
            || Model::load(p),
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
