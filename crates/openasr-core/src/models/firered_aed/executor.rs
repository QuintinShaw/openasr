//! FireRed AED: fbank/CMVN, Conformer encoder, and Transformer token decoder.

use std::sync::Arc;

use thiserror::Error;

use crate::api::backend::Transcription;
use crate::arch::FIRERED_AED_GGML_ADAPTER_ID;
use crate::ggml_runtime::{
    GgmlCpuGraphConfig, GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput,
};
use crate::models::device_greedy_token::device_greedy_step_output_mode_for_resolved_runtime;
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor, OfflineBatching,
    OfflineWeightKey,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT, StreamingPartialTuning,
    build_seq2seq_streaming_session,
};
use crate::models::model_executor::{ModelExecutor, ModelStages, ViewCpu};
use crate::models::native_execution_services::session::{
    LoadedModel, SessionError, SessionPoolLimits, SessionRequest,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteBuilder, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::seq2seq_decoder_state::{Seq2SeqDecoderState, Seq2SeqDecoderStateError};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryCapacity, SystemMemoryOwnerError,
};

use super::decoder_graph::{
    FireRedDecoderError, FireRedDecoderGraphRuntime, run_firered_aed_decoder_greedy_with_runtime,
};
use super::firered_encoder_support::{
    frontend::{FireRedFbankFrontend, FireRedFrontendError, apply_cmvn},
    graph::{FireRedEncoderError, FireRedEncoderGraphRuntime, predicted_encoder_time_frames},
    graph_config::firered_encoder_graph_config,
};
use super::graph_config::firered_decoder_graph_config;
use super::runtime_contract::{FireRedAedExecutionMetadata, parse_firered_aed_execution_metadata};
use super::tokenizer::FireRedTokenizer;

const EXECUTOR_ID: &str = crate::arch::FIRERED_AED_EXECUTOR_COMPONENT_ID;
const FIRERED_AED_STREAMING_EXECUTOR_ID: &str = "firered-aed-ggml-snapshot-streaming-executor-v1";
// A stopped stream can leave less than the encoder's receptive field after a
// finalized utterance. Finish the tail without discarding the emitted text.
const FIRERED_AED_STREAMING_TUNING: StreamingPartialTuning =
    STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT.with_minimum_encodable_samples(
        super::firered_encoder_support::frontend::FRAME_LENGTH_SAMPLES
            + (super::firered_encoder_support::graph::MIN_ENCODER_INPUT_FRAMES - 1)
                * super::firered_encoder_support::frontend::FRAME_SHIFT_SAMPLES,
    );
const CMVN_NEG_MEAN_TENSOR: &str = "frontend.cmvn.neg_mean";
const CMVN_INV_STDDEV_TENSOR: &str = "frontend.cmvn.inv_stddev";
const TOKENIZER_TOKENS_KEY: &str = "tokenizer.ggml.tokens";

#[derive(Debug, Error)]
enum FireRedAedExecutorError {
    #[error("firered-aed requires adapter '{FIRERED_AED_GGML_ADAPTER_ID}', got '{0}'")]
    AdapterMismatch(&'static str),
    #[error("firered-aed pack binding failed: {0}")]
    Preparation(String),
    #[error("firered-aed audio window {window_seconds:.1}s is too long: {reason}")]
    AudioWindowTooLong { window_seconds: f32, reason: String },
    #[error("firered-aed frontend failed: {0}")]
    Frontend(#[from] FireRedFrontendError),
    #[error("firered-aed encoder failed: {0}")]
    Encoder(#[from] FireRedEncoderError),
    #[error("firered-aed decoder failed: {0}")]
    Decoder(#[from] FireRedDecoderError),
    #[error("firered-aed decoder state planning failed: {0}")]
    State(#[from] Seq2SeqDecoderStateError),
    #[error("firered-aed runtime ownership failed: {0}")]
    Ownership(#[from] SessionError),
}

struct FireRedModel {
    tokenizer: FireRedTokenizer,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
}

impl HostNeutralPreparedRuntime for LoadedModel<FireRedModel> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let mut quote = PreparedRuntimeQuoteBuilder::new::<Self>(id);
        quote.add_owned_bytes(
            Self::binding_bytes(context.metadata, context.tensor_index, id)
                .map_err(|e| SystemMemoryOwnerError::capacity_failure("model binding", e))?,
            "model binding",
        )?;
        quote.add_tokenizer_metadata(context.metadata, false)?;
        for tensor in [CMVN_NEG_MEAN_TENSOR, CMVN_INV_STDDEV_TENSOR] {
            quote.add_tensor_f32(context.tensor_index, tensor)?;
        }
        quote.finish()
    }
}

impl SystemMemoryMaterialization for LoadedModel<FireRedModel> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let proof = &self.preflight;
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add(
            Self::binding_bytes(
                proof.metadata(),
                proof.tensor_index(),
                proof.runtime_source().content_id(),
            )?,
            "model binding",
        )?;
        self.weights.tokenizer.measure(&mut bytes)?;
        bytes.add_vec(&self.weights.neg_mean, "CMVN mean")?;
        bytes.add_vec(&self.weights.inv_stddev, "CMVN variance")?;
        Ok(bytes.finish())
    }
}

#[derive(Clone, Copy)]
struct FireRedStages {
    metadata: FireRedAedExecutionMetadata,
    decoder_state: Seq2SeqDecoderState,
    decoder_config: GgmlCpuGraphConfig,
    resolved: ResolvedFamilyRuntimeInput,
    discrete_device: bool,
}

impl ModelStages for FireRedStages {
    type ModelData = FireRedModel;
    type Encoder = FireRedEncoderGraphRuntime;
    type Decoder = FireRedDecoderGraphRuntime;
    type Error = FireRedAedExecutorError;

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        let tokens = proof
            .metadata()
            .get_string_array(TOKENIZER_TOKENS_KEY)
            .ok_or_else(|| {
                FireRedAedExecutorError::Preparation("missing tokenizer.ggml.tokens".into())
            })?;
        let metadata = parse_firered_aed_execution_metadata(proof.metadata())
            .map_err(|e| FireRedAedExecutorError::Preparation(e.to_string()))?;
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|e| FireRedAedExecutorError::Preparation(e.to_string()))?;
        let cmvn = |tensor| {
            reader
                .host_tensor_f32_copy_dequantized_by_name(tensor, &[metadata.feature_dim as u64])
                .map_err(|e| FireRedAedExecutorError::Preparation(e.to_string()))
        };
        Ok(FireRedModel {
            tokenizer: FireRedTokenizer::new(tokens.to_vec()),
            neg_mean: cmvn(CMVN_NEG_MEAN_TENSOR)?,
            inv_stddev: cmvn(CMVN_INV_STDDEV_TENSOR)?,
        })
    }

    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, Self::Error> {
        let proof = &model.preflight;
        Ok(FireRedEncoderGraphRuntime::new_from_preflight(
            proof,
            self.metadata,
            self.resolved.backend(),
        )?)
    }

    fn build_decoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Decoder, Self::Error> {
        let proof = &model.preflight;
        Ok(FireRedDecoderGraphRuntime::new(
            proof,
            self.metadata,
            self.decoder_state,
            self.decoder_config,
            device_greedy_step_output_mode_for_resolved_runtime(self.resolved),
            self.resolved.reuse_mode(),
        )?)
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        FireRedEncoderGraphRuntime::system_memory_quote(
            self.metadata,
            proof.runtime_source().content_id(),
        )
        .map_err(FireRedAedExecutorError::Preparation)
    }

    fn encoder_bytes(encoder: &Self::Encoder) -> Result<u64, String> {
        encoder.retained_system_memory_bytes()
    }

    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        FireRedDecoderGraphRuntime::system_memory_quote(
            self.metadata,
            proof.runtime_source().content_id(),
        )
        .map_err(FireRedAedExecutorError::Preparation)
    }

    fn decoder_bytes(decoder: &Self::Decoder) -> Result<u64, String> {
        decoder.retained_system_memory_bytes()
    }

    fn max_sessions(&self) -> usize {
        if self.discrete_device { 1 } else { 2 }
    }
}

#[derive(Clone)]
pub(crate) struct FireRedAedGgmlExecutor(Arc<ModelExecutor<FireRedStages>>);

impl std::fmt::Debug for FireRedAedGgmlExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FireRedAedGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for FireRedAedGgmlExecutor {
    fn default() -> Self {
        let bytes = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self(Arc::new(ModelExecutor::new(
            "openasr-firered-aed-owner",
            SessionPoolLimits::new(4, bytes, 2),
        )))
    }
}

impl FireRedAedGgmlExecutor {
    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        streaming: bool,
    ) -> Result<GgmlAsrExecutionResult, FireRedAedExecutorError> {
        if request.selected_family.adapter_id != FIRERED_AED_GGML_ADAPTER_ID {
            return Err(FireRedAedExecutorError::AdapterMismatch(
                request.selected_family.adapter_id,
            ));
        }
        let decoder_state = Seq2SeqDecoderState::from_request_state(
            &request.decoder_state,
            super::capacity::FIRERED_AED_DECODER_STATE_IDS,
        )?;
        let metadata =
            parse_firered_aed_execution_metadata(request.runtime_source_preflight().metadata())
                .map_err(|e| FireRedAedExecutorError::Preparation(e.to_string()))?;
        let resolved = request.resolved_runtime;
        let backend = resolved.backend();
        let encoder_config = firered_encoder_graph_config(backend);
        let decoder_config = firered_decoder_graph_config(backend);
        let cpu = if streaming {
            ViewCpu::Live(SessionRequest::cpu_live_stages(
                backend,
                encoder_config,
                decoder_config,
                resolved.reuse_mode(),
            ))
        } else {
            ViewCpu::File([encoder_config, decoder_config])
        };
        let discrete_device = request.has_proven_discrete_gpu_owner();
        let stages = FireRedStages {
            metadata,
            decoder_state,
            decoder_config,
            resolved,
            discrete_device,
        };
        let samples = &request.prepared_audio.samples_f32;
        let seconds = samples.len() as f32 / request.prepared_audio.sample_rate_hz.max(1) as f32;
        let context = Arc::clone(&request.execution_context);
        let decoded = self.0.execute(
            request, stages, cpu, false,
            || {
                let features = FireRedFbankFrontend::new().compute(samples)?;
                let predicted = predicted_encoder_time_frames(features.n_frames).map_err(|e|
                    FireRedAedExecutorError::AudioWindowTooLong { window_seconds: seconds, reason: e.to_string() })?;
                let cap = metadata.encoder_max_frames();
                if predicted > cap {
                    return Err(FireRedAedExecutorError::AudioWindowTooLong { window_seconds: seconds,
                        reason: format!("encoder frame count {predicted} exceeds the pack's positional capacity of {cap} frames") });
                }
                Ok(features)
            },
            |encoder, model, mut features| {
                apply_cmvn(&mut features.data, features.n_mels, &model.neg_mean, &model.inv_stddev)?;
                let output = encoder.encode(&features.data, features.n_frames);
                let released = encoder.release_transient_compute_memory();
                let output = output?;
                released?;
                Ok(output)
            },
            move |decoder, model, audio| {
                let result = run_firered_aed_decoder_greedy_with_runtime(decoder, metadata, &audio, decoder_state,
                    |ids| model.tokenizer.decode(ids).map_err(|error| error.to_string()), &context.control,
                    context.decode_work_progress_observer(), context.unstable_decode_text_observer());
                let released = decoder.release_transient_compute_memory();
                let result = result?;
                released?;
                Ok(result)
            },
        )?;
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription::single_segment(
                decoded.text.trim().to_owned(),
                seconds,
                Vec::new(),
                None,
            ),
            carry_context: None,
            decode_truncation: decoded.stop_reason.into_decode_truncation(None),
        })
    }

    fn execute_streaming_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, true)
            .map_err(request.executor_error(FIRERED_AED_STREAMING_EXECUTOR_ID))
    }
}

impl GgmlAsrViewExecutor for FireRedAedGgmlExecutor {
    fn offline_batching(
        &self,
        _: &crate::GgmlFamilyAdapterDescriptor,
        _: Option<&OfflineWeightKey>,
    ) -> OfflineBatching {
        OfflineBatching::CapacityKeyed
    }

    fn evict_prepared_runtime_content_id(&self, id: &str) {
        self.0.evict(id);
    }

    fn executor_id(&self) -> &'static str {
        EXECUTOR_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        false
    }

    fn decoder_state_contract(
        &self,
        _: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_firered_aed_decoder_state,
                super::capacity::FIRERED_AED_DECODER_STATE_STREAMS,
            ),
        )
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, false)
            .map_err(request.executor_error(EXECUTOR_ID))
    }

    fn unload_idle_state(&self) {
        self.0.clear();
    }
}

impl GgmlAsrStreamingExecutor for FireRedAedGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        FIRERED_AED_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn crate::NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            FIRERED_AED_STREAMING_EXECUTOR_ID,
            FIRERED_AED_GGML_ADAPTER_ID,
            "firered-aed",
            request,
            FIRERED_AED_STREAMING_TUNING,
            Self::execute_streaming_view,
        )
    }

    fn unload_idle_state(&self) {
        self.0.clear();
    }
}

#[cfg(test)]
#[path = "executor_streaming_tests.rs"]
mod tests;
