use std::sync::Arc;

use thiserror::Error;

use super::decoder_graph::{
    MoonshineDecoderGraphError, MoonshineDecoderGraphRuntime,
    run_moonshine_decoder_short_form_with_runtime,
};
use super::encoder_graph::{MoonshineEncoderError, MoonshineEncoderGraphRuntime};
use super::frontend::{MoonshineFrontendError, moonshine_waveform_from_prepared_audio};
use super::graph_config::{moonshine_decoder_graph_config, moonshine_encoder_graph_config};
use super::runtime_contract::{MoonshineExecutionMetadata, parse_moonshine_execution_metadata};
use super::tokenizer::MoonshineTokenizer;
use super::weights::{load_moonshine_decoder_weights, load_moonshine_encoder_weights};
use crate::MOONSHINE_GGML_ADAPTER_ID;
use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight};
use crate::models::device_greedy_token::{
    DeviceGreedyStepOutputMode, device_greedy_step_output_mode_for_resolved_runtime,
};
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor, OfflineBatching,
    OfflineWeightKey,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT, build_seq2seq_streaming_session,
};
use crate::models::model_executor::{ModelExecutor, ModelStages, ViewCpu};
use crate::models::native_execution_services::session::{
    LoadedModel, SessionError, SessionPoolLimits, SessionRequest,
};
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::seq2seq_decoder_state::{Seq2SeqDecoderState, Seq2SeqDecoderStateError};
use crate::models::system_memory_owner::SystemMemoryAllocationQuote;

const EXECUTOR_ID: &str = crate::arch::MOONSHINE_EXECUTOR_COMPONENT_ID;
const STREAMING_EXECUTOR_ID: &str = "moonshine-ggml-snapshot-streaming-executor-v1";

#[derive(Debug, Error)]
enum MoonshineError {
    #[error("moonshine executor requires adapter '{MOONSHINE_GGML_ADAPTER_ID}', got '{0}'")]
    AdapterMismatch(&'static str),
    #[error("moonshine runtime preparation failed: {0}")]
    Preparation(String),
    #[error("moonshine frontend failed: {0}")]
    Frontend(#[from] MoonshineFrontendError),
    #[error("moonshine encoder failed: {0}")]
    Encoder(#[from] MoonshineEncoderError),
    #[error("moonshine decoder failed: {0}")]
    Decoder(#[from] MoonshineDecoderGraphError),
    #[error("moonshine decoder state planning failed: {0}")]
    State(#[from] Seq2SeqDecoderStateError),
    #[error("moonshine runtime ownership failed: {0}")]
    Ownership(#[from] SessionError),
}

#[derive(Clone, Copy)]
struct MoonshineStages {
    metadata: MoonshineExecutionMetadata,
    encoder: GgmlCpuGraphConfig,
    decoder: GgmlCpuGraphConfig,
    reuse: GgmlDecodeReuseMode,
    native_q8_embedding: bool,
}

impl ModelStages for MoonshineStages {
    type ModelData = MoonshineTokenizer;
    type Encoder = MoonshineEncoderGraphRuntime;
    type Decoder = MoonshineDecoderGraphRuntime;
    type Error = MoonshineError;

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        MoonshineTokenizer::from_gguf_metadata(proof.metadata())
            .map_err(|e| MoonshineError::Preparation(e.to_string()))
    }

    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, Self::Error> {
        let proof = &model.preflight;
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|e| MoonshineError::Preparation(e.to_string()))?;
        let weights = load_moonshine_encoder_weights(&reader, self.metadata)
            .map_err(|e| MoonshineError::Preparation(e.to_string()))?;
        Ok(MoonshineEncoderGraphRuntime::new_with_graph_config(
            &weights,
            self.metadata,
            proof,
            self.encoder,
        )?)
    }

    fn build_decoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Decoder, Self::Error> {
        let proof = &model.preflight;
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|e| MoonshineError::Preparation(e.to_string()))?;
        let weights =
            load_moonshine_decoder_weights(&reader, self.metadata, self.native_q8_embedding)
                .map_err(|e| MoonshineError::Preparation(e.to_string()))?;
        Ok(MoonshineDecoderGraphRuntime::new(
            &weights,
            self.metadata,
            proof,
            self.decoder,
            self.reuse,
        )?)
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        super::prepared_runtime::encoder_quote(
            proof,
            self.metadata,
            MoonshineEncoderGraphRuntime::LAYER_BYTES,
        )
        .map_err(|e| MoonshineError::Preparation(e.to_string()))
    }

    fn encoder_bytes(encoder: &Self::Encoder) -> Result<u64, String> {
        descriptor_bytes(
            encoder.layer_capacity(),
            MoonshineEncoderGraphRuntime::LAYER_BYTES,
        )
    }

    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        super::prepared_runtime::decoder_quote(
            proof,
            self.metadata,
            MoonshineDecoderGraphRuntime::LAYER_BYTES,
            self.native_q8_embedding,
        )
        .map_err(|e| MoonshineError::Preparation(e.to_string()))
    }

    fn decoder_bytes(decoder: &Self::Decoder) -> Result<u64, String> {
        descriptor_bytes(
            decoder.layer_capacity(),
            MoonshineDecoderGraphRuntime::LAYER_BYTES,
        )
    }
}

fn descriptor_bytes(capacity: usize, layer_bytes: usize) -> Result<u64, String> {
    capacity
        .checked_mul(layer_bytes)
        .map(|bytes| bytes as u64)
        .ok_or_else(|| "moonshine layer descriptor capacity overflow".into())
}

#[derive(Clone)]
pub(crate) struct MoonshineGgmlExecutor(Arc<ModelExecutor<MoonshineStages>>);

impl std::fmt::Debug for MoonshineGgmlExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoonshineGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for MoonshineGgmlExecutor {
    fn default() -> Self {
        let bytes = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self(Arc::new(ModelExecutor::new(
            "openasr-moonshine-owner",
            SessionPoolLimits::new(4, bytes, 2),
        )))
    }
}

impl MoonshineGgmlExecutor {
    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        streaming: bool,
    ) -> Result<GgmlAsrExecutionResult, MoonshineError> {
        if request.selected_family.adapter_id != MOONSHINE_GGML_ADAPTER_ID {
            return Err(MoonshineError::AdapterMismatch(
                request.selected_family.adapter_id,
            ));
        }
        let state = Seq2SeqDecoderState::from_request_state(
            &request.decoder_state,
            super::capacity::MOONSHINE_DECODER_STATE_IDS,
        )?;
        let proof = request.runtime_source_preflight();
        let metadata = parse_moonshine_execution_metadata(proof.metadata())
            .map_err(|e| MoonshineError::Preparation(e.to_string()))?;
        let resolved = request.resolved_runtime;
        let backend = resolved.backend();
        let encoder = moonshine_encoder_graph_config(backend);
        let decoder = moonshine_decoder_graph_config(backend);
        let reuse = resolved.reuse_mode();
        let shared_team = SessionRequest::default_cpu_team(backend, [encoder, decoder], reuse);
        let cpu = if streaming {
            ViewCpu::Live(shared_team.then_some([encoder, decoder]))
        } else {
            ViewCpu::File([encoder, decoder])
        };
        let stages = MoonshineStages {
            metadata,
            encoder,
            decoder,
            reuse,
            native_q8_embedding: shared_team,
        };
        let duration = request.prepared_audio.samples_f32.len() as f32
            / request.prepared_audio.sample_rate_hz.max(1) as f32;
        let word_timestamps = request.request_options.word_timestamps;
        let phrase_bias = request.request_options.phrase_bias.clone();
        let context = Arc::clone(&request.execution_context);
        let output_mode = if streaming {
            DeviceGreedyStepOutputMode::FullLogits
        } else {
            device_greedy_step_output_mode_for_resolved_runtime(resolved)
        };

        let decoded = self.0.execute(
            request,
            stages,
            cpu,
            false,
            || {
                Ok(moonshine_waveform_from_prepared_audio(
                    &request.prepared_audio,
                    metadata.sample_rate_hz,
                )?)
            },
            move |encoder, _, features| {
                let result = if shared_team {
                    encoder.encode_bounded(&features)
                } else {
                    encoder.encode(&features)
                };
                let released = encoder.release_transient_compute_memory();
                let output = result?;
                released?;
                Ok(output)
            },
            move |decoder, tokenizer, audio| {
                decoder.set_output_mode(output_mode);
                let result = run_moonshine_decoder_short_form_with_runtime(
                    decoder,
                    tokenizer,
                    metadata,
                    &audio,
                    state,
                    phrase_bias.as_ref(),
                    word_timestamps,
                    duration,
                    &context.control,
                    context.decode_work_progress_observer(),
                    context.unstable_decode_text_observer(),
                );
                let released = decoder.release_transient_compute_memory();
                let output = result?;
                released?;
                Ok(output)
            },
        )?;
        Ok(GgmlAsrExecutionResult {
            transcription: decoded.transcription,
            carry_context: None,
            decode_truncation: decoded.stop_reason.into_decode_truncation(None),
        })
    }

    fn execute_streaming(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, true)
            .map_err(request.executor_error(STREAMING_EXECUTOR_ID))
    }
}

impl GgmlAsrViewExecutor for MoonshineGgmlExecutor {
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
        true
    }

    fn decoder_state_contract(
        &self,
        _: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_moonshine_decoder_state,
                super::capacity::MOONSHINE_DECODER_STATE_STREAMS,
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

impl GgmlAsrStreamingExecutor for MoonshineGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn crate::NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            STREAMING_EXECUTOR_ID,
            MOONSHINE_GGML_ADAPTER_ID,
            "moonshine",
            request,
            STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT,
            Self::execute_streaming,
        )
    }

    fn unload_idle_state(&self) {
        self.0.clear();
    }
}
