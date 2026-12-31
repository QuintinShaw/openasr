//! FunASR-Nano frontend, SAN-M encoder/adaptor, and ChatML decode policy.

use std::sync::Arc;

use thiserror::Error;

use crate::api::backend::Transcription;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight,
    ResolvedFamilyRuntimeInput,
};
use crate::models::decode_policy_component_registry::{
    BuiltinSeq2SeqDecodePolicyConfigInput, run_builtin_seq2seq_decode_policy,
};
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT, build_seq2seq_streaming_session,
};
use crate::models::model_executor::{FileCpuTeam, ModelExecutor, ModelStages, ViewCpu};
use crate::models::native_execution_services::session::{
    LoadedModel, SessionError, SessionPoolLimits,
};
use crate::models::seq2seq_greedy_decode::{Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult};
use crate::models::system_memory_owner::SystemMemoryAllocationQuote;
use crate::nn::causal_lm::{
    LlmDecodePrompt, LlmKvCacheCapacity, LlmKvCacheCapacityError, LlmPromptTokenInput,
    qwen_decoder_graph_config,
};
use crate::nn::sanm_support::frontend::{SanmFbankFrontend, apply_lfr};
use crate::nn::sanm_support::input::{SanmEncoderInput, build_sanm_encoder_input};
use crate::nn::sanm_support::sanm_graph_config;

use super::adapter_graph::{FunasrNanoAdapterError, FunasrNanoAdapterGraph};
use super::decode_prompt::{build_funasr_nano_decode_prompt, funasr_nano_audio_token_count};
use super::encoder_graph::{FunasrNanoEncoderError, FunasrNanoEncoderGraph};
use super::llm_transformer::{
    FunasrNanoDecoderRuntime, quoted_funasr_nano_decoder_system_memory_bytes,
};
use super::runtime_contract::{
    FunasrNanoAdapterMetadata, FunasrNanoDecoderMetadata, FunasrNanoEncoderMetadata,
    parse_funasr_nano_adapter_metadata, parse_funasr_nano_decoder_metadata,
    parse_funasr_nano_encoder_metadata,
};
use super::tokenizer::FunasrNanoTokenizer;

const EXECUTOR_ID: &str = crate::arch::FUNASR_NANO_EXECUTOR_COMPONENT_ID;
const STREAMING_EXECUTOR_ID: &str = "funasr-nano-ggml-snapshot-streaming-executor-v1";
/// Upstream utterance limit; longer audio goes through longform slicing.
pub(crate) const FUNASR_NANO_MAX_INPUT_SECONDS: f32 = 40.0;
pub(crate) const FUNASR_NANO_MAX_GENERATED_TOKENS: usize = 512;

#[derive(Debug, Error)]
enum FunasrNanoExecutorError {
    #[error("funasr-nano executor requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: &'static str,
    },
    #[error("funasr-nano runtime metadata contract failed: {0}")]
    RuntimeContract(String),
    #[error("funasr-nano tokenizer materialization failed: {0}")]
    Tokenizer(crate::NativeAsrError),
    #[error("funasr-nano audio duration {0:.1}s exceeds the upstream hard cap")]
    AudioTooLong(f32),
    #[error("funasr-nano frontend failed: {0}")]
    Frontend(String),
    #[error("funasr-nano encoder failed: {0}")]
    Encoder(#[from] FunasrNanoEncoderError),
    #[error("funasr-nano adapter failed: {0}")]
    Adapter(#[from] FunasrNanoAdapterError),
    #[error("funasr-nano audio embeddings are empty, malformed or non-finite")]
    InvalidEmbeddings,
    #[error("funasr-nano decode prompt failed: {0}")]
    Prompt(String),
    #[error("funasr-nano decoder-state capacity contract failed: {0}")]
    DecoderStateCapacity(#[from] LlmKvCacheCapacityError),
    #[error("funasr-nano decoder failed: {0}")]
    Decoder(#[from] crate::nn::causal_lm::audio_decoder::AudioDecoderError),
    #[error("funasr-nano runtime ownership failed: {0}")]
    Ownership(#[from] SessionError),
    #[error("funasr-nano decoder memory quote failed: {0}")]
    Quote(String),
    #[error("funasr-nano greedy decode failed: {0}")]
    Decode(#[from] Seq2SeqGreedyDecodeError),
}

#[derive(Clone, Copy)]
struct NanoStages {
    encoder: FunasrNanoEncoderMetadata,
    adapter: FunasrNanoAdapterMetadata,
    decoder: FunasrNanoDecoderMetadata,
    resolved: ResolvedFamilyRuntimeInput,
}

impl NanoStages {
    fn parse(request: &GgmlAsrExecutionViewRequest<'_>) -> Result<Self, FunasrNanoExecutorError> {
        let meta = request.runtime_source_preflight().metadata();
        let contract = |e: crate::models::runtime_contract::MetadataContractError| {
            FunasrNanoExecutorError::RuntimeContract(e.to_string())
        };
        Ok(Self {
            encoder: parse_funasr_nano_encoder_metadata(meta).map_err(contract)?,
            adapter: parse_funasr_nano_adapter_metadata(meta).map_err(contract)?,
            decoder: parse_funasr_nano_decoder_metadata(meta).map_err(contract)?,
            resolved: request.resolved_runtime,
        })
    }

    fn frontend(self, samples: &[f32]) -> Result<SanmEncoderInput, FunasrNanoExecutorError> {
        // FunASR takes Kaldi fbank + LFR directly, without CMVN.
        let fbank = SanmFbankFrontend::new()
            .compute(samples)
            .map_err(|e| FunasrNanoExecutorError::Frontend(e.to_string()))?;
        let lfr = apply_lfr(&fbank.data, fbank.n_mels)
            .map_err(|e| FunasrNanoExecutorError::Frontend(e.to_string()))?;
        if lfr.feature_dim != self.encoder.feature_dim {
            return Err(FunasrNanoExecutorError::Frontend(format!(
                "LFR feature dim {} does not match encoder feature dim {}",
                lfr.feature_dim, self.encoder.feature_dim
            )));
        }
        build_sanm_encoder_input(
            &[],
            &lfr.data,
            self.encoder.feature_dim,
            self.encoder.d_model,
        )
        .map_err(|e| FunasrNanoExecutorError::Frontend(e.to_string()))
    }

    fn encode(
        self,
        (encoder, adapter): &mut (FunasrNanoEncoderGraph, FunasrNanoAdapterGraph),
        input: SanmEncoderInput,
    ) -> Result<(Vec<f32>, usize), FunasrNanoExecutorError> {
        let result = encoder.encode(&input.data, input.n_frames, input.feature_dim);
        let released = encoder.release_transient_compute_memory();
        let output = result?;
        released?;
        let result = adapter.run(&output.rows, output.frame_count, output.d_model);
        let released = adapter.release_transient_compute_memory();
        let (mut rows, frames) = result?;
        released?;
        let tokens = funasr_nano_audio_token_count(output.frame_count).min(frames);
        let len = tokens
            .checked_mul(self.adapter.llm_dim)
            .filter(|&len| len != 0 && len <= rows.len())
            .ok_or(FunasrNanoExecutorError::InvalidEmbeddings)?;
        rows.truncate(len);
        if rows.iter().any(|value| !value.is_finite()) {
            return Err(FunasrNanoExecutorError::InvalidEmbeddings);
        }
        Ok((rows, tokens))
    }
}

impl ModelStages for NanoStages {
    fn file_cpu_team(&self, _: &GgmlAsrExecutionViewRequest<'_>) -> FileCpuTeam {
        if self.resolved.reuse_mode() == GgmlDecodeReuseMode::ReusableGraph {
            FileCpuTeam::Shared
        } else {
            FileCpuTeam::Configured
        }
    }

    type ModelData = FunasrNanoTokenizer;
    type Encoder = (FunasrNanoEncoderGraph, FunasrNanoAdapterGraph);
    type Decoder = FunasrNanoDecoderRuntime;
    type Error = FunasrNanoExecutorError;

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        FunasrNanoTokenizer::from_gguf_metadata(proof.metadata())
            .map_err(FunasrNanoExecutorError::Tokenizer)
    }

    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, Self::Error> {
        let proof = &model.preflight;
        let backend = self.resolved.backend();
        Ok((
            FunasrNanoEncoderGraph::new_from_preflight(proof, self.encoder, backend)?,
            FunasrNanoAdapterGraph::new_from_preflight(proof, self.adapter, backend)?,
        ))
    }

    fn build_decoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Decoder, Self::Error> {
        let proof = &model.preflight;
        Ok(FunasrNanoDecoderRuntime::new_from_preflight(
            proof,
            self.decoder,
            self.resolved,
        )?)
    }

    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let reader =
            crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(proof)
                .map_err(|e| FunasrNanoExecutorError::Quote(e.to_string()))?;
        let (peak, retained) = quoted_funasr_nano_decoder_system_memory_bytes(
            &reader,
            &self.decoder,
            self.resolved.backend(),
        )
        .map_err(FunasrNanoExecutorError::Quote)?;
        SystemMemoryAllocationQuote::new(
            format!(
                "funasr-nano-decoder-runtime:{}",
                proof.runtime_source.content_id()
            ),
            peak,
            retained,
        )
        .map_err(|e| FunasrNanoExecutorError::Quote(e.to_string()))
    }

    fn decoder_bytes(decoder: &Self::Decoder) -> Result<u64, String> {
        decoder.retained_system_memory_bytes()
    }
}

#[derive(Clone)]
pub(crate) struct FunasrNanoGgmlExecutor(Arc<ModelExecutor<NanoStages>>);

impl std::fmt::Debug for FunasrNanoGgmlExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FunasrNanoGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for FunasrNanoGgmlExecutor {
    fn default() -> Self {
        let bytes = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self(Arc::new(ModelExecutor::new(
            "openasr-funasr-nano-owner",
            SessionPoolLimits::new(4, bytes, 2),
        )))
    }
}

impl FunasrNanoGgmlExecutor {
    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        streaming: bool,
    ) -> Result<GgmlAsrExecutionResult, FunasrNanoExecutorError> {
        let expected = crate::arch::FUNASR_NANO_GGML_ADAPTER_ID;
        let found = request.selected_family.adapter_id;
        if found != expected {
            return Err(FunasrNanoExecutorError::AdapterMismatch { expected, found });
        }
        let stages = NanoStages::parse(request)?;
        let samples = &request.prepared_audio.samples_f32;
        let seconds = samples.len() as f32 / request.prepared_audio.sample_rate_hz.max(1) as f32;
        if seconds > FUNASR_NANO_MAX_INPUT_SECONDS {
            return Err(FunasrNanoExecutorError::AudioTooLong(seconds));
        }

        let backend = stages.resolved.backend();
        let resident_cpu = backend == GgmlCpuGraphBackend::Cpu
            && stages.resolved.reuse_mode() == GgmlDecodeReuseMode::ReusableGraph;
        let configs = [
            sanm_graph_config(backend),
            qwen_decoder_graph_config(backend),
        ];
        let cpu = if streaming {
            ViewCpu::Live(resident_cpu.then_some(configs))
        } else {
            ViewCpu::File(configs)
        };
        // FreshGraph (the streaming CPU plan) does not require rebuilding
        // immutable graph bindings on every view. Only the mixed layouts
        // outside the qualified F16/Q8 set need split-stage ownership.
        let release_before_decode = backend == GgmlCpuGraphBackend::Cpu
            && !resident_cpu
            && !crate::nn::causal_lm::audio_decoder::cpu_split_weights(
                true,
                request
                    .runtime_source_preflight()
                    .tensor_index()
                    .tensors()
                    .iter()
                    .map(|t| t.ggml_type),
            );
        let state = request.decoder_state.clone();
        let context = Arc::clone(&request.execution_context);
        let result = self.0.execute(
            request,
            stages,
            cpu,
            release_before_decode,
            || stages.frontend(samples),
            move |encoder, _, input| stages.encode(encoder, input),
            move |decoder, tokenizer, (rows, tokens)| {
                let prompt = build_funasr_nano_decode_prompt(tokenizer, tokens)
                    .map_err(|e| FunasrNanoExecutorError::Prompt(e.to_string()))?;
                let stream = super::capacity::FUNASR_NANO_SELF_KV_STATE_ID;
                let positions =
                    crate::capacity::topology::causal_prefix_positions_with_context_cap(
                        stream,
                        prompt.token_ids.len(),
                        FUNASR_NANO_MAX_GENERATED_TOKENS,
                        stages.decoder.max_positions,
                    )
                    .map_err(|e| FunasrNanoExecutorError::RuntimeContract(e.to_string()))?;
                let capacity = LlmKvCacheCapacity::from_decoder_state(&state, stream)?
                    .validate_measured_logical_positions(positions)?;
                let result = decode_with_decoder(
                    decoder,
                    stages.decoder.vocab_size,
                    prompt,
                    rows,
                    tokenizer,
                    capacity,
                    &context.control,
                    context.decode_work_progress_observer(),
                    context.unstable_decode_text_observer(),
                );
                decoder.release_session_scoped_buffers();
                result
            },
        )?;
        let transcription =
            Transcription::single_segment(result.text.trim().to_owned(), seconds, Vec::new(), None);
        Ok(GgmlAsrExecutionResult {
            transcription,
            carry_context: None,
            decode_truncation: result.stop_reason.into_decode_truncation(None),
        })
    }

    fn execute_streaming_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, true)
            .map_err(request.executor_error(STREAMING_EXECUTOR_ID))
    }
}

fn decode_with_decoder(
    decoder: &mut FunasrNanoDecoderRuntime,
    vocab_size: usize,
    prompt: LlmDecodePrompt,
    rows: Vec<f32>,
    tokenizer: &FunasrNanoTokenizer,
    capacity: LlmKvCacheCapacity,
    control: &Arc<crate::TranscriptionControl>,
    progress: Option<&crate::api::backend::WorkProgressObserver>,
    partial: Option<&crate::api::backend::UnstableDecodeTextObserver>,
) -> Result<Seq2SeqGreedyDecodeResult, FunasrNanoExecutorError> {
    let end = prompt
        .audio_pad_start_index
        .checked_add(prompt.audio_pad_count)
        .ok_or_else(|| FunasrNanoExecutorError::Prompt("audio pad position overflowed".into()))?;
    let config = BuiltinSeq2SeqDecodePolicyConfigInput {
        initial_prompt_tokens: prompt.token_ids.clone(),
        eot_token_id: tokenizer.chatml_im_end_token_id,
        vocab_size,
        max_generated_tokens: FUNASR_NANO_MAX_GENERATED_TOKENS,
    };
    let mut session = decoder.serial_session(
        LlmPromptTokenInput {
            token_ids: prompt.token_ids,
            audio_rows: rows,
            audio_positions: (prompt.audio_pad_start_index..end).collect(),
        },
        capacity,
        control,
    )?;
    Ok(run_builtin_seq2seq_decode_policy(
        crate::arch::FUNASR_NANO_DECODE_POLICY_ID,
        &config,
        &(),
        None,
        &mut session,
        &|ids| {
            tokenizer.decode_text_token_ids(ids).map_err(|e| {
                Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                    reason: e.to_string(),
                }
            })
        },
        control,
        progress,
        partial,
    )?)
}

impl GgmlAsrViewExecutor for FunasrNanoGgmlExecutor {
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
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_funasr_nano_decoder_state,
                super::capacity::FUNASR_NANO_DECODER_STATE_STREAMS,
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

impl GgmlAsrStreamingExecutor for FunasrNanoGgmlExecutor {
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
            crate::arch::FUNASR_NANO_GGML_ADAPTER_ID,
            "funasr-nano",
            request,
            STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT,
            FunasrNanoGgmlExecutor::execute_streaming_view,
        )
    }

    fn unload_idle_state(&self) {
        self.0.clear();
    }
}

#[cfg(test)]
#[path = "executor_tests.rs"]
mod tests;
