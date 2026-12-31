//! Qwen encoder, ChatML prompt, causal decode strategy and text post-processing.

use std::num::NonZeroUsize;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use thiserror::Error;

use super::audio_encoder::{Qwen3AsrAudioEncoderError, Qwen3AsrAudioEncoderRuntime};
#[cfg(test)]
use super::decode_budget::QWEN3_DECODE_MIN_GENERATED_TOKENS;
use super::decode_budget::qwen3_generated_token_budget as qwen3_budget_for_shape;
use super::decode_prompt::{Qwen3AsrDecodePromptError, build_qwen3_decode_prompt};
use super::frontend::{Qwen3AsrMelFrontendError, qwen3_mel_features_from_prepared_audio};
use super::graph_config::qwen_encoder_graph_config;
use super::greedy_decode::{greedy_decode_message, run_qwen3_greedy_decode_loop};
use super::prepared_runtime::{
    Qwen3AsrPreparedRuntime, Qwen3AsrPreparedRuntimeError, Qwen3AsrWeights,
    build_qwen_prepared_runtime,
};
use super::runtime_contract::Qwen3AsrExecutionMetadata;
use crate::arch::block_stack::{OpenAsrBlockKind, OpenAsrOrchestrationShape};
use crate::arch::hparams::{QWEN3_AUDIO_LAYERS_KEY, QWEN3_LLM_LAYERS_KEY};
use crate::arch::shape_orchestrator::{
    LayerCountResolver, OpenAsrStageRole, StageBuildPlan, validate_stage_against_descriptor,
};
use crate::arch::{
    OpenAsrArchitectureRegistry, OpenAsrBlockStackStrategy, QWEN3_ASR_GGML_ARCHITECTURE_ID,
};
use crate::device::execution_policy::ExecutionPlacement;
#[cfg(test)]
use crate::device::execution_route::ExecutionProvider;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlDecodeReuseMode, GgmlNativeGqaCapability, RequestBackendPreference,
    ResolvedFamilyRuntimeInput, request_backend_override,
};
use crate::models::decode_policy_component_registry::{
    BuiltinSeq2SeqDecodePolicyConfigInput, resolve_builtin_decode_policy,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ, build_seq2seq_streaming_session,
};
use crate::models::seq2seq_greedy_decode::{Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult};
use crate::models::seq2seq_word_timestamps::seq2seq_word_timestamps_from_generated_tokens;
use crate::nn::causal_lm::{
    LlmKvCacheCapacity, LlmKvCacheCapacityError, LlmLogitsHead, LlmLogitsHeadRuntime,
    LlmPromptTokenInput, LlmSerialPrefill, LlmWholeDecoderGraphExecutor, QwenQkvExecutionMode,
    SerialDecodeOptions, SerialDecodeSession, qwen_decoder_graph_config, qwen_runtime_graph_config,
};
use crate::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrPreparedAudioView, GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest,
    GgmlAsrViewExecutor, NativeAsrSession, QWEN3_ASR_GGML_ADAPTER_ID, Segment, Transcription,
};

#[cfg(test)]
use super::runtime_contract::parse_qwen3_execution_metadata;
use crate::GgufRuntimeSourcePreflight;

const QWEN3_EXECUTOR_ID: &str = crate::arch::QWEN3_ASR_EXECUTOR_COMPONENT_ID;
const QWEN3_STREAMING_EXECUTOR_ID: &str = "qwen3-asr-ggml-snapshot-streaming-executor-v1";
const QWEN3_RUNTIME_ACTOR_MAX_IDLE_ENTRIES: usize = 4;
const QWEN3_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY: usize = 2;
// Resident CPU prefill chunk widths. Chunk boundaries change reference-rounded
// KV rows and can change tokens, so each family keeps its own locked width.
const QWEN3_CPU_PREFILL_WIDTH: usize = 32;
const RUMBLE_CPU_PREFILL_WIDTH: usize = 128;

fn qwen_cpu_prefill_width(metadata: &Qwen3AsrExecutionMetadata) -> NonZeroUsize {
    let width = if metadata.audio_start_token_id == crate::models::qwen::rumble::AUDIO_START {
        RUMBLE_CPU_PREFILL_WIDTH
    } else {
        QWEN3_CPU_PREFILL_WIDTH
    };
    NonZeroUsize::new(width).expect("qwen prefill width is nonzero")
}
use crate::models::model_executor::{ModelExecutor, ModelStages};
use crate::models::native_execution_services::current_execution_placement;
use crate::models::native_execution_services::session::{
    LoadedModel, SessionError, SessionPoolLimits,
};
use crate::models::system_memory_owner::SystemMemoryAllocationQuote;
fn qwen_unified_runtime_owner_enabled(
    resolved_runtime: ResolvedFamilyRuntimeInput,
    native_logits_runtime: bool,
    backend_preference: Option<&RequestBackendPreference>,
    placement: Option<ExecutionPlacement>,
) -> bool {
    let backend = resolved_runtime.backend();
    // Native GQA is a kernel choice (and fail-closed on HIP). The unified
    // owner only coalesces encoder+decoder onto one ggml thread so device
    // weights upload once; it must not require GQA.
    if !backend.is_gpu_class()
        || resolved_runtime.reuse_mode() != GgmlDecodeReuseMode::ReusableGraph
        || !native_logits_runtime
        || placement != Some(ExecutionPlacement::FullDevice)
        || (backend != GgmlCpuGraphBackend::Metal
            && !crate::ggml_runtime::exact_discrete_gpu_unified_owner_is_proven(backend_preference))
    {
        return false;
    }
    let encoder = qwen_encoder_graph_config(backend);
    let decoder = qwen_decoder_graph_config(backend);
    [encoder, decoder].into_iter().all(|config| {
        config.backend == backend && config.backend.is_gpu_class() && !config.use_scheduler
    })
}

fn qwen_qkv_execution_mode(
    split_eligible: bool,
    native_gqa: GgmlNativeGqaCapability,
) -> QwenQkvExecutionMode {
    // Split-loaded QKV requires native GQA. HIP's native GQA
    // broadcast is fail-closed, so a unified HIP owner must keep the unfused
    // arena path rather than inherit the CUDA packing.
    if split_eligible && native_gqa.is_validated() {
        QwenQkvExecutionMode::SplitLoaded
    } else {
        QwenQkvExecutionMode::FusedArena
    }
}

#[derive(Debug, Error)]
enum Qwen3AsrGgmlExecutorError {
    #[error("qwen3-asr ggml executor requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: String,
    },
    #[error("qwen3-asr runtime contract check failed: {reason}")]
    RuntimeContractViolation { reason: String },
    #[error("qwen3-asr runtime metadata read failed: {reason}")]
    RuntimeMetadataReadFailed { reason: String },
    #[error("qwen3-asr decode prompt construction failed: {reason}")]
    DecodePromptConstructionFailed { reason: String },
    #[error("qwen3-asr mel frontend failed: {reason}")]
    MelFrontendFailed { reason: String },
    #[error("qwen3-asr audio encoder failed: {reason}")]
    AudioEncoderFailed { reason: String },
    #[error("qwen3-asr token embedding prefill failed: {reason}")]
    TokenEmbeddingPrefillFailed { reason: String },
    #[error("qwen3-asr prompt embedding assembly failed: {reason}")]
    PromptEmbeddingAssemblyFailed { reason: String },
    #[error("qwen3-asr greedy decode loop failed: {reason}")]
    GreedyDecodeFailed { reason: String },
    #[error("qwen3-asr decode token budget is unavailable: {reason}")]
    DecodeBudgetUnavailable { reason: String },
    #[error("qwen3-asr decoder-state capacity contract failed: {source}")]
    DecoderStateCapacity {
        #[source]
        source: LlmKvCacheCapacityError,
    },
    #[error("qwen3-asr llm logits head failed: {reason}")]
    LlmLogitsHeadFailed { reason: String },
    #[error("qwen3-asr llm transformer decode step failed: {reason}")]
    LlmTransformerDecodeStepFailed { reason: String },
    #[error("qwen3-asr {stage} runtime ownership failed: {reason}")]
    RuntimeOwnershipFailed { stage: &'static str, reason: String },
    #[error(
        "qwen3-asr ggml executor currently supports only {expected_sample_rate_hz}Hz mono input, got sample_rate={sample_rate_hz} channels={channels}"
    )]
    UnsupportedInputShape {
        expected_sample_rate_hz: u32,
        sample_rate_hz: u32,
        channels: u16,
    },
}

impl From<SessionError> for Qwen3AsrGgmlExecutorError {
    fn from(error: SessionError) -> Self {
        owner_error(error)
    }
}
fn owner_error(error: impl ToString) -> Qwen3AsrGgmlExecutorError {
    Qwen3AsrGgmlExecutorError::RuntimeOwnershipFailed {
        stage: "session",
        reason: error.to_string(),
    }
}

struct QwenDecoder {
    whole_decoder: LlmWholeDecoderGraphExecutor,
    logits_head: Arc<LlmLogitsHead>,
    logits_head_runtime: LlmLogitsHeadRuntime,
}
impl QwenDecoder {
    fn build(
        preflight: &GgufRuntimeSourcePreflight,
        prepared_runtime: &Qwen3AsrWeights,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        qkv_execution_mode: QwenQkvExecutionMode,
        native_cpu_logits: bool,
    ) -> Result<Self, Qwen3AsrGgmlExecutorError> {
        let whole_decoder = LlmWholeDecoderGraphExecutor::new_from_plan_for_qwen(
            &prepared_runtime.decoder_plan,
            preflight,
            prepared_runtime.logits_head.fused_top1_spec(),
            prepared_runtime.token_embedding_table.device_graph_spec(),
            resolved_runtime,
            qkv_execution_mode,
        )
        .map_err(
            |error| Qwen3AsrGgmlExecutorError::RuntimeContractViolation {
                reason: format!("qwen3-asr whole-decoder graph init failed: {error}"),
            },
        )?
        .with_cpu_prefill_width(qwen_cpu_prefill_width(&prepared_runtime.metadata));
        let backend = qwen_runtime_graph_config(resolved_runtime.backend()).backend;
        let logits_head_runtime = prepared_runtime
            .logits_head
            .new_decoder_runtime(backend, whole_decoder.loaded_weights(), native_cpu_logits)
            .map_err(|error| Qwen3AsrGgmlExecutorError::LlmLogitsHeadFailed {
                reason: error.to_string(),
            })?;
        Ok(Self {
            whole_decoder,
            logits_head: Arc::clone(&prepared_runtime.logits_head),
            logits_head_runtime,
        })
    }
}

struct QwenStages {
    runtime: ResolvedFamilyRuntimeInput,
    qkv_mode: QwenQkvExecutionMode,
    native_cpu_logits: bool,
    single_session: bool,
    #[cfg(test)]
    decoder_builds: Arc<AtomicUsize>,
}

impl ModelStages for QwenStages {
    type ModelData = Qwen3AsrWeights;
    type Encoder = Qwen3AsrAudioEncoderRuntime;
    type Decoder = QwenDecoder;
    type Error = Qwen3AsrGgmlExecutorError;

    fn max_sessions(&self) -> usize {
        if self.single_session {
            1
        } else {
            QWEN3_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY
        }
    }
    fn output_selector() -> Option<fn(&mut Self::Decoder, ResolvedFamilyRuntimeInput)> {
        Some(|decoder, runtime| decoder.whole_decoder.select_request_output(runtime))
    }

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        build_prepared_runtime(proof, backend).map(|model| model.weights)
    }
    fn graph_variant(&self) -> u8 {
        u8::from(self.qkv_mode == QwenQkvExecutionMode::SplitLoaded)
    }
    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, Self::Error> {
        Qwen3AsrAudioEncoderRuntime::new_from_preflight(&model.preflight, self.runtime.backend())
            .map_err(map_audio_encoder_error)
    }
    fn build_decoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<QwenDecoder, Self::Error> {
        let decoder = QwenDecoder::build(
            &model.preflight,
            &model.weights,
            self.runtime,
            self.qkv_mode,
            self.native_cpu_logits,
        )?;
        #[cfg(test)]
        self.decoder_builds.fetch_add(1, Ordering::Relaxed);
        Ok(decoder)
    }
    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let bytes = LlmWholeDecoderGraphExecutor::quoted_retained_system_memory_bytes(
            model.decoder_plan.layer_count(),
        )
        .map_err(owner_error)?;
        SystemMemoryAllocationQuote::new(
            format!(
                "qwen-session:{}",
                model.preflight.runtime_source().content_id()
            ),
            bytes,
            bytes,
        )
        .map_err(owner_error)
    }
    fn decoder_bytes(decoder: &QwenDecoder) -> Result<u64, String> {
        decoder.whole_decoder.retained_system_memory_bytes()
    }
}

#[derive(Clone)]
pub(crate) struct Qwen3AsrGgmlExecutor {
    owners: Arc<ModelExecutor<QwenStages>>,
    #[cfg(test)]
    decoder_builds: Arc<AtomicUsize>,
}
impl std::fmt::Debug for Qwen3AsrGgmlExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen3AsrGgmlExecutor")
            .finish_non_exhaustive()
    }
}
impl Default for Qwen3AsrGgmlExecutor {
    fn default() -> Self {
        let bytes = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self {
            #[cfg(test)]
            decoder_builds: Arc::new(AtomicUsize::new(0)),
            owners: Arc::new(ModelExecutor::new(
                "openasr-qwen3-owner",
                SessionPoolLimits::new(
                    QWEN3_RUNTIME_ACTOR_MAX_IDLE_ENTRIES,
                    bytes,
                    QWEN3_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
                ),
            )),
        }
    }
}
impl Qwen3AsrGgmlExecutor {
    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, Qwen3AsrGgmlExecutorError> {
        if request.selected_family.adapter_id != QWEN3_ASR_GGML_ADAPTER_ID {
            return Err(Qwen3AsrGgmlExecutorError::AdapterMismatch {
                expected: QWEN3_ASR_GGML_ADAPTER_ID,
                found: request.selected_family.adapter_id.into(),
            });
        }
        let runtime = request.resolved_runtime;
        let backend = runtime.backend();
        let resident_cpu = backend == GgmlCpuGraphBackend::Cpu
            && runtime.reuse_mode() == GgmlDecodeReuseMode::ReusableGraph;
        let preference = request_backend_override();
        let placement = current_execution_placement();
        let preflight = request.runtime_source_preflight();
        let encoder = qwen_encoder_graph_config(backend);
        let decoder = qwen_decoder_graph_config(backend);
        let split_cpu = cfg!(all(target_os = "linux", target_arch = "x86_64"))
            && resident_cpu
            && crate::nn::causal_lm::audio_decoder::cpu_split_weights(
                true,
                preflight
                    .tensor_index()
                    .tensors()
                    .iter()
                    .map(|t| t.ggml_type),
            );
        let stages = QwenStages {
            runtime,
            qkv_mode: QwenQkvExecutionMode::FusedArena,
            native_cpu_logits: resident_cpu,
            single_session: backend == GgmlCpuGraphBackend::Gpu
                && placement == Some(ExecutionPlacement::FullDevice),
            #[cfg(test)]
            decoder_builds: Arc::clone(&self.decoder_builds),
        };
        let decoder_state = request.decoder_state.clone();
        let options = request.request_options.clone();
        let context = Arc::clone(&request.execution_context);
        let audio_duration_seconds = audio_duration_seconds(&request.prepared_audio);
        let sample_count = request.prepared_audio.samples_f32.len();
        let sample_rate_hz = request.prepared_audio.sample_rate_hz;
        let fused_top1_hint_allowed = qwen_fused_top1_hint_allowed(
            options.word_timestamps,
            options.word_timestamps_forced_for_diarization,
            options.phrase_bias.is_some(),
        );
        self.owners.execute_with_model(
            request, stages, [encoder, decoder],
            |prepared, stages| {
                let metadata = prepared.metadata;
                self.validate_prepared_audio_shape(metadata, &request.prepared_audio)?;
                self.validate_materialized_block_stacks(
                    metadata,
                    prepared.audio_encoder_weights.layer_count(),
                    prepared.decoder_plan.layer_count(),
                )?;
                let exclusive_gpu = qwen_unified_runtime_owner_enabled(
                    runtime,
                    prepared.logits_head.supports_native_runtime(),
                    preference.as_ref(),
                    placement,
                );
                let split_rumble = metadata.audio_start_token_id == crate::models::qwen::rumble::AUDIO_START
                    && matches!(backend, GgmlCpuGraphBackend::Cpu | GgmlCpuGraphBackend::Metal);
                stages.qkv_mode = qwen_qkv_execution_mode(
                    exclusive_gpu || split_rumble || split_cpu,
                    runtime.native_gqa_capability(),
                );
                stages.single_session |= exclusive_gpu;
                let mel = qwen3_mel_features_from_prepared_audio(
                    &request.prepared_audio, &prepared.mel_frontend_plan,
                ).map_err(map_mel_frontend_error)?;
                Ok((mel, exclusive_gpu, stages.qkv_mode))
            },
            move |runtime, prepared, (mel, exclusive_gpu, qkv_execution_mode)| {
                if exclusive_gpu && runtime.graph_lane() != (backend, false) {
                    return Err(owner_error("Qwen encoder is not on the direct device lane"));
                }
                let result = runtime.encode(&prepared.audio_encoder_weights, prepared.metadata, &mel);
                let release = runtime.release_transient_compute_memory();
                let audio = result.and_then(|audio| release.map(|()| audio)).map_err(map_audio_encoder_error)?;
                Ok((audio, runtime.loaded_weight_binding_identity(), exclusive_gpu, qkv_execution_mode))
            },
            move |state, prepared, (audio_embeddings, encoder_binding, exclusive_gpu, qkv_execution_mode)| {
                if exclusive_gpu && (state.whole_decoder.graph_lane() != (backend, false)
                    || state.logits_head_runtime.graph_lane() != Some((backend, false))
                    || encoder_binding.is_none()
                    || encoder_binding != state.whole_decoder.loaded_weight_binding_identity())
                {
                    return Err(owner_error("Qwen stages did not share one direct device binding"));
                }
                let metadata = prepared.metadata;
                let tokenizer = prepared.tokenizer.as_ref();
                let decoder_plan = &prepared.decoder_plan;
                let decode_prompt = build_qwen3_decode_prompt(
                    metadata,
                    tokenizer,
                    audio_embeddings.row_count,
                    &options,
                )
                .map_err(map_decode_prompt_error)?;
                let audio_pad_end = decode_prompt
                    .audio_pad_start_index
                    .checked_add(decode_prompt.audio_pad_count)
                    .ok_or_else(
                        || Qwen3AsrGgmlExecutorError::PromptEmbeddingAssemblyFailed {
                            reason: "audio pad position overflowed".to_string(),
                        },
                    )?;
                let prompt_token_input = LlmPromptTokenInput {
                    token_ids: decode_prompt.token_ids.clone(),
                    audio_rows: audio_embeddings.rows,
                    audio_positions: (decode_prompt.audio_pad_start_index..audio_pad_end).collect(),
                };
                if decoder_plan.layer_count() == 0 {
                    return Err(Qwen3AsrGgmlExecutorError::RuntimeContractViolation {
                        reason: "qwen3-asr runtime exposes zero llm layers; at least 1 is required"
                            .to_string(),
                    });
                }
                let max_generated_tokens = qwen3_generated_token_budget(
                    sample_count, sample_rate_hz,
                    decode_prompt.token_ids.len(),
                    metadata,
                )?;
                let measured_positions =
                    crate::capacity::topology::causal_prefix_positions_with_context_cap(
                        super::capacity::QWEN3_SELF_KV_STATE_ID,
                        decode_prompt.token_ids.len(),
                        max_generated_tokens,
                        metadata.llm_max_positions,
                    )
                    .map_err(|error| Qwen3AsrGgmlExecutorError::DecodeBudgetUnavailable {
                        reason: error.to_string(),
                    })?;
                let kv_capacity = LlmKvCacheCapacity::from_decoder_state(
                    &decoder_state,
                    super::capacity::QWEN3_SELF_KV_STATE_ID,
                )
                .and_then(|capacity| capacity.validate_measured_logical_positions(measured_positions))
                .map_err(|source| Qwen3AsrGgmlExecutorError::DecoderStateCapacity { source })?;
                let decode_config = BuiltinSeq2SeqDecodePolicyConfigInput {
                    initial_prompt_tokens: decode_prompt.token_ids.clone(),
                    eot_token_id: tokenizer
                        .map(|tokenizer| tokenizer.eos_token_id)
                        .unwrap_or(metadata.eos_token_id),
                    vocab_size: metadata.vocab_size,
                    max_generated_tokens,
                };
                let decode_text_token_ids = |token_ids: &[u32]| {
                    if let Some(tokenizer) = tokenizer {
                        return tokenizer.decode_text_token_ids(token_ids).map_err(|error| {
                            Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                                reason: error.to_string(),
                            }
                        });
                    }
                    Ok(token_ids
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(" "))
                };
                let result: Result<Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeError> = (|| {
                    let token_source_for_actor: &dyn crate::models::decode_policy_component_registry::BuiltinSeq2SeqDecodePolicyTokenSource = tokenizer
                        .map(|tokenizer| tokenizer as _)
                        .unwrap_or(&metadata);
                    let chunk_override = if metadata.audio_start_token_id == crate::models::qwen::rumble::AUDIO_START {
                        (state.whole_decoder.graph_lane().0 != GgmlCpuGraphBackend::Gpu)
                            .then_some(RUMBLE_CPU_PREFILL_WIDTH)
                    } else {
                        (split_cpu && qkv_execution_mode == QwenQkvExecutionMode::SplitLoaded).then_some(32)
                    };
                    let prefill = LlmSerialPrefill::for_decoder(
                        &state.whole_decoder,
                        prompt_token_input.token_ids.len(),
                        chunk_override,
                    );
                    let mut step_executor = SerialDecodeSession::new(
                        &mut state.whole_decoder,
                        &state.logits_head,
                        &mut state.logits_head_runtime,
                        &prepared.token_embedding_table,
                        prompt_token_input,
                        kv_capacity,
                        &context.control,
                        SerialDecodeOptions {
                            rope_theta: 1_000_000.0,
                            prefill,
                            allow_top1: fused_top1_hint_allowed,
                            profile: None,
                        },
                    )?;
                    run_qwen3_greedy_decode_loop(
                        &decode_config,
                        token_source_for_actor,
                        options.phrase_bias.as_ref(),
                        &mut step_executor,
                        &decode_text_token_ids,
                        &context.control,
                        context.decode_work_progress_observer(),
                        context.unstable_decode_text_observer(),
                    )
                })();
                state.whole_decoder.release_session_scoped_buffers();
                state.logits_head_runtime.release_request_compute_residency();
                // Preserve the cancellation marker at the executor boundary.
                let decode_result = result.map_err(|error| Qwen3AsrGgmlExecutorError::GreedyDecodeFailed {
                    reason: greedy_decode_message(&error),
                })?;
                Self::finish_decode(
                    decode_result,
                    options.word_timestamps,
                    audio_duration_seconds,
                    &decode_text_token_ids,
                )
            },
        )
    }

    fn finish_decode(
        decode_result: Seq2SeqGreedyDecodeResult,
        word_timestamps: bool,
        audio_duration_seconds: f32,
        decode_text_token_ids: &impl Fn(&[u32]) -> Result<String, Seq2SeqGreedyDecodeError>,
    ) -> Result<GgmlAsrExecutionResult, Qwen3AsrGgmlExecutorError> {
        let Seq2SeqGreedyDecodeResult {
            text,
            generated_tokens,
            generated_probabilities,
            stop_reason,
        } = decode_result;
        let text = text.trim().to_string();
        let words = if word_timestamps {
            let decode_policy = resolve_builtin_decode_policy(crate::QWEN3_ASR_DECODE_POLICY_ID)
                .map_err(|error| Qwen3AsrGgmlExecutorError::GreedyDecodeFailed {
                    reason: error.to_string(),
                })?;
            seq2seq_word_timestamps_from_generated_tokens(
                &generated_tokens,
                &generated_probabilities,
                0.0,
                audio_duration_seconds,
                decode_policy.seq2seq_text_postprocess_kind,
                decode_text_token_ids,
            )
            .map_err(|error| Qwen3AsrGgmlExecutorError::GreedyDecodeFailed {
                reason: greedy_decode_message(&error),
            })?
        } else {
            Vec::new()
        };
        let segments = Segment::from_timed_words(&text, audio_duration_seconds, words);
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription {
                truncated_decodes: Vec::new(),
                unnamed_speakers: Vec::new(),
                text,
                segments,
                longform: None,
                language: None,
                ..Default::default()
            },
            carry_context: None,
            // qwen3-asr emits no intra-decode timestamps -- its one segment
            // spans the whole buffer -- so there is no honest second to anchor
            // the cut to. See `DecodeTruncation::transcript_covers_up_to_seconds`.
            decode_truncation: stop_reason.into_decode_truncation(None),
        })
    }

    fn validate_prepared_audio_shape(
        &self,
        metadata: Qwen3AsrExecutionMetadata,
        prepared_audio: &GgmlAsrPreparedAudioView,
    ) -> Result<(), Qwen3AsrGgmlExecutorError> {
        if prepared_audio.sample_rate_hz != metadata.sample_rate_hz || prepared_audio.channels != 1
        {
            return Err(Qwen3AsrGgmlExecutorError::UnsupportedInputShape {
                expected_sample_rate_hz: metadata.sample_rate_hz,
                sample_rate_hz: prepared_audio.sample_rate_hz,
                channels: prepared_audio.channels,
            });
        }
        Ok(())
    }

    fn validate_materialized_block_stacks(
        &self,
        metadata: Qwen3AsrExecutionMetadata,
        audio_layer_count: usize,
        llm_layer_count: usize,
    ) -> Result<(), Qwen3AsrGgmlExecutorError> {
        let qwen_descriptor = OpenAsrArchitectureRegistry::with_builtins()
            .find_by_model_architecture(QWEN3_ASR_GGML_ARCHITECTURE_ID);
        let qwen_block_stack = qwen_descriptor.as_ref().and_then(|descriptor| {
            match &descriptor.topology_contract.block_stack {
                OpenAsrBlockStackStrategy::Shared(stack) => Some(stack),
                OpenAsrBlockStackStrategy::ArchitectureGraph { .. } => None,
            }
        });
        let layer_resolver = Qwen3AsrLayerCountResolver {
            audio_layers: metadata.audio_layers,
            llm_layers: metadata.llm_layers,
        };
        validate_stage_against_descriptor(
            QWEN3_ASR_GGML_ARCHITECTURE_ID,
            qwen_block_stack,
            OpenAsrStageRole::Encoder,
            OpenAsrOrchestrationShape::LlmDecoder,
            StageBuildPlan {
                block_kind: OpenAsrBlockKind::TransformerEncoderLayer,
                tensor_name_scope: "audio.blk",
                family_layer_count: audio_layer_count,
            },
            &layer_resolver,
        )
        .map_err(
            |error| Qwen3AsrGgmlExecutorError::RuntimeContractViolation {
                reason: format!(
                    "qwen3-asr audio-encoder block-stack descriptor mismatch: {error:?}"
                ),
            },
        )?;
        validate_stage_against_descriptor(
            QWEN3_ASR_GGML_ARCHITECTURE_ID,
            qwen_block_stack,
            OpenAsrStageRole::Decoder,
            OpenAsrOrchestrationShape::LlmDecoder,
            StageBuildPlan {
                block_kind: OpenAsrBlockKind::LlmDecoderLayer,
                tensor_name_scope: "blk",
                family_layer_count: llm_layer_count,
            },
            &layer_resolver,
        )
        .map_err(
            |error| Qwen3AsrGgmlExecutorError::RuntimeContractViolation {
                reason: format!("qwen3-asr decoder block-stack descriptor mismatch: {error:?}"),
            },
        )?;
        Ok(())
    }

    pub(crate) fn evict_prepared_runtime_content_id(&self, id: &str) {
        self.owners.evict(id);
    }
}

fn build_prepared_runtime(
    preflight: &GgufRuntimeSourcePreflight,
    backend: GgmlCpuGraphBackend,
) -> Result<Qwen3AsrPreparedRuntime, Qwen3AsrGgmlExecutorError> {
    build_qwen_prepared_runtime(preflight, backend).map_err(map_prepared_runtime_error)
}

fn qwen3_generated_token_budget(
    sample_count: usize,
    sample_rate_hz: u32,
    prompt_tokens: usize,
    metadata: Qwen3AsrExecutionMetadata,
) -> Result<usize, Qwen3AsrGgmlExecutorError> {
    let sample_rate = usize::try_from(sample_rate_hz).map_err(|_| {
        Qwen3AsrGgmlExecutorError::DecodeBudgetUnavailable {
            reason: format!("sample_rate_hz={sample_rate_hz} does not fit usize"),
        }
    })?;
    qwen3_budget_for_shape(
        sample_count,
        sample_rate,
        prompt_tokens,
        metadata.llm_max_positions,
    )
    .map_err(|error| Qwen3AsrGgmlExecutorError::DecodeBudgetUnavailable {
        reason: error.to_string(),
    })
}

fn audio_duration_seconds(prepared_audio: &GgmlAsrPreparedAudioView) -> f32 {
    prepared_audio.samples_f32.len() as f32 / prepared_audio.sample_rate_hz.max(1) as f32
}

fn map_decode_prompt_error(error: Qwen3AsrDecodePromptError) -> Qwen3AsrGgmlExecutorError {
    Qwen3AsrGgmlExecutorError::DecodePromptConstructionFailed {
        reason: error.to_string(),
    }
}

fn map_mel_frontend_error(error: Qwen3AsrMelFrontendError) -> Qwen3AsrGgmlExecutorError {
    Qwen3AsrGgmlExecutorError::MelFrontendFailed {
        reason: error.to_string(),
    }
}

fn map_audio_encoder_error(error: Qwen3AsrAudioEncoderError) -> Qwen3AsrGgmlExecutorError {
    Qwen3AsrGgmlExecutorError::AudioEncoderFailed {
        reason: error.to_string(),
    }
}

fn map_prepared_runtime_error(error: Qwen3AsrPreparedRuntimeError) -> Qwen3AsrGgmlExecutorError {
    match error {
        Qwen3AsrPreparedRuntimeError::MappingAdmissionFailed { reason } => owner_error(reason),
        Qwen3AsrPreparedRuntimeError::RuntimeContractViolation { reason } => {
            Qwen3AsrGgmlExecutorError::RuntimeContractViolation { reason }
        }
        Qwen3AsrPreparedRuntimeError::RuntimeMetadataReadFailed { reason } => {
            Qwen3AsrGgmlExecutorError::RuntimeMetadataReadFailed { reason }
        }
        Qwen3AsrPreparedRuntimeError::MelFrontendFailed { reason } => {
            Qwen3AsrGgmlExecutorError::MelFrontendFailed { reason }
        }
        Qwen3AsrPreparedRuntimeError::AudioEncoderFailed { reason } => {
            Qwen3AsrGgmlExecutorError::AudioEncoderFailed { reason }
        }
        Qwen3AsrPreparedRuntimeError::TokenEmbeddingPrefillFailed { reason } => {
            Qwen3AsrGgmlExecutorError::TokenEmbeddingPrefillFailed { reason }
        }
        Qwen3AsrPreparedRuntimeError::LlmLogitsHeadFailed { reason } => {
            Qwen3AsrGgmlExecutorError::LlmLogitsHeadFailed { reason }
        }
        Qwen3AsrPreparedRuntimeError::LlmTransformerDecodeStepFailed { reason } => {
            Qwen3AsrGgmlExecutorError::LlmTransformerDecodeStepFailed { reason }
        }
    }
}

/// Resolves a qwen block-stack stage's `layer_count_hparam` to the count parsed
/// from the GGUF hparams (NOT `layers.len()` — see the [`LayerCountResolver`]
/// honesty contract), so `validate_stage_against_descriptor` can cross-check the
/// materialized layer count against the descriptor's declared key. Carries both
/// stages' counts so one resolver serves the audio-encoder and LLM-decoder gates.
struct Qwen3AsrLayerCountResolver {
    audio_layers: usize,
    llm_layers: usize,
}

impl LayerCountResolver for Qwen3AsrLayerCountResolver {
    fn resolve_layer_count(&self, hparam_key: &'static str) -> Option<usize> {
        match hparam_key {
            QWEN3_AUDIO_LAYERS_KEY => Some(self.audio_layers),
            QWEN3_LLM_LAYERS_KEY => Some(self.llm_layers),
            _ => None,
        }
    }
}

/// Whether this request may take the fused device-side top-1 (hint-only) lane.
///
/// Hint-only steps report `probability: 0.0` and never materialize a host
/// logit row, so they are only taken when nothing about the request consumes
/// that row:
///
/// - USER-REQUESTED `word_timestamps` feeds `generated_probabilities` into
///   the emitted per-word confidences, so a zeroed probability would change
///   the output. The CLI transcribe path, however, force-enables
///   `word_timestamps` for EVERY non-whisper family purely to obtain word
///   anchors for cue segmentation / diarization turn-splitting and then
///   strips the words from the result (`word_timestamps_forced_for_diarization`
///   marks exactly that case). Word anchor TIMES are index-positional
///   (`seq2seq_word_timestamps_from_generated_tokens` never reads
///   probabilities for timing) and the cue splitter emits `confidence: None`,
///   so on the forced-and-stripped lane the probabilities are invisible to
///   the output and the fused lane stays byte-identical.
/// - A phrase-bias request makes the shared driver require the full row to
///   apply biases (a hint-only step would fail closed on `EmptyStepLogits`).
///
/// Both gates are decided per request; the fused head stays resident in the
/// whole-decoder arena either way so a cached decoder serves both kinds of
/// request.
fn qwen_fused_top1_hint_allowed(
    word_timestamps: bool,
    word_timestamps_forced_for_diarization: bool,
    has_phrase_bias: bool,
) -> bool {
    (!word_timestamps || word_timestamps_forced_for_diarization) && !has_phrase_bias
}

impl GgmlAsrViewExecutor for Qwen3AsrGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        Qwen3AsrGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        QWEN3_EXECUTOR_ID
    }

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_qwen3_decoder_state,
                super::capacity::QWEN3_DECODER_STATE_STREAMS,
            ),
        )
    }

    fn plan_offline_decoder_state(
        &self,
        selected_family: &crate::GgmlFamilyAdapterDescriptor,
        input: &crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput<'_>,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderState, GgmlAsrExecutionError> {
        // Both planners consume the same explicit shape, options and envelope.
        self.replan_streaming_decoder_state(selected_family, input)
    }

    fn replan_streaming_decoder_state(
        &self,
        selected_family: &crate::GgmlFamilyAdapterDescriptor,
        input: &crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput<'_>,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderState, GgmlAsrExecutionError> {
        if let Some(model) = self.owners.ready_model(input.preflight, input.backend) {
            let plan =
                super::capacity::plan_qwen3_decoder_state_with_prepared_runtime(input, &model)?;
            return Ok(
                crate::models::ggml_asr_executor::GgmlAsrDecoderState::planned(
                    plan,
                    input.envelope,
                ),
            );
        }
        self.decoder_state_contract(selected_family)?
            .plan(input)
            .map_err(Into::into)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request)
            .map_err(|error| GgmlAsrExecutionError::ExecutorFailed {
                executor_id: QWEN3_EXECUTOR_ID,
                adapter_id: request.selected_family.adapter_id,
                reason: error.to_string(),
            })
    }

    fn unload_idle_state(&self) {
        self.owners.clear();
    }
}

impl GgmlAsrStreamingExecutor for Qwen3AsrGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        QWEN3_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            QWEN3_STREAMING_EXECUTOR_ID,
            QWEN3_ASR_GGML_ADAPTER_ID,
            "qwen3-asr",
            request,
            STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ,
            Qwen3AsrGgmlExecutor::execute_view,
        )
    }

    fn unload_idle_state(&self) {
        GgmlAsrViewExecutor::unload_idle_state(self);
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, path::PathBuf};

    use super::super::runtime_contract::QWEN3_LLM_VOCAB_SIZE_KEY;
    use super::super::tensor_names::{
        AUDIO_CONV_OUT_BIAS, AUDIO_CONV_OUT_WEIGHT, AUDIO_CONV1_BIAS, AUDIO_CONV1_WEIGHT,
        AUDIO_CONV2_BIAS, AUDIO_CONV2_WEIGHT, AUDIO_CONV3_BIAS, AUDIO_CONV3_WEIGHT,
        AUDIO_LN_POST_BIAS, AUDIO_LN_POST_WEIGHT, AUDIO_MEL_FILTERS, AUDIO_MEL_WINDOW,
        AUDIO_PROJ1_BIAS, AUDIO_PROJ1_WEIGHT, AUDIO_PROJ2_BIAS, AUDIO_PROJ2_WEIGHT,
        OUTPUT_NORM_WEIGHT, OUTPUT_WEIGHT, TOKEN_EMBD_WEIGHT, audio_layer_tensor_names,
        llm_layer_tensor_names,
    };

    use crate::arch::builtin_adapter_descriptor;
    use crate::testing::{
        TinyGgufFixtureSpec, with_forced_cpu_backend_for_test, write_tiny_gguf_runtime_source,
    };
    use crate::{
        GgmlAsrBackendPreference, GgmlAsrExecutionOptions, GgmlAsrExecutionViewRequest,
        GgmlAsrPreparedAudioView,
    };

    use super::*;

    fn qwen_metadata_with_llm_layers(llm_layers: usize) -> BTreeMap<String, String> {
        let mut metadata = BTreeMap::new();
        metadata.insert("general.architecture".to_string(), "qwen3-asr".to_string());
        metadata.insert("qwen3-asr.sample_rate".to_string(), "16000".to_string());
        metadata.insert("qwen3-asr.n_mels".to_string(), "8".to_string());
        metadata.insert("qwen3-asr.n_fft".to_string(), "400".to_string());
        metadata.insert("qwen3-asr.win_length".to_string(), "400".to_string());
        metadata.insert("qwen3-asr.hop_length".to_string(), "160".to_string());
        metadata.insert("qwen3-asr.audio.n_layers".to_string(), "2".to_string());
        metadata.insert("qwen3-asr.audio.d_model".to_string(), "16".to_string());
        metadata.insert("qwen3-asr.audio.n_heads".to_string(), "2".to_string());
        metadata.insert("qwen3-asr.llm.d_model".to_string(), "16".to_string());
        metadata.insert("qwen3-asr.llm.n_heads".to_string(), "2".to_string());
        metadata.insert("qwen3-asr.llm.n_kv_heads".to_string(), "2".to_string());
        metadata.insert("qwen3-asr.llm.head_dim".to_string(), "8".to_string());
        metadata.insert("qwen3-asr.llm.n_layers".to_string(), llm_layers.to_string());
        metadata.insert("qwen3-asr.llm.vocab_size".to_string(), "32".to_string());
        metadata.insert("qwen3-asr.llm.max_pos".to_string(), "256".to_string());
        metadata.insert(
            "qwen3-asr.audio_start_token_id".to_string(),
            "2".to_string(),
        );
        metadata.insert("qwen3-asr.audio_end_token_id".to_string(), "3".to_string());
        metadata.insert("qwen3-asr.audio_pad_token_id".to_string(), "4".to_string());
        metadata.insert("qwen3-asr.eos_token_id".to_string(), "0".to_string());
        metadata.insert("qwen3-asr.pad_token_id".to_string(), "6".to_string());
        metadata
    }

    fn qwen_metadata() -> BTreeMap<String, String> {
        qwen_metadata_with_llm_layers(2)
    }

    /// The fused hint-only lane must never serve a request that consumes the
    /// host logit row: USER-REQUESTED word timestamps feed per-token
    /// probabilities into the emitted word confidences, and phrase bias needs
    /// the full row for the driver to apply biases (a hint-only step would
    /// fail closed). Word timestamps that were only force-enabled for cue
    /// segmentation / diarization anchors (and are stripped from the result)
    /// never surface a probability, so that lane stays fused-eligible --
    /// otherwise the standard CLI transcribe path (which always forces them
    /// for non-whisper families) would never take the fused lane at all.
    #[test]
    fn fused_top1_hint_gate_rejects_row_consuming_requests() {
        // Plain request: fused allowed.
        assert!(qwen_fused_top1_hint_allowed(false, false, false));
        // Forced-and-stripped word anchors (the standard CLI transcribe
        // shape): probabilities are invisible, fused stays allowed.
        assert!(qwen_fused_top1_hint_allowed(true, true, false));
        // User-requested word timestamps: confidences are emitted, host row
        // required.
        assert!(!qwen_fused_top1_hint_allowed(true, false, false));
        // Phrase bias always requires the host row.
        assert!(!qwen_fused_top1_hint_allowed(false, false, true));
        assert!(!qwen_fused_top1_hint_allowed(true, true, true));
    }

    fn add_audio_layer_shapes(spec: TinyGgufFixtureSpec, layer_idx: usize) -> TinyGgufFixtureSpec {
        let names = audio_layer_tensor_names(layer_idx);
        spec.with_tensor_shape(names.attn_norm_weight, [16_u64])
            .with_tensor_shape(names.attn_norm_bias, [16_u64])
            .with_tensor_shape(names.attn_q_weight, [16_u64, 16_u64])
            .with_tensor_shape(names.attn_q_bias, [16_u64])
            .with_tensor_shape(names.attn_k_weight, [16_u64, 16_u64])
            .with_tensor_shape(names.attn_k_bias, [16_u64])
            .with_tensor_shape(names.attn_v_weight, [16_u64, 16_u64])
            .with_tensor_shape(names.attn_v_bias, [16_u64])
            .with_tensor_shape(names.attn_out_weight, [16_u64, 16_u64])
            .with_tensor_shape(names.attn_out_bias, [16_u64])
            .with_tensor_shape(names.ffn_norm_weight, [16_u64])
            .with_tensor_shape(names.ffn_norm_bias, [16_u64])
            .with_tensor_shape(names.ffn_up_weight, [16_u64, 32_u64])
            .with_tensor_shape(names.ffn_up_bias, [32_u64])
            .with_tensor_shape(names.ffn_down_weight, [32_u64, 16_u64])
            .with_tensor_shape(names.ffn_down_bias, [16_u64])
    }

    fn add_llm_layer_shapes(spec: TinyGgufFixtureSpec, layer_idx: usize) -> TinyGgufFixtureSpec {
        let names = llm_layer_tensor_names(layer_idx);
        spec.with_tensor_shape(names.attn_norm_weight, [16_u64])
            .with_tensor_shape(names.attn_q_weight, [16_u64, 16_u64])
            .with_tensor_shape(names.attn_k_weight, [16_u64, 16_u64])
            .with_tensor_shape(names.attn_v_weight, [16_u64, 16_u64])
            .with_tensor_shape(names.attn_output_weight, [16_u64, 16_u64])
            .with_tensor_shape(names.attn_q_norm_weight, [8_u64])
            .with_tensor_shape(names.attn_k_norm_weight, [8_u64])
            .with_tensor_shape(names.ffn_norm_weight, [16_u64])
            // ggml [in, out]: gate/up = [d_model, ffn_dim], down = [ffn_dim, d_model]
            .with_tensor_shape(names.ffn_gate_weight, [16_u64, 32_u64])
            .with_tensor_shape(names.ffn_up_weight, [16_u64, 32_u64])
            .with_tensor_shape(names.ffn_down_weight, [32_u64, 16_u64])
    }

    fn qwen_tensor_ready_fixture_spec_with_llm_layers(llm_layers: usize) -> TinyGgufFixtureSpec {
        let mut spec = TinyGgufFixtureSpec::new(qwen_metadata_with_llm_layers(llm_layers))
            .with_tensor_shape(AUDIO_MEL_FILTERS, [8_u64, 201_u64])
            .with_tensor_shape(AUDIO_MEL_WINDOW, [400_u64])
            .with_tensor_shape(AUDIO_CONV1_WEIGHT, [3_u64, 3_u64, 1_u64, 4_u64])
            .with_tensor_shape(AUDIO_CONV1_BIAS, [4_u64])
            .with_tensor_shape(AUDIO_CONV2_WEIGHT, [3_u64, 3_u64, 4_u64, 4_u64])
            .with_tensor_shape(AUDIO_CONV2_BIAS, [4_u64])
            .with_tensor_shape(AUDIO_CONV3_WEIGHT, [3_u64, 3_u64, 4_u64, 4_u64])
            .with_tensor_shape(AUDIO_CONV3_BIAS, [4_u64])
            .with_tensor_shape(AUDIO_CONV_OUT_WEIGHT, [4_u64, 16_u64])
            .with_tensor_shape(AUDIO_CONV_OUT_BIAS, [16_u64])
            .with_tensor_shape(AUDIO_LN_POST_WEIGHT, [16_u64])
            .with_tensor_shape(AUDIO_LN_POST_BIAS, [16_u64])
            .with_tensor_shape(AUDIO_PROJ1_WEIGHT, [16_u64, 16_u64])
            .with_tensor_shape(AUDIO_PROJ1_BIAS, [16_u64])
            .with_tensor_shape(AUDIO_PROJ2_WEIGHT, [16_u64, 16_u64])
            .with_tensor_shape(AUDIO_PROJ2_BIAS, [16_u64])
            .with_tensor_shape(TOKEN_EMBD_WEIGHT, [16_u64, 32_u64])
            .with_tensor_shape(OUTPUT_WEIGHT, [16_u64, 32_u64])
            .with_tensor_shape(OUTPUT_NORM_WEIGHT, [16_u64]);
        for layer_idx in 0..2 {
            spec = add_audio_layer_shapes(spec, layer_idx);
        }
        for layer_idx in 0..llm_layers {
            spec = add_llm_layer_shapes(spec, layer_idx);
        }
        spec
    }

    fn qwen_tensor_ready_fixture_spec() -> TinyGgufFixtureSpec {
        qwen_tensor_ready_fixture_spec_with_llm_layers(2)
    }

    fn qwen_request(runtime_source_path: PathBuf) -> GgmlAsrExecutionViewRequest<'static> {
        let runtime_source_preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index(
                &runtime_source_path,
            )
            .expect("qwen runtime fixture must pass preflight");
        qwen_request_from_preflight(runtime_source_preflight)
    }

    fn qwen_request_from_preflight(
        runtime_source_preflight: crate::GgufRuntimeSourcePreflight,
    ) -> GgmlAsrExecutionViewRequest<'static> {
        GgmlAsrExecutionViewRequest {
            execution_services:
                crate::models::native_execution_services::test_native_execution_services(),
            decoder_state: crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
            verified_pack: crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                runtime_source_preflight,
                crate::arch::QWEN3_ASR_GGML_ARCHITECTURE_ID,
            ),
            selected_family: builtin_adapter_descriptor(
                crate::arch::QWEN3_ASR_GGML_ARCHITECTURE_ID,
            ),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(vec![0.0; 160]),
            request_options: GgmlAsrExecutionOptions::default(),
            backend_preference: GgmlAsrBackendPreference::CpuOnly,
            resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
                (GgmlAsrBackendPreference::CpuOnly).request_backend_override(),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            ),
            execution_context: std::sync::Arc::new(crate::RequestExecutionContext::uncancellable(
                "test fixture",
            )),
        }
    }

    fn plan_qwen_request_decoder_state(request: &mut GgmlAsrExecutionViewRequest<'_>) {
        let preflight = request.runtime_source_preflight();
        // The shared view intentionally borrows PCM, while the common offline
        // planning helper accepts the public owned DTO. This copy is test-only
        // and keeps the production execute_view path zero-copy.
        let prepared_audio = crate::models::ggml_asr_executor::GgmlAsrPreparedAudio {
            sample_rate_hz: request.prepared_audio.sample_rate_hz,
            channels: request.prepared_audio.channels,
            samples_f32: request.prepared_audio.samples_f32.to_vec(),
        };
        let planning_input = crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput::for_offline_request(
            preflight,
            &prepared_audio,
            &request.request_options,
            request.resolved_runtime.backend(),
        )
        .expect("build qwen decoder-state planning input");
        let plan = super::super::capacity::plan_qwen3_decoder_state(&planning_input)
            .expect("plan qwen decoder state");
        request.decoder_state =
            crate::models::ggml_asr_executor::GgmlAsrDecoderState::planned_for_test(
                plan,
                planning_input.envelope,
            );
    }

    fn exactly_addressable_preference(provider: ExecutionProvider) -> RequestBackendPreference {
        RequestBackendPreference::Exact(crate::device::execution_route::ResolvedExecutionRoute {
            provider,
            stable_id: format!("{}0", provider.as_str()),
            registry_ordinal: 0,
            kind: crate::device::execution_route::RouteDeviceKind::Accelerated,
            addressability:
                crate::device::execution_route::DeviceAddressability::ExactlyAddressable {
                    physical_key: crate::device::execution_route::PhysicalResourceKey::new(
                        "0000:01:00.0",
                    )
                    .expect("physical key"),
                },
        })
    }

    #[test]
    fn split_loaded_qkv_stays_disabled_until_exact_gpu_reuse_is_proven() {
        for provider in [ExecutionProvider::Cuda, ExecutionProvider::Vulkan] {
            let preference = exactly_addressable_preference(provider);
            let resolved = ResolvedFamilyRuntimeInput::resolve(
                Some(preference.clone()),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            );
            assert_eq!(
                resolved.reuse_mode(),
                crate::ggml_runtime::GgmlDecodeReuseMode::FreshGraph
            );
            let enabled = qwen_unified_runtime_owner_enabled(
                resolved,
                true,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
            );
            assert!(!enabled);
            assert_eq!(
                qwen_qkv_execution_mode(enabled, GgmlNativeGqaCapability::Validated),
                QwenQkvExecutionMode::FusedArena
            );
            assert_eq!(
                qwen_qkv_execution_mode(true, GgmlNativeGqaCapability::Validated),
                QwenQkvExecutionMode::SplitLoaded
            );
            assert_eq!(
                qwen_qkv_execution_mode(true, GgmlNativeGqaCapability::Unsupported),
                QwenQkvExecutionMode::FusedArena
            );
        }

        for provider in [
            ExecutionProvider::Cpu,
            ExecutionProvider::Metal,
            ExecutionProvider::Hip,
            ExecutionProvider::Accelerator,
            ExecutionProvider::Unknown,
        ] {
            let preference = exactly_addressable_preference(provider);
            let resolved = ResolvedFamilyRuntimeInput::resolve(
                Some(preference.clone()),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            );
            assert!(!qwen_unified_runtime_owner_enabled(
                resolved,
                true,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
            ));
        }
        assert_eq!(
            qwen_qkv_execution_mode(false, GgmlNativeGqaCapability::Validated),
            QwenQkvExecutionMode::FusedArena
        );
    }

    #[test]
    fn cpu_prefill_width_keeps_rumble_wide_and_qwen_default() {
        let qwen = parse_qwen3_execution_metadata(&qwen_metadata()).expect("qwen metadata");
        assert_eq!(qwen_cpu_prefill_width(&qwen).get(), 32);

        let mut rumble_raw = qwen_metadata();
        rumble_raw.insert(
            "qwen3-asr.audio_start_token_id".to_string(),
            crate::models::qwen::rumble::AUDIO_START.to_string(),
        );
        let rumble = parse_qwen3_execution_metadata(&rumble_raw).expect("rumble metadata");
        assert_eq!(
            rumble.audio_start_token_id,
            crate::models::qwen::rumble::AUDIO_START
        );
        assert_eq!(qwen_cpu_prefill_width(&rumble).get(), 128);
    }

    #[test]
    fn decode_token_budget_scales_with_audio_and_context() {
        let metadata = parse_qwen3_execution_metadata(&qwen_metadata()).expect("metadata");
        let short_audio = GgmlAsrPreparedAudioView::mono_16khz(vec![0.0; 16_000]);
        let long_audio = GgmlAsrPreparedAudioView::mono_16khz(vec![0.0; 240_000]);

        let short_budget = qwen3_generated_token_budget(
            short_audio.samples_f32.len(),
            short_audio.sample_rate_hz,
            32,
            metadata,
        )
        .expect("short budget");
        let long_budget = qwen3_generated_token_budget(
            long_audio.samples_f32.len(),
            long_audio.sample_rate_hz,
            32,
            metadata,
        )
        .expect("long budget");
        let context_limited = qwen3_generated_token_budget(
            long_audio.samples_f32.len(),
            long_audio.sample_rate_hz,
            240,
            metadata,
        )
        .expect("limited budget");

        assert_eq!(short_budget, QWEN3_DECODE_MIN_GENERATED_TOKENS);
        assert!(long_budget > short_budget);
        assert_eq!(context_limited, 16);
    }

    #[test]
    fn decode_token_budget_rejects_full_prompt_context() {
        let metadata = parse_qwen3_execution_metadata(&qwen_metadata()).expect("metadata");
        let audio = GgmlAsrPreparedAudioView::mono_16khz(vec![0.0; 16_000]);

        let error = qwen3_generated_token_budget(
            audio.samples_f32.len(),
            audio.sample_rate_hz,
            metadata.llm_max_positions,
            metadata,
        )
        .expect_err("full context should fail");

        assert!(error.to_string().contains("exhausts llm_max_positions"));
    }

    #[test]
    fn qwen_executor_rejects_non_qwen_adapter() {
        let mut request = qwen_request_from_preflight(
            crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight(),
        );
        request.selected_family =
            builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);
        let executor = Qwen3AsrGgmlExecutor::default();
        let error = executor
            .execute_view(&request)
            .expect_err("wrong adapter must fail");
        match error {
            GgmlAsrExecutionError::ExecutorFailed { reason, .. } => {
                assert!(reason.contains("requires adapter"), "{reason}");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn qwen_executor_fails_closed_when_required_metadata_missing() {
        let mut metadata = qwen_metadata();
        metadata.remove(QWEN3_LLM_VOCAB_SIZE_KEY);
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime_path = temp.path().join("qwen3-asr-missing-metadata.gguf");
        let fixture_spec = TinyGgufFixtureSpec::new(metadata);
        write_tiny_gguf_runtime_source(&runtime_path, &fixture_spec).expect("write gguf fixture");
        let request = qwen_request(runtime_path);
        let executor = Qwen3AsrGgmlExecutor::default();
        let error = executor
            .execute_view(&request)
            .expect_err("missing metadata must fail");
        match error {
            GgmlAsrExecutionError::ExecutorFailed { reason, .. } => {
                assert!(reason.contains(QWEN3_LLM_VOCAB_SIZE_KEY), "{reason}");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn qwen_executor_fails_closed_when_required_tensor_missing() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime_path = temp.path().join("qwen3-asr-0.6b-q4_k.gguf");
        let fixture_spec = qwen_tensor_ready_fixture_spec().without_tensor(OUTPUT_NORM_WEIGHT);
        write_tiny_gguf_runtime_source(&runtime_path, &fixture_spec).expect("write gguf fixture");
        let request = qwen_request(runtime_path);

        let executor = Qwen3AsrGgmlExecutor::default();
        let error = executor
            .execute_view(&request)
            .expect_err("missing required tensor must fail");
        match error {
            GgmlAsrExecutionError::ExecutorFailed { reason, .. } => {
                assert!(reason.contains("missing"), "{reason}");
                assert!(reason.contains(OUTPUT_NORM_WEIGHT), "{reason}");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    fn assert_qwen_executor_runs(runtime_path: PathBuf) {
        let mut request = qwen_request(runtime_path);
        plan_qwen_request_decoder_state(&mut request);
        let executor = Qwen3AsrGgmlExecutor::default();
        with_forced_cpu_backend_for_test(|| {
            let result = crate::models::native_execution_services::with_test_cpu_candidate(
                &request.execution_services,
                &request.verified_pack,
                || executor.execute_view(&request),
            );
            match result {
                Ok(_) => {}
                Err(GgmlAsrExecutionError::ExecutorFailed { reason, .. })
                    if reason.contains("reached max_generated_tokens") => {}
                Err(error) => panic!("qwen executor should reach decode boundary, got {error:?}"),
            }
        });
    }

    #[test]
    fn qwen_executor_runs_full_stack_with_base_fixture() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime_path = temp.path().join("qwen3-asr-0.6b-q4_k.gguf");
        let fixture_spec = qwen_tensor_ready_fixture_spec();
        write_tiny_gguf_runtime_source(&runtime_path, &fixture_spec).expect("write gguf fixture");
        assert_qwen_executor_runs(runtime_path);
    }

    #[test]
    fn prepared_model_charges_unrelated_metadata() {
        use crate::models::prepared_runtime_cache::SystemMemoryMaterialization;

        let temp = tempfile::tempdir().unwrap();
        let retained = |extra: usize| {
            let path = temp.path().join(format!("metadata-{extra}.gguf"));
            let spec =
                qwen_tensor_ready_fixture_spec().with_metadata("fixture.unused", "x".repeat(extra));
            write_tiny_gguf_runtime_source(&path, &spec).unwrap();
            let request = qwen_request(path);
            build_prepared_runtime(request.runtime_source_preflight(), GgmlCpuGraphBackend::Cpu)
                .unwrap()
                .retained_system_memory_bytes()
                .unwrap()
        };
        assert!(retained(256 * 1024) >= retained(1) + 256 * 1024 - 1);
    }

    #[test]
    fn qwen_prepared_runtime_materializes_frontend_with_optional_tokenizer() {
        use super::super::prepared_runtime::build_qwen_prepared_runtime;
        use crate::models::prepared_runtime_cache::{
            HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
        };
        let temp = tempfile::tempdir().expect("tempdir");
        for with_tokenizer in [false, true] {
            let path = temp.path().join(format!("qwen-{with_tokenizer}.gguf"));
            let mut spec = qwen_tensor_ready_fixture_spec();
            if with_tokenizer {
                spec = spec
                    .with_metadata("tokenizer.ggml.model", "gpt2")
                    .with_string_array_metadata(
                        "tokenizer.ggml.tokens",
                        (0..32).map(|id| format!("token{id}")),
                    )
                    .with_string_array_metadata("tokenizer.ggml.merges", ["h e"]);
            }
            write_tiny_gguf_runtime_source(&path, &spec).expect("write qwen fixture");
            let preflight =
                crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&path)
                    .expect("qwen preflight");
            let backend = GgmlCpuGraphBackend::Cpu;
            let runtime =
                build_qwen_prepared_runtime(&preflight, backend).expect("prepared runtime");
            assert_eq!(runtime.tokenizer.is_some(), with_tokenizer);
            if let Some(tokenizer) = &runtime.tokenizer {
                assert_eq!(tokenizer.audio_prompt_token_triplet(), (2, 3, 4));
            }
            assert_eq!(runtime.mel_frontend_plan.n_mels, 8);
            assert_eq!(runtime.mel_frontend_plan.n_fft, 400);
            assert_eq!(runtime.decoder_plan.layer_count(), 2);

            let context = PreparedRuntimeQuoteContext {
                metadata: preflight.metadata(),
                tensor_index: preflight.tensor_index(),
                backend,
            };
            let content_id = preflight.runtime_source().content_id();
            assert_ne!(
                QWEN3_ASR_GGML_ARCHITECTURE_ID,
                crate::arch::hparams::QWEN3_ARCHITECTURE_VALUE
            );
            let quote = Qwen3AsrPreparedRuntime::system_memory_quote(context, content_id)
                .expect("qwen quote with registered architecture");
            let retained = runtime
                .retained_system_memory_bytes()
                .expect("actual retained bytes");
            assert!(
                retained > 0 && retained <= quote.retained_bytes,
                "{retained} vs {quote:?}"
            );
        }
    }

    #[test]
    fn builtin_qwen_offline_dispatch_reuses_and_releases_direct_packs() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime_path = temp.path().join("qwen3-asr-0.6b-q4_k.gguf");
        let fixture_spec = qwen_tensor_ready_fixture_spec();
        write_tiny_gguf_runtime_source(&runtime_path, &fixture_spec).expect("write gguf fixture");

        let mut request = qwen_request(runtime_path);
        plan_qwen_request_decoder_state(&mut request);
        let services = &request.execution_services;
        let dispatch = services.offline_dispatch();
        let preflight = request.runtime_source_preflight();
        let input = crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput::for_offline_view_request(
            preflight,
            &request.prepared_audio,
            &request.request_options,
            request.resolved_runtime.backend(),
        )
        .expect("offline planning input");
        let assert_planning = |warm: bool| {
            let builds = &super::super::capacity::PLANNING_TOKENIZER_BUILDS;
            let before = builds.get();
            assert_eq!(
                dispatch
                    .plan_offline_decoder_state(&request.selected_family, &input)
                    .unwrap(),
                request.decoder_state,
            );
            assert_eq!(builds.get() - before, usize::from(!warm));
        };
        let execute = || match crate::models::native_execution_services::with_test_cpu_candidate(
            services,
            &request.verified_pack,
            || dispatch.execute_view(&request),
        ) {
            Ok(_) => {}
            Err(GgmlAsrExecutionError::ExecutorFailed { reason, .. })
                if reason.contains("reached max_generated_tokens") => {}
            Err(error) => {
                panic!("qwen cached runtime path should reach decode boundary, got {error:?}")
            }
        };

        let usage = || {
            services
                .memory_broker()
                .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
        };
        with_forced_cpu_backend_for_test(|| {
            let before = usage();
            assert_planning(false);
            execute();
            let retained = usage();
            assert!(retained.committed_bytes > before.committed_bytes);
            assert_planning(false);
            services.evict_prepared_runtime_content_id("unrelated-content");
            assert_eq!(usage(), retained);
            execute();
            assert_eq!(usage(), retained);
            services.evict_prepared_runtime_content_id(preflight.runtime_source().content_id());
            assert_eq!(usage(), before);
            assert_planning(false);
            execute();
            assert_eq!(usage(), retained);
            // Only unload this dispatch, so the streaming map cannot mask a
            // missing unload call to the shared Qwen executor.
            dispatch.unload_all();
            assert_eq!(usage(), before);
            assert_planning(false);
        });
    }

    #[test]
    fn installed_qwen_reuses_the_admitted_model_for_planning_and_releases_it_on_eviction() {
        use crate::device::execution_memory::MemoryDomainKey;
        use crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput;
        use crate::models::native_execution_services::session::is_sealed_store_source;
        use crate::models::native_execution_services::with_test_cpu_candidate;

        // Keep the sealed store local to this test process.
        const CHILD: &str = "OPENASR_TEST_QWEN_MODEL_STORE";
        if std::env::var_os(CHILD).is_none() {
            let home = tempfile::tempdir().unwrap();
            assert!(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        std::thread::current().name().unwrap(),
                        "--nocapture"
                    ])
                    .env("OPENASR_HOME", home.path())
                    .env_remove("OPENASR_MODELS_DIR")
                    .env(CHILD, "1")
                    .status()
                    .unwrap()
                    .success()
            );
            return;
        }

        let tmp = tempfile::tempdir().unwrap();
        let loose = tmp.path().join("qwen.oasr");
        write_tiny_gguf_runtime_source(&loose, &qwen_tensor_ready_fixture_spec()).unwrap();
        let loose_request = qwen_request(loose.clone());
        let id = loose_request.verified_pack.content_id();
        let root = crate::content_store::default_models_root().unwrap();
        let path =
            crate::content_store::object_path(&root, id.strip_prefix("sha256:").unwrap()).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::copy(&loose, &path).unwrap();
        crate::content_store::seal_object(&path).unwrap();
        let mut request = qwen_request(path);
        plan_qwen_request_decoder_state(&mut request);
        let proof = request.runtime_source_preflight();
        let backend = request.resolved_runtime.backend();
        assert!(is_sealed_store_source(proof.runtime_source()));

        let executor = Qwen3AsrGgmlExecutor::default();
        let services = &request.execution_services;
        let usage = || {
            services
                .memory_broker()
                .usage(&MemoryDomainKey::SystemMemory)
        };
        let before = usage();
        let ready = || executor.owners.ready_model(proof, backend);
        let planning = GgmlAsrDecoderStatePlanningInput::for_offline_view_request(
            proof,
            &request.prepared_audio,
            &request.request_options,
            backend,
        )
        .unwrap();
        let assert_plan = |cold: bool| {
            let builds = &super::super::capacity::PLANNING_TOKENIZER_BUILDS;
            let before = builds.get();
            assert_eq!(
                executor
                    .plan_offline_decoder_state(&request.selected_family, &planning)
                    .unwrap(),
                request.decoder_state
            );
            assert_eq!(builds.get() - before, usize::from(cold));
        };
        let execute = || match with_test_cpu_candidate(services, &request.verified_pack, || {
            executor.execute_view(&request)
        }) {
            Ok(_) => {}
            Err(GgmlAsrExecutionError::ExecutorFailed { reason, .. })
                if reason.contains("reached max_generated_tokens") => {}
            Err(error) => panic!("Qwen did not reach decode: {error:?}"),
        };
        with_forced_cpu_backend_for_test(|| {
            assert_plan(true);
            assert!(ready().is_none());
            assert_eq!(usage(), before);
            execute();
            let first = ready().expect("execution must publish its prepared model");
            assert!(first.committed_requested_bytes() > 0);
            let warm = usage();
            assert_plan(false);
            execute();
            assert!(Arc::ptr_eq(&first, &ready().unwrap()));
            assert_eq!(usage(), warm);
            let weak = Arc::downgrade(&first);
            drop(first);
            executor.evict_prepared_runtime_content_id(id);
            assert!(ready().is_none());
            assert!(weak.upgrade().is_none());
            assert_eq!(usage(), before);
            assert_plan(true);
            assert!(ready().is_none());
        });
    }

    #[test]
    fn qwen_prepared_runtime_builder_accepts_deeper_layer_fixtures() {
        for llm_layers in 3..=9 {
            let temp = tempfile::tempdir().expect("tempdir");
            let runtime_path = temp
                .path()
                .join(format!("qwen3-asr-0.6b-q4_k-layer{llm_layers}.gguf"));
            let fixture_spec = qwen_tensor_ready_fixture_spec_with_llm_layers(llm_layers);
            write_tiny_gguf_runtime_source(&runtime_path, &fixture_spec)
                .expect("write gguf fixture");
            let request = qwen_request(runtime_path);
            let preflight = request.runtime_source_preflight();
            build_prepared_runtime(preflight, GgmlCpuGraphBackend::Cpu)
                .expect("prepared runtime should build");
        }
    }

    #[test]
    fn qwen_prepared_runtime_drops_zero_copy_audio_projection_payloads() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime_path = temp.path().join("qwen3-asr-0.6b-q4_k.gguf");
        let fixture_spec = qwen_tensor_ready_fixture_spec();
        write_tiny_gguf_runtime_source(&runtime_path, &fixture_spec).expect("write gguf fixture");
        let request = qwen_request(runtime_path);
        let preflight = request.runtime_source_preflight();
        let prepared = build_prepared_runtime(preflight, GgmlCpuGraphBackend::Cpu)
            .expect("prepared runtime should build");
        assert!(
            prepared
                .audio_encoder_weights
                .zero_copy_audio_projection_payloads_dropped_for_test()
        );
    }

    #[test]
    fn qwen_executor_rejects_non_empty_prompt_option_until_tokenization_lands() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime_path = temp.path().join("qwen3-asr-0.6b-q4_k.gguf");
        let fixture_spec = qwen_tensor_ready_fixture_spec();
        write_tiny_gguf_runtime_source(&runtime_path, &fixture_spec).expect("write gguf fixture");
        let mut request = qwen_request(runtime_path);
        request.request_options.prompt = Some("test".to_string());
        let executor = Qwen3AsrGgmlExecutor::default();
        let error = crate::models::native_execution_services::with_test_cpu_candidate(
            &request.execution_services,
            &request.verified_pack,
            || executor.execute_view(&request),
        )
        .expect_err("non-empty prompt must fail closed");
        match error {
            GgmlAsrExecutionError::ExecutorFailed { reason, .. } => {
                assert!(
                    reason.contains("decode prompt construction failed"),
                    "{reason}"
                );
                assert!(reason.contains("request option 'prompt'"), "{reason}");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    #[ignore = "requires a Qwen 0.6B pack and a WAV fixture; run in isolation"]
    fn qwen_resident_cpu_file_holds_a_permit_during_decode() {
        use crate::api::backend::WorkProgressObserver;
        use crate::models::native_execution_services::session::test_active_cpu_file_sessions;
        use crate::models::native_execution_services::with_test_cpu_candidate;

        let pack = PathBuf::from(std::env::var_os("OPENASR_QWEN_TEST_PACK").expect("Qwen pack"));
        let clip = PathBuf::from(std::env::var_os("OPENASR_QWEN_TEST_WAV").expect("WAV fixture"));
        let mut request = qwen_request(pack);
        request.prepared_audio = GgmlAsrPreparedAudioView::mono_16khz(
            crate::api::audio_io::load_wav_16khz_mono_f32_v0(clip, "qwen CPU admission", "fixture")
                .expect("load WAV fixture"),
        );
        request.resolved_runtime = request.resolved_runtime.for_serial_cpu_resident_kv();
        assert_eq!(request.resolved_runtime.backend(), GgmlCpuGraphBackend::Cpu);
        assert!(qwen_decoder_graph_config(GgmlCpuGraphBackend::Cpu).use_scheduler);
        plan_qwen_request_decoder_state(&mut request);
        let observed = Arc::new(AtomicUsize::new(0));
        request.execution_context = Arc::new(
            request
                .execution_context
                .with_decode_work_progress_observer(WorkProgressObserver::new({
                    let observed = Arc::clone(&observed);
                    move |_, _| {
                        observed.fetch_max(test_active_cpu_file_sessions(), Ordering::Relaxed);
                    }
                })),
        );
        assert_eq!(test_active_cpu_file_sessions(), 0);
        let executor = Qwen3AsrGgmlExecutor::default();
        let result =
            with_test_cpu_candidate(&request.execution_services, &request.verified_pack, || {
                executor.execute_view(&request)
            })
            .expect("transcribe");
        assert!(!result.transcription.text.trim().is_empty());
        assert_eq!(
            observed.load(Ordering::Relaxed),
            1,
            "CPU file permit during decode"
        );
        assert_eq!(test_active_cpu_file_sessions(), 0);
    }

    #[test]
    #[ignore = "requires an installed Qwen pack, a WAV fixture and a compact-capable Metal device"]
    fn qwen_reuses_one_session_when_hotwords_switch_decoder_output() {
        use crate::device::execution_policy::ExecutionIntent;
        use crate::ggml_runtime::{
            AutoGpuPolicy, GgmlDecodeLogitsConsumers, GgmlDecodeOutputContract,
            GgmlDecodeOutputPlan,
        };
        use crate::models::native_execution_services::session::is_sealed_store_source;
        use crate::models::native_execution_services::{
            install_candidate_activation_pack, install_native_execution_services,
            resolve_candidate_activation_lane, run_execution_candidate_attempt,
        };

        let pack =
            PathBuf::from(std::env::var_os("OPENASR_QWEN_TEST_PACK").expect("installed pack"));
        let clip = PathBuf::from(std::env::var_os("OPENASR_QWEN_TEST_WAV").expect("WAV fixture"));
        let mut request = qwen_request(pack);
        assert!(is_sealed_store_source(
            request.runtime_source_preflight().runtime_source()
        ));
        request.prepared_audio = GgmlAsrPreparedAudioView::mono_16khz(
            crate::api::audio_io::load_wav_16khz_mono_f32_v0(clip, "qwen selector", "fixture")
                .expect("load WAV fixture"),
        );
        let services = Arc::clone(&request.execution_services);
        let _services = install_native_execution_services(&services);
        let candidate = resolve_candidate_activation_lane(
            &services,
            &request.verified_pack,
            ExecutionIntent::AcceleratedOnly,
        )
        .expect("resolve Metal candidate");
        assert_eq!(candidate.device.route.provider, ExecutionProvider::Metal);
        assert_eq!(candidate.placement, ExecutionPlacement::FullDevice);
        let _pack = install_candidate_activation_pack(request.verified_pack.clone());
        let mut run = |executor: &Qwen3AsrGgmlExecutor, hotword: bool| {
            request.request_options.phrase_bias = hotword.then(|| {
                crate::PhraseBiasConfig::from_phrases([("fellow Americans", 6.0)])
                    .expect("hotword configuration")
            });
            request.resolved_runtime = ResolvedFamilyRuntimeInput::resolve_decode(
                Some(RequestBackendPreference::Exact(
                    candidate.device.route.clone(),
                )),
                AutoGpuPolicy::AllBackends,
                GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
                GgmlDecodeLogitsConsumers::new(hotword, false, false, false),
                !hotword,
            );
            assert_eq!(
                request.resolved_runtime.output_plan(),
                if hotword {
                    GgmlDecodeOutputPlan::FullLogits
                } else {
                    GgmlDecodeOutputPlan::NativeFirstMaxToken
                }
            );
            plan_qwen_request_decoder_state(&mut request);
            let attempt = run_execution_candidate_attempt(&services, &candidate, || {
                executor.execute_view(&request)
            });
            assert!(
                attempt.candidate_failure.is_none(),
                "{:?}",
                attempt.candidate_failure
            );
            attempt.result.expect("transcribe").transcription.text
        };
        let sequence = [false, true, false];
        let cold = sequence.map(|hotword| run(&Qwen3AsrGgmlExecutor::default(), hotword));
        assert!(cold.iter().all(|text| !text.trim().is_empty()));
        let executor = Qwen3AsrGgmlExecutor::default();
        assert_eq!(sequence.map(|hotword| run(&executor, hotword)), cold);
        assert_eq!(executor.decoder_builds.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn prefill_chunk_cancel_poll_returns_typed_canceled() {
        use std::sync::Arc;

        use crate::api::backend::TranscriptionControl;
        use crate::ggml_runtime::GgmlCpuGraphError;

        let control = Arc::new(TranscriptionControl::new());
        assert!(crate::nn::causal_lm::ensure_prefill_chunk_not_canceled(&control).is_ok());
        control.request_cancel();
        assert_eq!(
            crate::nn::causal_lm::ensure_prefill_chunk_not_canceled(&control),
            Err(super::Seq2SeqGreedyDecodeError::Canceled)
        );
        // Graph-level cancel maps to the same typed family error.
        assert_eq!(
            crate::nn::causal_lm::map_graph_error(GgmlCpuGraphError::Canceled),
            super::Seq2SeqGreedyDecodeError::Canceled
        );
        // Stable marker used by dispatch_error_to_backend.
        assert!(
            super::greedy_decode_message(&super::Seq2SeqGreedyDecodeError::Canceled)
                .contains("canceled by transcription control")
        );
    }

    #[test]
    fn prefill_chunk_loop_harness_stops_between_chunks_on_cancel() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::api::backend::TranscriptionControl;

        // Lightweight stand-in for the host-cache chunk walk: each "chunk" is a
        // pure counter bump with the same cancel poll the production loop uses.
        // Cancel after the second chunk completes; the third poll must abort
        // before another chunk runs.
        let control = Arc::new(TranscriptionControl::new());
        let chunks_run = AtomicUsize::new(0);
        let token_count = 12usize;
        let chunk_size = 4usize;
        let mut position_offset = 0usize;
        let mut canceled = false;
        while position_offset < token_count {
            if let Err(error) = crate::nn::causal_lm::ensure_prefill_chunk_not_canceled(&control) {
                assert_eq!(error, super::Seq2SeqGreedyDecodeError::Canceled);
                canceled = true;
                break;
            }
            let chunk_len = (token_count - position_offset).min(chunk_size);
            let seen = chunks_run.fetch_add(1, Ordering::SeqCst) + 1;
            if seen == 2 {
                control.request_cancel();
            }
            position_offset = position_offset.saturating_add(chunk_len);
        }
        assert!(canceled, "cancel must abort the harness loop");
        assert_eq!(
            chunks_run.load(Ordering::SeqCst),
            2,
            "exactly two chunks should run before the next boundary poll aborts"
        );
        assert!(
            position_offset < token_count,
            "cancel must leave residual tokens unprocessed"
        );
    }
}
