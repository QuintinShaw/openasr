//! MiMo ASR frontend, audio tokenizer/RVQ, input-local transformer, and decode policy.

use std::sync::Arc;

use thiserror::Error;

use crate::NativeAsrSession;
use crate::api::backend::Transcription;
use crate::arch::MIMO_ASR_DECODE_POLICY_ID;
use crate::ggml_runtime::{
    GgmlCpuGraphConfig, GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput,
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
use crate::models::model_executor::{FileCpuTeam, ModelExecutor, ModelStages};
use crate::models::native_execution_services::session::{
    LoadedModel, SessionError, SessionPoolLimits,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_memory::checked_bytes;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::seq2seq_greedy_decode::{Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult};
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::nn::causal_lm::{LlmKvCacheCapacity, LlmKvCacheCapacityError, LlmPromptTokenInput};

use super::audio_tokenizer_graph::{MimoAudiotokEncoderOutput, MimoAudiotokEncoderRuntime};
use super::decode_prompt::build_mimo_asr_decode_prompt;
use super::input_local_graph::{
    MimoInputLocalInput, MimoInputLocalRuntime, MimoSpeechEmbeddingTables,
    load_speech_embedding_tables_from_reader, sum_speech_embeddings,
};
use super::llm_transformer::MimoLlmDecoderRuntime;
use super::mel_frontend::{
    MimoMelFrontendPlan, load_mimo_mel_frontend_plan_from_reader, mimo_mel_features_from_samples,
    resample_mono,
};
use super::runtime_contract::{
    MimoAudiotokMetadata, MimoInlocalMetadata, MimoLlmMetadata, MimoMelMetadata,
    parse_mimo_audiotok_metadata, parse_mimo_inlocal_metadata, parse_mimo_llm_metadata,
    parse_mimo_mel_metadata, parse_mimo_special_tokens,
};
use super::rvq::{MimoRvqCodebooks, encode_rvq_codes, load_mimo_rvq_codebooks_from_reader};
use super::tokenizer::MimoAsrTokenizer;

const MIMO_ASR_EXECUTOR_ID: &str = crate::arch::MIMO_ASR_EXECUTOR_COMPONENT_ID;
const MIMO_ASR_STREAMING_EXECUTOR_ID: &str = "mimo-asr-ggml-snapshot-streaming-executor-v1";
/// The reference `preprocess_input` re-chunks internally at 30s (`chunk_samples
/// = 30 * sampling_rate`); this executor instead fails closed above that same
/// bound and leaves multi-chunk orchestration to the shared longform slicer
/// (mirrors `firered_llm`'s upstream-hard-cap precedent).
pub(crate) const MIMO_ASR_MAX_INPUT_SECONDS: f32 = 30.0;
pub(crate) const MIMO_ASR_MAX_GENERATED_TOKENS: usize = 512;

#[derive(Debug, Error)]
enum MimoAsrExecutorError {
    #[error("mimo-asr executor requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: String,
    },
    #[error("mimo-asr runtime metadata contract failed: {reason}")]
    RuntimeContractViolation { reason: String },
    #[error("mimo-asr tokenizer materialization failed: {reason}")]
    TokenizerBuildFailed { reason: String },
    #[error("mimo-asr audio duration {seconds:.1}s exceeds the {limit:.0}s per-chunk cap")]
    AudioTooLong { seconds: f32, limit: f32 },
    #[error("mimo-asr mel frontend failed: {reason}")]
    MelFrontendFailed { reason: String },
    #[error("mimo-asr audio-tokenizer encoder failed: {reason}")]
    EncoderFailed { reason: String },
    #[error("mimo-asr RVQ encode failed: {reason}")]
    RvqFailed { reason: String },
    #[error("mimo-asr input-local transformer failed: {reason}")]
    InputLocalFailed { reason: String },
    #[error("mimo-asr decode prompt failed: {reason}")]
    DecodePromptFailed { reason: String },
    #[error("mimo-asr prompt embedding splice failed: {reason}")]
    PromptEmbeddingFailed { reason: String },
    #[error("mimo-asr decoder-state capacity contract failed: {source}")]
    DecoderStateCapacity {
        #[source]
        source: LlmKvCacheCapacityError,
    },
    #[error("mimo-asr backbone decoder failed: {reason}")]
    DecoderFailed { reason: String },
    #[error("mimo-asr greedy decode failed: {reason}")]
    GreedyDecodeFailed { reason: String },
    #[error("mimo-asr {stage} runtime ownership failed: {reason}")]
    RuntimeOwnershipFailed { stage: &'static str, reason: String },
}

struct MimoModel {
    tokenizer: MimoAsrTokenizer,
    mel_plan: MimoMelFrontendPlan,
}

impl HostNeutralPreparedRuntime for LoadedModel<MimoModel> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let capacity =
            |reason: String| SystemMemoryOwnerError::capacity_failure("mimo-asr-model", reason);
        let mel = parse_mimo_mel_metadata(context.metadata).map_err(|e| capacity(e.to_string()))?;
        let bytes = checked_bytes(
            [
                Self::binding_bytes(context.metadata, context.tensor_index, id)
                    .map_err(capacity)?,
                MimoAsrTokenizer::quoted_retained_system_memory_bytes(context.metadata)
                    .map_err(capacity)?,
                MimoMelFrontendPlan::quoted_retained_system_memory_bytes(&mel).map_err(capacity)?,
            ],
            "mimo-asr immutable model",
        )
        .map_err(capacity)?;
        SystemMemoryAllocationQuote::new(format!("mimo-asr-model:{id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for LoadedModel<MimoModel> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        checked_bytes(
            [
                Self::binding_bytes(
                    self.preflight.metadata(),
                    self.preflight.tensor_index(),
                    self.preflight.runtime_source().content_id(),
                )?,
                self.tokenizer.retained_system_memory_bytes()?,
                self.mel_plan.retained_system_memory_bytes()?,
            ],
            "mimo-asr immutable model",
        )
    }
}

struct MimoEncoder {
    encoder_runtime: MimoAudiotokEncoderRuntime,
    inlocal_runtime: MimoInputLocalRuntime,
    codebooks: Option<MimoRvqCodebooks>,
    speech_embedding_tables: Option<MimoSpeechEmbeddingTables>,
    inlocal_metadata: MimoInlocalMetadata,
    llm_metadata: MimoLlmMetadata,
}

struct MimoStages {
    runtime: ResolvedFamilyRuntimeInput,
    llm: MimoLlmMetadata,
    inlocal: MimoInlocalMetadata,
    audiotok: MimoAudiotokMetadata,
}

impl MimoStages {
    fn metadata(
        preflight: &crate::GgufRuntimeSourcePreflight,
    ) -> Result<
        (
            MimoLlmMetadata,
            MimoInlocalMetadata,
            MimoAudiotokMetadata,
            MimoMelMetadata,
        ),
        MimoAsrExecutorError,
    > {
        let metadata = preflight.metadata();
        Ok((
            parse_mimo_llm_metadata(metadata).map_err(contract_error)?,
            parse_mimo_inlocal_metadata(metadata).map_err(contract_error)?,
            parse_mimo_audiotok_metadata(metadata).map_err(contract_error)?,
            parse_mimo_mel_metadata(metadata).map_err(contract_error)?,
        ))
    }
}

impl ModelStages for MimoStages {
    fn file_cpu_team(&self, request: &GgmlAsrExecutionViewRequest<'_>) -> FileCpuTeam {
        if request.request_options.phrase_bias.is_some()
            || crate::models::native_execution_services::selection_evidence_requested()
        {
            FileCpuTeam::Configured
        } else {
            FileCpuTeam::Default
        }
    }

    type ModelData = MimoModel;
    type Encoder = MimoEncoder;
    type Decoder = MimoLlmDecoderRuntime;
    type Error = MimoAsrExecutorError;

    fn load_model(
        preflight: &GgufRuntimeSourcePreflight,
        _: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<MimoModel, Self::Error> {
        let mel = parse_mimo_mel_metadata(preflight.metadata()).map_err(contract_error)?;
        let reader =
            build_runtime_tensor_reader_from_preflight(preflight).map_err(encoder_error)?;
        let mel_plan = load_mimo_mel_frontend_plan_from_reader(&reader, &mel).map_err(|e| {
            MimoAsrExecutorError::MelFrontendFailed {
                reason: e.to_string(),
            }
        })?;
        let special = parse_mimo_special_tokens(preflight.metadata()).map_err(contract_error)?;
        let tokenizer = MimoAsrTokenizer::from_gguf_metadata(preflight.metadata(), special)
            .map_err(|e| MimoAsrExecutorError::TokenizerBuildFailed {
                reason: e.to_string(),
            })?;
        Ok(MimoModel {
            tokenizer,
            mel_plan,
        })
    }

    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<MimoEncoder, Self::Error> {
        let preflight = &model.preflight;
        let backend = self.runtime.backend();
        let reader =
            build_runtime_tensor_reader_from_preflight(preflight).map_err(encoder_error)?;
        let encoder_runtime = MimoAudiotokEncoderRuntime::new_from_preflight(
            preflight,
            self.audiotok.clone(),
            backend,
        )
        .map_err(encoder_error)?;

        let accelerated = backend.is_gpu_class();
        let codebooks = (!accelerated)
            .then(|| load_mimo_rvq_codebooks_from_reader(&reader, &self.audiotok))
            .transpose()
            .map_err(rvq_error)?;

        // `mimo.speech.vocab_size` (LLM-side embedding table sizes) is each
        // RVQ codebook's size +1 (a trailing zeroemb padding row); `mimo.speech.
        // zeroemb_idx` equals the codebook size itself (the last row's index).
        // Reconstruct from `mimo.tok.rvq.codebook_sizes` rather than re-parse
        // a fourth metadata group solely for this (both are baked from the
        // exact same upstream `codebook_size`/`speech_vocab_size` config
        // fields, see GGUF_MANIFEST.md and P2.0 findings SS3 point 7).
        let speech_vocab_sizes: Vec<u32> = self
            .audiotok
            .codebook_sizes
            .iter()
            .map(|size| {
                size.checked_add(1)
                    .ok_or_else(|| MimoAsrExecutorError::RuntimeContractViolation {
                        reason: "speech vocabulary size overflowed".to_string(),
                    })
            })
            .collect::<Result<_, _>>()?;
        let speech_embedding_tables = if accelerated {
            None
        } else {
            let zeroemb_idx: Vec<u32> = self.audiotok.codebook_sizes.clone();
            Some(
                load_speech_embedding_tables_from_reader(
                    &reader,
                    self.inlocal.d_model,
                    &speech_vocab_sizes,
                    &zeroemb_idx,
                )
                .map_err(input_local_error)?,
            )
        };

        let inlocal_runtime = MimoInputLocalRuntime::new_from_preflight(
            preflight,
            self.inlocal,
            &speech_vocab_sizes,
            backend,
        )
        .map_err(input_local_error)?;

        Ok(MimoEncoder {
            encoder_runtime,
            inlocal_runtime,
            codebooks,
            speech_embedding_tables,
            inlocal_metadata: self.inlocal,
            llm_metadata: self.llm,
        })
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let backend = self.runtime.backend();
        let reader =
            build_runtime_tensor_reader_from_preflight(proof).map_err(capacity_error_display)?;
        let encoder = MimoAudiotokEncoderRuntime::quoted_retained_system_memory_bytes(
            &self.audiotok,
            backend,
        )
        .map_err(capacity_error)?;
        let codebooks =
            MimoRvqCodebooks::quoted_construction_system_memory_bytes(&reader, &self.audiotok)
                .map_err(capacity_error)?;
        let tables = if backend.is_gpu_class() {
            0
        } else {
            let sizes = self
                .audiotok
                .codebook_sizes
                .iter()
                .map(|n| {
                    n.checked_add(1)
                        .ok_or_else(|| capacity_error("speech vocabulary size overflowed"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            MimoSpeechEmbeddingTables::quoted_retained_system_memory_bytes(
                self.inlocal.d_model,
                &sizes,
            )
            .map_err(capacity_error)?
        };
        let inlocal =
            MimoInputLocalRuntime::quoted_retained_system_memory_bytes(&self.inlocal, backend)
                .map_err(capacity_error)?;
        let (peak, retained) = phase_aware_quote([
            (encoder, encoder),
            codebooks,
            (tables, tables),
            (inlocal, inlocal),
        ])?;
        SystemMemoryAllocationQuote::new("mimo-asr encoder", peak, retained)
            .map_err(capacity_error_display)
    }

    fn encoder_bytes(state: &MimoEncoder) -> Result<u64, String> {
        checked_bytes(
            [
                state.encoder_runtime.retained_system_memory_bytes()?,
                state.inlocal_runtime.retained_system_memory_bytes()?,
                state
                    .codebooks
                    .as_ref()
                    .map(MimoRvqCodebooks::retained_system_memory_bytes)
                    .transpose()?
                    .unwrap_or(0),
                state
                    .speech_embedding_tables
                    .as_ref()
                    .map(MimoSpeechEmbeddingTables::retained_system_memory_bytes)
                    .transpose()?
                    .unwrap_or(0),
            ],
            "mimo-asr encoder",
        )
    }

    fn build_decoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<MimoLlmDecoderRuntime, Self::Error> {
        let proof = &model.preflight;
        MimoLlmDecoderRuntime::new_from_preflight(proof, self.llm, self.runtime).map_err(|e| {
            MimoAsrExecutorError::DecoderFailed {
                reason: e.to_string(),
            }
        })
    }

    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let reader =
            build_runtime_tensor_reader_from_preflight(proof).map_err(capacity_error_display)?;
        let (peak, retained) = super::llm_transformer::quoted_mimo_llm_decoder_system_memory_bytes(
            &reader,
            &self.llm,
            self.runtime.backend(),
        )
        .map_err(capacity_error)?;
        SystemMemoryAllocationQuote::new("mimo-asr decoder", peak, retained)
            .map_err(capacity_error_display)
    }

    fn decoder_bytes(decoder: &MimoLlmDecoderRuntime) -> Result<u64, String> {
        decoder.retained_system_memory_bytes()
    }
}

fn capacity_error_display(error: impl ToString) -> MimoAsrExecutorError {
    capacity_error(error.to_string())
}

fn contract_error(error: impl ToString) -> MimoAsrExecutorError {
    MimoAsrExecutorError::RuntimeContractViolation {
        reason: error.to_string(),
    }
}

fn encoder_error(error: impl ToString) -> MimoAsrExecutorError {
    MimoAsrExecutorError::EncoderFailed {
        reason: error.to_string(),
    }
}

fn input_local_error(error: impl ToString) -> MimoAsrExecutorError {
    MimoAsrExecutorError::InputLocalFailed {
        reason: error.to_string(),
    }
}

fn rvq_error(error: impl ToString) -> MimoAsrExecutorError {
    MimoAsrExecutorError::RvqFailed {
        reason: error.to_string(),
    }
}

fn capacity_error(reason: impl Into<String>) -> MimoAsrExecutorError {
    MimoAsrExecutorError::RuntimeOwnershipFailed {
        stage: "prepared-runtime",
        reason: reason.into(),
    }
}

fn phase_aware_quote<const N: usize>(
    components: [(u64, u64); N],
) -> Result<(u64, u64), MimoAsrExecutorError> {
    let mut retained = 0u64;
    let mut peak = 0u64;
    for (component_peak, component_retained) in components {
        if component_retained > component_peak {
            return Err(capacity_error(format!(
                "mimo component retained bytes {component_retained} exceed peak {component_peak}"
            )));
        }
        peak = peak.max(
            retained
                .checked_add(component_peak)
                .ok_or_else(|| capacity_error("mimo construction peak quote overflowed"))?,
        );
        retained = retained
            .checked_add(component_retained)
            .ok_or_else(|| capacity_error("mimo retained quote overflowed"))?;
    }
    Ok((peak, retained))
}

impl From<SessionError> for MimoAsrExecutorError {
    fn from(error: SessionError) -> Self {
        capacity_error(error.to_string())
    }
}

#[derive(Clone)]
pub(crate) struct MimoAsrGgmlExecutor(Arc<ModelExecutor<MimoStages>>);

impl std::fmt::Debug for MimoAsrGgmlExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MimoAsrGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for MimoAsrGgmlExecutor {
    fn default() -> Self {
        let bytes = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self(Arc::new(ModelExecutor::new(
            "openasr-mimo-owner",
            SessionPoolLimits::new(2, bytes, 2),
        )))
    }
}

impl MimoAsrGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, id: &str) {
        self.0.evict(id);
    }
    fn clear_runtime_actors(&self) {
        self.0.clear();
    }

    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, MimoAsrExecutorError> {
        let expected = crate::arch::MIMO_ASR_GGML_ADAPTER_ID;
        let found = request.selected_family.adapter_id;
        if found != expected {
            return Err(MimoAsrExecutorError::AdapterMismatch {
                expected,
                found: found.into(),
            });
        }
        let (llm, inlocal, audiotok, mel) =
            MimoStages::metadata(request.runtime_source_preflight())?;
        let runtime = request.resolved_runtime;
        let backend = runtime.backend();
        let stages = MimoStages {
            runtime,
            llm,
            inlocal,
            audiotok,
        };
        let configs = [
            crate::models::graph_runtime_config::apply_request_execution_placement(
                GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
            ),
            crate::nn::causal_lm::qwen_decoder_graph_config(backend),
        ];
        let samples = &request.prepared_audio.samples_f32;
        let rate = request.prepared_audio.sample_rate_hz;
        let seconds = samples.len() as f32 / rate.max(1) as f32;
        if seconds > MIMO_ASR_MAX_INPUT_SECONDS {
            return Err(MimoAsrExecutorError::AudioTooLong {
                seconds,
                limit: MIMO_ASR_MAX_INPUT_SECONDS,
            });
        }
        let capacity = LlmKvCacheCapacity::from_decoder_state(
            &request.decoder_state,
            super::capacity::MIMO_ASR_SELF_KV_STATE_ID,
        )
        .map_err(|source| MimoAsrExecutorError::DecoderStateCapacity { source })?;
        let context = Arc::clone(&request.execution_context);
        let result = self.0.execute(
            request,
            stages,
            configs,
            false,
            || {
                resample_mono(samples, rate, mel.sample_rate_hz as u32).ok_or_else(|| {
                    MimoAsrExecutorError::MelFrontendFailed {
                        reason: format!("failed to resample {rate}Hz -> {}Hz", mel.sample_rate_hz),
                    }
                })
            },
            Self::encode,
            move |decoder, model, encoded| {
                let result = Self::decode(
                    decoder,
                    &model.tokenizer,
                    llm,
                    encoded,
                    capacity,
                    Arc::clone(&context.control),
                    context.decode_work_progress_observer().cloned(),
                    context.unstable_decode_text_observer().cloned(),
                );
                decoder.release_session_scoped_buffers();
                result
            },
        )?;
        let transcription = Transcription::single_segment(
            strip_mimo_language_tags(&result.text),
            seconds,
            Vec::new(),
            None,
        );
        Ok(GgmlAsrExecutionResult {
            transcription,
            carry_context: None,
            decode_truncation: result.stop_reason.into_decode_truncation(None),
        })
    }

    fn encode(
        prepared: &mut MimoEncoder,
        model: &MimoModel,
        resampled: Vec<f32>,
    ) -> Result<(Vec<f32>, usize), MimoAsrExecutorError> {
        let mel_features =
            mimo_mel_features_from_samples(&resampled, &model.mel_plan).map_err(|error| {
                MimoAsrExecutorError::MelFrontendFailed {
                    reason: error.to_string(),
                }
            })?;

        let encode_result = prepared.encoder_runtime.encode(&mel_features);
        let release_result = prepared.encoder_runtime.release_transient_compute_memory();
        let encoder_output = match (encode_result, release_result) {
            (Ok(output), Ok(())) => output,
            (Err(error), _) | (Ok(_), Err(error)) => {
                return Err(MimoAsrExecutorError::EncoderFailed {
                    reason: error.to_string(),
                });
            }
        };

        let mut codes =
            match encoder_output {
                MimoAudiotokEncoderOutput::HostHiddenRows {
                    frame_count, rows, ..
                } => {
                    let codebooks = prepared.codebooks.as_ref().ok_or_else(|| {
                        MimoAsrExecutorError::RvqFailed {
                            reason: "host encoder output has no resident CPU RVQ codebooks"
                                .to_string(),
                        }
                    })?;
                    encode_rvq_codes(codebooks, &rows, frame_count).map_err(rvq_error)?
                }
                MimoAudiotokEncoderOutput::HostCodes(codes) => codes,
            };

        // Truncate to the nearest group_size multiple (drop up to
        // group_size-1 trailing 25Hz frames = well under 200ms of audio) --
        // the reference asserts exact divisibility rather than padding.
        let group_size = prepared.inlocal_metadata.group_size;
        let usable_frames = (codes.frame_count() / group_size) * group_size;
        if usable_frames == 0 {
            return Err(MimoAsrExecutorError::RvqFailed {
                reason: format!(
                    "audio too short: {} RVQ frames produced, need at least {group_size}",
                    codes.frame_count()
                ),
            });
        }
        codes.truncate_frames(usable_frames).map_err(rvq_error)?;

        let llm_d_model = prepared.llm_metadata.d_model;
        let inlocal_result = if let Some(tables) = &prepared.speech_embedding_tables {
            let summed = sum_speech_embeddings(tables, &codes).map_err(input_local_error)?;
            prepared.inlocal_runtime.run(
                MimoInputLocalInput::HostSummedEmbeddings(&summed),
                usable_frames,
                llm_d_model,
            )
        } else {
            prepared.inlocal_runtime.run(
                MimoInputLocalInput::DeviceRvqCodes(&codes),
                usable_frames,
                llm_d_model,
            )
        };
        let inlocal_release = prepared.inlocal_runtime.release_transient_compute_memory();
        let speech_rows = match (inlocal_result, inlocal_release) {
            (Ok(output), Ok(())) => output,
            (Err(error), _) | (Ok(_), Err(error)) => {
                return Err(MimoAsrExecutorError::InputLocalFailed {
                    reason: error.to_string(),
                });
            }
        };
        Ok((speech_rows, usable_frames / group_size))
    }

    fn decode(
        decoder: &mut MimoLlmDecoderRuntime,
        tokenizer: &MimoAsrTokenizer,
        llm_metadata: MimoLlmMetadata,
        (speech_rows, audio_group_count): (Vec<f32>, usize),
        kv_capacity: LlmKvCacheCapacity,
        control: Arc<crate::api::backend::TranscriptionControl>,
        decode_work_progress: Option<crate::api::backend::WorkProgressObserver>,
        unstable_decode_text: Option<crate::api::backend::UnstableDecodeTextObserver>,
    ) -> Result<Seq2SeqGreedyDecodeResult, MimoAsrExecutorError> {
        let decode_prompt =
            build_mimo_asr_decode_prompt(tokenizer, audio_group_count).map_err(|error| {
                MimoAsrExecutorError::DecodePromptFailed {
                    reason: error.to_string(),
                }
            })?;

        let audio_pad_end = decode_prompt
            .audio_pad_start_index
            .checked_add(decode_prompt.audio_pad_count)
            .ok_or_else(|| MimoAsrExecutorError::PromptEmbeddingFailed {
                reason: "audio pad position overflowed".to_string(),
            })?;
        let measured_positions =
            crate::capacity::topology::causal_prefix_positions_with_context_cap(
                super::capacity::MIMO_ASR_SELF_KV_STATE_ID,
                decode_prompt.token_ids.len(),
                MIMO_ASR_MAX_GENERATED_TOKENS,
                llm_metadata.max_positions,
            )
            .map_err(|error| MimoAsrExecutorError::RuntimeContractViolation {
                reason: error.to_string(),
            })?;
        let kv_capacity = kv_capacity
            .validate_measured_logical_positions(measured_positions)
            .map_err(|source| MimoAsrExecutorError::DecoderStateCapacity { source })?;
        let config = BuiltinSeq2SeqDecodePolicyConfigInput {
            initial_prompt_tokens: decode_prompt.token_ids.clone(),
            eot_token_id: tokenizer.special.im_end_id,
            vocab_size: llm_metadata.vocab_size,
            max_generated_tokens: MIMO_ASR_MAX_GENERATED_TOKENS,
        };
        let prompt_input = LlmPromptTokenInput {
            token_ids: decode_prompt.token_ids,
            audio_rows: speech_rows,
            audio_positions: (decode_prompt.audio_pad_start_index..audio_pad_end).collect(),
        };

        let mut step_executor = decoder
            .serial_session(prompt_input, kv_capacity, &control)
            .map_err(|error| MimoAsrExecutorError::DecoderFailed {
                reason: error.to_string(),
            })?;
        run_builtin_seq2seq_decode_policy(
            MIMO_ASR_DECODE_POLICY_ID,
            &config,
            &(),
            None,
            &mut step_executor,
            &|token_ids: &[u32]| {
                tokenizer.decode_text_token_ids(token_ids).map_err(|error| {
                    Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                        reason: error.to_string(),
                    }
                })
            },
            &control,
            decode_work_progress.as_ref(),
            unstable_decode_text.as_ref(),
        )
        .map_err(|error| MimoAsrExecutorError::GreedyDecodeFailed {
            reason: error.to_string(),
        })
    }
}

/// Strip the `<chinese>`/`<english>` language-detection tags MiMo auto-emits
/// as leading text under this family's automatic-language ASR mode.
///
/// We build the decode prompt without an explicit `audio_tag` (see
/// [`super::decode_prompt`]), i.e. the reference's auto mode, so the model
/// self-emits the detected language as a leading `<chinese>`/`<english>` marker
/// (analogous to Whisper's `<|zh|>` tag). These are ordinary decoded *text* --
/// not vocab special tokens -- so [`super::tokenizer::MimoAsrTokenizer::decode_text_token_ids`]'s
/// special-token filter never removes them. The reference
/// `mimo_audio.py::asr_sft` strips them from the returned transcript as a final
/// per-utterance postprocess step (`result.replace('<chinese>', '')
/// .replace('<english>', '').strip()`); this mirrors that exactly, applied to
/// each single-utterance result *before* any longform segment join, so both the
/// direct and longform paths match the reference's user-visible output.
fn strip_mimo_language_tags(text: &str) -> String {
    text.replace("<chinese>", "")
        .replace("<english>", "")
        .trim()
        .to_string()
}

impl GgmlAsrViewExecutor for MimoAsrGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        MimoAsrGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        MIMO_ASR_EXECUTOR_ID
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
                super::capacity::plan_mimo_asr_decoder_state,
                super::capacity::MIMO_ASR_DECODER_STATE_STREAMS,
            ),
        )
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request)
            .map_err(request.executor_error(GgmlAsrViewExecutor::executor_id(self)))
    }

    fn unload_idle_state(&self) {
        self.clear_runtime_actors();
    }
}

impl GgmlAsrStreamingExecutor for MimoAsrGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        MIMO_ASR_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            MIMO_ASR_STREAMING_EXECUTOR_ID,
            crate::arch::MIMO_ASR_GGML_ADAPTER_ID,
            "mimo-asr",
            request,
            STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT,
            MimoAsrGgmlExecutor::execute_view,
        )
    }

    fn unload_idle_state(&self) {
        self.clear_runtime_actors();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ggml_asr_executor::GgmlAsrBackendPreference;
    use std::path::PathBuf;
    #[test]
    fn strip_mimo_language_tags_matches_reference_asr_sft_postprocess() {
        // Leading auto-tag (the common single-utterance case) is removed and
        // the exposed leading space trimmed.
        assert_eq!(
            strip_mimo_language_tags("<chinese> 今天天气非常好。"),
            "今天天气非常好。"
        );
        assert_eq!(
            strip_mimo_language_tags("<english> And so, my fellow Americans."),
            "And so, my fellow Americans."
        );
        // Global replace (mirrors Python `str.replace`): every occurrence goes,
        // and `.trim()` only touches the ends -- an interior tag leaves the
        // surrounding spaces exactly as the reference's `.strip()` would.
        assert_eq!(strip_mimo_language_tags("a <chinese> b"), "a  b");
        // No tag -> only the outer trim applies (a plain no-op replace).
        assert_eq!(strip_mimo_language_tags("  hello  "), "hello");
    }

    /// Real converted dev pack from P2.1+P2.2 (`tooling/mimo-asr/convert_mimo_asr.py`),
    /// NOT committed to the repo (dev-only artifact, same convention as
    /// firered2-llm's own `tmp-weights/fr2/out/firered2-llm-q8_0.oasr`).
    fn dev_pack_path() -> Option<PathBuf> {
        match crate::testing::external_test_fixture_path(
            "OPENASR_MIMO_ASR_PACK",
            "MiMo ASR .oasr pack",
        ) {
            Ok(path) => Some(path),
            Err(skip) => {
                eprintln!("skipping: {skip}");
                None
            }
        }
    }

    // Pinned to the real dev-pack decode. CPU is the deterministic transcript
    // oracle; dedicated tests below validate the fused Metal RVQ bridge and
    // the full explicit-Metal product route with placement telemetry. JFK is
    // word-for-word correct; the Mandarin sentence is sentence-correct
    // (matches firered-llm/firered-aed's own `zh_sample.wav` reference
    // meaning, with MiMo additionally emitting punctuation).
    //
    // These are the post-`strip_mimo_language_tags` transcripts: the raw decode
    // leads with the model's auto `<chinese>`/`<english>` language marker (see
    // that function's doc comment), which the executor strips per-utterance to
    // match the reference `mimo_audio.py::asr_sft`. `concat!` keeps the literals
    // robust to line wrapping (a trailing-`\` continuation would silently eat a
    // significant leading space on the next line).
    //
    // Confirmed byte-for-byte against a clean-window re-run of these tests
    // against the real pack (all three asserted equal below).
    const GOLDEN_JFK_TEXT: &str = concat!(
        "And so, my fellow Americans, ask not what your country can do for you. ",
        "Ask what you can do for your country.",
    );

    const GOLDEN_ZH_TEXT: &str = concat!(
        "今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭，",
        "听说那里的麻婆豆腐特别正宗。周末的时候，我通常会读书或者看一部电影放松一下。",
    );

    // Code-switch coverage: `en_zh_mixed.wav` is first 5s of jfk.wav + first
    // 8s of zh_sample.wav concatenated (see firered-llm's identical fixture
    // doc comment), a single <=40s utterance -- both languages' tokenizer/
    // decode paths run in one prefill+decode call, no longform slicing
    // involved. The transcript correctly switches languages mid-utterance
    // and both halves truncate exactly where their source clip was cut
    // (English stops at "ask not", the Mandarin half at the truncated word
    // "新[开]"). Post-strip like the single-language goldens above.
    const GOLDEN_EN_ZH_MIXED_TEXT: &str = concat!(
        "And so, my fellow Americans, ask not. ",
        "今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新",
    );

    fn jfk_wav_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav")
    }

    fn zh_wav_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/zh_sample.wav")
    }

    fn en_zh_mixed_wav_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/en_zh_mixed.wav")
    }

    fn transcribe_with_dev_pack(wav_path: PathBuf) -> Option<(String, std::time::Duration, f32)> {
        transcribe_with_dev_pack_backend(wav_path, GgmlAsrBackendPreference::CpuOnly)
    }

    fn transcribe_with_dev_pack_backend(
        wav_path: PathBuf,
        backend: GgmlAsrBackendPreference,
    ) -> Option<(String, std::time::Duration, f32)> {
        Some(
            crate::NativeBackend::for_pack_test().transcribe_pack_fixture(
                dev_pack_path()?,
                crate::arch::MIMO_ASR_GGML_ARCHITECTURE_ID,
                wav_path,
                backend,
            ),
        )
    }

    #[test]
    #[ignore = "requires a private converted MiMo-V2.5-ASR .oasr pack"]
    fn golden_diff_end_to_end_transcribe_jfk_wav() {
        let Some((text, elapsed, audio_duration_seconds)) =
            transcribe_with_dev_pack(jfk_wav_path())
        else {
            return;
        };
        eprintln!(
            "mimo-asr e2e [jfk.wav]: rtf={:.3} elapsed={elapsed:?} audio_duration={audio_duration_seconds:.2}s",
            elapsed.as_secs_f32() / audio_duration_seconds.max(0.001)
        );
        assert_eq!(text, GOLDEN_JFK_TEXT);
    }

    #[test]
    #[ignore = "requires the private ~9.6GB dev-only mimo-v2.5-asr-q8_0.oasr pack; \
                OPENASR_GGML_BACKEND=cpu recommended"]
    fn golden_diff_end_to_end_transcribe_zh_sample_wav() {
        let Some((text, elapsed, audio_duration_seconds)) = transcribe_with_dev_pack(zh_wav_path())
        else {
            return;
        };
        eprintln!(
            "mimo-asr e2e [zh_sample.wav]: rtf={:.3} elapsed={elapsed:?} audio_duration={audio_duration_seconds:.2}s",
            elapsed.as_secs_f32() / audio_duration_seconds.max(0.001)
        );
        assert_eq!(text, GOLDEN_ZH_TEXT);
    }

    // Code-switch coverage: a single <=40s utterance mixing both languages
    // (no longform slicing involved), reusing the same `en_zh_mixed.wav`
    // fixture firered-llm's own golden test built (first 5s of jfk.wav +
    // first 8s of zh_sample.wav) so both families exercise identical
    // code-switch audio.
    #[test]
    #[ignore = "requires the private ~9.6GB dev-only mimo-v2.5-asr-q8_0.oasr pack; \
                OPENASR_GGML_BACKEND=cpu recommended"]
    fn golden_diff_end_to_end_transcribe_en_zh_mixed_wav() {
        let Some((text, elapsed, audio_duration_seconds)) =
            transcribe_with_dev_pack(en_zh_mixed_wav_path())
        else {
            return;
        };
        eprintln!(
            "mimo-asr e2e [en_zh_mixed.wav]: rtf={:.3} elapsed={elapsed:?} audio_duration={audio_duration_seconds:.2}s",
            elapsed.as_secs_f32() / audio_duration_seconds.max(0.001)
        );
        assert_eq!(text, GOLDEN_EN_ZH_MIXED_TEXT);
    }

    /// Exact bridge gate for the accelerated rewrite: a diagnostic Metal
    /// The encoder graph remains on Metal, but RVQ selection is deliberately
    /// host-oracle based: compare its compact output with the diagnostic
    /// hidden-row path while also checking graph placement.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "host-local: needs OPENASR_MIMO_ASR_PACK and Metal"]
    fn metal_rvq_host_oracle_matches_scalar_oracle_on_same_metal_hidden_rows() {
        use crate::ggml_runtime::GgmlCpuGraphBackend;

        let Some(pack_path) = dev_pack_path() else {
            return;
        };
        let preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index(
                &pack_path,
            )
            .expect("mimo runtime preflight");
        let audiotok_metadata =
            parse_mimo_audiotok_metadata(&preflight.metadata).expect("audio-tokenizer metadata");
        let mel_metadata = parse_mimo_mel_metadata(&preflight.metadata).expect("mel metadata");
        let reader =
            build_runtime_tensor_reader_from_preflight(&preflight).expect("runtime tensor reader");
        let mel_plan =
            load_mimo_mel_frontend_plan_from_reader(&reader, &mel_metadata).expect("mel plan");
        let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            en_zh_mixed_wav_path(),
            "mimo RVQ bridge parity",
            "mimo RVQ bridge parity",
        )
        .expect("load audio");
        let resampled = resample_mono(&samples, 16_000, mel_plan.sample_rate_hz as u32)
            .expect("resample audio");
        let mel = mimo_mel_features_from_samples(&resampled, &mel_plan).expect("mel features");

        let placement = crate::GgmlExecutionTelemetryCollector::new();
        let _placement_guard = placement.install();
        let expected = {
            let mut diagnostic =
                MimoAudiotokEncoderRuntime::new_from_preflight_without_rvq_fusion_for_test(
                    &preflight,
                    audiotok_metadata.clone(),
                    GgmlCpuGraphBackend::Metal,
                )
                .expect("diagnostic Metal audio-tokenizer");
            let output = diagnostic
                .encode(&mel)
                .expect("diagnostic Metal hidden rows");
            diagnostic
                .release_transient_compute_memory()
                .expect("release diagnostic Metal transient memory");
            let MimoAudiotokEncoderOutput::HostHiddenRows {
                frame_count, rows, ..
            } = output
            else {
                panic!("non-fused Metal encoder must expose scalar-oracle hidden rows");
            };
            let codebooks = load_mimo_rvq_codebooks_from_reader(&reader, &audiotok_metadata)
                .expect("scalar RVQ codebooks");
            encode_rvq_codes(&codebooks, &rows, frame_count).expect("scalar RVQ")
        };

        let mut metal = MimoAudiotokEncoderRuntime::new_from_preflight(
            &preflight,
            audiotok_metadata,
            GgmlCpuGraphBackend::Metal,
        )
        .expect("Metal audio-tokenizer");
        let output = metal.encode(&mel).expect("Metal encoder plus RVQ output");
        metal
            .release_transient_compute_memory()
            .expect("release Metal transient memory");
        let MimoAudiotokEncoderOutput::HostCodes(actual) = output else {
            panic!("Metal encoder must return host RVQ codes");
        };
        let observed = placement.snapshot();
        let mismatches = actual
            .values()
            .iter()
            .zip(expected.values())
            .enumerate()
            .filter_map(|(index, (&actual, &expected))| {
                (actual != expected).then_some((index, actual, expected))
            })
            .collect::<Vec<_>>();
        assert_eq!(actual.frame_count(), expected.frame_count());
        assert_eq!(actual.channels(), expected.channels());
        assert!(
            mismatches.is_empty(),
            "Metal RVQ fusion changed {} code(s); first mismatches: {:?}",
            mismatches.len(),
            &mismatches[..mismatches.len().min(16)]
        );
        assert!(
            !observed.observed_compute_nodes_by_backend.is_empty()
                && observed
                    .observed_compute_nodes_by_backend
                    .keys()
                    .all(|backend| {
                        let backend = backend.to_ascii_lowercase();
                        backend.starts_with("mtl") || backend.contains("metal")
                    }),
            "explicit Metal MiMo encoder/RVQ observed non-Metal compute: {:?}",
            observed.observed_compute_nodes_by_backend
        );
    }

    /// Full product-route acceptance for the host-table removal: explicit
    /// accelerated execution must retain the CPU transcript exactly while
    /// every observed ggml compute node stays on Metal. The lower-level RVQ
    /// gate above localizes code selection; this gate covers device speech
    /// lookup, input-local transformer, prompt splice and decoder together.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "host-local: needs OPENASR_MIMO_ASR_PACK and Metal"]
    fn explicit_metal_product_route_matches_cpu_transcript_and_uses_only_metal() {
        let Some((cpu_text, _, _)) = transcribe_with_dev_pack_backend(
            en_zh_mixed_wav_path(),
            GgmlAsrBackendPreference::CpuOnly,
        ) else {
            return;
        };

        let placement = crate::GgmlExecutionTelemetryCollector::new();
        let _placement_guard = placement.install();
        let Some((metal_text, elapsed, audio_duration_seconds)) = transcribe_with_dev_pack_backend(
            en_zh_mixed_wav_path(),
            GgmlAsrBackendPreference::Accelerated,
        ) else {
            return;
        };
        let observed = placement.snapshot();
        eprintln!(
            "MIMO_METAL_PRODUCT_PARITY elapsed={elapsed:?} audio_duration={audio_duration_seconds:.3}s rtf={:.4} observed_compute_nodes={:?}",
            elapsed.as_secs_f32() / audio_duration_seconds.max(0.001),
            observed.observed_compute_nodes_by_backend,
        );
        assert_eq!(cpu_text, GOLDEN_EN_ZH_MIXED_TEXT);
        assert_eq!(metal_text, cpu_text);
        assert!(
            !observed.observed_compute_nodes_by_backend.is_empty()
                && observed
                    .observed_compute_nodes_by_backend
                    .keys()
                    .all(|backend| {
                        let backend = backend.to_ascii_lowercase();
                        backend.starts_with("mtl") || backend.contains("metal")
                    }),
            "explicit Metal MiMo route observed non-Metal compute: {:?}",
            observed.observed_compute_nodes_by_backend
        );
    }
}
