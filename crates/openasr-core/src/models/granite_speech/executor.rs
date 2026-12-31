//! `GgmlAsrViewExecutor` implementation for granite-speech, wiring the already-
//! validated pipeline (`frontend` -> `encoder_graph` -> `qformer` -> `prompt`
//! -> `decode_executor` -> shared greedy-decode driver -> `tokenizer`)
//! against a real `.oasr` pack through typed, already-open runtime views.
//!
//! Registry status: wired into `arch::mod`'s `OpenAsrArchitectureRegistry`
//! (architecture descriptor, executor factory and family runtime validator)
//! and uses the shared decode-policy components. The executor constructs
//! `GraniteSpeechMelFrontend` and `GraniteSpeechTokenizer` directly.
//!
//! Streaming: this pass was scoped "file-transcribe only, no streaming", but
//! `builtin_execution_dispatch::build_builtin_ggml_streaming_execution_dispatch`
//! has a fail-closed completeness gate that rejects its ENTIRE dispatch (for
//! every family, not just this one) if any registered architecture has no
//! streaming executor at all -- discovered by a workspace-wide test failure
//! across unrelated families after this one's architecture descriptor
//! landed, not a granite-speech-specific test. `GgmlAsrStreamingExecutor`
//! below is therefore a required registration, not scope creep: it reuses
//! the exact same offline `execute_inner` through the shared buffered
//! snapshot streaming driver (`build_seq2seq_streaming_session`, matching
//! moonshine/qwen's own precedent for a family with no incremental decode
//! session yet) -- no new streaming-specific logic, and no claim of
//! streaming-tuned latency.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use thiserror::Error;

use super::decode_executor::GraniteSpeechResidentAudioDecodeStepExecutor;
use super::decode_session::{
    GraniteSpeechDecodeSession, GraniteSpeechKvCacheCapacity, GraniteSpeechKvCacheCapacityError,
    decoder_graph_config,
};
use super::decoder_graph::GraniteSpeechDecoderConfig;
use super::encoder_graph::{
    GraniteSpeechEncoderConfig, GraniteSpeechEncoderRuntime, encoder_graph_config,
};
use super::model;
use super::prompt::{build_audio_prompt_token_ids, build_granite_speech_prompt_text};
use super::qformer::{
    GraniteSpeechProjectorConfig, GraniteSpeechProjectorOutput, GraniteSpeechProjectorRuntime,
};
use super::runtime_contract::{
    parse_decoder_metadata, parse_encoder_metadata, parse_projector_metadata,
};
use crate::api::backend::Transcription;
use crate::ggml_runtime::{
    GgmlCpuGraphConfig, GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput,
};
use crate::models::decode_policy_component_registry::{
    BuiltinSeq2SeqDecodePolicyConfigInput, run_builtin_seq2seq_decode_policy,
};
use crate::models::device_greedy_token::device_greedy_step_output_mode_for_resolved_runtime;
use crate::models::ggml_asr_executor::{
    GgmlAsrDecoderState, GgmlAsrDecoderStatePlanningInput, GgmlAsrExecutionError,
    GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest, GgmlAsrPreparedAudioView,
    GgmlAsrViewExecutor,
};
use crate::models::mapped_token_embedding::{
    MappedTokenEmbeddingTable, load_mapped_token_embedding_table_from_reader,
};
use crate::models::model_executor::{ModelExecutor, ModelSession, ModelStages, ViewCpu};
use crate::models::native_execution_services::session::{
    LoadedModel, SessionError, SessionPoolLimits, SessionRequest, is_sealed_store_source,
};
use crate::models::runtime_memory::checked_bytes;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeError;
use crate::models::system_memory_owner::SystemMemoryAllocationQuote;

use crate::arch::{GRANITE_SPEECH_DECODE_POLICY_ID, GRANITE_SPEECH_GGML_ADAPTER_ID};

const GRANITE_SPEECH_TOKEN_EMBEDDING: &str = "language_model.model.embed_tokens.weight";

struct Encoder {
    encoder_config: GraniteSpeechEncoderConfig,
    projector_config: GraniteSpeechProjectorConfig,
    encoder: GraniteSpeechEncoderRuntime,
    projector: GraniteSpeechProjectorRuntime,
}

struct Decoder {
    config: GraniteSpeechDecoderConfig,
    session: GraniteSpeechDecodeSession,
    embed_table: MappedTokenEmbeddingTable,
}

struct GraniteStages(ResolvedFamilyRuntimeInput);

type GraniteSession = ModelSession<GraniteStages>;

// The family key oracle uses the shared executor's actual cache key.
#[cfg(test)]
type GraniteSpeechPreparedRuntimeCacheKey = crate::models::model_executor::StagesKey;

impl GraniteStages {
    fn graph_configs(&self) -> [GgmlCpuGraphConfig; 2] {
        let backend = self.0.backend();
        [encoder_graph_config(backend), decoder_graph_config(backend)]
    }

    fn cpu_live(&self) -> Option<[GgmlCpuGraphConfig; 2]> {
        let [encoder, decoder] = self.graph_configs();
        SessionRequest::cpu_live_stages(self.0.backend(), encoder, decoder, self.0.reuse_mode())
    }
}

impl ModelStages for GraniteStages {
    type ModelData = model::Model;
    type Encoder = Encoder;
    type Decoder = Decoder;
    type Error = GraniteSpeechGgmlExecutorError;

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        model::Model::load(proof)
    }

    fn build_encoder(&self, model: &LoadedModel<Self::ModelData>) -> Result<Encoder, Self::Error> {
        let proof = &model.preflight;
        let backend = self.0.backend();
        let encoder_config = parse_encoder_metadata(proof.metadata()).map_err(metadata_error)?;
        let projector_config =
            parse_projector_metadata(proof.metadata()).map_err(metadata_error)?;
        let encoder =
            GraniteSpeechEncoderRuntime::new_from_preflight(proof, &encoder_config, backend)
                .map_err(|error| Self::Error::EncoderFailed {
                    reason: error.to_string(),
                })?;
        let projector =
            GraniteSpeechProjectorRuntime::new_from_preflight(proof, &projector_config, backend)
                .map_err(|error| Self::Error::ProjectorFailed {
                    reason: error.to_string(),
                })?;
        Ok(Encoder {
            encoder_config,
            projector_config,
            encoder,
            projector,
        })
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let encoder = parse_encoder_metadata(proof.metadata()).map_err(metadata_error)?;
        let projector = parse_projector_metadata(proof.metadata()).map_err(metadata_error)?;
        let (encoder_peak, encoder_retained) =
            GraniteSpeechEncoderRuntime::quoted_system_memory_bytes(&encoder)
                .map_err(quote_error)?;
        let (projector_peak, projector_retained) =
            GraniteSpeechProjectorRuntime::quoted_system_memory_bytes(&projector)
                .map_err(quote_error)?;
        let overlap = checked_bytes(
            [encoder_retained, projector_peak],
            "granite projector construction",
        )
        .map_err(capacity_error)?;
        let retained = checked_bytes(
            [encoder_retained, projector_retained],
            "granite encoder retention",
        )
        .map_err(capacity_error)?;
        SystemMemoryAllocationQuote::new(
            format!(
                "granite-speech-encoder:{}",
                proof.runtime_source().content_id()
            ),
            encoder_peak.max(overlap),
            retained,
        )
        .map_err(|e| capacity_error(e.to_string()))
    }

    fn encoder_bytes(encoder: &Encoder) -> Result<u64, String> {
        checked_bytes(
            [
                encoder.encoder.retained_system_memory_bytes()?,
                encoder.projector.retained_system_memory_bytes(),
            ],
            "granite retained encoder",
        )
        .map_err(|e| e.to_string())
    }

    fn build_decoder(&self, model: &LoadedModel<Self::ModelData>) -> Result<Decoder, Self::Error> {
        let proof = &model.preflight;
        let config = parse_decoder_metadata(proof.metadata()).map_err(metadata_error)?;
        let reader = build_runtime_tensor_reader_from_preflight(proof).map_err(decode_error)?;
        let embed_table = load_mapped_token_embedding_table_from_reader(
            &reader,
            GRANITE_SPEECH_TOKEN_EMBEDDING,
            config.hidden_size,
            config.vocab_size,
        )
        .map_err(decode_error)?;
        let session = GraniteSpeechDecodeSession::new_keep_quantized_from_preflight(
            config,
            proof,
            embed_table.device_graph_spec(),
            self.0.backend(),
            device_greedy_step_output_mode_for_resolved_runtime(self.0),
            self.0.reuse_mode(),
        )
        .map_err(decode_error)?;
        Ok(Decoder {
            config,
            session,
            embed_table,
        })
    }

    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let config = parse_decoder_metadata(proof.metadata()).map_err(metadata_error)?;
        let reader = build_runtime_tensor_reader_from_preflight(proof).map_err(decode_error)?;
        let (embedding_peak, embedding_retained) =
            MappedTokenEmbeddingTable::quoted_system_memory_bytes_from_reader(
                &reader,
                GRANITE_SPEECH_TOKEN_EMBEDDING,
                config.hidden_size,
                config.vocab_size,
            )
            .map_err(decode_error)?;
        let session_retained =
            GraniteSpeechDecodeSession::quoted_retained_system_memory_bytes(&config)
                .map_err(quote_error)?;
        let session_transient =
            GraniteSpeechDecodeSession::quoted_construction_transient_system_memory_bytes(
                &config,
                device_greedy_step_output_mode_for_resolved_runtime(self.0),
            )
            .map_err(quote_error)?;
        let retained = checked_bytes(
            [embedding_retained, session_retained],
            "granite decoder retention",
        )
        .map_err(capacity_error)?;
        let peak = checked_bytes(
            [retained, session_transient],
            "granite decoder construction",
        )
        .map_err(capacity_error)?;
        SystemMemoryAllocationQuote::new(
            format!(
                "granite-speech-decoder:{}",
                proof.runtime_source().content_id()
            ),
            embedding_peak.max(peak),
            retained,
        )
        .map_err(|e| capacity_error(e.to_string()))
    }

    fn decoder_bytes(decoder: &Decoder) -> Result<u64, String> {
        checked_bytes(
            [
                decoder.embed_table.retained_system_memory_bytes()?,
                decoder.session.retained_system_memory_bytes()?,
            ],
            "granite retained decoder",
        )
        .map_err(|e| e.to_string())
    }
}

fn metadata_error(error: impl ToString) -> GraniteSpeechGgmlExecutorError {
    GraniteSpeechGgmlExecutorError::MetadataFailed {
        reason: error.to_string(),
    }
}

fn quote_error(reason: String) -> GraniteSpeechGgmlExecutorError {
    GraniteSpeechGgmlExecutorError::RuntimeOwnershipFailed {
        stage: "prepared-runtime-quote",
        reason,
    }
}

fn decode_error(error: impl ToString) -> GraniteSpeechGgmlExecutorError {
    GraniteSpeechGgmlExecutorError::DecodeFailed {
        reason: error.to_string(),
    }
}

pub(super) fn tokenizer_error(error: impl ToString) -> GraniteSpeechGgmlExecutorError {
    GraniteSpeechGgmlExecutorError::TokenizerFailed {
        reason: error.to_string(),
    }
}

pub(super) fn capacity_error(reason: impl Into<String>) -> GraniteSpeechGgmlExecutorError {
    GraniteSpeechGgmlExecutorError::RuntimeOwnershipFailed {
        stage: "prepared-runtime",
        reason: reason.into(),
    }
}

const GRANITE_SPEECH_EXECUTOR_ID: &str = crate::arch::GRANITE_SPEECH_EXECUTOR_COMPONENT_ID;
/// Greedy decode stop token (`<|end_of_text|>` in the packed GPT-2 BPE
/// table). Shared with the runtime contract validator, which fails closed on
/// a pack whose vocab or token table cannot represent it.
pub(crate) const GRANITE_SPEECH_EOT_TOKEN_ID: u32 = 100_257;
/// Fail-closed backstop against a non-terminating decode -- greedy decode stops
/// at `<|end_of_text|>` well before this in practice. Also a first-class input
/// to `capacity::derive_max_input_whole_seconds` (must stay in lockstep with that
/// derivation's published limit).
pub(crate) const GRANITE_SPEECH_MAX_GENERATED_TOKENS: usize = 256;

#[derive(Debug, Error)]
pub(super) enum GraniteSpeechGgmlExecutorError {
    #[error("granite-speech ggml executor requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: String,
    },
    #[error(
        "granite-speech audio duration {seconds:.1}s exceeds the derived {limit:.0}s \
         single-decode cap (decoder context {ctx} tokens at {rate:.0} audio tokens/s; \
         longer audio is the shared longform slicer's job)"
    )]
    AudioTooLong {
        seconds: f32,
        limit: f32,
        ctx: usize,
        rate: f32,
    },
    #[error("granite-speech ggml executor frontend failed: {reason}")]
    FrontendFailed { reason: String },
    #[error("granite-speech ggml executor metadata contract failed: {reason}")]
    MetadataFailed { reason: String },
    #[error("granite-speech ggml executor encoder failed: {reason}")]
    EncoderFailed { reason: String },
    #[error("granite-speech ggml executor projector failed: {reason}")]
    ProjectorFailed { reason: String },
    #[error("granite-speech ggml executor tokenizer failed: {reason}")]
    TokenizerFailed { reason: String },
    #[error("granite-speech ggml executor prompt assembly failed: {reason}")]
    PromptFailed { reason: String },
    #[error("granite-speech decoder-state capacity contract failed: {source}")]
    DecoderStateCapacity {
        #[source]
        source: GraniteSpeechKvCacheCapacityError,
    },
    #[error("granite-speech ggml executor decode failed: {reason}")]
    DecodeFailed { reason: String },
    #[error("granite-speech {stage} runtime ownership failed: {reason}")]
    RuntimeOwnershipFailed { stage: &'static str, reason: String },
}

/// Fail-closed single-decode duration gate. Pure so unit tests can exercise the
/// typed `AudioTooLong` path without materializing a multi-GB pack. Limit and
/// rate come from `super::capacity` (derived, not guessed).
fn ensure_audio_within_capacity(sample_count: usize) -> Result<(), GraniteSpeechGgmlExecutorError> {
    use super::capacity::{
        GRANITE_SPEECH_DECODER_MAX_POSITIONS, GRANITE_SPEECH_MAX_INPUT_SAMPLES,
        GRANITE_SPEECH_MAX_INPUT_SECONDS, granite_speech_audio_tokens_per_second,
    };
    if sample_count > GRANITE_SPEECH_MAX_INPUT_SAMPLES {
        return Err(GraniteSpeechGgmlExecutorError::AudioTooLong {
            seconds: sample_count as f32 / super::frontend::SAMPLE_RATE_HZ,
            limit: GRANITE_SPEECH_MAX_INPUT_SECONDS as f32,
            ctx: GRANITE_SPEECH_DECODER_MAX_POSITIONS,
            rate: granite_speech_audio_tokens_per_second(),
        });
    }
    Ok(())
}

const GRANITE_SPEECH_RUNTIME_MAX_IDLE_ENTRIES: usize = 4;
const GRANITE_SPEECH_RUNTIME_MAX_INSTANCES_PER_KEY: usize = 2;

#[derive(Clone)]
pub(crate) struct GraniteSpeechGgmlExecutor {
    executor: Arc<ModelExecutor<GraniteStages>>,
}

impl std::fmt::Debug for GraniteSpeechGgmlExecutor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GraniteSpeechGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for GraniteSpeechGgmlExecutor {
    fn default() -> Self {
        let limits = SessionPoolLimits::new(
            GRANITE_SPEECH_RUNTIME_MAX_IDLE_ENTRIES,
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
            GRANITE_SPEECH_RUNTIME_MAX_INSTANCES_PER_KEY,
        );
        Self {
            executor: Arc::new(ModelExecutor::new(
                "openasr-granite-speech-runtime-owner",
                limits,
            )),
        }
    }
}

impl From<SessionError> for GraniteSpeechGgmlExecutorError {
    fn from(error: SessionError) -> Self {
        capacity_error(error.to_string())
    }
}

impl GraniteSpeechGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, id: &str) {
        self.executor.evict(id);
    }

    fn plan_decoder_state(
        &self,
        input: &GgmlAsrDecoderStatePlanningInput<'_>,
    ) -> Result<GgmlAsrDecoderState, GgmlAsrExecutionError> {
        let model = self.executor.ready_model(input.preflight, input.backend);
        let plan = super::capacity::plan_with_model(
            input,
            model.as_deref().map(|loaded| &loaded.weights),
        )?;
        Ok(GgmlAsrDecoderState::planned(plan, input.envelope))
    }

    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        session: Option<&GraniteSession>,
        streaming: bool,
    ) -> Result<GgmlAsrExecutionResult, GraniteSpeechGgmlExecutorError> {
        if request.selected_family.adapter_id != GRANITE_SPEECH_GGML_ADAPTER_ID {
            return Err(GraniteSpeechGgmlExecutorError::AdapterMismatch {
                expected: GRANITE_SPEECH_GGML_ADAPTER_ID,
                found: request.selected_family.adapter_id.to_string(),
            });
        }

        let prepare = || {
            let samples = downmix_prepared_audio(&request.prepared_audio);
            ensure_audio_within_capacity(samples.len())?;
            super::frontend::GraniteSpeechMelFrontend::new()
                .extract(samples.as_ref())
                .map_err(|error| GraniteSpeechGgmlExecutorError::FrontendFailed {
                    reason: error.to_string(),
                })
        };
        // KWB (keyword-list biasing): the model's own documented prompt
        // convention -- "transcribe the speech to text. Keywords: <kw1>,
        // <kw2>, ..." -- not a decode-time logit bias (see the family's
        // end-to-end KWB test). `phrase_bias`'s configured phrases become
        // the `Keywords:` suffix when present.
        let bias = request
            .request_options
            .phrase_bias
            .as_ref()
            .filter(|bias| !bias.is_empty());
        let default_prompt = bias.is_none();
        let prompt_text = build_granite_speech_prompt_text(bias);
        let kv_capacity = GraniteSpeechKvCacheCapacity::from_decoder_state(&request.decoder_state)
            .and_then(|capacity| {
                capacity.validate_hard_cap(super::capacity::GRANITE_SPEECH_DECODER_MAX_POSITIONS)
            })
            .map_err(|source| GraniteSpeechGgmlExecutorError::DecoderStateCapacity { source })?;
        let control = Arc::clone(&request.execution_context.control);
        let decode_work_progress = request
            .execution_context
            .decode_work_progress_observer()
            .cloned();
        let unstable_decode_text = request
            .execution_context
            .unstable_decode_text_observer()
            .cloned();
        let encode = move |prepared: &mut Encoder,
                           _: &model::Model,
                           (features, frames): (Vec<f32>, usize)| {
            let encoder_result =
                prepared
                    .encoder
                    .encode(&prepared.encoder_config, &features, frames);
            let encoder_release = prepared.encoder.release_transient_compute_memory();
            let encoder_output = match (encoder_result, encoder_release) {
                (Ok(output), Ok(())) => output,
                (Err(error), _) | (Ok(_), Err(error)) => {
                    return Err(GraniteSpeechGgmlExecutorError::EncoderFailed {
                        reason: error.to_string(),
                    });
                }
            };
            let projector_result = prepared.projector.project(
                &prepared.projector_config,
                &encoder_output.encoder_out,
                encoder_output.frames,
            );
            let projector_release = prepared.projector.release_transient_compute_memory();
            let projector_output = match (projector_result, projector_release) {
                (Ok(output), Ok(())) => output,
                (Err(error), _) | (Ok(_), Err(error)) => {
                    return Err(GraniteSpeechGgmlExecutorError::ProjectorFailed {
                        reason: error.to_string(),
                    });
                }
            };
            Ok(projector_output)
        };
        let decode = move |prepared: &mut Decoder,
                           model: &model::Model,
                           projector_output: GraniteSpeechProjectorOutput| {
            let tokenizer = &model.tokenizer;
            let prompt_token_ids =
                build_audio_prompt_token_ids(tokenizer, &prompt_text, projector_output.tokens)
                    .map_err(|error| GraniteSpeechGgmlExecutorError::PromptFailed {
                        reason: error.to_string(),
                    })?;
            if default_prompt {
                // Prompt construction has verified the exact audio token count.
                let _ = model
                    .default_prompt_tokens
                    .set(prompt_token_ids.len() - projector_output.tokens);
            }
            let measured_positions =
                crate::capacity::topology::causal_prefix_positions_with_context_cap(
                    super::capacity::GRANITE_SPEECH_SELF_KV_STATE_ID,
                    prompt_token_ids.len(),
                    GRANITE_SPEECH_MAX_GENERATED_TOKENS,
                    super::capacity::GRANITE_SPEECH_DECODER_MAX_POSITIONS,
                )
                .map_err(|_| {
                    GraniteSpeechGgmlExecutorError::DecoderStateCapacity {
                        source: GraniteSpeechKvCacheCapacityError::LogicalPositionOverflow,
                    }
                })?;
            let kv_capacity = kv_capacity
                .validate_measured_logical_positions(measured_positions)
                .map_err(
                    |source| GraniteSpeechGgmlExecutorError::DecoderStateCapacity { source },
                )?;
            let decode_config = BuiltinSeq2SeqDecodePolicyConfigInput {
                initial_prompt_tokens: prompt_token_ids.clone(),
                eot_token_id: GRANITE_SPEECH_EOT_TOKEN_ID,
                vocab_size: prepared.config.vocab_size,
                max_generated_tokens: GRANITE_SPEECH_MAX_GENERATED_TOKENS,
            };
            let decode_text_token_ids =
                |token_ids: &[u32]| -> Result<String, Seq2SeqGreedyDecodeError> {
                    tokenizer.decode_text_token_ids(token_ids).map_err(|error| {
                        Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                            reason: error.to_string(),
                        }
                    })
                };
            let mut step_executor = GraniteSpeechResidentAudioDecodeStepExecutor::new(
                &mut prepared.session,
                &prepared.embed_table,
                prompt_token_ids,
                projector_output.projected,
                kv_capacity,
            );
            let result = run_builtin_seq2seq_decode_policy(
                GRANITE_SPEECH_DECODE_POLICY_ID,
                &decode_config,
                &(),
                None,
                &mut step_executor,
                &decode_text_token_ids,
                &control,
                decode_work_progress.as_ref(),
                unstable_decode_text.as_ref(),
            )
            .map_err(decode_error);
            prepared.session.release_session_scoped_buffers();
            result
        };
        let result = if let Some(session) = session {
            session.run(prepare()?, encode, decode)?
        } else {
            let stages = GraniteStages(request.resolved_runtime);
            let cpu = if streaming {
                ViewCpu::Live(stages.cpu_live())
            } else {
                ViewCpu::File(stages.graph_configs())
            };
            // All three graphs bind the same whole-pack arena on this lane.
            // Dropping the encoder cannot make a too-large weight arena fit;
            // retain the decoder and let admission enforce device capacity.
            self.executor
                .execute(request, stages, cpu, false, prepare, encode, decode)?
        };
        let audio_duration_seconds = request.prepared_audio.samples_f32.len() as f32
            / request.prepared_audio.sample_rate_hz.max(1) as f32;
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription::single_segment(
                result.text,
                audio_duration_seconds,
                Vec::new(),
                None,
            ),
            carry_context: None,
            // No intra-decode timestamps -- the single segment spans the whole
            // buffer -- so the cut point has no honest second to name, same as
            // mimo-asr / firered-aed.
            decode_truncation: result.stop_reason.into_decode_truncation(None),
        })
    }
}

fn downmix_prepared_audio<'a>(audio: &'a GgmlAsrPreparedAudioView<'_>) -> Cow<'a, [f32]> {
    if audio.channels <= 1 {
        return Cow::Borrowed(audio.samples_f32.as_ref());
    }
    let channels = audio.channels as usize;
    Cow::Owned(
        audio
            .samples_f32
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect(),
    )
}

impl GgmlAsrViewExecutor for GraniteSpeechGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        GraniteSpeechGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        GRANITE_SPEECH_EXECUTOR_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        // Native KWB via the prompt convention above -- not the shared
        // decode-time phrase_bias_decode logit-boost mechanism (unused here,
        // matching AGENTS.md's per-family explicit-declaration rule: a family
        // states its own true/false, it never inherits a default).
        true
    }

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_granite_speech_decoder_state,
                super::capacity::GRANITE_SPEECH_DECODER_STATE_STREAMS,
            ),
        )
    }

    fn plan_offline_decoder_state(
        &self,
        _family: &crate::GgmlFamilyAdapterDescriptor,
        input: &GgmlAsrDecoderStatePlanningInput<'_>,
    ) -> Result<GgmlAsrDecoderState, GgmlAsrExecutionError> {
        self.plan_decoder_state(input)
    }

    fn replan_streaming_decoder_state(
        &self,
        _family: &crate::GgmlFamilyAdapterDescriptor,
        input: &GgmlAsrDecoderStatePlanningInput<'_>,
    ) -> Result<GgmlAsrDecoderState, GgmlAsrExecutionError> {
        self.plan_decoder_state(input)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, None, false)
            .map_err(request.executor_error(GgmlAsrViewExecutor::executor_id(self)))
    }

    fn unload_idle_state(&self) {
        self.executor.clear();
    }
}

const GRANITE_SPEECH_STREAMING_EXECUTOR_ID: &str =
    "granite-speech-ggml-snapshot-streaming-executor-v1";

impl crate::models::ggml_asr_executor::GgmlAsrStreamingExecutor for GraniteSpeechGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        GRANITE_SPEECH_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &crate::models::ggml_asr_executor::GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn crate::NativeAsrSession>, GgmlAsrExecutionError> {
        let fail = |error: GraniteSpeechGgmlExecutorError| {
            GgmlAsrExecutionError::executor_failed(
                GRANITE_SPEECH_STREAMING_EXECUTOR_ID,
                request.selected_family.adapter_id,
                error.to_string(),
            )
        };
        if request.selected_family.adapter_id != GRANITE_SPEECH_GGML_ADAPTER_ID {
            return Err(fail(GraniteSpeechGgmlExecutorError::AdapterMismatch {
                expected: GRANITE_SPEECH_GGML_ADAPTER_ID,
                found: request.selected_family.adapter_id.to_string(),
            }));
        }
        let sealed = is_sealed_store_source(request.runtime_source_preflight().runtime_source());
        crate::models::incremental_streaming_driver::build_seq2seq_streaming_session(
            (self.clone(), Arc::new(Mutex::new(None)), sealed),
            GRANITE_SPEECH_STREAMING_EXECUTOR_ID,
            GRANITE_SPEECH_GGML_ADAPTER_ID,
            "granite-speech",
            request,
            crate::models::incremental_streaming_driver::STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ,
            |(executor, local, sealed), request| {
                let fail = request.executor_error(GRANITE_SPEECH_STREAMING_EXECUTOR_ID);
                let checkout = || {
                    let stages = GraniteStages(request.resolved_runtime);
                    let cpu = stages.cpu_live();
                    executor
                        .executor
                        .checkout(
                            &request.verified_pack,
                            request.resolved_runtime,
                            stages,
                            // Operation admission does not wait for batch CPU permits.
                            cpu,
                            Arc::clone(&request.execution_context.control),
                        )
                        .map_err(|e| fail(e.to_string()))
                };
                if *sealed {
                    let session = checkout()?;
                    executor
                        .execute_inner(request, Some(&session), true)
                        .map_err(|e| fail(e.to_string()))
                } else {
                    let mut session = local
                        .lock()
                        .map_err(|_| fail("granite streaming session lock poisoned".to_owned()))?;
                    if session.is_none() {
                        *session = Some(checkout()?);
                    }
                    executor
                        .execute_inner(request, session.as_ref(), true)
                        .map_err(|e| fail(e.to_string()))
                }
            },
        )
    }

    fn unload_idle_state(&self) {
        self.executor.clear();
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::api::backend::{
        DecodeTruncationReason, ExecutionTarget, NATIVE_RUNTIME_MODEL_ID_AUTO, NativeBackend,
        TranscriptionBackend, TranscriptionRequest,
    };
    use crate::arch::builtin_adapter_descriptor;
    use crate::models::ggml_asr_executor::GgmlAsrBackendPreference;
    use crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason;
    use crate::{LongFormMode, LongFormOptions};

    #[test]
    fn streaming_start_does_not_load_granite_model() {
        use crate::models::ggml_asr_executor::GgmlAsrStreamingExecutor;
        let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
            GgmlAsrBackendPreference::CpuOnly.request_backend_override(),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        let request = crate::models::ggml_asr_executor::GgmlAsrStreamingSessionRequest {
            execution_services:
                crate::models::native_execution_services::test_native_execution_services(),
            decoder_state: crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
            verified_pack: crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight(),
                crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
            ),
            selected_family: builtin_adapter_descriptor(
                crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
            ),
            request_options: Default::default(),
            configured_diarize: false,
            backend_preference: GgmlAsrBackendPreference::CpuOnly,
            resolved_runtime,
            execution_lane: crate::models::native_execution_services::current_execution_lane_key(
                resolved_runtime.backend(),
            ),
            final_text_processor: None,
            session_context: crate::NativeAsrSessionContext::new("granite_lazy_start"),
            session_config: crate::NativeAsrStreamingSessionConfig::new()
                .with_partial_results(true)
                .into(),
        };
        let result = GraniteSpeechGgmlExecutor::default().start_streaming_session(&request);
        assert!(
            result.is_ok(),
            "starting should not load the intentionally invalid model: {:?}",
            result.err()
        );
    }

    #[test]
    fn granite_uses_the_shared_output_and_reuse_sensitive_key() {
        use crate::ggml_runtime::{AutoGpuPolicy, GgmlDecodeOutputContract};
        let proof = crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight();
        let key = |resolved| -> GraniteSpeechPreparedRuntimeCacheKey {
            ModelExecutor::<GraniteStages>::session_key(
                &proof,
                resolved,
                &GraniteStages(resolved),
                false,
            )
        };
        let serial = ResolvedFamilyRuntimeInput::resolve(None, AutoGpuPolicy::Never);
        let scores = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
            None,
            AutoGpuPolicy::Never,
            GgmlDecodeOutputContract::CompleteScores,
        );
        assert_ne!(key(serial), key(scores));
        assert_ne!(key(serial), key(serial.for_serial_cpu_seq2seq()));
    }

    /// Points at a real converted granite-speech `.oasr` pack via
    /// `OPENASR_GRANITE_SPEECH_PACK`. Loading it mmaps + touches a multi-GB
    /// file plus materializes the f16 token-embedding table -- a real memory
    /// commitment, not a network fetch -- so this stays `#[ignore]`d and skips
    /// silently when the env var is unset (same convention as firered-llm's
    /// own dev-pack test) rather than gating CI on a private multi-GB artifact.
    fn dev_pack_path() -> Option<PathBuf> {
        match crate::testing::external_test_fixture_path(
            "OPENASR_GRANITE_SPEECH_PACK",
            "granite-speech .oasr pack",
        ) {
            Ok(path) => Some(path),
            Err(skip) => {
                eprintln!("skipping: {skip}");
                None
            }
        }
    }

    fn jfk_wav_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav")
    }

    fn english_longform_fixture() -> (tempfile::TempDir, PathBuf) {
        // Granite's catalog does not advertise Chinese. Exercise longform with
        // supported speech, keeping each committed JFK clip whole inside a
        // 15-second window. The upstream model can omit a repeated utterance
        // inside one longer window; this gate isolates cross-window assembly.
        let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            jfk_wav_path(),
            "Granite longform fixture",
            "Granite longform fixture",
        )
        .unwrap();
        let block_len = 15 * 16000;
        assert!(samples.len() < block_len);
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("jfk-three-clips.wav");
        let data_bytes = u32::try_from(3 * block_len * 2).unwrap();
        let mut bytes = Vec::with_capacity(data_bytes as usize + 44);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(data_bytes + 36).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&16000u32.to_le_bytes());
        bytes.extend_from_slice(&32000u32.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for _ in 0..3 {
            for sample in samples
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0.0, block_len - samples.len()))
            {
                bytes.extend_from_slice(&((sample * 32768.0) as i16).to_le_bytes());
            }
        }
        std::fs::write(&path, bytes).unwrap();
        (directory, path)
    }

    const JFK_REFERENCE_TRANSCRIPT: &str = "and so my fellow americans ask not what your country can do for you ask what you can do for your country";
    /// Each complete English fixture clip contains this anchor once.
    const JFK_ANCHOR_PHRASE: &str = "ask not what your country can do for you";

    /// Generation budget backstop the executor hands the shared greedy driver.
    /// Multi-minute audio is NOT served by raising this -- it is served by the
    /// SharedWindow longform slicer keeping each buffer inside one decode's
    /// budget. Pinning the number here keeps the audit form and the code from
    /// drifting independently.
    #[test]
    fn generation_budget_backstop_is_finite_and_not_a_longform_substitute() {
        // Pin the published backstop: audit form + long-audio degradation gate
        // assume this exact figure. Multi-minute audio is served by the
        // SharedWindow slicer, not by raising this into the thousands.
        const {
            assert!(GRANITE_SPEECH_MAX_GENERATED_TOKENS == 256);
            assert!(GRANITE_SPEECH_MAX_GENERATED_TOKENS < 1024);
        }
    }

    #[test]
    fn mono_frontend_borrows_the_prepared_pcm_backing() {
        let backing = crate::PcmBuffer::from_vec(vec![0.25, -0.5, 0.75]);
        let prepared = GgmlAsrPreparedAudioView::mono_16khz_shared(backing.full_slice());
        let samples = downmix_prepared_audio(&prepared);

        assert!(matches!(samples, Cow::Borrowed(_)));
        assert_eq!(samples.as_ptr(), prepared.samples_f32.as_ptr());
    }

    #[test]
    fn multichannel_frontend_owns_only_the_required_downmix() {
        let backing = crate::PcmBuffer::from_vec(vec![1.0, 3.0, -1.0, 1.0]);
        let prepared = GgmlAsrPreparedAudioView {
            sample_rate_hz: 16_000,
            channels: 2,
            samples_f32: backing.full_slice().into(),
        };
        let samples = downmix_prepared_audio(&prepared);

        assert!(matches!(samples, Cow::Owned(_)));
        assert_eq!(samples.as_ref(), &[2.0, 0.0]);
    }

    /// The executor lifts every driver stop reason through
    /// `into_decode_truncation` so a truncated decode cannot be laundered into a
    /// normal success. Weight-free contract test: the mapping itself, which is
    /// the only place a silent-truncation regression can hide on this family.
    #[test]
    fn stop_reason_maps_to_visible_decode_truncation() {
        assert!(
            Seq2SeqGreedyDecodeStopReason::StopToken
                .into_decode_truncation(None)
                .is_none(),
            "a clean EOT must not mark the transcript truncated"
        );

        let guard = Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard
            .into_decode_truncation(None)
            .expect("guard trip must surface");
        assert_eq!(guard.reason, DecodeTruncationReason::DegenerateRepeatGuard);
        assert!(Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard.is_truncated());

        let budget = Seq2SeqGreedyDecodeStopReason::BudgetExhausted
            .into_decode_truncation(None)
            .expect("budget exhaustion must surface");
        assert_eq!(budget.reason, DecodeTruncationReason::BudgetExhausted);
        assert!(Seq2SeqGreedyDecodeStopReason::BudgetExhausted.is_truncated());

        // Granite has no honest intra-decode time anchor (one segment spans the
        // whole buffer), so the cut point stays None -- same as mimo/firered.
        // Presence of the truncation entry is the load-bearing signal.
        assert!(guard.transcript_covers_up_to_seconds.is_none());
        assert!(budget.transcript_covers_up_to_seconds.is_none());
    }

    fn transcribe_twice_with_pack(
        backend_preference: GgmlAsrBackendPreference,
    ) -> (String, String) {
        let pack_path =
            dev_pack_path().expect("Granite reuse test requires OPENASR_GRANITE_SPEECH_PACK");
        let home = tempfile::tempdir().unwrap();
        let root = home.path().join("models");
        let installed = crate::content_store::admit_file(&pack_path, &root, |_| Ok(())).unwrap();
        crate::test_process_env::with_test_process_env(
            [
                ("OPENASR_HOME", Some(home.path().as_os_str().to_owned())),
                ("OPENASR_MODELS_DIR", Some(root.into_os_string())),
            ],
            || transcribe_twice_sealed(&installed.object_path, backend_preference),
        )
    }

    fn transcribe_twice_sealed(
        pack_path: &std::path::Path,
        backend_preference: GgmlAsrBackendPreference,
    ) -> (String, String) {
        let wav_path = jfk_wav_path();
        let backend = crate::NativeBackend::for_pack_test();
        let executor = GraniteSpeechGgmlExecutor::default();
        let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            wav_path,
            "granite-speech e2e test",
            "granite-speech e2e test",
        )
        .expect("load wav fixture");
        let runtime_source_preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index(
                pack_path,
            )
            .expect("granite runtime must pass preflight");

        let resolved_runtime = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
            backend_preference.request_backend_override(),
            crate::arch::family_auto_gpu_policy_for_model_architecture(
                crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
            ),
        );
        if backend_preference == GgmlAsrBackendPreference::Accelerated {
            assert!(
                resolved_runtime.backend().is_gpu_class(),
                "accelerated Granite acceptance must resolve to a GPU-class backend"
            );
            #[cfg(target_os = "macos")]
            assert_eq!(
                resolved_runtime.backend(),
                crate::ggml_runtime::GgmlCpuGraphBackend::Metal,
                "macOS Granite Metal acceptance must not silently run another backend"
            );
        }
        let mut request = GgmlAsrExecutionViewRequest {
            execution_services: backend.execution_services().clone(),
            decoder_state: crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
            verified_pack: crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                runtime_source_preflight,
                crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
            ),
            selected_family: builtin_adapter_descriptor(
                crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
            ),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(samples),
            request_options: Default::default(),
            backend_preference,
            resolved_runtime,
            execution_context: std::sync::Arc::new(crate::RequestExecutionContext::uncancellable(
                "test fixture",
            )),
        };
        request.decoder_state = {
            let planning_input = crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput::for_offline_view_request(
                request.runtime_source_preflight(),
                &request.prepared_audio,
                &request.request_options,
                request.resolved_runtime.backend(),
            )
            .expect("build Granite decoder-state planning input");
            executor
                .decoder_state_contract(&request.selected_family)
                .expect("load Granite decoder-state contract")
                .plan(&planning_input)
                .expect("plan Granite decoder state")
        };
        let _backend_guard = crate::ggml_runtime::install_request_backend_override(
            request.backend_preference.request_backend_override(),
        );

        let transcribe = || {
            let _context = backend.begin_executor_fixture_request();
            let result = executor
                .execute_view(&request)
                .expect("granite-speech transcribe");
            // Single-pass path: a clean EOT leaves decode_truncation unset. If the
            // driver ever trips the budget/guard on short JFK audio, surface it
            // rather than silently returning a short "success" string.
            assert!(
                result.decode_truncation.is_none(),
                "short JFK fixture must finish on EOT, not truncate: {:?}",
                result.decode_truncation
            );
            result.transcription.text
        };
        let first_text = transcribe();
        let first = backend.execution_services().runtime_receipts().snapshot();
        let input = GgmlAsrDecoderStatePlanningInput::for_offline_view_request(
            request.runtime_source_preflight(),
            &request.prepared_audio,
            &request.request_options,
            request.resolved_runtime.backend(),
        )
        .unwrap();
        assert!(
            executor
                .executor
                .ready_model(input.preflight, input.backend)
                .is_some()
        );
        assert_eq!(
            executor.plan_decoder_state(&input).unwrap(),
            request.decoder_state
        );
        let second_text = transcribe();
        backend.assert_fixture_actor_reused("openasr-granite-speech-runtime-owner", &first);
        (first_text, second_text)
    }

    /// Count case-insensitive non-overlapping occurrences of `needle` in `hay`.
    fn count_phrase_occurrences(hay: &str, needle: &str) -> usize {
        let hay_l = hay.to_lowercase();
        let needle_l = needle.to_lowercase();
        if needle_l.is_empty() {
            return 0;
        }
        let mut count = 0usize;
        let mut start = 0usize;
        while let Some(offset) = hay_l[start..].find(&needle_l) {
            count += 1;
            start += offset + needle_l.len();
        }
        count
    }

    /// True when a medium-length token window repeats back-to-back enough times
    /// to indicate a runaway decode loop rather than ordinary seam overlap.
    fn has_pathological_token_run(text: &str) -> bool {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        if tokens.len() < 16 {
            return false;
        }
        // 4-token window repeating 6+ times consecutively is not human speech.
        const WINDOW: usize = 4;
        const MIN_REPEATS: usize = 6;
        if tokens.len() < WINDOW * MIN_REPEATS {
            return false;
        }
        let mut i = 0usize;
        while i + WINDOW * MIN_REPEATS <= tokens.len() {
            let pattern = &tokens[i..i + WINDOW];
            let mut repeats = 1usize;
            let mut cursor = i + WINDOW;
            while cursor + WINDOW <= tokens.len() && &tokens[cursor..cursor + WINDOW] == pattern {
                repeats += 1;
                cursor += WINDOW;
            }
            if repeats >= MIN_REPEATS {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Full native longform path (not the low-level single-buffer executor): the
    /// SharedWindow slicer must split three complete JFK clips (45s) into
    /// multiple chunks, assemble a multi-clip transcript without pathological
    /// repetition, and never claim success while a slice hit the 256-token
    /// budget or the degenerate-loop guard without recording it on
    /// `truncated_decodes`.
    #[test]
    #[ignore = "requires a private multi-GB granite-speech .oasr pack via \
                OPENASR_GRANITE_SPEECH_PACK; runs the real native longform path on \
                three committed JFK clips (multi-slice, CPU)"]
    fn longform_multi_slice_avoids_repetition_and_silent_truncation() {
        let Some(pack_path) = dev_pack_path() else {
            return;
        };
        let (_fixture_directory, audio) = english_longform_fixture();

        // Keep one complete utterance per window to isolate assembly from the
        // upstream model's within-window repeated-speech accuracy limitation.
        let longform = LongFormOptions {
            mode: LongFormMode::Fixed,
            chunk_seconds: 15.0,
            overlap_seconds: 0.0,
            padding_seconds: 0.0,
            // Granite has no token-history producer. Deliberately request carry
            // here so the architecture policy must normalize it off on the
            // production path.
            carry_prompt_across_slices: true,
            ..LongFormOptions::default()
        };
        let request = TranscriptionRequest::new(audio, NATIVE_RUNTIME_MODEL_ID_AUTO)
            .with_model_pack_path(Some(pack_path))
            .with_execution_target(Some(ExecutionTarget::Cpu))
            .with_longform(Some(longform));
        let transcription = NativeBackend::new(
            crate::models::native_execution_services::test_native_execution_services(),
        )
        .transcribe(request)
        .expect("granite-speech longform native transcribe");

        let longform_meta = transcription
            .longform
            .as_ref()
            .expect("longform metadata must be present on a multi-slice run");
        assert!(
            longform_meta.chunk_count == 3,
            "45s fixture must have three 15s windows, got chunk_count={}",
            longform_meta.chunk_count
        );

        let text = transcription.text.trim();
        assert!(!text.is_empty(), "longform transcript must be non-empty");
        eprintln!(
            "granite-speech longform: chunk_count={} truncated={} text_chars={} text={text:?}",
            longform_meta.chunk_count,
            transcription.is_truncated(),
            text.len(),
        );

        // Truncation visibility: either every slice finished on EOT (happy path
        // for this fixture), or any budget/guard stop is recorded on the
        // transcript. Claiming success with a short string and an empty
        // truncated_decodes list is the silent-truncation defect.
        if transcription.is_truncated() {
            assert!(
                !transcription.truncated_decodes.is_empty(),
                "is_truncated() without truncated_decodes entries"
            );
            for entry in &transcription.truncated_decodes {
                assert!(
                    matches!(
                        entry.truncation.reason,
                        DecodeTruncationReason::BudgetExhausted
                            | DecodeTruncationReason::DegenerateRepeatGuard
                    ),
                    "unexpected truncation reason: {:?}",
                    entry.truncation.reason
                );
            }
            // A truncated multi-slice run is still a degradation we want the
            // audit to see -- fail the gate so it cannot be marked Supported
            // while this fixture trips the budget/guard.
            panic!(
                "longform fixture truncated on one or more slices: {:?}; \
                 multi-slice path must finish this 45s recording without hitting \
                 the 256-token backstop or the degenerate-loop guard",
                transcription.truncated_decodes
            );
        }

        assert!(
            !has_pathological_token_run(text),
            "pathological consecutive n-gram run in longform transcript: {text:?}"
        );

        // All three utterances must survive, without omission or duplication.
        let jfk_hits = count_phrase_occurrences(text, JFK_ANCHOR_PHRASE);
        assert!(
            jfk_hits == 3,
            "JFK anchor should appear exactly 3 times; got {jfk_hits} in {text:?}"
        );
    }

    /// Cross-backend parity skeleton on a medium multi-slice fixture. Compares
    /// CPU vs Accelerated (Metal on macOS) transcripts under the same Fixed
    /// longform plan. Not a bit-exact logits gate -- greedy text equivalence is
    /// the external contract, matching the short JFK Metal/CPU acceptance.
    #[test]
    #[ignore = "requires a private multi-GB granite-speech .oasr pack via \
                OPENASR_GRANITE_SPEECH_PACK and a GPU-class host; runs CPU + \
                Accelerated native longform on three committed JFK clips"]
    fn longform_cpu_vs_accelerated_transcript_parity() {
        let Some(pack_path) = dev_pack_path() else {
            return;
        };
        let (_fixture_directory, audio) = english_longform_fixture();

        let longform = LongFormOptions {
            mode: LongFormMode::Fixed,
            chunk_seconds: 15.0,
            overlap_seconds: 0.0,
            padding_seconds: 0.0,
            carry_prompt_across_slices: true,
            ..LongFormOptions::default()
        };

        let transcribe = |target: ExecutionTarget| {
            NativeBackend::new(
                crate::models::native_execution_services::test_native_execution_services(),
            )
            .transcribe(
                TranscriptionRequest::new(audio.clone(), NATIVE_RUNTIME_MODEL_ID_AUTO)
                    .with_model_pack_path(Some(pack_path.clone()))
                    .with_execution_target(Some(target.clone()))
                    .with_longform(Some(longform.clone())),
            )
            .unwrap_or_else(|error| panic!("{target:?} longform failed: {error}"))
        };

        let cpu = transcribe(ExecutionTarget::Cpu);
        let accelerated = transcribe(ExecutionTarget::Accelerated);

        assert!(
            cpu.longform.as_ref().map(|m| m.chunk_count).unwrap_or(0) >= 2,
            "CPU longform must multi-slice"
        );
        assert_eq!(
            cpu.longform.as_ref().map(|m| m.chunk_count),
            accelerated.longform.as_ref().map(|m| m.chunk_count),
            "CPU and Accelerated must share the same slice plan shape"
        );
        assert!(
            !cpu.is_truncated() && !accelerated.is_truncated(),
            "parity gate requires both backends finish without truncation; cpu={:?} accel={:?}",
            cpu.truncated_decodes,
            accelerated.truncated_decodes
        );

        let cpu_text = cpu.text.trim();
        let accel_text = accelerated.text.trim();
        eprintln!("granite longform CPU text:  {cpu_text:?}");
        eprintln!("granite longform Accel text:{accel_text:?}");
        assert_eq!(
            cpu_text, accel_text,
            "CPU and Accelerated longform transcripts must match under greedy decode"
        );
    }

    /// Resident prepared-runtime pool regression: calling `execute()` twice in
    /// a row against the same pack content and execution lane must reuse the
    /// executor-owned actor on the second call and still
    /// produce a byte-identical transcript to the first (cache-miss/build)
    /// call. This is the load-bearing correctness gate for the resident cache:
    /// the second decode reuses a logically reset session. The selected backend
    /// plan owns graph/KV reuse policy; this gate checks observable text across
    /// both cold and warm prepared runtimes.
    ///
    /// Transcript-vs-reference correctness (that the decode produces the RIGHT
    /// text) is covered by the reference fixtures and the bit-exact
    /// incremental-session gate in `decode_session`; this test isolates the
    /// "reuse == fresh" invariant the resident cache adds, which those do not
    /// exercise.
    #[test]
    #[ignore = "requires a private multi-GB granite-speech .oasr pack via \
                OPENASR_GRANITE_SPEECH_PACK and a Metal-capable host"]
    fn metal_prepared_runtime_matches_reference_cold_and_warm() {
        let (first_text, second_text) =
            transcribe_twice_with_pack(GgmlAsrBackendPreference::Accelerated);
        // Metal and CPU use different parallel reduction orders, so their f32
        // logits are not expected to be bit-identical. The load-bearing external
        // equivalence is the greedy token sequence rendered as the known JFK
        // reference transcript, for both the cold graph build and the warm reuse.
        assert_eq!(
            first_text, JFK_REFERENCE_TRANSCRIPT,
            "cold Metal transcript"
        );
        assert_eq!(
            second_text, JFK_REFERENCE_TRANSCRIPT,
            "warm Metal transcript"
        );
        assert_eq!(
            first_text, second_text,
            "warm resident graph reuse must preserve the cold greedy transcript"
        );
    }

    #[test]
    fn audio_within_derived_capacity_is_accepted() {
        use super::super::capacity::{
            GRANITE_SPEECH_MAX_INPUT_SAMPLES, GRANITE_SPEECH_SAMPLE_RATE_HZ,
        };
        ensure_audio_within_capacity(0).expect("empty buffer");
        ensure_audio_within_capacity(30 * GRANITE_SPEECH_SAMPLE_RATE_HZ as usize)
            .expect("shared-window slice");
        ensure_audio_within_capacity(GRANITE_SPEECH_MAX_INPUT_SAMPLES)
            .expect("exactly at the derived limit must pass (strict >)");
    }

    #[test]
    fn audio_past_derived_capacity_fails_closed_with_typed_error() {
        use super::super::capacity::{
            GRANITE_SPEECH_DECODER_MAX_POSITIONS, GRANITE_SPEECH_MAX_INPUT_SAMPLES,
            GRANITE_SPEECH_MAX_INPUT_SECONDS, GRANITE_SPEECH_SAMPLE_RATE_HZ,
            granite_speech_audio_tokens_per_second,
        };
        let over = GRANITE_SPEECH_MAX_INPUT_SAMPLES + 1;
        let err = ensure_audio_within_capacity(over).expect_err("over-limit must fail closed");
        let message = err.to_string();
        match err {
            GraniteSpeechGgmlExecutorError::AudioTooLong {
                seconds,
                limit,
                ctx,
                rate,
            } => {
                assert!(seconds > GRANITE_SPEECH_MAX_INPUT_SECONDS as f32);
                assert_eq!(limit, GRANITE_SPEECH_MAX_INPUT_SECONDS as f32);
                assert_eq!(ctx, GRANITE_SPEECH_DECODER_MAX_POSITIONS);
                assert_eq!(rate, granite_speech_audio_tokens_per_second());
            }
            other => panic!("expected AudioTooLong, got {other}"),
        }
        assert!(
            message.contains("exceeds the derived"),
            "error text must name the derived cap: {message}"
        );
        assert!(
            message.contains("381"),
            "error text must surface the numeric limit: {message}"
        );
        // A multi-minute buffer that would previously have run OOD against the
        // 4096-token context must also hit the same typed path.
        let long = ensure_audio_within_capacity(600 * GRANITE_SPEECH_SAMPLE_RATE_HZ as usize)
            .expect_err("10-minute buffer");
        assert!(matches!(
            long,
            GraniteSpeechGgmlExecutorError::AudioTooLong { .. }
        ));
    }

    #[test]
    #[ignore = "requires a private multi-GB granite-speech .oasr pack via \
                OPENASR_GRANITE_SPEECH_PACK"]
    fn resident_prepared_runtime_reuse_across_consecutive_calls_stays_byte_identical() {
        let (first_text, second_text) =
            transcribe_twice_with_pack(GgmlAsrBackendPreference::CpuOnly);
        assert!(
            !first_text.trim().is_empty(),
            "first (cache-miss/build) transcript must be non-empty"
        );
        assert_eq!(
            first_text, second_text,
            "second execute() (a resident prepared-runtime cache hit) must match the first \
             (cache-miss/build) call byte-for-byte"
        );
    }
}
