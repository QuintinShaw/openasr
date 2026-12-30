//! funasr-nano dedicated executor: fbank+LFR frontend (`sensevoice` WavFrontend,
//! NO CMVN -- Fun-ASR-Nano runs directly on fbank+LFR) -> the SAN-M
//! [`encoder_graph`] (eps 1e-5, hidden-state output) -> the 2-layer transformer
//! [`adapter_graph`] -> low-frame-rate audio-token truncation -> ChatML+audio
//! splice ([`decode_prompt`] + `crate::nn::causal_lm::build_qwen3_prompt_embeddings_with_audio_splice`)
//! -> Qwen3-0.6B [`llm_transformer`] prefill/decode, driven through the ONE
//! shared greedy decode loop (`models::decode_policy_component_registry::
//! run_builtin_seq2seq_decode_policy`) via a `Seq2SeqGreedyDecodeStepExecutor`
//! shared with Qwen audio decoders -- never a hand-rolled argmax loop (the repo's
//! `model-integration-shared-driver` invariant, see `AGENTS.md`).

#![allow(dead_code)]

use std::sync::Arc;

use thiserror::Error;

use crate::NativeAsrError;
use crate::NativeAsrSession;
use crate::api::backend::Transcription;
use crate::arch::FUNASR_NANO_DECODE_POLICY_ID;
use crate::device::execution_policy::ExecutionPlacement;
#[cfg(test)]
use crate::device::execution_route::ExecutionProvider;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlDecodeOutputPlan, RequestBackendPreference, request_backend_override,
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
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SealedModelCache, SealedModelCacheError, SealedModelTicket,
    Session, SessionCheckout, SessionError, SessionPool, SessionPoolLimits, SessionRequest, Stage,
};
use crate::models::native_execution_services::{
    ExecutionLaneKey, current_execution_lane_key, current_execution_placement,
};
use crate::models::prepared_runtime_cache::{PreparedRuntimeHandle, PreparedRuntimeQuoteContext};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::sensevoice::encoder_graph::build_sensevoice_encoder_input;
use crate::models::sensevoice::frontend::{SenseVoiceFbankFrontend, apply_lfr};
use crate::models::sensevoice::graph_config::sensevoice_encoder_graph_config;
use crate::models::seq2seq_greedy_decode::{Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryOwner,
};
use crate::nn::causal_lm::qwen_decoder_graph_config;
use crate::nn::causal_lm::{
    Qwen3AsrKvCacheCapacity, Qwen3AsrKvCacheCapacityError, Qwen3AsrPromptTokenInput,
};

use super::adapter_graph::FunasrNanoAdapterGraph;
use super::decode_prompt::{build_funasr_nano_decode_prompt, funasr_nano_audio_token_count};
use super::encoder_graph::FunasrNanoEncoderGraph;
use super::llm_transformer::FunasrNanoDecoderRuntime;
use super::runtime_contract::{
    FunasrNanoDecoderMetadata, parse_funasr_nano_adapter_metadata,
    parse_funasr_nano_decoder_metadata, parse_funasr_nano_encoder_metadata,
};
use super::tokenizer::FunasrNanoTokenizer;

const FUNASR_NANO_EXECUTOR_ID: &str = crate::arch::FUNASR_NANO_EXECUTOR_COMPONENT_ID;
const FUNASR_NANO_STREAMING_EXECUTOR_ID: &str = "funasr-nano-ggml-snapshot-streaming-executor-v1";
/// Upstream single-utterance hard cap (the official runtime warns that a single
/// clip beyond ~40s greedily repeats out of distribution; `--chunk 15` fixes
/// it). The executor fails closed rather than silently running an OOD
/// multi-minute prefill; longer audio is the shared longform slicing
/// orchestrator's job (see the `ConservativeSeq2SeqV1` longform profile).
pub(crate) const FUNASR_NANO_MAX_INPUT_SECONDS: f32 = 40.0;
/// Fail-closed backstop against a non-terminating decode -- greedy decode stops
/// at `<|im_end|>` well before this in practice. The decoder-state topology
/// reserves the same limit.
pub(crate) const FUNASR_NANO_MAX_GENERATED_TOKENS: usize = 512;

type FunasrNanoEncoderAdapterRuntimeCacheKey = (PackContentKey, ExecutionLaneKey);
type FunasrNanoDecoderRuntimeCacheKey = (PackContentKey, ExecutionLaneKey, GgmlDecodeOutputPlan);

/// Resident encoder-side runtime: the SAN-M encoder graph + transformer
/// adaptor with their weights already uploaded to (or bound zero-copy in)
/// backend memory. It is owned by a finite service-root actor pool so each
/// graph remains on the thread that created it while repeat requests reuse
/// the immutable weights and only rebuild transient forward graphs.
struct FunasrNanoEncoderAdapterRuntime {
    encoder: FunasrNanoEncoderGraph,
    adapter: FunasrNanoAdapterGraph,
}

type FunasrNanoEncoderAdapterRuntimePool =
    SessionPool<FunasrNanoEncoderAdapterRuntimeCacheKey, FunasrNanoEncoderAdapterRuntime>;
type FunasrNanoDecoderRuntimePool =
    SessionPool<FunasrNanoDecoderRuntimeCacheKey, FunasrNanoDecoderRuntime>;
type FunasrNanoEncoderAdapterRuntimeActor =
    SessionCheckout<FunasrNanoEncoderAdapterRuntimeCacheKey, FunasrNanoEncoderAdapterRuntime>;
type FunasrNanoDecoderRuntimeActor =
    SessionCheckout<FunasrNanoDecoderRuntimeCacheKey, FunasrNanoDecoderRuntime>;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FunasrNanoUnifiedRuntimeCacheKey {
    content: PackContentKey,
    lane: ExecutionLaneKey,
    output_plan: GgmlDecodeOutputPlan,
    reuse: crate::ggml_runtime::GgmlDecodeReuseMode,
}

struct FunasrNanoUnifiedRuntime {
    audio: FunasrNanoEncoderAdapterRuntime,
    // GPU admits only the decoder after building both audio graphs. CPU
    // charges the decoder to the enclosing session transaction instead.
    decoder: SystemMemoryOwner<FunasrNanoDecoderRuntime>,
    // Retain the admitted proof as long as any graph borrows its mapping.
    _model: Option<PreparedRuntimeHandle<LoadedModel<FunasrNanoTokenizer>>>,
}

type FunasrNanoUnifiedRuntimePool =
    SessionPool<FunasrNanoUnifiedRuntimeCacheKey, FunasrNanoUnifiedRuntime>;

enum FunasrNanoUnifiedRuntimeActor {
    Cpu(Session<FunasrNanoUnifiedRuntimeCacheKey, FunasrNanoUnifiedRuntime>),
    Gpu(SessionCheckout<FunasrNanoUnifiedRuntimeCacheKey, FunasrNanoUnifiedRuntime>),
}

impl FunasrNanoUnifiedRuntimeActor {
    fn run<O: Send + 'static, E: Send + 'static>(
        &self,
        stage: Stage,
        job: impl FnOnce(&mut FunasrNanoUnifiedRuntime) -> Result<O, E> + Send + 'static,
    ) -> Result<Result<O, E>, SessionError> {
        match self {
            Self::Cpu(session) => session.run(stage, job),
            Self::Gpu(actor) => actor.call_mut_fallible(job),
        }
    }
}

#[derive(Debug, Error)]
enum FunasrNanoExecutorError {
    #[error("funasr-nano executor requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: String,
    },
    #[error("funasr-nano runtime metadata contract failed: {reason}")]
    RuntimeContractViolation { reason: String },
    #[error("funasr-nano tokenizer materialization failed: {reason}")]
    TokenizerBuildFailed { reason: String },
    #[error("funasr-nano audio duration {seconds:.1}s exceeds the upstream {limit:.0}s hard cap")]
    AudioTooLong { seconds: f32, limit: f32 },
    #[error("funasr-nano frontend failed: {reason}")]
    FrontendFailed { reason: String },
    #[error("funasr-nano encoder failed: {reason}")]
    EncoderFailed { reason: String },
    #[error("funasr-nano adapter failed: {reason}")]
    AdapterFailed { reason: String },
    #[error("funasr-nano decode prompt failed: {reason}")]
    DecodePromptFailed { reason: String },
    #[error("funasr-nano prompt embedding splice failed: {reason}")]
    PromptEmbeddingFailed { reason: String },
    #[error("funasr-nano decoder-state capacity contract failed: {source}")]
    DecoderStateCapacity {
        #[source]
        source: Qwen3AsrKvCacheCapacityError,
    },
    #[error("funasr-nano decoder failed: {reason}")]
    DecoderFailed { reason: String },
    #[error("funasr-nano {stage} runtime ownership failed: {reason}")]
    RuntimeOwnershipFailed { stage: &'static str, reason: String },
    #[error("funasr-nano greedy decode failed: {reason}")]
    GreedyDecodeFailed { reason: String },
}

const FUNASR_NANO_RUNTIME_ACTOR_MAX_IDLE_ENTRIES: usize = 4;
const FUNASR_NANO_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY: usize = 2;

fn funasr_nano_unified_gpu_enabled(
    allow_unified_runtime: bool,
    backend: GgmlCpuGraphBackend,
    backend_preference: Option<&RequestBackendPreference>,
    placement: Option<ExecutionPlacement>,
) -> bool {
    allow_unified_runtime
        && backend == GgmlCpuGraphBackend::Gpu
        && placement == Some(ExecutionPlacement::FullDevice)
        && crate::ggml_runtime::exact_discrete_gpu_unified_owner_is_proven(backend_preference)
}

fn validate_funasr_nano_unified_runtime(
    runtime: &FunasrNanoUnifiedRuntime,
    backend: GgmlCpuGraphBackend,
) -> Result<(), FunasrNanoExecutorError> {
    let lanes = [
        runtime.audio.encoder.graph_lane(),
        runtime.audio.adapter.graph_lane(),
        runtime.decoder.graph_lane(),
    ];
    if lanes.iter().any(|&(actual, scheduler)| {
        actual != backend || (backend != GgmlCpuGraphBackend::Cpu && scheduler)
    }) {
        return Err(FunasrNanoExecutorError::RuntimeContractViolation {
            reason: "unified FunASR-Nano requires matching CPU or direct GPU lanes".into(),
        });
    }
    if backend == GgmlCpuGraphBackend::Cpu {
        return Ok(());
    }
    let encoder_binding = runtime
        .audio
        .encoder
        .loaded_weight_binding_identity()
        .ok_or_else(|| FunasrNanoExecutorError::RuntimeContractViolation {
            reason: "unified FunASR-Nano encoder did not retain a loaded weight binding"
                .to_string(),
        })?;
    let adapter_binding = runtime.audio.adapter.loaded_weight_binding_identity();
    let decoder_binding = runtime
        .decoder
        .loaded_weight_binding_identity()
        .ok_or_else(|| FunasrNanoExecutorError::RuntimeContractViolation {
            reason: "unified FunASR-Nano decoder did not retain a loaded weight binding"
                .to_string(),
        })?;
    if encoder_binding != adapter_binding || encoder_binding != decoder_binding {
        return Err(FunasrNanoExecutorError::RuntimeContractViolation {
            reason: "unified FunASR-Nano runtime did not coalesce its pack-wide weight binding"
                .to_string(),
        });
    }
    Ok(())
}

fn funasr_nano_decoder_system_memory_quote(
    preflight: &crate::GgufRuntimeSourcePreflight,
    metadata: FunasrNanoDecoderMetadata,
    backend: GgmlCpuGraphBackend,
) -> Result<SystemMemoryAllocationQuote, FunasrNanoExecutorError> {
    let reader =
        crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(preflight)
            .map_err(|error| FunasrNanoExecutorError::RuntimeOwnershipFailed {
                stage: "decoder",
                reason: format!("decoder quote tensor reader failed: {error}"),
            })?;
    let (peak_bytes, retained_bytes) =
        super::llm_transformer::quoted_funasr_nano_decoder_system_memory_bytes(
            &reader, &metadata, backend,
        )
        .map_err(|reason| FunasrNanoExecutorError::RuntimeOwnershipFailed {
            stage: "decoder",
            reason,
        })?;
    SystemMemoryAllocationQuote::new(
        format!(
            "funasr-nano-decoder-runtime:{}",
            preflight.runtime_source.content_id()
        ),
        peak_bytes,
        retained_bytes,
    )
    .map_err(|error| FunasrNanoExecutorError::RuntimeOwnershipFailed {
        stage: "decoder",
        reason: error.to_string(),
    })
}

fn allocate_funasr_nano_decoder_runtime(
    preflight: &crate::GgufRuntimeSourcePreflight,
    metadata: FunasrNanoDecoderMetadata,
    resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput,
    quote: SystemMemoryAllocationQuote,
) -> Result<SystemMemoryOwner<FunasrNanoDecoderRuntime>, FunasrNanoExecutorError> {
    match SystemMemoryOwner::try_allocate_transaction(quote, || {
        let runtime =
            FunasrNanoDecoderRuntime::new_from_preflight(preflight, metadata, resolved_runtime)
                .map_err(|error| FunasrNanoExecutorError::DecoderFailed {
                    reason: error.to_string(),
                })?;
        let retained = runtime.retained_system_memory_bytes().map_err(|reason| {
            FunasrNanoExecutorError::RuntimeOwnershipFailed {
                stage: "decoder",
                reason,
            }
        })?;
        Ok(SystemMemoryAllocationOutcome::new(
            runtime, retained, retained,
        ))
    }) {
        Ok(owner) => Ok(owner),
        Err(SystemMemoryAllocationTransactionError::Allocation(error)) => Err(error),
        Err(SystemMemoryAllocationTransactionError::Capacity(error)) => {
            Err(FunasrNanoExecutorError::RuntimeOwnershipFailed {
                stage: "decoder",
                reason: error.to_string(),
            })
        }
    }
}

fn encode_funasr_nano_with_runtime(
    encoder: &mut FunasrNanoEncoderGraph,
    adapter: &mut FunasrNanoAdapterGraph,
    encoder_input: &crate::models::sensevoice::encoder_graph::SenseVoiceEncoderInput,
    adapter_metadata: super::runtime_contract::FunasrNanoAdapterMetadata,
) -> Result<(Vec<f32>, usize), FunasrNanoExecutorError> {
    let encode_result = encoder.encode(
        &encoder_input.data,
        encoder_input.n_frames,
        encoder_input.feature_dim,
    );
    let encoder_release = encoder.release_transient_compute_memory();
    let encoder_output = match (encode_result, encoder_release) {
        (Ok(output), Ok(())) => output,
        (Err(error), _) | (Ok(_), Err(error)) => {
            return Err(FunasrNanoExecutorError::EncoderFailed {
                reason: error.to_string(),
            });
        }
    };
    let adapter_result = adapter.run(
        &encoder_output.rows,
        encoder_output.frame_count,
        encoder_output.d_model,
    );
    let adapter_release = adapter.release_transient_compute_memory();
    let (adapter_rows, adapter_frames) = match (adapter_result, adapter_release) {
        (Ok(output), Ok(())) => output,
        (Err(error), _) | (Ok(_), Err(error)) => {
            return Err(FunasrNanoExecutorError::AdapterFailed {
                reason: error.to_string(),
            });
        }
    };
    let audio_token_count =
        funasr_nano_audio_token_count(encoder_output.frame_count).min(adapter_frames);
    if audio_token_count == 0 {
        return Err(FunasrNanoExecutorError::AdapterFailed {
            reason: "no audio tokens produced".to_string(),
        });
    }
    let speech_value_count = audio_token_count
        .checked_mul(adapter_metadata.llm_dim)
        .ok_or_else(|| FunasrNanoExecutorError::AdapterFailed {
            reason: "audio token row length overflowed".to_string(),
        })?;
    let speech_rows = adapter_rows
        .get(..speech_value_count)
        .ok_or_else(|| FunasrNanoExecutorError::AdapterFailed {
            reason: format!(
                "adapter returned {} values, expected at least {speech_value_count}",
                adapter_rows.len()
            ),
        })?
        .to_vec();
    Ok((speech_rows, audio_token_count))
}

#[derive(Clone)]
pub(crate) struct FunasrNanoGgmlExecutor {
    encoder_adapter_runtimes: Arc<FunasrNanoEncoderAdapterRuntimePool>,
    decoder_runtimes: Arc<FunasrNanoDecoderRuntimePool>,
    models: Arc<SealedModelCache<LoadedModel<FunasrNanoTokenizer>>>,
    sessions: Arc<SessionPool<FunasrNanoUnifiedRuntimeCacheKey, FunasrNanoUnifiedRuntime>>,
    unified_gpu_runtimes: Arc<FunasrNanoUnifiedRuntimePool>,
}

impl std::fmt::Debug for FunasrNanoGgmlExecutor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FunasrNanoGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for FunasrNanoGgmlExecutor {
    fn default() -> Self {
        let max_committed_requested_bytes =
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        let limits = || {
            SessionPoolLimits::new(
                FUNASR_NANO_RUNTIME_ACTOR_MAX_IDLE_ENTRIES,
                max_committed_requested_bytes,
                FUNASR_NANO_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
            )
        };
        Self {
            encoder_adapter_runtimes: Arc::new(SessionPool::new(
                "openasr-funasr-nano-encoder-adapter-owner",
                limits(),
            )),
            decoder_runtimes: Arc::new(SessionPool::new(
                "openasr-funasr-nano-decoder-owner",
                limits(),
            )),
            models: Arc::default(),
            sessions: Arc::new(SessionPool::new("openasr-funasr-nano-cpu-owner", limits())),
            unified_gpu_runtimes: Arc::new(SessionPool::new(
                "openasr-funasr-nano-unified-gpu-owner",
                limits(),
            )),
        }
    }
}

impl FunasrNanoGgmlExecutor {
    fn map_actor_error(stage: &'static str, error: SessionError) -> FunasrNanoExecutorError {
        FunasrNanoExecutorError::RuntimeOwnershipFailed {
            stage,
            reason: error.to_string(),
        }
    }

    fn build_audio(
        preflight: &crate::GgufRuntimeSourcePreflight,
        encoder_metadata: super::runtime_contract::FunasrNanoEncoderMetadata,
        adapter_metadata: super::runtime_contract::FunasrNanoAdapterMetadata,
        backend: GgmlCpuGraphBackend,
    ) -> Result<FunasrNanoEncoderAdapterRuntime, FunasrNanoExecutorError> {
        let encoder =
            FunasrNanoEncoderGraph::new_from_preflight(preflight, encoder_metadata, backend)
                .map_err(|e| FunasrNanoExecutorError::EncoderFailed {
                    reason: e.to_string(),
                })?;
        let adapter =
            FunasrNanoAdapterGraph::new_from_preflight(preflight, adapter_metadata, backend)
                .map_err(|e| FunasrNanoExecutorError::AdapterFailed {
                    reason: e.to_string(),
                })?;
        Ok(FunasrNanoEncoderAdapterRuntime { encoder, adapter })
    }

    fn checkout_encoder_adapter_runtime(
        &self,
        preflight: &crate::GgufRuntimeSourcePreflight,
        encoder_metadata: super::runtime_contract::FunasrNanoEncoderMetadata,
        adapter_metadata: super::runtime_contract::FunasrNanoAdapterMetadata,
        backend: GgmlCpuGraphBackend,
    ) -> Result<FunasrNanoEncoderAdapterRuntimeActor, FunasrNanoExecutorError> {
        let key = (
            PackContentKey::for_runtime_source(&preflight.runtime_source),
            current_execution_lane_key(backend),
        );
        let preflight = preflight.clone();
        self.encoder_adapter_runtimes.checkout_or_try_build_with(
            key,
            move || Ok((0, preflight)),
            move |preflight| {
                Self::build_audio(&preflight, encoder_metadata, adapter_metadata, backend)
                    .map(SystemMemoryOwner::without_allocation)
            },
            |error| Self::map_actor_error("encoder-adapter", error),
        )
    }

    fn encode_with_owned_encoder_adapter_runtime(
        &self,
        preflight: &crate::GgufRuntimeSourcePreflight,
        encoder_metadata: super::runtime_contract::FunasrNanoEncoderMetadata,
        adapter_metadata: super::runtime_contract::FunasrNanoAdapterMetadata,
        encoder_input: crate::models::sensevoice::encoder_graph::SenseVoiceEncoderInput,
        backend: GgmlCpuGraphBackend,
    ) -> Result<(Vec<f32>, usize), FunasrNanoExecutorError> {
        let actor = self.checkout_encoder_adapter_runtime(
            preflight,
            encoder_metadata,
            adapter_metadata,
            backend,
        )?;
        actor
            .call_mut(move |runtime| {
                encode_funasr_nano_with_runtime(
                    &mut runtime.encoder,
                    &mut runtime.adapter,
                    &encoder_input,
                    adapter_metadata,
                )
            })
            .map_err(|error| Self::map_actor_error("encoder-adapter", error))?
    }

    fn checkout_decoder_runtime(
        &self,
        preflight: &crate::GgufRuntimeSourcePreflight,
        metadata: FunasrNanoDecoderMetadata,
        resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput,
    ) -> Result<FunasrNanoDecoderRuntimeActor, FunasrNanoExecutorError> {
        let backend = resolved_runtime.backend();
        let key = (
            PackContentKey::for_runtime_source(&preflight.runtime_source),
            current_execution_lane_key(backend),
            resolved_runtime.output_plan(),
        );
        let quote_preflight = preflight.clone();
        let build_preflight = preflight.clone();
        self.decoder_runtimes.checkout_or_try_build_with(
            key,
            move || {
                let quote =
                    funasr_nano_decoder_system_memory_quote(&quote_preflight, metadata, backend)?;
                Ok((quote.retained_bytes, (build_preflight, quote)))
            },
            move |(preflight, quote)| {
                allocate_funasr_nano_decoder_runtime(&preflight, metadata, resolved_runtime, quote)
            },
            |error| Self::map_actor_error("decoder", error),
        )
    }

    fn load_model(
        preflight: &crate::GgufRuntimeSourcePreflight,
    ) -> Result<LoadedModel<FunasrNanoTokenizer>, FunasrNanoExecutorError> {
        let weights = FunasrNanoTokenizer::from_gguf_metadata(preflight.metadata()).map_err(
            |error: NativeAsrError| FunasrNanoExecutorError::TokenizerBuildFailed {
                reason: error.to_string(),
            },
        )?;
        Ok(LoadedModel {
            preflight: preflight.clone(),
            weights,
        })
    }

    fn cache_error(error: SealedModelCacheError) -> FunasrNanoExecutorError {
        FunasrNanoExecutorError::RuntimeOwnershipFailed {
            stage: "model",
            reason: error.to_string(),
        }
    }

    fn cpu_model(
        &self,
        ticket: &SealedModelTicket,
        control: &crate::TranscriptionControl,
        preflight: &crate::GgufRuntimeSourcePreflight,
    ) -> Result<PreparedRuntimeHandle<LoadedModel<FunasrNanoTokenizer>>, FunasrNanoExecutorError>
    {
        self.models.get_or_try_insert_with(
            ticket,
            || control.is_canceled(),
            PreparedRuntimeQuoteContext {
                model_architecture: crate::arch::FUNASR_NANO_GGML_ARCHITECTURE_ID,
                metadata: preflight.metadata(),
                tensor_index: preflight.tensor_index(),
                backend: GgmlCpuGraphBackend::Cpu,
            },
            || Self::load_model(preflight),
            Self::cache_error,
            |error| FunasrNanoExecutorError::RuntimeOwnershipFailed {
                stage: "model",
                reason: error.to_string(),
            },
        )
    }

    fn checkout_session(
        &self,
        ticket: Option<&SealedModelTicket>,
        control: &crate::TranscriptionControl,
        model: &PreparedRuntimeHandle<LoadedModel<FunasrNanoTokenizer>>,
        encoder_metadata: super::runtime_contract::FunasrNanoEncoderMetadata,
        adapter_metadata: super::runtime_contract::FunasrNanoAdapterMetadata,
        decoder_metadata: FunasrNanoDecoderMetadata,
        resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput,
    ) -> Result<FunasrNanoUnifiedRuntimeActor, FunasrNanoExecutorError> {
        let preflight = &model.preflight;
        let backend = resolved_runtime.backend();
        let key = FunasrNanoUnifiedRuntimeCacheKey {
            content: PackContentKey::for_runtime_source(&preflight.runtime_source),
            lane: current_execution_lane_key(backend),
            output_plan: resolved_runtime.output_plan(),
            reuse: resolved_runtime.reuse_mode(),
        };
        let quote =
            || funasr_nano_decoder_system_memory_quote(preflight, decoder_metadata, backend);
        let map = |error| Self::map_actor_error("unified-runtime", error);
        if backend != GgmlCpuGraphBackend::Cpu {
            // Do not share the CPU idle LRU, host budget or acquisition order.
            let source = preflight.clone();
            return self
                .unified_gpu_runtimes
                .checkout_or_try_build_with(
                    key,
                    || Ok((0, quote()?)),
                    move |quote| {
                        let audio = Self::build_audio(
                            &source,
                            encoder_metadata,
                            adapter_metadata,
                            backend,
                        )?;
                        let decoder = allocate_funasr_nano_decoder_runtime(
                            &source,
                            decoder_metadata,
                            resolved_runtime,
                            quote,
                        )?;
                        let runtime = FunasrNanoUnifiedRuntime {
                            audio,
                            decoder,
                            _model: None,
                        };
                        validate_funasr_nano_unified_runtime(&runtime, backend)?;
                        Ok(SystemMemoryOwner::without_allocation(runtime))
                    },
                    map,
                )
                .map(FunasrNanoUnifiedRuntimeActor::Gpu);
        }
        let ticket = ticket.ok_or_else(|| FunasrNanoExecutorError::RuntimeOwnershipFailed {
            stage: "model",
            reason: "CPU session requires a model ticket".into(),
        })?;
        let owner = Arc::clone(model);
        let session = self.sessions.checkout_session(
            key,
            SessionRequest {
                content_id: preflight.runtime_source.content_id(),
                control,
                cpu: Some([
                    sensevoice_encoder_graph_config(backend),
                    qwen_decoder_graph_config(backend),
                ]),
                max_sessions: FUNASR_NANO_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
            },
            || {
                ticket.check().map_err(Self::cache_error)?;
                quote()
            },
            move || {
                let audio = Self::build_audio(
                    &owner.preflight,
                    encoder_metadata,
                    adapter_metadata,
                    backend,
                )?;
                let decoder = FunasrNanoDecoderRuntime::new_from_preflight(
                    &owner.preflight,
                    decoder_metadata,
                    resolved_runtime,
                )
                .map_err(|error| FunasrNanoExecutorError::DecoderFailed {
                    reason: error.to_string(),
                })?;
                let runtime = FunasrNanoUnifiedRuntime {
                    audio,
                    decoder: SystemMemoryOwner::without_allocation(decoder),
                    _model: Some(owner),
                };
                validate_funasr_nano_unified_runtime(&runtime, backend)?;
                Ok(runtime)
            },
            |state| state.decoder.retained_system_memory_bytes(),
            map,
        )?;
        ticket.check().map_err(Self::cache_error)?;
        Ok(FunasrNanoUnifiedRuntimeActor::Cpu(session))
    }

    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.encoder_adapter_runtimes
            .evict_where(|key| key.0.pack_content_id == pack_content_id);
        self.decoder_runtimes
            .evict_where(|key| key.0.pack_content_id == pack_content_id);
        self.unified_gpu_runtimes
            .evict_where(|key| key.content.pack_content_id == pack_content_id);
        let _fence = self.models.evict(pack_content_id);
        self.sessions
            .evict_where(|key| key.content.pack_content_id == pack_content_id);
    }

    fn clear_runtime_actors(&self) {
        self.encoder_adapter_runtimes.clear();
        self.decoder_runtimes.clear();
        self.unified_gpu_runtimes.clear();
        let _fence = self.models.clear();
        self.sessions.clear();
    }

    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, FunasrNanoExecutorError> {
        self.execute_inner_with_runtime_mode(request, true)
    }

    fn execute_streaming_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner_with_runtime_mode(request, false)
            .map_err(|error| GgmlAsrExecutionError::ExecutorFailed {
                executor_id: FUNASR_NANO_STREAMING_EXECUTOR_ID,
                adapter_id: request.selected_family.adapter_id,
                reason: error.to_string(),
            })
    }

    fn execute_inner_with_runtime_mode(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        allow_unified_runtime: bool,
    ) -> Result<GgmlAsrExecutionResult, FunasrNanoExecutorError> {
        let expected_adapter = crate::arch::FUNASR_NANO_GGML_ADAPTER_ID;
        if request.selected_family.adapter_id != expected_adapter {
            return Err(FunasrNanoExecutorError::AdapterMismatch {
                expected: expected_adapter,
                found: request.selected_family.adapter_id.to_string(),
            });
        }
        let preflight = request.runtime_source_preflight();

        let encoder_metadata =
            parse_funasr_nano_encoder_metadata(&*preflight.metadata).map_err(|error| {
                FunasrNanoExecutorError::RuntimeContractViolation {
                    reason: error.to_string(),
                }
            })?;
        let adapter_metadata =
            parse_funasr_nano_adapter_metadata(&*preflight.metadata).map_err(|error| {
                FunasrNanoExecutorError::RuntimeContractViolation {
                    reason: error.to_string(),
                }
            })?;
        let decoder_metadata =
            parse_funasr_nano_decoder_metadata(&*preflight.metadata).map_err(|error| {
                FunasrNanoExecutorError::RuntimeContractViolation {
                    reason: error.to_string(),
                }
            })?;
        let backend = request.resolved_runtime.backend();
        // Only the offline planner opts into resident CPU graphs. Host-KV
        // fallbacks must not construct private decoder weights before encode.
        let cpu = allow_unified_runtime
            && backend == GgmlCpuGraphBackend::Cpu
            && request.resolved_runtime.reuse_mode()
                == crate::ggml_runtime::GgmlDecodeReuseMode::ReusableGraph;
        // Offline reusable CPU graphs accept direct packs as well as store packs.
        let ticket = cpu
            .then(|| self.models.ticket(&preflight.runtime_source, ()))
            .transpose()
            .map_err(Self::cache_error)?;
        let demand = cpu.then(CpuSessionDemand::preparing);
        let tokenizer = if let Some(ticket) = ticket.as_ref() {
            self.cpu_model(ticket, &request.execution_context.control, preflight)?
        } else {
            Arc::new(SystemMemoryOwner::without_allocation(Self::load_model(
                preflight,
            )?))
        };

        let samples = &request.prepared_audio.samples_f32;
        let audio_duration_seconds =
            samples.len() as f32 / request.prepared_audio.sample_rate_hz.max(1) as f32;
        if audio_duration_seconds > FUNASR_NANO_MAX_INPUT_SECONDS {
            return Err(FunasrNanoExecutorError::AudioTooLong {
                seconds: audio_duration_seconds,
                limit: FUNASR_NANO_MAX_INPUT_SECONDS,
            });
        }

        // Frontend: kaldi fbank + FunASR LFR stacking, NO CMVN (Fun-ASR-Nano's
        // config carries `cmvn_file: null`; the official runtime runs directly
        // on fbank+LFR).
        let fbank = SenseVoiceFbankFrontend::new()
            .compute(samples)
            .map_err(|error| FunasrNanoExecutorError::FrontendFailed {
                reason: error.to_string(),
            })?;
        let lfr = apply_lfr(&fbank.data, fbank.n_mels).map_err(|error| {
            FunasrNanoExecutorError::FrontendFailed {
                reason: error.to_string(),
            }
        })?;
        if lfr.feature_dim != encoder_metadata.feature_dim {
            return Err(FunasrNanoExecutorError::FrontendFailed {
                reason: format!(
                    "LFR feature dim {} does not match encoder feature dim {}",
                    lfr.feature_dim, encoder_metadata.feature_dim
                ),
            });
        }
        let encoder_input = build_sensevoice_encoder_input(
            &[],
            &lfr.data,
            encoder_metadata.feature_dim,
            encoder_metadata.d_model,
        )
        .map_err(|error| FunasrNanoExecutorError::FrontendFailed {
            reason: error.to_string(),
        })?;

        let backend_preference = request_backend_override();
        let placement = current_execution_placement();
        let session = if cpu
            || funasr_nano_unified_gpu_enabled(
                allow_unified_runtime,
                backend,
                backend_preference.as_ref(),
                placement,
            ) {
            Some(self.checkout_session(
                ticket.as_ref(),
                &request.execution_context.control,
                &tokenizer,
                encoder_metadata,
                adapter_metadata,
                decoder_metadata,
                request.resolved_runtime,
            )?)
        } else {
            None
        };
        drop(demand);
        let (speech_rows, audio_token_count) = if let Some(runtime) = session.as_ref() {
            runtime
                .run(Stage::Encoder, move |state| {
                    encode_funasr_nano_with_runtime(
                        &mut state.audio.encoder,
                        &mut state.audio.adapter,
                        &encoder_input,
                        adapter_metadata,
                    )
                })
                .map_err(|error| Self::map_actor_error("unified-encoder-adapter", error))??
        } else {
            self.encode_with_owned_encoder_adapter_runtime(
                preflight,
                encoder_metadata,
                adapter_metadata,
                encoder_input,
                backend,
            )?
        };
        if speech_rows.iter().any(|value| !value.is_finite()) {
            return Err(FunasrNanoExecutorError::AdapterFailed {
                reason: "adapter output contains non-finite values".to_string(),
            });
        }

        let decode_prompt = build_funasr_nano_decode_prompt(&tokenizer, audio_token_count)
            .map_err(|error| FunasrNanoExecutorError::DecodePromptFailed {
                reason: error.to_string(),
            })?;

        let measured_positions =
            crate::capacity::topology::causal_prefix_positions_with_context_cap(
                super::capacity::FUNASR_NANO_SELF_KV_STATE_ID,
                decode_prompt.token_ids.len(),
                FUNASR_NANO_MAX_GENERATED_TOKENS,
                decoder_metadata.max_positions,
            )
            .map_err(|error| FunasrNanoExecutorError::RuntimeContractViolation {
                reason: error.to_string(),
            })?;
        let kv_capacity = Qwen3AsrKvCacheCapacity::from_decoder_state(
            &request.decoder_state,
            super::capacity::FUNASR_NANO_SELF_KV_STATE_ID,
        )
        .and_then(|capacity| capacity.validate_measured_logical_positions(measured_positions))
        .map_err(|source| FunasrNanoExecutorError::DecoderStateCapacity { source })?;
        let decoder_control = Arc::clone(&request.execution_context.control);
        let decoder_decode_work_progress = request
            .execution_context
            .decode_work_progress_observer()
            .cloned();
        let decoder_unstable_decode_text = request
            .execution_context
            .unstable_decode_text_observer()
            .cloned();
        let decode = move |decoder: &mut FunasrNanoDecoderRuntime| {
            let result = decode_with_decoder(
                decoder,
                &decoder_metadata,
                &decode_prompt,
                &speech_rows,
                &tokenizer,
                kv_capacity,
                &decoder_control,
                decoder_decode_work_progress.as_ref(),
                decoder_unstable_decode_text.as_ref(),
            );
            decoder.release_session_scoped_buffers();
            result
        };
        let result = if let Some(runtime) = session.as_ref() {
            runtime
                .run(Stage::Decoder, move |state| decode(&mut state.decoder))
                .map_err(|error| Self::map_actor_error("unified-decoder", error))??
        } else {
            let decoder_actor = self.checkout_decoder_runtime(
                preflight,
                decoder_metadata,
                request.resolved_runtime,
            )?;
            decoder_actor
                .call_mut(decode)
                .map_err(|error| Self::map_actor_error("decoder", error))??
        };
        let decode_truncation = result.stop_reason.into_decode_truncation(None);

        let text = result.text.trim().to_string();
        let transcription =
            Transcription::single_segment(text, audio_duration_seconds.max(0.0), Vec::new(), None);
        Ok(GgmlAsrExecutionResult {
            transcription,
            carry_context: None,
            decode_truncation,
        })
    }
}

fn decode_with_decoder(
    decoder: &mut FunasrNanoDecoderRuntime,
    decoder_metadata: &FunasrNanoDecoderMetadata,
    decode_prompt: &crate::nn::causal_lm::Qwen3AsrDecodePrompt,
    speech_rows: &[f32],
    tokenizer: &FunasrNanoTokenizer,
    kv_capacity: Qwen3AsrKvCacheCapacity,
    control: &Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    unstable_decode_text: Option<&crate::api::backend::UnstableDecodeTextObserver>,
) -> Result<Seq2SeqGreedyDecodeResult, FunasrNanoExecutorError> {
    let audio_pad_end = decode_prompt
        .audio_pad_start_index
        .checked_add(decode_prompt.audio_pad_count)
        .ok_or_else(|| FunasrNanoExecutorError::PromptEmbeddingFailed {
            reason: "audio pad position overflowed".to_string(),
        })?;
    let prompt_input = Qwen3AsrPromptTokenInput {
        token_ids: decode_prompt.token_ids.clone(),
        audio_rows: speech_rows.to_vec(),
        audio_positions: (decode_prompt.audio_pad_start_index..audio_pad_end).collect(),
    };

    let mut step_executor = decoder
        .greedy_steps(prompt_input, kv_capacity, Arc::clone(control))
        .map_err(|reason| FunasrNanoExecutorError::DecoderFailed { reason })?;
    let config = BuiltinSeq2SeqDecodePolicyConfigInput {
        initial_prompt_tokens: decode_prompt.token_ids.clone(),
        eot_token_id: tokenizer.chatml_im_end_token_id,
        vocab_size: decoder_metadata.vocab_size,
        max_generated_tokens: FUNASR_NANO_MAX_GENERATED_TOKENS,
    };
    let result = run_builtin_seq2seq_decode_policy(
        FUNASR_NANO_DECODE_POLICY_ID,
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
        control,
        decode_work_progress,
        unstable_decode_text,
    )
    .map_err(|error| FunasrNanoExecutorError::GreedyDecodeFailed {
        reason: error.to_string(),
    })?;
    Ok(result)
}

impl GgmlAsrViewExecutor for FunasrNanoGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        FunasrNanoGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        FUNASR_NANO_EXECUTOR_ID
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
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request)
            .map_err(|error| GgmlAsrExecutionError::ExecutorFailed {
                executor_id: GgmlAsrViewExecutor::executor_id(self),
                adapter_id: request.selected_family.adapter_id,
                reason: error.to_string(),
            })
    }

    fn unload_idle_state(&self) {
        self.clear_runtime_actors();
    }
}

impl GgmlAsrStreamingExecutor for FunasrNanoGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        FUNASR_NANO_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            FUNASR_NANO_STREAMING_EXECUTOR_ID,
            crate::arch::FUNASR_NANO_GGML_ADAPTER_ID,
            "funasr-nano",
            request,
            STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT,
            FunasrNanoGgmlExecutor::execute_streaming_view,
        )
    }

    fn unload_idle_state(&self) {
        self.clear_runtime_actors();
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn model_fixture(dir: &std::path::Path, extra: usize) -> crate::GgufRuntimeSourcePreflight {
        let path = dir.join(format!("nano-{extra}.oasr"));
        let spec =
            crate::testing::TinyGgufFixtureSpec::funasr_nano_oasr_v1_runtime_ready("funasr-nano")
                .with_metadata("tokenizer.ggml.model", "gpt2")
                .with_string_array_metadata(
                    "tokenizer.ggml.tokens",
                    (0..32).map(|i| format!("t{i}")),
                )
                .with_string_array_metadata("tokenizer.ggml.merges", ["t 1"])
                .with_string_array_metadata("fixture.unused", ["x".repeat(extra)]);
        crate::testing::write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&path).unwrap()
    }

    #[test]
    fn cached_preflight_is_quoted_and_measured_including_nested_metadata() {
        use crate::models::native_execution_services::{
            install_native_execution_services, test_native_execution_services,
        };
        use crate::models::prepared_runtime_cache::{
            HostNeutralPreparedRuntime, SystemMemoryMaterialization,
        };
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let executor = FunasrNanoGgmlExecutor::default();
        let tmp = tempfile::tempdir().unwrap();
        let charged = |extra| {
            let p = model_fixture(tmp.path(), extra);
            let ctx = PreparedRuntimeQuoteContext {
                model_architecture: crate::arch::FUNASR_NANO_GGML_ARCHITECTURE_ID,
                metadata: p.metadata(),
                tensor_index: p.tensor_index(),
                backend: GgmlCpuGraphBackend::Cpu,
            };
            let quote = LoadedModel::<FunasrNanoTokenizer>::system_memory_quote(
                ctx,
                p.runtime_source.content_id(),
            )
            .unwrap();
            let control = crate::TranscriptionControl::new();
            let ticket = executor.models.ticket(&p.runtime_source, ()).unwrap();
            let model = executor.cpu_model(&ticket, &control, &p).unwrap();
            assert!(Arc::ptr_eq(
                &model,
                &executor.cpu_model(&ticket, &control, &p).unwrap()
            ));
            executor.evict_prepared_runtime_content_id(p.runtime_source.content_id());
            assert!(executor.cpu_model(&ticket, &control, &p).is_err());
            drop(p);
            let measured = model.retained_system_memory_bytes().unwrap();
            assert_eq!(
                model.committed_requested_bytes(),
                quote.retained_bytes.max(measured)
            );
            (quote.retained_bytes, measured)
        };
        let small = charged(1);
        let large = charged(262144);
        assert!(large.0 >= small.0 + 262143 && large.1 >= small.1 + 262143);
    }

    #[test]
    fn failed_decoder_releases_the_owner_before_the_cpu_permit() {
        use crate::models::native_execution_services::{
            install_native_execution_services, test_native_execution_services,
        };
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let tmp = tempfile::tempdir().unwrap();
        let p = model_fixture(tmp.path(), 1);
        let executor = FunasrNanoGgmlExecutor::default();
        let control = crate::TranscriptionControl::new();
        let ticket = executor.models.ticket(&p.runtime_source, ()).unwrap();
        let model = executor.cpu_model(&ticket, &control, &p).unwrap();
        let resolved = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
            Some(RequestBackendPreference::CpuOnly),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        )
        .for_serial_cpu_resident_kv();
        let checkout = || {
            executor
                .checkout_session(
                    Some(&ticket),
                    &control,
                    &model,
                    parse_funasr_nano_encoder_metadata(p.metadata()).unwrap(),
                    parse_funasr_nano_adapter_metadata(p.metadata()).unwrap(),
                    parse_funasr_nano_decoder_metadata(p.metadata()).unwrap(),
                    resolved,
                )
                .unwrap()
        };
        use crate::models::native_execution_services::{
            CandidateActivationQuoteSource, install_candidate_activation_quote,
            run_execution_candidate_attempt,
        };
        let candidate = crate::device::execution_policy::ExecutionCandidate {
            device: crate::device::execution_policy::ExecutionDeviceSnapshot {
                route: crate::device::execution_route::ResolvedExecutionRoute::cpu(),
                ggml_kind: crate::ggml_runtime::GgmlBackendKind::Cpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: ExecutionPlacement::CpuOnly,
        };
        let _quote = install_candidate_activation_quote(CandidateActivationQuoteSource::Declared(
            SystemMemoryAllocationQuote::new("nano-fixture", 65536, 65536).unwrap(),
        ));
        let before = Arc::strong_count(&model);
        assert!(!Arc::ptr_eq(
            &executor.sessions,
            &executor.unified_gpu_runtimes
        ));
        let failed = run_execution_candidate_attempt(&services, &candidate, || {
            let session = checkout();
            assert_eq!(Arc::strong_count(&model), before + 1);
            use crate::models::graph_runtime_config::request_inference_threads_override;
            assert_eq!(request_inference_threads_override(), None);
            let owner = || {
                // A plain actor would inherit None. Both stages must run under
                // the CPU grant even without an explicit request budget.
                assert!(request_inference_threads_override().is_some_and(|n| n > 0));
                std::thread::current().id()
            };
            let encoder = session
                .run(Stage::Encoder, move |_| Ok::<_, ()>(owner()))
                .unwrap()
                .unwrap();
            assert_eq!(
                session
                    .run(Stage::Decoder, move |_| Err::<(), _>(owner()))
                    .unwrap(),
                Err(encoder)
            );
            // The actor's last field is the binding. Destruction must have run even
            // before dropping the permit and returning the checkout.
            assert_eq!(Arc::strong_count(&model), before);
            Err::<(), _>(encoder)
        });
        assert!(failed.candidate_failure.is_none());
        let encoder = failed.result.unwrap_err();
        let recovered = run_execution_candidate_attempt(&services, &candidate, || {
            checkout()
                .run(Stage::Decoder, |_| Ok::<_, ()>(std::thread::current().id()))
                .unwrap()
        });
        assert!(recovered.candidate_failure.is_none());
        assert_ne!(recovered.result.unwrap(), encoder);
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
    fn unified_gpu_owner_is_limited_to_offline_exact_cuda_hip_and_vulkan_full_device() {
        for provider in [
            ExecutionProvider::Cuda,
            ExecutionProvider::Hip,
            ExecutionProvider::Vulkan,
        ] {
            let preference = exactly_addressable_preference(provider);
            assert!(funasr_nano_unified_gpu_enabled(
                true,
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
            ));
            assert!(!funasr_nano_unified_gpu_enabled(
                false,
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
            ));
            assert!(!funasr_nano_unified_gpu_enabled(
                true,
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::Hybrid),
            ));
        }
        for provider in [
            ExecutionProvider::Cpu,
            ExecutionProvider::Metal,
            ExecutionProvider::Accelerator,
            ExecutionProvider::Unknown,
        ] {
            let preference = exactly_addressable_preference(provider);
            assert!(!funasr_nano_unified_gpu_enabled(
                true,
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
            ));
        }
    }

    #[test]
    fn output_plan_partitions_unified_runtime_cache_identity() {
        let content = PackContentKey::new("sha256:funasr-nano-output-plan-fixture");
        let lane = current_execution_lane_key(GgmlCpuGraphBackend::Cpu);
        let full_logits = FunasrNanoUnifiedRuntimeCacheKey {
            content: content.clone(),
            lane: lane.clone(),
            output_plan: GgmlDecodeOutputPlan::FullLogits,
            reuse: Default::default(),
        };
        let compact = FunasrNanoUnifiedRuntimeCacheKey {
            content: content.clone(),
            lane: lane.clone(),
            output_plan: GgmlDecodeOutputPlan::NativeFirstMaxToken,
            reuse: Default::default(),
        };
        assert_ne!(full_logits, compact);
        let resident = FunasrNanoUnifiedRuntimeCacheKey {
            reuse: crate::ggml_runtime::GgmlDecodeReuseMode::ReusableGraph,
            ..full_logits.clone()
        };
        assert_ne!(full_logits, resident);

        let full_decoder: FunasrNanoDecoderRuntimeCacheKey = (
            content.clone(),
            lane.clone(),
            GgmlDecodeOutputPlan::FullLogits,
        );
        let compact_decoder: FunasrNanoDecoderRuntimeCacheKey =
            (content, lane, GgmlDecodeOutputPlan::NativeFirstMaxToken);
        assert_ne!(full_decoder, compact_decoder);
    }

    /// Bring-up golden: reads the committed reference LFR features + adaptor
    /// output + reference transcript for the two clips the model.pt-derived
    /// oracle produced (`OPENASR_FUNASR_NANO_GOLDEN_DIR`), plus the fp16 `.oasr`
    /// pack (`OPENASR_FUNASR_NANO_PACK`, ~1.97GB dev-only artifact, NOT
    /// committed). Runs the SAN-M encoder + transformer adaptor against the
    /// reference LFR and asserts a near-1.0 cosine similarity vs the reference
    /// adaptor output, then drives the Qwen3-0.6B decoder through the shared
    /// greedy loop and asserts the decoded transcript matches the reference
    /// text. Stays `#[ignore]`d (multi-GB pack) like every other builtin
    /// family's real-weights golden.
    fn golden_dir() -> Option<PathBuf> {
        std::env::var_os("OPENASR_FUNASR_NANO_GOLDEN_DIR").map(PathBuf::from)
    }

    fn pack_path() -> Option<PathBuf> {
        std::env::var_os("OPENASR_FUNASR_NANO_PACK").map(PathBuf::from)
    }

    fn read_f32(path: &std::path::Path) -> Vec<f32> {
        std::fs::read(path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
        let na: f64 = a.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
        (dot / (na * nb + 1e-12)) as f32
    }

    #[test]
    #[ignore = "requires OPENASR_FUNASR_NANO_GOLDEN_DIR + the ~1.97GB dev-only \
                OPENASR_FUNASR_NANO_PACK fp16 .oasr; runs encoder+adaptor cosine parity vs the \
                model.pt oracle and end-to-end greedy decode vs the reference transcript"]
    fn golden_encoder_adapter_cosine_and_end_to_end_text() {
        let (Some(dir), Some(pack)) = (golden_dir(), pack_path()) else {
            eprintln!("skipping: set OPENASR_FUNASR_NANO_GOLDEN_DIR and OPENASR_FUNASR_NANO_PACK");
            return;
        };
        let runtime_source =
            crate::validate_ggml_runtime_source_path(&pack).expect("runtime source");
        let preflight = crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(
            &runtime_source,
        )
        .expect("runtime preflight");
        let gguf_metadata = crate::ggml_runtime::read_gguf_metadata(&pack).expect("metadata");
        let encoder_metadata =
            parse_funasr_nano_encoder_metadata(&gguf_metadata).expect("encoder metadata");
        let adapter_metadata =
            parse_funasr_nano_adapter_metadata(&gguf_metadata).expect("adapter metadata");
        let decoder_metadata =
            parse_funasr_nano_decoder_metadata(&gguf_metadata).expect("decoder metadata");
        let tokenizer = FunasrNanoTokenizer::from_gguf_metadata(&gguf_metadata).expect("tokenizer");

        for (tag, expected_text) in [
            (
                "en",
                "The tribal chieftain called for the boy, and presented him with fifty pieces of gold.",
            ),
            ("zh", "开饭时间早上九点至下午五点。"),
        ] {
            let lfr = read_f32(&dir.join(format!("lfr_{tag}.bin")));
            let ref_adp = read_f32(&dir.join(format!("adp_{tag}.bin")));
            let n_frames = lfr.len() / encoder_metadata.feature_dim;

            let encoder_input = build_sensevoice_encoder_input(
                &[],
                &lfr,
                encoder_metadata.feature_dim,
                encoder_metadata.d_model,
            )
            .expect("encoder input");
            let (speech_rows_full, _) = {
                let mut encoder = FunasrNanoEncoderGraph::new_from_preflight(
                    &preflight,
                    encoder_metadata,
                    GgmlCpuGraphBackend::Cpu,
                )
                .expect("encoder");
                let out = encoder
                    .encode(
                        &encoder_input.data,
                        encoder_input.n_frames,
                        encoder_input.feature_dim,
                    )
                    .expect("encode");
                let mut adapter = FunasrNanoAdapterGraph::new_from_preflight(
                    &preflight,
                    adapter_metadata,
                    GgmlCpuGraphBackend::Cpu,
                )
                .expect("adapter");
                adapter
                    .run(&out.rows, out.frame_count, out.d_model)
                    .expect("adapter")
            };
            assert_eq!(
                speech_rows_full.len(),
                ref_adp.len(),
                "[{tag}] adaptor shape"
            );
            let cos = cosine(&speech_rows_full, &ref_adp);
            eprintln!("[{tag}] adaptor cosine = {cos:.6} (frames={n_frames})");
            assert!(cos > 0.999, "[{tag}] adaptor cosine {cos} below 0.999");

            // End-to-end greedy decode from the reference-derived audio rows.
            let n_aud = funasr_nano_audio_token_count(n_frames);
            let speech_rows = speech_rows_full[..n_aud * adapter_metadata.llm_dim].to_vec();
            let decode_prompt =
                build_funasr_nano_decode_prompt(&tokenizer, n_aud).expect("decode prompt");
            let resolved_runtime = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
                Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            );
            let mut decoder = FunasrNanoDecoderRuntime::new_from_preflight(
                &preflight,
                decoder_metadata,
                resolved_runtime,
            )
            .expect("decoder");
            let control = std::sync::Arc::new(crate::api::backend::TranscriptionControl::new());
            let result = decode_with_decoder(
                &mut decoder,
                &decoder_metadata,
                &decode_prompt,
                &speech_rows,
                &tokenizer,
                Qwen3AsrKvCacheCapacity::new(
                    decode_prompt.token_ids.len() + FUNASR_NANO_MAX_GENERATED_TOKENS,
                    decode_prompt.token_ids.len() + FUNASR_NANO_MAX_GENERATED_TOKENS,
                )
                .expect("test KV capacity"),
                &control,
                None,
                None,
            )
            .expect("decode");
            eprintln!("[{tag}] text = {}", result.text);
            assert_eq!(
                result.text.trim(),
                expected_text,
                "[{tag}] transcript mismatch"
            );
        }
    }

    /// Residency must not change output: the resident encoder+adaptor actor
    /// path (pool miss on the first call, then actor reuse at both a different
    /// and a previously seen frame count) must
    /// produce bit-for-bit the same audio-token rows as a freshly built
    /// one-shot encoder + adaptor over the same reference LFR features
    /// (the dolphin prepared-runtime bit-identity pinning pattern).
    #[test]
    #[ignore = "requires OPENASR_FUNASR_NANO_GOLDEN_DIR + the ~1.97GB dev-only \
                OPENASR_FUNASR_NANO_PACK fp16 .oasr; pins bit-identity of the resident \
                cached encoder+adaptor runtime vs a fresh one-shot build"]
    fn cached_encoder_adapter_matches_fresh_build_bit_for_bit() {
        let (Some(dir), Some(pack)) = (golden_dir(), pack_path()) else {
            eprintln!("skipping: set OPENASR_FUNASR_NANO_GOLDEN_DIR and OPENASR_FUNASR_NANO_PACK");
            return;
        };
        let runtime_source =
            crate::validate_ggml_runtime_source_path(&pack).expect("runtime source");
        let preflight = crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(
            &runtime_source,
        )
        .expect("runtime preflight");
        let gguf_metadata = crate::ggml_runtime::read_gguf_metadata(&pack).expect("metadata");
        let encoder_metadata =
            parse_funasr_nano_encoder_metadata(&gguf_metadata).expect("encoder metadata");
        let adapter_metadata =
            parse_funasr_nano_adapter_metadata(&gguf_metadata).expect("adapter metadata");
        let executor = FunasrNanoGgmlExecutor::default();

        // en = cache miss (build + insert), zh = cache hit at a different
        // frame count, en again = cache hit at a previously seen frame count.
        for tag in ["en", "zh", "en"] {
            let lfr = read_f32(&dir.join(format!("lfr_{tag}.bin")));
            let encoder_input = build_sensevoice_encoder_input(
                &[],
                &lfr,
                encoder_metadata.feature_dim,
                encoder_metadata.d_model,
            )
            .expect("encoder input");

            // Fresh one-shot reference: a brand-new encoder + adaptor per call.
            let mut encoder = FunasrNanoEncoderGraph::new_from_preflight(
                &preflight,
                encoder_metadata,
                GgmlCpuGraphBackend::Cpu,
            )
            .expect("fresh encoder");
            let out = encoder
                .encode(
                    &encoder_input.data,
                    encoder_input.n_frames,
                    encoder_input.feature_dim,
                )
                .expect("fresh encode");
            let mut adapter = FunasrNanoAdapterGraph::new_from_preflight(
                &preflight,
                adapter_metadata,
                GgmlCpuGraphBackend::Cpu,
            )
            .expect("fresh adapter");
            let (full_rows, adapter_frames) = adapter
                .run(&out.rows, out.frame_count, out.d_model)
                .expect("fresh adapter run");
            let fresh_n_aud = funasr_nano_audio_token_count(out.frame_count).min(adapter_frames);
            let fresh_rows = &full_rows[..fresh_n_aud * adapter_metadata.llm_dim];

            // Resident cached path (what execute_inner runs).
            let (cached_rows, cached_n_aud) = executor
                .encode_with_owned_encoder_adapter_runtime(
                    &preflight,
                    encoder_metadata,
                    adapter_metadata,
                    encoder_input,
                    GgmlCpuGraphBackend::Cpu,
                )
                .expect("cached encoder+adapter");

            assert_eq!(cached_n_aud, fresh_n_aud, "[{tag}] audio token count");
            assert_eq!(cached_rows.len(), fresh_rows.len(), "[{tag}] row length");
            for (index, (cached, fresh)) in cached_rows.iter().zip(fresh_rows).enumerate() {
                assert_eq!(
                    cached.to_bits(),
                    fresh.to_bits(),
                    "[{tag}] audio-token value {index} differs: cached {cached} vs fresh {fresh}"
                );
            }
            eprintln!("[{tag}] cached == fresh bit-for-bit ({cached_n_aud} audio tokens)");
        }
    }
}
