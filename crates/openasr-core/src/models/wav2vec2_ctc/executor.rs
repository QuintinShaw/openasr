//! wav2vec2-ctc transcription core: raw-waveform frontend → encoder graph → CTC
//! greedy decode → char detokenize. The WER gate test exercises the whole
//! pipeline on the fixed LibriSpeech clip.

#![allow(dead_code)]

use std::fmt;
use std::sync::Arc;

use crate::PhraseBiasConfig;
use crate::WAV2VEC2_CTC_DECODE_POLICY_ID;
use crate::api::backend::WordTimestamp;
use crate::arch::block_stack::{OpenAsrBlockKind, OpenAsrOrchestrationShape};
use crate::arch::shape_orchestrator::{
    LayerCountResolver, OpenAsrStageRole, StageBuildPlan, validate_stage_against_descriptor,
};
use crate::arch::{
    OpenAsrArchitectureRegistry, OpenAsrBlockStackStrategy, WAV2VEC2_CTC_GGML_ARCHITECTURE_ID,
};
use crate::ggml_runtime::GgufRuntimeSourcePreflight;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufMetadata, GgufTensorDataReader};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPool, AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    PinnedRuntimeActorCheckout,
};
use crate::models::ctc_greedy_decode::CtcGreedyDecodeResult;
use crate::models::ctc_streaming_driver::build_ctc_streaming_driver;
use crate::models::decode_policy_component_registry::run_builtin_ctc_decode_policy;
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionViewRequest, GgmlAsrStreamingExecutor,
    GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor,
};
use crate::models::ggml_streaming_session::GgmlAsrStreamingTranscriptSession;
use crate::models::incremental_streaming_driver::STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT;
use crate::models::native_execution_services::{ExecutionLaneKey, current_execution_lane_key};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::runtime_memory::checked_sum;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryOwner, SystemMemoryOwnerError,
};
use crate::{NativeAsrSession, WAV2VEC2_CTC_GGML_ADAPTER_ID};

use super::cpu_session::CpuSessions;
use super::encoder_graph::Wav2Vec2CtcEncoderGraph;
use super::encoder_weights::{
    Wav2Vec2EncoderWeights, load_wav2vec2_ctc_encoder_weights, plan_wav2vec2_system_memory,
};
use super::frontend::Wav2Vec2Frontend;
use super::graph_config::wav2vec2_ctc_encoder_graph_config;
use super::runtime_contract::{
    Wav2Vec2CtcExecutionMetadata, parse_wav2vec2_ctc_execution_metadata,
};
use super::tokenizer::Wav2Vec2Tokenizer;

type Wav2Vec2RuntimeCacheKey = (PackContentKey, ExecutionLaneKey);
struct Wav2Vec2RuntimePool {
    actors:
        AdmittedPinnedRuntimeActorCheckoutPool<Wav2Vec2RuntimeCacheKey, Wav2Vec2CtcPreparedRuntime>,
    stream_generation: Option<crate::StrongFileIdentity>,
}
type Wav2Vec2RuntimeActor =
    PinnedRuntimeActorCheckout<Wav2Vec2RuntimeCacheKey, Wav2Vec2CtcPreparedRuntime>;

const WAV2VEC2_CTC_RUNTIME_MAX_IDLE_ENTRIES: usize = 4;
const WAV2VEC2_CTC_RUNTIME_MAX_INSTANCES_PER_KEY: usize = 4;

/// Resolves the wav2vec2 block-stack `layer_count_hparam` against the parsed
/// metadata (HONESTY CONTRACT: reads the named hparam, NOT `weights.layers.len()`).
struct Wav2Vec2LayerCountResolver {
    n_layers: usize,
}

impl LayerCountResolver for Wav2Vec2LayerCountResolver {
    fn resolve_layer_count(&self, hparam_key: &'static str) -> Option<usize> {
        match hparam_key {
            "wav2vec2.n_layers" => Some(self.n_layers),
            _ => None,
        }
    }
}

struct Wav2Vec2CtcPreparedRuntime {
    tokenizer: Wav2Vec2Tokenizer,
    graph: Wav2Vec2CtcEncoderGraph,
}

impl Wav2Vec2CtcPreparedRuntime {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        checked_sum(
            [
                self.tokenizer.retained_system_memory_bytes()?,
                self.graph.retained_system_memory_bytes()?,
            ],
            "wav2vec2-ctc",
            "runtime retained bytes",
        )
        .map_err(|error| error.to_string())
    }
}

const WAV2VEC2_CTC_STREAMING_EXECUTOR_ID: &str = "wav2vec2-ctc-ggml-snapshot-streaming-executor-v1";

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Wav2Vec2CtcTranscription {
    pub text: String,
    pub words: Vec<WordTimestamp>,
}

/// Transcribe 16 kHz mono f32 PCM through the wav2vec2-ctc pipeline.
/// `runtime_source` is the same already-open pack `reader` was built from;
/// the encoder binds 2-D linears zero-copy from its mapping.
pub(crate) fn transcribe_wav2vec2_ctc_pcm(
    reader: &GgufTensorDataReader,
    gguf_metadata: &GgufMetadata,
    samples: &[f32],
    runtime_preflight: &GgufRuntimeSourcePreflight,
    phrase_bias: Option<&PhraseBiasConfig>,
    word_timestamps: bool,
    backend: GgmlCpuGraphBackend,
) -> Result<Wav2Vec2CtcTranscription, String> {
    let metadata =
        parse_wav2vec2_ctc_execution_metadata(gguf_metadata).map_err(|e| e.to_string())?;
    let tokenizer = Wav2Vec2Tokenizer::from_metadata(gguf_metadata)?;
    let frontend = Wav2Vec2Frontend::new();
    let audio = frontend
        .features_from_samples(samples)
        .map_err(|e| e.to_string())?;
    let weights =
        load_wav2vec2_ctc_encoder_weights(reader, &metadata).map_err(|e| e.to_string())?;
    validate_wav2vec2_block_stack(metadata, &weights)?;
    let mut graph = Wav2Vec2CtcEncoderGraph::new(&weights, metadata, runtime_preflight, backend)
        .map_err(|e| e.to_string())?;
    let output = graph.encode(&audio.samples).map_err(|e| e.to_string())?;
    decode_wav2vec2_output(
        output,
        &tokenizer,
        phrase_bias,
        word_timestamps,
        samples.len() as f32 / 16_000.0_f32,
    )
}

fn transcribe_wav2vec2_ctc_pcm_cached(
    runtime_pool: &Arc<Wav2Vec2RuntimePool>,
    samples: &[f32],
    preflight: &crate::GgufRuntimeSourcePreflight,
    phrase_bias: Option<&PhraseBiasConfig>,
    word_timestamps: bool,
    backend: GgmlCpuGraphBackend,
    decode_work_progress: Option<crate::api::backend::WorkProgressObserver>,
) -> Result<Wav2Vec2CtcTranscription, String> {
    let actor = checkout_wav2vec2_prepared_runtime(runtime_pool, preflight, backend)?;
    let samples = samples.to_vec();
    let phrase_bias = phrase_bias.cloned();
    actor
        .call_mut(move |runtime| {
            runtime.transcribe(
                &samples,
                phrase_bias.as_ref(),
                word_timestamps,
                decode_work_progress.as_ref(),
            )
        })
        .map_err(|error| error.to_string())?
}

fn decode_wav2vec2_ctc_pcm_cached(
    runtime_pool: &Arc<Wav2Vec2RuntimePool>,
    samples: &[f32],
    preflight: &crate::GgufRuntimeSourcePreflight,
    phrase_bias: Option<&PhraseBiasConfig>,
    backend: GgmlCpuGraphBackend,
) -> Result<CtcGreedyDecodeResult, String> {
    let actor = checkout_wav2vec2_prepared_runtime(runtime_pool, preflight, backend)?;
    let samples = samples.to_vec();
    let phrase_bias = phrase_bias.cloned();
    actor
        .call_mut(move |runtime| runtime.decode_result(&samples, phrase_bias.as_ref(), None))
        .map_err(|error| error.to_string())?
}

fn new_wav2vec2_runtime_pool(
    stream_generation: Option<crate::StrongFileIdentity>,
) -> Arc<Wav2Vec2RuntimePool> {
    Arc::new(Wav2Vec2RuntimePool {
        stream_generation,
        actors: AdmittedPinnedRuntimeActorCheckoutPool::new(
            "openasr-wav2vec2-ctc-runtime-owner",
            AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                WAV2VEC2_CTC_RUNTIME_MAX_IDLE_ENTRIES,
                crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
                WAV2VEC2_CTC_RUNTIME_MAX_INSTANCES_PER_KEY,
            ),
        ),
    })
}

fn checkout_wav2vec2_prepared_runtime(
    runtime_pool: &Arc<Wav2Vec2RuntimePool>,
    preflight: &crate::GgufRuntimeSourcePreflight,
    resolved_backend: GgmlCpuGraphBackend,
) -> Result<Wav2Vec2RuntimeActor, String> {
    let backend = wav2vec2_ctc_encoder_graph_config(resolved_backend).backend;
    let source = preflight.runtime_source();
    let key = (
        PackContentKey::for_runtime_source(source),
        current_execution_lane_key(backend),
    );
    let build_key = key.clone();
    let pool = Arc::clone(runtime_pool);
    let preflight = preflight.clone();
    let pack_content_id = preflight.runtime_source.content_id().to_string();
    runtime_pool.actors.checkout_or_try_build_with(
        key,
        move || {
            let reader = build_runtime_tensor_reader_from_preflight(&preflight)
                .map_err(|error| error.to_string())?;
            let metadata = parse_wav2vec2_ctc_execution_metadata(&preflight.metadata)
                .map_err(|error| error.to_string())?;
            let tokenizer_bytes = crate::models::runtime_memory::tokenizer_btree_quote_bytes(
                preflight.metadata(),
                "wav2vec2-ctc",
            )
            .map_err(|error| error.to_string())?;
            let quote = wav2vec2_runtime_system_memory_quote(
                &preflight.tensor_index,
                metadata,
                &pack_content_id,
                tokenizer_bytes,
            )
            .map_err(|error| error.to_string())?;
            Ok((
                quote.retained_bytes,
                (preflight, reader, metadata, quote, backend),
            ))
        },
        move |(preflight, reader, metadata, quote, backend)| {
            let measured_peak = quote.peak_bytes;
            match SystemMemoryOwner::try_allocate_transaction(quote, || {
                let tokenizer = Wav2Vec2Tokenizer::from_metadata(&preflight.metadata)?;
                let weights = load_wav2vec2_ctc_encoder_weights(&reader, &metadata)
                    .map_err(|error| error.to_string())?;
                validate_wav2vec2_block_stack(metadata, &weights)?;
                let graph = Wav2Vec2CtcEncoderGraph::new(&weights, metadata, &preflight, backend)
                    .map_err(|error| error.to_string())?;
                if graph.retains_source_mapping()
                    && pool.stream_generation
                        != Some(preflight.runtime_source().strong_file_identity())
                {
                    // Only a stream-local pool pinned to this sealed generation
                    // can reuse mapped weights under the content/lane key.
                    pool.actors.evict_where(|key| key == &build_key);
                }
                let runtime = Wav2Vec2CtcPreparedRuntime { tokenizer, graph };
                let retained = runtime.retained_system_memory_bytes()?;
                // The count-only plan is the authoritative peak quote. Loader
                // temporaries are gone by the time this outcome is measured.
                Ok(SystemMemoryAllocationOutcome::new(
                    runtime,
                    measured_peak,
                    retained,
                ))
            }) {
                Ok(owner) => Ok(owner),
                Err(SystemMemoryAllocationTransactionError::Allocation(reason)) => Err(reason),
                Err(SystemMemoryAllocationTransactionError::Capacity(error)) => {
                    Err(error.to_string())
                }
            }
        },
        |error| error.to_string(),
    )
}

pub(super) fn wav2vec2_runtime_system_memory_quote(
    tensor_index: &crate::GgufTensorIndex,
    metadata: Wav2Vec2CtcExecutionMetadata,
    pack_content_id: &str,
    tokenizer_bytes: u64,
) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
    let plan = plan_wav2vec2_system_memory(tensor_index, metadata)?;
    let retained_bytes = checked_sum(
        [tokenizer_bytes, plan.graph_retained_bytes],
        "wav2vec2-ctc",
        "quoted runtime retained bytes",
    )?;
    let construction_bytes = checked_sum(
        [plan.weights_stable_bytes, plan.graph_retained_bytes],
        "wav2vec2-ctc",
        "quoted graph construction bytes",
    )?;
    let peak_bytes = tokenizer_bytes
        .checked_add(plan.weights_peak_bytes.max(construction_bytes))
        .ok_or_else(|| {
            SystemMemoryOwnerError::capacity_failure(
                "wav2vec2_ctc_runtime_quote",
                "quoted runtime peak overflowed",
            )
        })?;
    SystemMemoryAllocationQuote::new(
        format!("wav2vec2-ctc-prepared-runtime:{pack_content_id}"),
        peak_bytes,
        retained_bytes,
    )
}

impl Wav2Vec2CtcPreparedRuntime {
    fn transcribe(
        &mut self,
        samples: &[f32],
        phrase_bias: Option<&PhraseBiasConfig>,
        word_timestamps: bool,
        decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    ) -> Result<Wav2Vec2CtcTranscription, String> {
        let result = self.decode_result(samples, phrase_bias, decode_work_progress)?;
        wav2vec2_ctc_result_to_transcription(
            result,
            &self.tokenizer,
            word_timestamps,
            samples.len() as f32 / 16_000.0_f32,
        )
    }

    fn decode_result(
        &mut self,
        samples: &[f32],
        phrase_bias: Option<&PhraseBiasConfig>,
        decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    ) -> Result<CtcGreedyDecodeResult, String> {
        let frontend = Wav2Vec2Frontend::new();
        let audio = frontend
            .features_from_samples(samples)
            .map_err(|e| e.to_string())?;
        let output = self
            .graph
            .encode(&audio.samples)
            .map_err(|e| e.to_string())?;
        decode_wav2vec2_ctc_result_with_progress(
            &output,
            &self.tokenizer,
            phrase_bias,
            decode_work_progress,
        )
    }
}

pub(super) fn validate_wav2vec2_block_stack(
    metadata: Wav2Vec2CtcExecutionMetadata,
    weights: &Wav2Vec2EncoderWeights,
) -> Result<(), String> {
    // Make the block-stack descriptor LOAD-BEARING (P4 exit-signal honesty): the
    // Ctc encoder stack this pack materialized must agree with the wav2vec2
    // descriptor's declared shape / block kind / tensor scope / layer count.
    let wav2vec2_block_stack = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(WAV2VEC2_CTC_GGML_ARCHITECTURE_ID)
        .and_then(
            |descriptor| match descriptor.topology_contract.block_stack {
                OpenAsrBlockStackStrategy::Shared(stack) => Some(stack),
                OpenAsrBlockStackStrategy::ArchitectureGraph { .. } => None,
            },
        );
    validate_stage_against_descriptor(
        WAV2VEC2_CTC_GGML_ARCHITECTURE_ID,
        wav2vec2_block_stack.as_ref(),
        OpenAsrStageRole::Encoder,
        OpenAsrOrchestrationShape::Ctc,
        StageBuildPlan {
            block_kind: OpenAsrBlockKind::Wav2Vec2PostNormEncoderLayer,
            tensor_name_scope: "enc.blk",
            family_layer_count: weights.layers.len(),
        },
        &Wav2Vec2LayerCountResolver {
            n_layers: metadata.n_layers,
        },
    )
    .map_err(|error| format!("wav2vec2-ctc encoder block-stack descriptor mismatch: {error:?}"))?;
    Ok(())
}

fn decode_wav2vec2_output(
    output: super::encoder_graph::Wav2Vec2CtcEncoderOutput,
    tokenizer: &Wav2Vec2Tokenizer,
    phrase_bias: Option<&PhraseBiasConfig>,
    word_timestamps: bool,
    duration_seconds: f32,
) -> Result<Wav2Vec2CtcTranscription, String> {
    let result = decode_wav2vec2_ctc_result(&output, tokenizer, phrase_bias)?;
    wav2vec2_ctc_result_to_transcription(result, tokenizer, word_timestamps, duration_seconds)
}

pub(crate) fn decode_wav2vec2_ctc_result(
    output: &super::encoder_graph::Wav2Vec2CtcEncoderOutput,
    tokenizer: &Wav2Vec2Tokenizer,
    phrase_bias: Option<&PhraseBiasConfig>,
) -> Result<CtcGreedyDecodeResult, String> {
    decode_wav2vec2_ctc_result_with_progress(output, tokenizer, phrase_bias, None)
}

pub(super) fn decode_wav2vec2_ctc_result_with_progress(
    output: &super::encoder_graph::Wav2Vec2CtcEncoderOutput,
    tokenizer: &Wav2Vec2Tokenizer,
    phrase_bias: Option<&PhraseBiasConfig>,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
) -> Result<CtcGreedyDecodeResult, String> {
    let frame_logits: Vec<&[f32]> = (0..output.frame_count)
        .map(|f| &output.logits[f * output.vocab_size..(f + 1) * output.vocab_size])
        .collect();
    let detok = |ids: &[u32]| tokenizer.decode(ids);
    run_builtin_ctc_decode_policy(
        WAV2VEC2_CTC_DECODE_POLICY_ID,
        &frame_logits,
        output.vocab_size,
        phrase_bias,
        tokenizer,
        &detok,
        decode_work_progress,
        None,
    )
}

pub(crate) fn wav2vec2_ctc_result_to_transcription(
    result: CtcGreedyDecodeResult,
    tokenizer: &Wav2Vec2Tokenizer,
    word_timestamps: bool,
    duration_seconds: f32,
) -> Result<Wav2Vec2CtcTranscription, String> {
    let words = if word_timestamps {
        tokenizer.word_timestamps_from_token_spans(
            &result.token_spans,
            duration_seconds,
            result.frame_count,
        )?
    } else {
        Vec::new()
    };
    Ok(Wav2Vec2CtcTranscription {
        text: result.text,
        words,
    })
}

/// Dedicated GgmlAsrViewExecutor for wav2vec2-ctc (DedicatedRuntimeExecutorV1).
#[derive(Clone)]
pub(crate) struct Wav2Vec2CtcGgmlExecutor {
    cpu_sessions: Arc<CpuSessions>,
    runtime_pool: Arc<Wav2Vec2RuntimePool>,
}

impl fmt::Debug for Wav2Vec2CtcGgmlExecutor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Wav2Vec2CtcGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for Wav2Vec2CtcGgmlExecutor {
    fn default() -> Self {
        Self {
            cpu_sessions: Arc::new(CpuSessions::default()),
            runtime_pool: new_wav2vec2_runtime_pool(None),
        }
    }
}

impl Wav2Vec2CtcGgmlExecutor {
    fn for_stream(&self, source: &crate::GgmlRuntimeSource, backend: GgmlCpuGraphBackend) -> Self {
        // The CTC driver clones one verified pack for warm-up, partials and final.
        // Its private pool cannot outlive that stream or serve another generation.
        // Keep discrete GPU uploads in the shared bounded pool. A backend
        // retaining a mapping there is still detached at materialization.
        if backend != GgmlCpuGraphBackend::Gpu && super::cpu_session::is_sealed(source) {
            Self {
                cpu_sessions: Arc::clone(&self.cpu_sessions),
                runtime_pool: new_wav2vec2_runtime_pool(Some(source.strong_file_identity())),
            }
        } else {
            self.clone()
        }
    }

    fn execute_ctc_result(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<CtcGreedyDecodeResult, GgmlAsrExecutionError> {
        let fail = |reason: String| GgmlAsrExecutionError::ExecutorFailed {
            executor_id: crate::arch::WAV2VEC2_CTC_EXECUTOR_COMPONENT_ID,
            adapter_id: request.selected_family.adapter_id,
            reason,
        };
        let preflight = request.runtime_source_preflight();
        decode_wav2vec2_ctc_pcm_cached(
            &self.runtime_pool,
            &request.prepared_audio.samples_f32,
            preflight,
            request.request_options.phrase_bias.as_ref(),
            request.resolved_runtime.backend(),
        )
        .map_err(fail)
    }
}

impl Wav2Vec2CtcGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.cpu_sessions.evict(pack_content_id);
        self.runtime_pool
            .actors
            .evict_where(|(key, ..)| key.pack_content_id == pack_content_id);
    }

    fn clear_idle_state(&self) {
        self.cpu_sessions.clear();
        self.runtime_pool.actors.clear();
    }

    fn execute_streaming_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrExecutionResult, GgmlAsrExecutionError>
    {
        self.execute_inner(request, false)
    }
}

impl GgmlAsrViewExecutor for Wav2Vec2CtcGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        Wav2Vec2CtcGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        crate::arch::WAV2VEC2_CTC_EXECUTOR_COMPONENT_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<
        crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract,
        crate::GgmlAsrExecutionError,
    > {
        Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrExecutionResult, GgmlAsrExecutionError>
    {
        self.execute_inner(request, true)
    }

    fn unload_idle_state(&self) {
        self.clear_idle_state();
    }
}

impl Wav2Vec2CtcGgmlExecutor {
    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        offline: bool,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrExecutionResult, GgmlAsrExecutionError>
    {
        use crate::api::backend::Transcription;
        use crate::models::ggml_asr_executor::{GgmlAsrExecutionError, GgmlAsrExecutionResult};
        let fail = |reason: String| GgmlAsrExecutionError::ExecutorFailed {
            executor_id: crate::arch::WAV2VEC2_CTC_EXECUTOR_COMPONENT_ID,
            adapter_id: request.selected_family.adapter_id,
            reason,
        };
        // Fail-closed: consume the already-admitted Gate-0 proof, then run the
        // cached prepared-runtime path against that exact source generation.
        let session_output = if offline {
            self.cpu_sessions.transcribe(request).map_err(fail)?
        } else {
            None
        };
        let output = if let Some(output) = session_output {
            output
        } else {
            transcribe_wav2vec2_ctc_pcm_cached(
                &self.runtime_pool,
                &request.prepared_audio.samples_f32,
                request.runtime_source_preflight(),
                request.request_options.phrase_bias.as_ref(),
                request.request_options.word_timestamps,
                request.resolved_runtime.backend(),
                request
                    .execution_context
                    .decode_work_progress_observer()
                    .cloned(),
            )
            .map_err(fail)?
        };
        let duration = request.prepared_audio.samples_f32.len() as f32 / 16_000.0_f32;
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription::segment_if_nonempty(
                output.text,
                duration,
                output.words,
                None,
            ),
            carry_context: None,
            decode_truncation: None,
        })
    }
}

impl GgmlAsrStreamingExecutor for Wav2Vec2CtcGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        WAV2VEC2_CTC_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        if request.selected_family.adapter_id != WAV2VEC2_CTC_GGML_ADAPTER_ID {
            return Err(GgmlAsrExecutionError::ExecutorFailed {
                executor_id: WAV2VEC2_CTC_STREAMING_EXECUTOR_ID,
                adapter_id: request.selected_family.adapter_id,
                reason: format!(
                    "wav2vec2-ctc streaming executor requires adapter '{WAV2VEC2_CTC_GGML_ADAPTER_ID}', got '{}'",
                    request.selected_family.adapter_id
                ),
            });
        }

        // Gate-off → snapshot driver; gate-on → incremental/windowed
        // driver. The FINAL is byte-identical either way; only partials differ.
        let driver = build_ctc_streaming_driver(
            self.for_stream(
                request.verified_pack.preflight().runtime_source(),
                request.resolved_runtime.backend(),
            ),
            WAV2VEC2_CTC_STREAMING_EXECUTOR_ID,
            WAV2VEC2_CTC_GGML_ADAPTER_ID,
            request,
            STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT,
            Wav2Vec2CtcGgmlExecutor::execute_ctc_result,
            Wav2Vec2CtcGgmlExecutor::execute_streaming_view,
        );
        let session = GgmlAsrStreamingTranscriptSession::new(
            WAV2VEC2_CTC_STREAMING_EXECUTOR_ID,
            request,
            driver,
        )?;
        Ok(Box::new(session))
    }

    fn unload_idle_state(&self) {
        self.clear_idle_state();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn sealed_stream_reuses_the_warm_up_actor_for_the_first_partial() {
        use crate::content_store::{admit_file, open_declared_lease};
        use crate::device::execution_policy::ExecutionIntent;
        use crate::models::native_execution_services::{
            install_activation_reservation_context, install_native_execution_services,
            quote_and_reserve_candidate_activation, resolve_candidate_activation_lane,
            test_native_execution_services,
        };
        use crate::models::pack_verifier::PackVerifier;

        let temp = tempfile::tempdir().unwrap();
        let loose = temp.path().join("direct.oasr");
        super::super::cpu_session::tests::write_fixture(&loose);
        let root = temp.path().join("store");
        let installed = admit_file(&loose, &root, |_| Ok(())).unwrap();
        let lease = open_declared_lease(&root, &installed.digest, installed.size_bytes).unwrap();
        let pack = PackVerifier.verify_admission_lease(&lease).unwrap();
        crate::test_process_env::with_test_process_env(
            [("OPENASR_MODELS_DIR", Some(root.into_os_string()))],
            || {
                let services = test_native_execution_services();
                let _services = install_native_execution_services(&services);
                let candidate =
                    resolve_candidate_activation_lane(&services, &pack, ExecutionIntent::CpuOnly)
                        .unwrap();
                let reservation =
                    quote_and_reserve_candidate_activation(&services, &candidate, &pack).unwrap();
                let _cohort = install_activation_reservation_context(Some(reservation.context()));
                let p = pack.preflight();
                let executor = Wav2Vec2CtcGgmlExecutor::default();
                let gpu = executor.for_stream(p.runtime_source(), GgmlCpuGraphBackend::Gpu);
                assert!(Arc::ptr_eq(&gpu.runtime_pool, &executor.runtime_pool));
                let stream = executor.for_stream(p.runtime_source(), GgmlCpuGraphBackend::Cpu);
                let pool = &stream.runtime_pool;
                assert!(!Arc::ptr_eq(pool, &executor.runtime_pool));
                let backend = GgmlCpuGraphBackend::Cpu;
                let decode = |samples| {
                    decode_wav2vec2_ctc_pcm_cached(pool, &vec![0.0; samples], p, None, backend)
                        .unwrap()
                };
                let actor_id = || {
                    let key = (
                        PackContentKey::for_runtime_source(p.runtime_source()),
                        current_execution_lane_key(backend),
                    );
                    assert!(pool.actors.has_idle(&key));
                    checkout_wav2vec2_prepared_runtime(pool, p, backend)
                        .unwrap()
                        .call_mut(|_| std::thread::current().id())
                        .unwrap()
                };
                decode(3_200);
                let warm = actor_id();
                decode(6_400);
                assert_eq!(actor_id(), warm);
            },
        );
    }

    fn read_wav_mono_16k(path: &Path) -> Option<Vec<f32>> {
        let bytes = std::fs::read(path).ok()?;
        let mut i = 12;
        while i + 8 <= bytes.len() {
            let id = &bytes[i..i + 4];
            let size = u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]])
                as usize;
            if id == b"data" {
                let start = i + 8;
                let end = (start + size).min(bytes.len());
                return Some(
                    bytes[start..end]
                        .chunks_exact(2)
                        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                        .collect(),
                );
            }
            i += 8 + size + (size & 1);
        }
        None
    }

    fn wer(reference: &str, hypothesis: &str) -> f64 {
        let norm = |s: &str| -> Vec<String> {
            s.to_uppercase()
                .chars()
                .map(|c| {
                    if c.is_alphanumeric() || c.is_whitespace() {
                        c
                    } else {
                        ' '
                    }
                })
                .collect::<String>()
                .split_whitespace()
                .map(str::to_string)
                .collect()
        };
        let r = norm(reference);
        let h = norm(hypothesis);
        if r.is_empty() {
            return if h.is_empty() { 0.0 } else { 1.0 };
        }
        let mut prev: Vec<usize> = (0..=h.len()).collect();
        let mut cur = vec![0usize; h.len() + 1];
        for (i, rw) in r.iter().enumerate() {
            cur[0] = i + 1;
            for (j, hw) in h.iter().enumerate() {
                let cost = usize::from(rw != hw);
                cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        prev[h.len()] as f64 / r.len() as f64
    }

    fn roots() -> [std::path::PathBuf; 1] {
        [Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")]
    }

    fn find_rel(rel: &str) -> Option<std::path::PathBuf> {
        roots().iter().map(|r| r.join(rel)).find(|p| p.exists())
    }

    fn pack_and_clip() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
        let pack =
            find_rel("tmp/models/wav2vec2-base-960h-source/openasr/wav2vec2-base-960h-q4k.oasr")?;
        let clip = find_rel("tmp/audio/librispeech/237-134500-0000.wav")?;
        Some((pack, clip))
    }

    /// Run the LibriSpeech-clean clip through one sibling pack and assert a low
    /// WER. Skipped when the pack/clip are absent. Exercises the large-variant
    /// branches (feat_extract_norm=layer, do_stable_layer_norm, conv_bias).
    fn assert_sibling_transcribes(pack_rel: &str) {
        let (Some(pack), Some(clip)) = (
            find_rel(pack_rel),
            find_rel("tmp/audio/librispeech/237-134500-0000.wav"),
        ) else {
            eprintln!("skipping: sibling pack or clip absent ({pack_rel})");
            return;
        };
        let reference = "FRANK READ ENGLISH SLOWLY AND THE MORE HE READ ABOUT THIS \
                         DIVORCE CASE THE ANGRIER HE GREW";
        let samples = read_wav_mono_16k(&clip).expect("wav");
        let preflight = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&pack)
            .expect("runtime preflight");
        let reader = crate::ggml_runtime::build_runtime_tensor_reader_from_preflight(&preflight)
            .expect("reader");
        let metadata = preflight.metadata.as_ref();
        let hypothesis = transcribe_wav2vec2_ctc_pcm(
            &reader,
            metadata,
            &samples,
            &preflight,
            None,
            false,
            GgmlCpuGraphBackend::Cpu,
        )
        .expect("decode")
        .text;
        let wer = wer(reference, &hypothesis);
        eprintln!("{pack_rel}: hypothesis {hypothesis:?}\nWER = {wer:.3}");
        assert!(
            wer <= 0.15,
            "WER {wer:.3} too high; hypothesis: {hypothesis:?}"
        );
    }

    /// HuBERT-large-ls960-ft: feat_extract_norm=layer, stable (pre-norm) encoder,
    /// conv_bias=true. Same grouped pos-conv as base-960h.
    #[test]
    fn hubert_large_ls960_ft_transcribes_clip_when_present() {
        assert_sibling_transcribes(
            "tmp/models/hubert-large-ls960-ft-source/openasr/hubert-large-ls960-ft-q4k.oasr",
        );
    }

    /// wav2vec2-large-960h-lv60-self: same large config as HuBERT
    /// (layer/stable/conv_bias) under the `wav2vec2.` prefix.
    #[test]
    fn wav2vec2_large_lv60_transcribes_clip_when_present() {
        assert_sibling_transcribes(
            "tmp/models/wav2vec2-large-960h-lv60-self-source/openasr/\
             wav2vec2-large-960h-lv60-self-q4k.oasr",
        );
    }

    /// The WER gate: wav2vec2-base-960h transcribes the fixed clip. Skipped when
    /// the pack/clip are absent. Prints the hypothesis + WER so the per-stage
    /// pipeline can be bisected if WER is high.
    #[test]
    fn wav2vec2_ctc_transcribes_librispeech_clip_when_present() {
        let Some((pack, clip)) = pack_and_clip() else {
            eprintln!("skipping: wav2vec2 pack or clip absent");
            return;
        };
        let reference = "FRANK READ ENGLISH SLOWLY AND THE MORE HE READ ABOUT THIS \
                         DIVORCE CASE THE ANGRIER HE GREW";
        let samples = read_wav_mono_16k(&clip).expect("wav");
        let preflight = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&pack)
            .expect("runtime preflight");
        let reader = crate::ggml_runtime::build_runtime_tensor_reader_from_preflight(&preflight)
            .expect("reader");
        let metadata = preflight.metadata.as_ref();

        let hypothesis = transcribe_wav2vec2_ctc_pcm(
            &reader,
            metadata,
            &samples,
            &preflight,
            None,
            false,
            GgmlCpuGraphBackend::Cpu,
        )
        .expect("decode")
        .text;
        let wer = wer(reference, &hypothesis);
        eprintln!("wav2vec2-ctc hypothesis: {hypothesis:?}\nWER = {wer:.3}");
        assert!(
            wer <= 0.15,
            "WER {wer:.3} too high; hypothesis: {hypothesis:?}"
        );
    }
}
