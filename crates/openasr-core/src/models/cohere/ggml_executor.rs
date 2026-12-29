use std::sync::Arc;
use std::time::Instant;

use thiserror::Error;

#[cfg(test)]
use std::path::{Path, PathBuf};

use super::batched_decode::{
    CohereServeBatchEngineRegistry, CohereServeBatchJob,
    cohere_serve_batch_config_from_server_policy, cohere_serve_batch_decode_config,
    cohere_serve_batch_text_postprocess_kind, shutdown_cohere_serve_batch_engines,
    submit_cohere_serve_batch_job,
};
use super::decoder_graph::{
    CohereDecoderGraphError, CohereDecoderGraphRuntime,
    run_cohere_decoder_graph_short_form_with_runtime,
};
use super::encoder_graph::{CohereTranscribeEncoderError, CohereTranscribeEncoderGraphRuntime};
use super::frontend::{
    CohereTranscribeFrontendError, CohereTranscribeMelFeatures,
    cohere_transcribe_features_from_prepared_audio,
};
use super::graph_config::{cohere_decoder_graph_config, cohere_encoder_graph_config};
use super::prepared_runtime::{CoherePreparedRuntime, CoherePreparedRuntimeError};
use crate::COHERE_TRANSCRIBE_GGML_ADAPTER_ID;
use crate::NativeAsrSession;
use crate::arch::block_stack::{OpenAsrBlockKind, OpenAsrOrchestrationShape};
use crate::arch::hparams::{
    COHERE_TRANSCRIBE_DECODER_LAYERS_KEY, COHERE_TRANSCRIBE_ENCODER_LAYERS_KEY,
};
use crate::arch::shape_orchestrator::{
    LayerCountResolver, OpenAsrStageRole, StageBuildPlan, validate_stage_against_descriptor,
};
use crate::arch::{
    COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID, OpenAsrArchitectureRegistry, OpenAsrBlockStackStrategy,
};
use crate::ggml_runtime::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GgmlCpuGraphBackend, GgmlDecodeOutputPlan,
    GgmlDecodeReuseMode, GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput,
};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPool, AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    PinnedRuntimeActorCheckout, PinnedRuntimeActorError,
};
use crate::models::decode_token_history::build_longform_token_history_carry;
use crate::models::device_greedy_token::DeviceGreedyStepOutputMode;
use crate::models::ggml_asr_executor::{
    GgmlAsrCarryContext, GgmlAsrExecutionError, GgmlAsrExecutionResult,
    GgmlAsrExecutionViewRequest, GgmlAsrPreparedAudioView, GgmlAsrStreamingExecutor,
    GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor, OfflineBatching, OfflineWeightKey,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ, build_seq2seq_streaming_session,
};
use crate::models::native_execution_services::session::{
    CpuSessionDemand, Session, SessionPool, SessionRequest, Stage,
};
use crate::models::native_execution_services::{ExecutionLaneKey, current_execution_lane_key};
use crate::models::prepared_runtime_cache::PreparedRuntimeCache;
use crate::models::runtime_cache_coordinator::{PackContentKey, canonical_runtime_cache_path};
use crate::models::runtime_prepared_registry::BuiltinPreparedRuntimeRegistryError;
use crate::models::seq2seq_decoder_state::{Seq2SeqDecoderState, Seq2SeqResidentCapacity};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryCapacity, SystemMemoryOwner,
};

const COHERE_EXECUTOR_ID: &str = crate::arch::COHERE_TRANSCRIBE_EXECUTOR_COMPONENT_ID;
const COHERE_STREAMING_EXECUTOR_ID: &str = "cohere-transcribe-ggml-snapshot-streaming-executor-v1";
const COHERE_RUNTIME_ACTOR_MAX_IDLE_ENTRIES: usize = 4;
const COHERE_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY: usize = 2;
use super::prompt::{
    COHERE_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT, build_cohere_initial_prompt_token_ids,
};
const COHERE_DEBUG_TIMINGS_ENV: &str = "OPENASR_COHERE_DEBUG_TIMINGS";
const COHERE_DEBUG_ENCODER_ENV: &str = "OPENASR_COHERE_DEBUG_ENCODER";

type CohereEncoderRuntimeCacheKey = (PackContentKey, ExecutionLaneKey);
/// (pack content id, backend, resident self/cross spans). The content id
/// ([`PackContentKey::for_runtime_source`]) keeps an in-place pack
/// replacement at the same path from reusing a runtime built from the old
/// bytes. Logical per-chunk shapes do not belong in this key: the runtime
/// activates them inside the planner-reserved spans without reallocating.
type CohereDecoderRuntimeCacheKey = (
    PackContentKey,
    ExecutionLaneKey,
    Seq2SeqResidentCapacity,
    GgmlDecodeOutputPlan,
    GgmlDecodeReuseMode,
);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CohereUnifiedRuntimeCacheKey {
    content: PackContentKey,
    cpu_generation: Option<(crate::StrongFileIdentity, usize)>,
    lane: ExecutionLaneKey,
    resident_capacity: Seq2SeqResidentCapacity,
    output_plan: GgmlDecodeOutputPlan,
    reuse_mode: GgmlDecodeReuseMode,
}

/// The graph runtimes are backend-owned (`GgmlCpuGraphRunner` is not `Send`)
/// and therefore must stay on one owner thread for their whole lifetime. The
/// prepared-runtime handle is deliberately part of the actor state rather
/// than merely a build-closure capture: it keeps the host lease that backs the
/// mmap/dequantized weights alive for as long as the native arena can refer to
/// them, including while the actor is idle in the checkout pool.
struct CohereEncoderRuntimeActorState {
    runtime: CohereTranscribeEncoderGraphRuntime,
    _prepared_owner: model_load::Owner,
}

impl std::fmt::Debug for CohereEncoderRuntimeActorState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereEncoderRuntimeActorState")
            .finish_non_exhaustive()
    }
}

struct CohereDecoderRuntimeActorState {
    runtime: CohereDecoderGraphRuntime,
    _prepared_owner: model_load::Owner,
}

struct CohereUnifiedRuntimeActorState {
    encoder: CohereTranscribeEncoderGraphRuntime,
    decoder: CohereDecoderGraphRuntime,
    _prepared_owner: model_load::Owner,
}

impl std::fmt::Debug for CohereUnifiedRuntimeActorState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereUnifiedRuntimeActorState")
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for CohereDecoderRuntimeActorState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereDecoderRuntimeActorState")
            .finish_non_exhaustive()
    }
}

type CohereEncoderRuntimePool = AdmittedPinnedRuntimeActorCheckoutPool<
    CohereEncoderRuntimeCacheKey,
    CohereEncoderRuntimeActorState,
>;
type CohereDecoderRuntimePool = AdmittedPinnedRuntimeActorCheckoutPool<
    CohereDecoderRuntimeCacheKey,
    CohereDecoderRuntimeActorState,
>;
type CohereUnifiedRuntimePool = AdmittedPinnedRuntimeActorCheckoutPool<
    CohereUnifiedRuntimeCacheKey,
    CohereUnifiedRuntimeActorState,
>;
type CohereEncoderRuntimeActor =
    PinnedRuntimeActorCheckout<CohereEncoderRuntimeCacheKey, CohereEncoderRuntimeActorState>;
type CohereDecoderRuntimeActor =
    PinnedRuntimeActorCheckout<CohereDecoderRuntimeCacheKey, CohereDecoderRuntimeActorState>;
enum CohereUnifiedRuntimeActor {
    Cpu(Session<CohereUnifiedRuntimeCacheKey, CohereUnifiedRuntimeActorState>),
    Gpu(PinnedRuntimeActorCheckout<CohereUnifiedRuntimeCacheKey, CohereUnifiedRuntimeActorState>),
}

impl CohereUnifiedRuntimeActor {
    fn run<O: Send + 'static, E: Send + 'static>(
        &self,
        stage: Stage,
        job: impl FnOnce(&mut CohereUnifiedRuntimeActorState) -> Result<O, E> + Send + 'static,
    ) -> Result<Result<O, E>, PinnedRuntimeActorError> {
        match self {
            Self::Cpu(session) => session.run(stage, job),
            Self::Gpu(actor) => actor.call_mut_fallible(job),
        }
    }
}

// Test-only build counters, incremented from inside the two caches' `build`
// closures below -- lets a same-thread test pin "a second call against the
// same pack content id reuses the cached runtime" as a structural fact
// (build count stays put across two calls) rather than inferring cache-hit
// behavior from wall-clock timing. Mirrors
// `moss_transcribe_diarize::executor`'s `MOSS_TD_ENCODER_RUNTIME_BUILD_COUNT`.
#[cfg(test)]
thread_local! {
    static COHERE_ENCODER_RUNTIME_BUILD_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COHERE_DECODER_RUNTIME_BUILD_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn cohere_runtime_build_counts_for_test() -> (usize, usize) {
    (
        COHERE_ENCODER_RUNTIME_BUILD_COUNT.with(std::cell::Cell::get),
        COHERE_DECODER_RUNTIME_BUILD_COUNT.with(std::cell::Cell::get),
    )
}

fn cohere_unified_system_memory_shape(
    encoder_retained: u64,
    decoder_peak: u64,
    decoder_retained: u64,
) -> Result<(u64, u64), String> {
    let retained = encoder_retained
        .checked_add(decoder_retained)
        .ok_or_else(|| "cohere unified retained bytes overflowed".to_string())?;
    let peak = encoder_retained
        .checked_add(decoder_peak)
        .ok_or_else(|| "cohere unified construction peak overflowed".to_string())?;
    Ok((peak, retained))
}

impl CohereUnifiedRuntimeActorState {
    fn system_memory_quote(
        metadata: super::runtime_contract::CohereTranscribeExecutionMetadata,
        decoder_state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
        pack_content_id: &str,
        greedy_step_output_mode: DeviceGreedyStepOutputMode,
    ) -> Result<SystemMemoryAllocationQuote, String> {
        let encoder =
            CohereTranscribeEncoderGraphRuntime::quoted_retained_system_memory_bytes(metadata)?;
        let decoder_retained =
            CohereDecoderGraphRuntime::quoted_retained_system_memory_bytes(metadata)?;
        let decoder_peak = CohereDecoderGraphRuntime::quoted_construction_peak_system_memory_bytes(
            metadata,
            greedy_step_output_mode,
        )?;
        let (peak, retained) =
            cohere_unified_system_memory_shape(encoder, decoder_peak, decoder_retained)?;
        let capacity = decoder_state.resident_capacity();
        SystemMemoryAllocationQuote::new(
            format!(
                "cohere-unified-runtime:{pack_content_id}:self={}:cross={}",
                capacity.self_attention_positions, capacity.cross_attention_positions
            ),
            peak,
            retained,
        )
        .map_err(|error| error.to_string())
    }

    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add(
            self.encoder.retained_system_memory_bytes()?,
            "cohere unified encoder runtime",
        )?;
        bytes.add(
            self.decoder.retained_system_memory_bytes()?,
            "cohere unified decoder runtime",
        )?;
        Ok(bytes.finish())
    }

    fn construction_peak_system_memory_bytes(&self) -> Result<u64, String> {
        cohere_unified_system_memory_shape(
            self.encoder.retained_system_memory_bytes()?,
            self.decoder.construction_peak_system_memory_bytes()?,
            self.decoder.retained_system_memory_bytes()?,
        )
        .map(|(peak, _)| peak)
    }
}

mod model_load;

fn cohere_cpu_session_pack(
    model_id: Option<&str>,
    tensor_types: impl Iterator<Item = i32>,
) -> bool {
    let tier = match model_id {
        Some("cohere-transcribe-03-2026") => None,
        Some(id) => match id.split_once(':') {
            Some(("cohere-transcribe-03-2026", tag)) => match crate::canonical_quant_tag(tag) {
                "fp16" => Some(GGML_TYPE_F16),
                "q8_0" => Some(GGML_TYPE_Q8_0),
                _ => return false,
            },
            _ => return false,
        },
        None => return false,
    };
    let mut actual = GGML_TYPE_F32;
    for storage in tensor_types {
        match storage {
            GGML_TYPE_Q8_0 => actual = GGML_TYPE_Q8_0,
            GGML_TYPE_F16 if actual == GGML_TYPE_F32 => actual = GGML_TYPE_F16,
            GGML_TYPE_F32 | GGML_TYPE_F16 => (),
            _ => return false,
        }
    }
    actual != GGML_TYPE_F32 && tier.is_none_or(|tier| tier == actual)
}

fn cohere_unified_runtime_enabled(
    allow_unified_runtime: bool,
    resolved_runtime: ResolvedFamilyRuntimeInput,
    adapter_active: bool,
    serve_batch_active: bool,
) -> bool {
    // The request boundary owns the immutable output/reuse decision. Cohere's
    // production decoder is deliberately complete-logits + fresh-graph for
    // every lane; this gate only keeps the unified owner available for the
    // same selected GPU without reintroducing provider, scheduler, or
    // placement-derived authorization.
    allow_unified_runtime
        && !adapter_active
        && !serve_batch_active
        && resolved_runtime.backend() == GgmlCpuGraphBackend::Gpu
        && resolved_runtime.output_plan() != GgmlDecodeOutputPlan::NativeFirstMaxToken
        && resolved_runtime.reuse_mode() == GgmlDecodeReuseMode::FreshGraph
        && {
            let encoder = cohere_encoder_graph_config(GgmlCpuGraphBackend::Gpu);
            let decoder = cohere_decoder_graph_config(GgmlCpuGraphBackend::Gpu, false);
            !encoder.use_scheduler && !decoder.use_scheduler
        }
}

fn cohere_greedy_step_output_mode(
    resolved_runtime: ResolvedFamilyRuntimeInput,
    force_full_logits: bool,
) -> DeviceGreedyStepOutputMode {
    if force_full_logits {
        return DeviceGreedyStepOutputMode::FullLogits;
    }
    crate::models::device_greedy_token::device_greedy_step_output_mode_for_resolved_runtime(
        resolved_runtime,
    )
}

#[derive(Debug, Error)]
enum CohereTranscribeGgmlExecutorError {
    #[error("cohere-transcribe ggml executor requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: String,
    },
    #[error("cohere-transcribe ggml executor runtime preparation failed: {reason}")]
    PreparedRuntimeFailed { reason: String },
    #[error("cohere-transcribe ggml executor frontend failed: {reason}")]
    FrontendFailed { reason: String },
    #[error("cohere-transcribe ggml executor encoder failed: {reason}")]
    EncoderFailed { reason: String },
    #[error("cohere-transcribe ggml executor decoder failed: {reason}")]
    DecoderFailed { reason: String },
    #[error("cohere-transcribe {stage} runtime ownership failed: {reason}")]
    RuntimeOwnershipFailed { stage: &'static str, reason: String },
    /// Carries a transient serve-batch failure (queue full / owner gone / reply
    /// timeout) through to the `execute` trait boundary so it can become a
    /// retryable HTTP status instead of a generic 500.
    #[error("{reason}")]
    ServeBatchUnavailable { reason: String, retryable: bool },
}

/// Resolves a cohere block-stack stage's `layer_count_hparam` to the count parsed
/// from the GGUF hparams (NOT `layers.len()` — see the [`LayerCountResolver`]
/// honesty contract), so `validate_stage_against_descriptor` can cross-check each
/// materialized stack against the descriptor's declared key.
struct CohereLayerCountResolver {
    encoder_layers: usize,
    decoder_layers: usize,
}

impl LayerCountResolver for CohereLayerCountResolver {
    fn resolve_layer_count(&self, hparam_key: &'static str) -> Option<usize> {
        match hparam_key {
            COHERE_TRANSCRIBE_ENCODER_LAYERS_KEY => Some(self.encoder_layers),
            COHERE_TRANSCRIBE_DECODER_LAYERS_KEY => Some(self.decoder_layers),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CohereTranscribeGgmlExecutor {
    model_builds: model_load::ModelBuilds,
    runtime_cache_by_path: PreparedRuntimeCache<model_load::MappedRuntime>,
    encoder_runtimes: Arc<CohereEncoderRuntimePool>,
    decoder_runtimes: Arc<CohereDecoderRuntimePool>,
    unified_gpu_runtimes: Arc<CohereUnifiedRuntimePool>,
    cpu_sessions: Arc<SessionPool<CohereUnifiedRuntimeCacheKey, CohereUnifiedRuntimeActorState>>,
    serve_batch_engines: CohereServeBatchEngineRegistry,
}

impl Default for CohereTranscribeGgmlExecutor {
    fn default() -> Self {
        let max_committed_requested_bytes =
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        let limits = AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
            COHERE_RUNTIME_ACTOR_MAX_IDLE_ENTRIES,
            max_committed_requested_bytes,
            COHERE_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
        );
        Self {
            model_builds: model_load::ModelBuilds::default(),
            runtime_cache_by_path: PreparedRuntimeCache::default(),
            encoder_runtimes: Arc::new(AdmittedPinnedRuntimeActorCheckoutPool::new(
                "openasr-cohere-encoder-owner",
                limits,
            )),
            decoder_runtimes: Arc::new(AdmittedPinnedRuntimeActorCheckoutPool::new(
                "openasr-cohere-decoder-owner",
                limits,
            )),
            unified_gpu_runtimes: Arc::new(AdmittedPinnedRuntimeActorCheckoutPool::new(
                "openasr-cohere-unified-gpu-owner",
                limits,
            )),
            cpu_sessions: Arc::new(SessionPool::new("openasr-coh-cpu", limits)),
            serve_batch_engines: CohereServeBatchEngineRegistry::default(),
        }
    }
}

impl CohereTranscribeGgmlExecutor {
    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        skip_serve_batch: bool,
        allow_unified_runtime: bool,
    ) -> Result<GgmlAsrExecutionResult, CohereTranscribeGgmlExecutorError> {
        if request.selected_family.adapter_id != COHERE_TRANSCRIBE_GGML_ADAPTER_ID {
            return Err(CohereTranscribeGgmlExecutorError::AdapterMismatch {
                expected: COHERE_TRANSCRIBE_GGML_ADAPTER_ID,
                found: request.selected_family.adapter_id.to_string(),
            });
        }
        let decoder_state =
            crate::models::seq2seq_decoder_state::Seq2SeqDecoderState::from_request_state(
                &request.decoder_state,
                super::capacity::COHERE_DECODER_STATE_IDS,
            )
            .map_err(|error| CohereTranscribeGgmlExecutorError::DecoderFailed {
                reason: error.to_string(),
            })?;

        let preflight_start = debug_timing_start();
        let preflight = request.runtime_source_preflight();
        let resolved_runtime = request.resolved_runtime;
        let backend = resolved_runtime.backend();
        // Snapshot the exact request lane once at the boundary. Every owner and
        // cache below receives this identity; none may re-read ambient TLS.
        let execution_lane = current_execution_lane_key(backend);
        // The legacy Cohere CPU runner computes full logits even when the
        // shared planner authorizes native first-max. Keep that behavior and
        // the request's plan unchanged when selecting its owner.
        let cpu_demand = (allow_unified_runtime
            && backend == GgmlCpuGraphBackend::Cpu
            && !request.request_options.serve_batch.enabled()
            && request.request_options.adapter_path.is_none()
            && resolved_runtime.reuse_mode() == GgmlDecodeReuseMode::FreshGraph
            && cohere_cpu_session_pack(
                preflight.metadata().get_string("openasr.model.id"),
                preflight
                    .tensor_index()
                    .tensors()
                    .iter()
                    .map(|t| t.ggml_type),
            )
            && model_load::sealed_cpu_source(preflight.runtime_source()).is_some())
        .then(CpuSessionDemand::preparing);
        emit_cohere_debug_timing_if_enabled("runtime_preflight", preflight_start, None);
        let prepared_runtime_start = debug_timing_start();
        let prepared_runtime_owner = self.prepare_for_route(request, cpu_demand.is_some())?;
        let prepared_runtime = prepared_runtime_owner
            .as_ref()
            .as_cohere_transcribe()
            .ok_or_else(|| CohereTranscribeGgmlExecutorError::PreparedRuntimeFailed {
                reason: format!(
                    "prepared runtime registry returned non-cohere runtime for architecture '{}'",
                    request.selected_family.model_architecture
                ),
            })?;
        emit_cohere_debug_timing_if_enabled("prepared_runtime", prepared_runtime_start, None);
        let frontend_start = debug_timing_start();
        let features = cohere_transcribe_features_from_prepared_audio(
            &request.prepared_audio,
            &prepared_runtime.frontend_plan,
        )
        .map_err(map_frontend_error)?;
        emit_cohere_debug_timing_if_enabled(
            "frontend",
            frontend_start,
            Some(format!(
                "frames={} mels={}",
                features.n_frames, features.n_mels
            )),
        );
        emit_cohere_debug_feature_preview_if_enabled(&features);
        self.decode_with_prepared_runtime(
            preflight,
            request,
            prepared_runtime,
            Arc::clone(&prepared_runtime_owner),
            features,
            decoder_state,
            skip_serve_batch,
            allow_unified_runtime,
            execution_lane,
            cpu_demand,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_prepared_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        request: &GgmlAsrExecutionViewRequest,
        prepared_runtime: &CoherePreparedRuntime,
        prepared_runtime_owner: model_load::Owner,
        features: CohereTranscribeMelFeatures,
        decoder_state: Seq2SeqDecoderState,
        skip_serve_batch: bool,
        allow_unified_runtime: bool,
        execution_lane: ExecutionLaneKey,
        cpu_demand: Option<CpuSessionDemand>,
    ) -> Result<GgmlAsrExecutionResult, CohereTranscribeGgmlExecutorError> {
        let runtime_source = &preflight.runtime_source;
        let runtime_path = runtime_source.path();
        // Make the block-stack descriptor load-bearing (P4 S5e/S5f): fail closed
        // unless the conformer-encoder + seq2seq-decoder stacks this runtime
        // materialized agree with the cohere descriptor's declared shape / block
        // kinds / tensor-name scopes / layer counts. A drift means the data and
        // the hand-wired composers disagree — never silently build the wrong thing.
        let cohere_descriptor = OpenAsrArchitectureRegistry::with_builtins()
            .find_by_model_architecture(COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID);
        let cohere_block_stack =
            cohere_descriptor.as_ref().and_then(|descriptor| {
                match &descriptor.topology_contract.block_stack {
                    OpenAsrBlockStackStrategy::Shared(stack) => Some(stack),
                    OpenAsrBlockStackStrategy::ArchitectureGraph { .. } => None,
                }
            });
        let layer_resolver = CohereLayerCountResolver {
            encoder_layers: prepared_runtime.metadata.encoder_layers,
            decoder_layers: prepared_runtime.metadata.decoder_layers,
        };
        validate_stage_against_descriptor(
            COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            cohere_block_stack,
            OpenAsrStageRole::Encoder,
            OpenAsrOrchestrationShape::Seq2SeqEncoderDecoder,
            StageBuildPlan {
                block_kind: OpenAsrBlockKind::ConformerBlock,
                tensor_name_scope: "enc.blk",
                family_layer_count: prepared_runtime.encoder_weights.layers.len(),
            },
            &layer_resolver,
        )
        .map_err(
            |error| CohereTranscribeGgmlExecutorError::PreparedRuntimeFailed {
                reason: format!("cohere encoder block-stack descriptor mismatch: {error:?}"),
            },
        )?;
        validate_stage_against_descriptor(
            COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            cohere_block_stack,
            OpenAsrStageRole::Decoder,
            OpenAsrOrchestrationShape::Seq2SeqEncoderDecoder,
            StageBuildPlan {
                block_kind: OpenAsrBlockKind::Seq2SeqDecoderLayer,
                tensor_name_scope: "dec.blk",
                family_layer_count: prepared_runtime.decoder_weights.layers.len(),
            },
            &layer_resolver,
        )
        .map_err(
            |error| CohereTranscribeGgmlExecutorError::PreparedRuntimeFailed {
                reason: format!("cohere decoder block-stack descriptor mismatch: {error:?}"),
            },
        )?;

        let prompt = prepared_runtime
            .decode_prompt(
                request.request_options.language.as_deref(),
                &request.request_options,
            )
            .map_err(|error| CohereTranscribeGgmlExecutorError::DecoderFailed {
                reason: error.to_string(),
            })?;
        let initial_prompt_tokens = build_cohere_initial_prompt_token_ids(
            prompt.token_ids,
            &request.request_options,
            prepared_runtime.metadata,
        )
        .map_err(|error| CohereTranscribeGgmlExecutorError::DecoderFailed {
            reason: error.to_string(),
        })?;
        let eos_token_id = prompt.eos_token_id.ok_or_else(|| {
            CohereTranscribeGgmlExecutorError::DecoderFailed {
                reason: "cohere decode prompt is missing EOS token id".to_string(),
            }
        })?;
        let resolved_runtime = request.resolved_runtime;
        let backend = resolved_runtime.backend();
        // Cohere must keep the request-selected GPU lane. Do not re-resolve a
        // provider, consult placement telemetry, or opt into a CPU decoder.
        let prefer_cpu_decoder = false;
        let serve_batch_config =
            cohere_serve_batch_config_from_server_policy(request.request_options.serve_batch);
        let decoder_config = cohere_decoder_graph_config(backend, prefer_cpu_decoder);
        let can_use_serve_batch = !skip_serve_batch
            && decoder_config.backend.is_gpu_class()
            && !decoder_config.use_scheduler
            && resolved_runtime.output_plan() == GgmlDecodeOutputPlan::FullLogits
            // The generic owner currently requires a persistent batched graph;
            // no evidence means FreshGraph, so production Cohere serve-batch is
            // deliberately disabled rather than silently reusing topology.
            && resolved_runtime.reuse_mode() == GgmlDecodeReuseMode::ReusableGraph;
        let serve_batch_active = serve_batch_config.is_some() && can_use_serve_batch;
        let greedy_step_output_mode = cohere_greedy_step_output_mode(
            resolved_runtime,
            skip_serve_batch || !allow_unified_runtime || serve_batch_active,
        );
        let unified_runtime = if cpu_demand.is_some() {
            Some(self.checkout_cpu_session(
                request,
                prepared_runtime,
                Arc::clone(&prepared_runtime_owner),
                decoder_state,
                execution_lane.clone(),
            )?)
        } else if cohere_unified_runtime_enabled(
            allow_unified_runtime,
            resolved_runtime,
            request.request_options.adapter_path.is_some(),
            serve_batch_active,
        ) {
            Some(self.checkout_unified_gpu_runtime(
                preflight,
                Arc::clone(&prepared_runtime_owner),
                prepared_runtime.metadata,
                decoder_state,
                prepared_runtime.metadata.decoder_d_model,
                backend,
                execution_lane.clone(),
                resolved_runtime,
                greedy_step_output_mode,
            )?)
        } else {
            None
        };
        drop(cpu_demand);
        let encoder_start = debug_timing_start();
        let encoder_output = match unified_runtime.as_ref() {
            Some(actor) => self.encode_with_unified_runtime(actor, features),
            None => self.encode_with_owned_cohere_encoder_runtime(
                preflight,
                features,
                backend,
                execution_lane.clone(),
                Arc::clone(&prepared_runtime_owner),
            ),
        }
        .map_err(map_encoder_error)?;
        emit_cohere_debug_timing_if_enabled(
            "encoder",
            encoder_start,
            Some(format!(
                "frames={} hidden={}",
                encoder_output.frame_count, encoder_output.hidden_size
            )),
        );
        emit_cohere_debug_encoder_preview_if_enabled(&encoder_output);
        let decoder_start = debug_timing_start();
        let audio_duration = audio_duration_seconds(&request.prepared_audio);
        let decode = if let Some(actor) = unified_runtime.as_ref() {
            self.decode_with_unified_runtime(
                actor,
                &prepared_runtime.tokenizer,
                prepared_runtime.metadata,
                &initial_prompt_tokens,
                eos_token_id,
                encoder_output,
                decoder_state,
                request.request_options.phrase_bias.as_ref(),
                request.request_options.word_timestamps,
                audio_duration,
                &request.execution_context.control,
                request.execution_context.decode_work_progress_observer(),
                request.execution_context.unstable_decode_text_observer(),
            )
            .map_err(map_decoder_error)?
        } else if let Some(serve_batch_config) = serve_batch_config.filter(|_| can_use_serve_batch)
        {
            let decode_config = cohere_serve_batch_decode_config(
                &initial_prompt_tokens,
                prepared_runtime.metadata,
                encoder_output.frame_count,
                decoder_state,
                eos_token_id,
                &prepared_runtime.tokenizer,
                request.request_options.phrase_bias.as_ref(),
            )
            .map_err(|error| CohereTranscribeGgmlExecutorError::DecoderFailed {
                reason: error.to_string(),
            })?;
            submit_cohere_serve_batch_job(
                &self.serve_batch_engines,
                serve_batch_config,
                CohereServeBatchJob {
                    runtime_cache_path: canonical_runtime_cache_path(runtime_path),
                    build_identity:
                        crate::models::ggml_asr_executor::serve_batch_build_identity_for_request(
                            &request.request_options,
                            "cohere",
                            decoder_config.backend,
                            runtime_source,
                        ),
                    backend: decoder_config.backend,
                    lane: execution_lane.clone(),
                    output_plan: resolved_runtime.output_plan(),
                    reuse_mode: resolved_runtime.reuse_mode(),
                    uses_scheduler: decoder_config.use_scheduler,
                    decoder_weights: prepared_runtime.decoder_weights.clone(),
                    decoder_state,
                    tokenizer: prepared_runtime.tokenizer.clone(),
                    metadata: prepared_runtime.metadata,
                    // Moved (not cloned): this branch is the last use of
                    // `encoder_output` -- the `else` branch below only
                    // borrows it, and nothing reads it after the if/else.
                    encoder_output,
                    decode_config,
                    text_postprocess_kind: cohere_serve_batch_text_postprocess_kind().map_err(
                        |error| CohereTranscribeGgmlExecutorError::DecoderFailed {
                            reason: error.to_string(),
                        },
                    )?,
                    word_timestamps: request.request_options.word_timestamps,
                    audio_duration_seconds: audio_duration,
                    prefer_cpu_backend: prefer_cpu_decoder,
                    execution_context: Arc::clone(&request.execution_context),
                },
            )
            .map_err(|error| match error.unavailable_retryable() {
                Some(retryable) => CohereTranscribeGgmlExecutorError::ServeBatchUnavailable {
                    reason: error.to_string(),
                    retryable,
                },
                None => CohereTranscribeGgmlExecutorError::DecoderFailed {
                    reason: error.to_string(),
                },
            })?
        } else {
            self.decode_with_owned_cohere_decoder_runtime(
                preflight.runtime_source.content_id(),
                &prepared_runtime.tokenizer,
                prepared_runtime.metadata,
                &initial_prompt_tokens,
                eos_token_id,
                encoder_output,
                decoder_state,
                request.request_options.phrase_bias.as_ref(),
                backend,
                prefer_cpu_decoder,
                resolved_runtime,
                execution_lane.clone(),
                request.request_options.word_timestamps,
                audio_duration,
                &request.execution_context.control,
                request.execution_context.decode_work_progress_observer(),
                request.execution_context.unstable_decode_text_observer(),
                Arc::clone(&prepared_runtime_owner),
            )
            .map_err(map_decoder_error)?
        };
        emit_cohere_debug_timing_if_enabled(
            "decoder",
            decoder_start,
            Some(format!(
                "generated_tokens={} text_len={}",
                decode.generated_tokens.len(),
                decode.transcription.text.len()
            )),
        );
        emit_cohere_debug_tokens_if_enabled(
            &prepared_runtime.tokenizer,
            &initial_prompt_tokens,
            &decode.generated_tokens,
            &decode.transcription.text,
        );
        let carry_prompt_token_ids =
            build_cohere_carry_prompt_token_ids(&request.request_options, &decode.generated_tokens);
        // cohere-transcribe's diarized mode emits inline speaker turns but no
        // audio timestamps the decode could be anchored to, and its plain mode
        // is a single whole-buffer span -- so the cut point has no honest
        // second to name. See `DecodeTruncation::transcript_covers_up_to_seconds`.
        let decode_truncation = decode.stop_reason.into_decode_truncation(None);
        Ok(GgmlAsrExecutionResult {
            transcription: decode.transcription,
            carry_context: carry_prompt_token_ids.map(|prompt_token_ids| GgmlAsrCarryContext {
                prompt_text: None,
                prompt_token_ids: Some(prompt_token_ids),
            }),
            decode_truncation,
        })
    }

    /// Evicts exactly `pack_content_id`'s cached prepared runtime, releasing
    /// resident state left over from a since-replaced pack without touching
    /// any other content identity. Reached through
    /// [`crate::NativeExecutionServices::evict_prepared_runtime_content_id`].
    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.encoder_runtimes
            .evict_where(|key| key.0.pack_content_id == pack_content_id);
        self.decoder_runtimes
            .evict_where(|key| key.0.pack_content_id == pack_content_id);
        self.unified_gpu_runtimes
            .evict_where(|key| key.content.pack_content_id == pack_content_id);
        self.model_builds.invalidate(Some(pack_content_id));
        self.runtime_cache_by_path.evict_content_id(pack_content_id);
        self.cpu_sessions
            .evict_where(|key| key.content.pack_content_id == pack_content_id);
        shutdown_cohere_serve_batch_engines(&self.serve_batch_engines);
    }
}

// Covers both a genuinely poisoned slot mutex and a build attempt that
// panicked and was caught (mutex stays unpoisoned, slot stays empty,
// retryable) -- see `PreparedRuntimeCache::get_or_try_insert_with`. Either way
// the cache could not deliver a prepared runtime for this attempt; the
// caller's next request retries clean.
fn cohere_runtime_cache_slot_unavailable() -> CohereTranscribeGgmlExecutorError {
    CohereTranscribeGgmlExecutorError::PreparedRuntimeFailed {
        reason:
            "cohere runtime cache slot unavailable (poisoned lock or a caught build panic); retry"
                .to_string(),
    }
}

fn audio_duration_seconds(prepared_audio: &GgmlAsrPreparedAudioView) -> f32 {
    prepared_audio.samples_f32.len() as f32 / prepared_audio.sample_rate_hz.max(1) as f32
}

impl CohereTranscribeGgmlExecutor {
    fn map_actor_error(
        stage: &'static str,
        error: PinnedRuntimeActorError,
    ) -> CohereTranscribeGgmlExecutorError {
        CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
            stage,
            reason: error.to_string(),
        }
    }

    fn checkout_cpu_session(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        model: &CoherePreparedRuntime,
        prepared_owner: model_load::Owner,
        decoder_state: Seq2SeqDecoderState,
        lane: ExecutionLaneKey,
    ) -> Result<CohereUnifiedRuntimeActor, CohereTranscribeGgmlExecutorError> {
        let source = model.preflight.runtime_source();
        let content_id = source.content_id();
        let key = CohereUnifiedRuntimeCacheKey {
            content: PackContentKey::for_runtime_source(source),
            // The session pins this allocation, so its address cannot be
            // reused while a stale session or queued checkout still owns it.
            cpu_generation: Some((
                source.strong_file_identity(),
                Arc::as_ptr(&prepared_owner) as usize,
            )),
            lane,
            resident_capacity: decoder_state.resident_capacity(),
            output_plan: request.resolved_runtime.output_plan(),
            reuse_mode: request.resolved_runtime.reuse_mode(),
        };
        let capacity_error = |reason| CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
            stage: "cpu-session",
            reason,
        };
        let backend = GgmlCpuGraphBackend::Cpu;
        let generation = Arc::downgrade(&prepared_owner);
        let session = self.cpu_sessions.checkout_session(
            key.clone(),
            SessionRequest {
                content_id,
                control: &request.execution_context.control,
                cpu: Some([
                    cohere_encoder_graph_config(backend),
                    cohere_decoder_graph_config(backend, false),
                ]),
                max_sessions: COHERE_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
            },
            || {
                CohereUnifiedRuntimeActorState::system_memory_quote(
                    model.metadata,
                    decoder_state,
                    content_id,
                    DeviceGreedyStepOutputMode::FullLogits,
                )
                .map_err(capacity_error)
            },
            move || {
                let model = prepared_owner
                    .as_ref()
                    .as_cohere_transcribe()
                    .ok_or_else(|| {
                        capacity_error("CPU session received a non-Cohere prepared model".into())
                    })?;
                model
                    .retain_cpu_weight_residency()
                    .map_err(capacity_error)?;
                let encoder = CohereTranscribeEncoderGraphRuntime::new(
                    &model.encoder_weights,
                    model.metadata,
                    &model.preflight,
                    backend,
                )
                .map_err(map_encoder_error)?;
                let loaded = encoder.loaded_weight_context().ok_or_else(|| {
                    capacity_error("CPU encoder did not retain the loaded weight context".into())
                })?;
                let decoder = CohereDecoderGraphRuntime::new_with_shared_cpu_weights(
                    &model.decoder_weights,
                    model.metadata,
                    decoder_state,
                    loaded.clone(),
                )
                .map_err(map_decoder_error)?;
                Ok(CohereUnifiedRuntimeActorState {
                    encoder,
                    decoder,
                    _prepared_owner: prepared_owner,
                })
            },
            CohereUnifiedRuntimeActorState::retained_system_memory_bytes,
            |error| Self::map_actor_error("cpu-session", error),
        )?;
        // Eviction detaches the model first. If it raced a queued checkout,
        // invalidate only that old session before its staged return can commit.
        if !self
            .runtime_cache_by_path
            .ready(source)
            .is_some_and(|current| std::sync::Weak::ptr_eq(&generation, &Arc::downgrade(&current)))
        {
            self.cpu_sessions.evict_where(|candidate| candidate == &key);
        }
        Ok(CohereUnifiedRuntimeActor::Cpu(session))
    }

    fn checkout_unified_gpu_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        prepared_owner: model_load::Owner,
        metadata: super::runtime_contract::CohereTranscribeExecutionMetadata,
        decoder_state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
        cross_hidden_size: usize,
        backend: GgmlCpuGraphBackend,
        lane: ExecutionLaneKey,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        greedy_step_output_mode: DeviceGreedyStepOutputMode,
    ) -> Result<CohereUnifiedRuntimeActor, CohereTranscribeGgmlExecutorError> {
        let key = CohereUnifiedRuntimeCacheKey {
            content: PackContentKey::for_runtime_source(&preflight.runtime_source),
            cpu_generation: None,
            lane: lane.clone(),
            resident_capacity: decoder_state.resident_capacity(),
            output_plan: resolved_runtime.output_plan(),
            reuse_mode: resolved_runtime.reuse_mode(),
        };
        let preflight = preflight.clone();
        let pack_content_id = preflight.runtime_source.content_id().to_string();
        self.unified_gpu_runtimes.checkout_or_try_build_with(
            key,
            move || {
                let quote = CohereUnifiedRuntimeActorState::system_memory_quote(
                    metadata,
                    decoder_state,
                    &pack_content_id,
                    greedy_step_output_mode,
                )
                .map_err(|reason| CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
                    stage: "unified-runtime",
                    reason,
                })?;
                Ok((quote.retained_bytes, (preflight, prepared_owner, quote)))
            },
            move |(preflight, prepared_owner, quote)| {
                match SystemMemoryOwner::try_allocate_transaction(quote, || {
                    let prepared_runtime = prepared_owner
                        .as_ref()
                        .as_cohere_transcribe()
                        .ok_or_else(|| {
                            CohereTranscribeGgmlExecutorError::PreparedRuntimeFailed {
                                reason: "unified actor received a non-cohere prepared runtime"
                                    .to_string(),
                            }
                        })?;
                    // Both runtimes are built on this actor's owner thread. The
                    // decoder upgrades the encoder's live thread-local loaded
                    // context and binds its weights directly from that one pack.
                    let encoder = CohereTranscribeEncoderGraphRuntime::new_fully_loaded(
                        &prepared_runtime.encoder_weights,
                        prepared_runtime.metadata,
                        &preflight,
                        backend,
                    )
                    .map_err(|error| CohereTranscribeGgmlExecutorError::EncoderFailed {
                        reason: error.to_string(),
                    })?;
                    let decoder = CohereDecoderGraphRuntime::new_from_preflight(
                        &prepared_runtime.decoder_weights,
                        prepared_runtime.metadata,
                        decoder_state,
                        cross_hidden_size,
                        backend,
                        false,
                        &preflight,
                        resolved_runtime.reuse_mode(),
                    )
                    .map_err(|error| CohereTranscribeGgmlExecutorError::DecoderFailed {
                        reason: error.to_string(),
                    })?;
                    let state = CohereUnifiedRuntimeActorState {
                        encoder,
                        decoder,
                        _prepared_owner: prepared_owner,
                    };
                    let expected_lane = (lane.backend(), false);
                    if state.encoder.graph_lane() != expected_lane
                        || state.decoder.graph_lane() != expected_lane
                    {
                        return Err(
                            CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
                                stage: "unified-runtime",
                                reason: format!(
                                    "unified Cohere runtime lane drift: expected {:?}, encoder={:?}, decoder={:?}",
                                    expected_lane,
                                    state.encoder.graph_lane(),
                                    state.decoder.graph_lane(),
                                ),
                            },
                        );
                    }
                    let encoder_binding = state.encoder.loaded_weight_binding_identity();
                    let decoder_binding = state.decoder.loaded_weight_binding_identity();
                    if encoder_binding.is_none() || encoder_binding != decoder_binding {
                        return Err(
                            CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
                                stage: "unified-runtime",
                                reason: "unified Cohere runtime did not coalesce its pack-wide weight binding"
                                    .to_string(),
                            },
                        );
                    }
                    let retained = state.retained_system_memory_bytes().map_err(|reason| {
                        CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
                            stage: "unified-runtime",
                            reason,
                        }
                    })?;
                    let peak = state.construction_peak_system_memory_bytes().map_err(|reason| {
                        CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
                            stage: "unified-runtime",
                            reason,
                        }
                    })?;
                    Ok(SystemMemoryAllocationOutcome::new(
                        state, peak, retained,
                    ))
                }) {
                    Ok(owner) => Ok(owner),
                    Err(SystemMemoryAllocationTransactionError::Allocation(error)) => Err(error),
                    Err(SystemMemoryAllocationTransactionError::Capacity(error)) => {
                        Err(CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
                            stage: "unified-runtime",
                            reason: error.to_string(),
                        })
                    }
                }
            },
            |error| Self::map_actor_error("unified-runtime", error),
        ).map(CohereUnifiedRuntimeActor::Gpu)
    }

    fn checkout_encoder_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        prepared_owner: model_load::Owner,
        backend: GgmlCpuGraphBackend,
        lane: ExecutionLaneKey,
    ) -> Result<CohereEncoderRuntimeActor, CohereTranscribeGgmlExecutorError> {
        let key = (
            PackContentKey::for_runtime_source(&preflight.runtime_source),
            lane.clone(),
        );
        let preflight = preflight.clone();
        self.encoder_runtimes.checkout_or_try_build_with(
            key,
            move || {
                #[cfg(test)]
                COHERE_ENCODER_RUNTIME_BUILD_COUNT.with(|count| count.set(count.get() + 1));
                Ok((0, (preflight, prepared_owner)))
            },
            move |(preflight, prepared_owner)| {
                let prepared_runtime =
                    prepared_owner
                        .as_ref()
                        .as_cohere_transcribe()
                        .ok_or_else(|| {
                            CohereTranscribeGgmlExecutorError::PreparedRuntimeFailed {
                                reason: "encoder actor received a non-cohere prepared runtime"
                                    .to_string(),
                            }
                        })?;
                let runtime = CohereTranscribeEncoderGraphRuntime::new(
                    &prepared_runtime.encoder_weights,
                    prepared_runtime.metadata,
                    &preflight,
                    backend,
                )
                .map_err(|error| {
                    CohereTranscribeGgmlExecutorError::EncoderFailed {
                        reason: error.to_string(),
                    }
                })?;
                if runtime.graph_lane().0 != lane.backend() {
                    return Err(CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
                        stage: "encoder",
                        reason: format!(
                            "Cohere encoder lane drift: request={:?}, runtime={:?}",
                            lane.backend(),
                            runtime.graph_lane(),
                        ),
                    });
                }
                Ok(SystemMemoryOwner::without_allocation(
                    CohereEncoderRuntimeActorState {
                        runtime,
                        _prepared_owner: prepared_owner,
                    },
                ))
            },
            |error| Self::map_actor_error("encoder", error),
        )
    }

    fn encode_with_owned_cohere_encoder_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        features: CohereTranscribeMelFeatures,
        backend: GgmlCpuGraphBackend,
        lane: ExecutionLaneKey,
        prepared_owner: model_load::Owner,
    ) -> Result<super::encoder_graph::CohereTranscribeEncoderOutput, CohereTranscribeEncoderError>
    {
        let actor = self
            .checkout_encoder_runtime(preflight, prepared_owner, backend, lane)
            .map_err(|error| CohereTranscribeEncoderError::GraphExecutionFailed {
                reason: error.to_string(),
            })?;
        actor
            .call_mut(move |state| {
                let encode_result = state.runtime.encode(&features);
                let release_result = state.runtime.release_transient_compute_memory();
                match (encode_result, release_result) {
                    (Ok(output), Ok(())) => Ok(output),
                    (Err(error), _) => Err(error),
                    (Ok(_), Err(error)) => Err(error),
                }
            })
            .map_err(|error| CohereTranscribeEncoderError::GraphExecutionFailed {
                reason: error.to_string(),
            })?
    }

    fn encode_with_unified_runtime(
        &self,
        actor: &CohereUnifiedRuntimeActor,
        features: CohereTranscribeMelFeatures,
    ) -> Result<super::encoder_graph::CohereTranscribeEncoderOutput, CohereTranscribeEncoderError>
    {
        actor
            .run(Stage::Encoder, move |state| {
                let encode_result = state.encoder.encode(&features);
                let release_result = state.encoder.release_transient_compute_memory();
                match (encode_result, release_result) {
                    (Ok(output), Ok(())) => Ok(output),
                    (Err(error), _) => Err(error),
                    (Ok(_), Err(error)) => Err(error),
                }
            })
            .map_err(|error| CohereTranscribeEncoderError::GraphExecutionFailed {
                reason: error.to_string(),
            })?
    }

    fn checkout_decoder_runtime(
        &self,
        pack_content_id: &str,
        prepared_owner: model_load::Owner,
        decoder_state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
        cross_hidden_size: usize,
        backend: GgmlCpuGraphBackend,
        prefer_cpu_backend: bool,
        lane: ExecutionLaneKey,
        resolved_runtime: ResolvedFamilyRuntimeInput,
    ) -> Result<CohereDecoderRuntimeActor, CohereTranscribeGgmlExecutorError> {
        let key = (
            PackContentKey::new(pack_content_id),
            lane.clone(),
            decoder_state.resident_capacity(),
            resolved_runtime.output_plan(),
            resolved_runtime.reuse_mode(),
        );
        self.decoder_runtimes.checkout_or_try_build_with(
            key,
            move || {
                #[cfg(test)]
                COHERE_DECODER_RUNTIME_BUILD_COUNT.with(|count| count.set(count.get() + 1));
                Ok((0, prepared_owner))
            },
            move |prepared_owner| {
                let prepared_runtime =
                    prepared_owner
                        .as_ref()
                        .as_cohere_transcribe()
                        .ok_or_else(|| {
                            CohereTranscribeGgmlExecutorError::PreparedRuntimeFailed {
                                reason: "decoder actor received a non-cohere prepared runtime"
                                    .to_string(),
                            }
                        })?;
                let runtime = CohereDecoderGraphRuntime::new_with_reuse_mode(
                    &prepared_runtime.decoder_weights,
                    prepared_runtime.metadata,
                    decoder_state,
                    cross_hidden_size,
                    backend,
                    prefer_cpu_backend,
                    resolved_runtime.reuse_mode(),
                )
                .map_err(|error| {
                    CohereTranscribeGgmlExecutorError::DecoderFailed {
                        reason: error.to_string(),
                    }
                })?;
                if runtime.graph_lane().0 != lane.backend() {
                    return Err(CohereTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
                        stage: "decoder",
                        reason: format!(
                            "Cohere decoder lane drift: request={:?}, runtime={:?}",
                            lane.backend(),
                            runtime.graph_lane(),
                        ),
                    });
                }
                Ok(SystemMemoryOwner::without_allocation(
                    CohereDecoderRuntimeActorState {
                        runtime,
                        _prepared_owner: prepared_owner,
                    },
                ))
            },
            |error| Self::map_actor_error("decoder", error),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_owned_cohere_decoder_runtime(
        &self,
        pack_content_id: &str,
        tokenizer: &super::tokenizer::CohereTranscribeTokenizer,
        metadata: super::runtime_contract::CohereTranscribeExecutionMetadata,
        initial_prompt_tokens: &[u32],
        eos_token_id: u32,
        encoder_output: super::encoder_graph::CohereTranscribeEncoderOutput,
        decoder_state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
        phrase_bias: Option<&crate::PhraseBiasConfig>,
        backend: GgmlCpuGraphBackend,
        prefer_cpu_backend: bool,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        lane: ExecutionLaneKey,
        word_timestamps: bool,
        audio_duration_seconds: f32,
        control: &Arc<crate::TranscriptionControl>,
        decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
        unstable_decode_text: Option<&crate::api::backend::UnstableDecodeTextObserver>,
        prepared_owner: model_load::Owner,
    ) -> Result<super::decoder_graph::CohereDecoderGraphDecodeOutput, CohereDecoderGraphError> {
        let actor = self
            .checkout_decoder_runtime(
                pack_content_id,
                prepared_owner,
                decoder_state,
                encoder_output.hidden_size,
                backend,
                prefer_cpu_backend,
                lane,
                resolved_runtime,
            )
            .map_err(|error| CohereDecoderGraphError::GraphExecutionFailed {
                reason: format!("decoder runtime actor checkout failed: {error}"),
            })?;
        let tokenizer = tokenizer.clone();
        let initial_prompt_tokens = initial_prompt_tokens.to_vec();
        let encoder_output = Arc::new(encoder_output);
        let phrase_bias = phrase_bias.cloned();
        let control = Arc::clone(control);
        let decode_work_progress = decode_work_progress.cloned();
        let unstable_decode_text = unstable_decode_text.cloned();
        actor
            .call_mut(move |state| {
                state.runtime.activate_decoder_state(decoder_state)?;
                run_cohere_decoder_graph_short_form_with_runtime(
                    &mut state.runtime,
                    &tokenizer,
                    metadata,
                    &initial_prompt_tokens,
                    eos_token_id,
                    &encoder_output,
                    phrase_bias.as_ref(),
                    word_timestamps,
                    audio_duration_seconds,
                    &control,
                    decode_work_progress.as_ref(),
                    unstable_decode_text.as_ref(),
                )
            })
            .map_err(|error| CohereDecoderGraphError::GraphExecutionFailed {
                reason: format!("decoder runtime actor call failed: {error}"),
            })?
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_unified_runtime(
        &self,
        actor: &CohereUnifiedRuntimeActor,
        tokenizer: &super::tokenizer::CohereTranscribeTokenizer,
        metadata: super::runtime_contract::CohereTranscribeExecutionMetadata,
        initial_prompt_tokens: &[u32],
        eos_token_id: u32,
        encoder_output: super::encoder_graph::CohereTranscribeEncoderOutput,
        decoder_state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
        phrase_bias: Option<&crate::PhraseBiasConfig>,
        word_timestamps: bool,
        audio_duration_seconds: f32,
        control: &Arc<crate::TranscriptionControl>,
        decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
        unstable_decode_text: Option<&crate::api::backend::UnstableDecodeTextObserver>,
    ) -> Result<super::decoder_graph::CohereDecoderGraphDecodeOutput, CohereDecoderGraphError> {
        let tokenizer = tokenizer.clone();
        let initial_prompt_tokens = initial_prompt_tokens.to_vec();
        let encoder_output = Arc::new(encoder_output);
        let phrase_bias = phrase_bias.cloned();
        let control = Arc::clone(control);
        let decode_work_progress = decode_work_progress.cloned();
        let unstable_decode_text = unstable_decode_text.cloned();
        actor
            .run(Stage::Decoder, move |state| {
                state.decoder.activate_decoder_state(decoder_state)?;
                run_cohere_decoder_graph_short_form_with_runtime(
                    &mut state.decoder,
                    &tokenizer,
                    metadata,
                    &initial_prompt_tokens,
                    eos_token_id,
                    &encoder_output,
                    phrase_bias.as_ref(),
                    word_timestamps,
                    audio_duration_seconds,
                    &control,
                    decode_work_progress.as_ref(),
                    unstable_decode_text.as_ref(),
                )
            })
            .map_err(|error| CohereDecoderGraphError::GraphExecutionFailed {
                reason: format!("unified decoder runtime actor call failed: {error}"),
            })?
    }
}

impl GgmlAsrViewExecutor for CohereTranscribeGgmlExecutor {
    fn offline_batching(
        &self,
        _family: &crate::GgmlFamilyAdapterDescriptor,
        _weights: Option<&OfflineWeightKey>,
    ) -> OfflineBatching {
        OfflineBatching::CapacityKeyed
    }

    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        CohereTranscribeGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        COHERE_EXECUTOR_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_cohere_decoder_state,
                super::capacity::COHERE_DECODER_STATE_STREAMS,
            ),
        )
    }

    fn replan_streaming_decoder_state(
        &self,
        selected_family: &crate::GgmlFamilyAdapterDescriptor,
        input: &crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput<'_>,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderState, GgmlAsrExecutionError> {
        if let Some(owner) = self
            .runtime_cache_by_path
            .ready(input.preflight.runtime_source())
            && let Some(prepared) = owner.as_ref().as_cohere_transcribe()
        {
            let plan =
                super::capacity::plan_cohere_decoder_state_with_prepared_runtime(input, prepared)?;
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
        // Offline decode: no token observer, batch worker allowed.
        self.execute_inner(request, false, true)
            .map_err(|error| cohere_execute_error_to_ggml(self, error, request))
    }

    fn unload_idle_state(&self) {
        shutdown_cohere_serve_batch_engines(&self.serve_batch_engines);
        self.encoder_runtimes.clear();
        self.decoder_runtimes.clear();
        self.unified_gpu_runtimes.clear();
        self.model_builds.invalidate(None);
        self.runtime_cache_by_path.clear();
        self.cpu_sessions.clear();
    }
}

impl CohereTranscribeGgmlExecutor {
    /// Streaming decode bypasses the batch worker so live sessions stay on the
    /// direct greedy loop. The FINAL transcript remains byte-identical to `execute`.
    pub(crate) fn execute_streaming(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, true, false)
            .map_err(|error| cohere_execute_error_to_ggml(self, error, request))
    }
}

fn cohere_execute_error_to_ggml(
    executor: &CohereTranscribeGgmlExecutor,
    error: CohereTranscribeGgmlExecutorError,
    request: &GgmlAsrExecutionViewRequest,
) -> GgmlAsrExecutionError {
    match error {
        CohereTranscribeGgmlExecutorError::ServeBatchUnavailable { reason, retryable } => {
            GgmlAsrExecutionError::ServeBatchUnavailable { reason, retryable }
        }
        error => GgmlAsrExecutionError::ExecutorFailed {
            executor_id: GgmlAsrViewExecutor::executor_id(executor),
            adapter_id: request.selected_family.adapter_id,
            reason: error.to_string(),
        },
    }
}

impl GgmlAsrStreamingExecutor for CohereTranscribeGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        COHERE_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            COHERE_STREAMING_EXECUTOR_ID,
            COHERE_TRANSCRIBE_GGML_ADAPTER_ID,
            "cohere-transcribe",
            request,
            STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ,
            CohereTranscribeGgmlExecutor::execute_streaming,
        )
    }

    fn unload_idle_state(&self) {
        shutdown_cohere_serve_batch_engines(&self.serve_batch_engines);
        self.encoder_runtimes.clear();
        self.decoder_runtimes.clear();
        self.unified_gpu_runtimes.clear();
        self.model_builds.invalidate(None);
        self.runtime_cache_by_path.clear();
        self.cpu_sessions.clear();
    }
}

fn map_prepared_runtime_error(
    error: CoherePreparedRuntimeError,
) -> CohereTranscribeGgmlExecutorError {
    CohereTranscribeGgmlExecutorError::PreparedRuntimeFailed {
        reason: error.to_string(),
    }
}

fn map_prepared_runtime_registry_error(
    error: BuiltinPreparedRuntimeRegistryError,
) -> CohereTranscribeGgmlExecutorError {
    match error {
        BuiltinPreparedRuntimeRegistryError::CohereTranscribeBuild { source } => {
            map_prepared_runtime_error(source)
        }
        other => CohereTranscribeGgmlExecutorError::PreparedRuntimeFailed {
            reason: other.to_string(),
        },
    }
}

fn map_frontend_error(error: CohereTranscribeFrontendError) -> CohereTranscribeGgmlExecutorError {
    CohereTranscribeGgmlExecutorError::FrontendFailed {
        reason: error.to_string(),
    }
}

fn map_encoder_error(error: CohereTranscribeEncoderError) -> CohereTranscribeGgmlExecutorError {
    CohereTranscribeGgmlExecutorError::EncoderFailed {
        reason: error.to_string(),
    }
}

fn map_decoder_error(error: CohereDecoderGraphError) -> CohereTranscribeGgmlExecutorError {
    CohereTranscribeGgmlExecutorError::DecoderFailed {
        reason: error.to_string(),
    }
}

fn emit_cohere_debug_tokens_if_enabled(
    tokenizer: &super::tokenizer::CohereTranscribeTokenizer,
    prompt_tokens: &[u32],
    generated_tokens: &[u32],
    decoded_text: &str,
) {
    if std::env::var_os("OPENASR_COHERE_DEBUG_TOKENS").is_none() {
        return;
    }
    let prompt_debug = prompt_tokens
        .iter()
        .map(|token_id| {
            format!(
                "{}:{}",
                token_id,
                tokenizer
                    .token_content_by_id(*token_id)
                    .unwrap_or("<missing>")
            )
        })
        .collect::<Vec<_>>()
        .join(" | ");
    let generated_debug = generated_tokens
        .iter()
        .map(|token_id| {
            format!(
                "{}:{}",
                token_id,
                tokenizer
                    .token_content_by_id(*token_id)
                    .unwrap_or("<missing>")
            )
        })
        .collect::<Vec<_>>()
        .join(" | ");
    eprintln!("openasr cohere prompt tokens: {prompt_debug}");
    eprintln!("openasr cohere generated tokens: {generated_debug}");
    eprintln!("openasr cohere decoded text: {decoded_text}");
}

fn emit_cohere_debug_feature_preview_if_enabled(features: &CohereTranscribeMelFeatures) {
    if std::env::var_os("OPENASR_COHERE_DEBUG_TOKENS").is_none()
        || features.n_frames == 0
        || features.n_mels == 0
    {
        return;
    }
    let m0 = (0..features.n_frames.min(5))
        .map(|frame_idx| format!("{:.4}", features.data[frame_idx * features.n_mels]))
        .collect::<Vec<_>>()
        .join(", ");
    let t0 = (0..features.n_mels.min(5))
        .map(|mel_idx| format!("{:.4}", features.data[mel_idx]))
        .collect::<Vec<_>>()
        .join(", ");
    eprintln!("openasr cohere mel m=0, t=0..4: [{m0}]");
    eprintln!("openasr cohere mel t=0, m=0..4: [{t0}]");
}

fn emit_cohere_debug_encoder_preview_if_enabled(
    encoder_output: &super::encoder_graph::CohereTranscribeEncoderOutput,
) {
    if std::env::var_os(COHERE_DEBUG_ENCODER_ENV).is_none()
        || encoder_output.frame_count == 0
        || encoder_output.hidden_size == 0
        || encoder_output.rows.is_empty()
    {
        return;
    }

    let first_values = encoder_output
        .rows
        .iter()
        .take(8)
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(", ");
    let first_frame =
        &encoder_output.rows[..encoder_output.hidden_size.min(encoder_output.rows.len())];
    let mut min_value = f32::INFINITY;
    let mut max_value = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;
    for value in first_frame {
        min_value = min_value.min(*value);
        max_value = max_value.max(*value);
        sum += f64::from(*value);
    }
    let mean_value = sum / first_frame.len() as f64;
    eprintln!(
        "openasr cohere encoder: frames={} hidden={} first8=[{}] frame0_mean={:.6} frame0_min={:.6} frame0_max={:.6}",
        encoder_output.frame_count,
        encoder_output.hidden_size,
        first_values,
        mean_value,
        min_value,
        max_value
    );
}

fn debug_timing_start() -> Option<Instant> {
    std::env::var_os(COHERE_DEBUG_TIMINGS_ENV).map(|_| Instant::now())
}

fn emit_cohere_debug_timing_if_enabled(
    stage: &str,
    start: Option<Instant>,
    detail: Option<String>,
) {
    let Some(start) = start else {
        return;
    };
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    match detail {
        Some(detail) => {
            eprintln!("openasr cohere timing: stage={stage} elapsed_ms={elapsed_ms:.2} {detail}")
        }
        None => eprintln!("openasr cohere timing: stage={stage} elapsed_ms={elapsed_ms:.2}"),
    }
}

fn build_cohere_carry_prompt_token_ids(
    request_options: &crate::GgmlAsrExecutionOptions,
    generated_tokens: &[u32],
) -> Option<Vec<u32>> {
    build_longform_token_history_carry(
        request_options.longform_prompt_carry_enabled(),
        request_options.prompt_token_ids.clone().unwrap_or_default(),
        generated_tokens,
        COHERE_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
    )
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::*;
    use crate::api::backend::{NativeBackend, TranscriptionBackend};
    use crate::arch::builtin_adapter_descriptor;
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, PhysicalResourceKey, ResolvedExecutionRoute,
        RouteDeviceKind,
    };
    use crate::ggml_runtime::RequestBackendPreference;
    use crate::models::serve_batch_env::OPENASR_SERVE_BATCH_ENV;
    use crate::testing::{
        TinyGgufFixtureSpec, with_forced_cpu_backend_for_test, write_tiny_gguf_runtime_source,
    };
    use crate::{
        GgmlAsrBackendPreference, GgmlAsrExecutionOptions, GgmlAsrPreparedAudioView,
        LongFormOptions, TranscriptionRequest,
    };

    fn exact_route(provider: ExecutionProvider) -> RequestBackendPreference {
        RequestBackendPreference::Exact(ResolvedExecutionRoute {
            provider,
            stable_id: format!("{provider:?}-cohere-test"),
            registry_ordinal: 0,
            kind: RouteDeviceKind::Accelerated,
            addressability: DeviceAddressability::ExactlyAddressable {
                physical_key: PhysicalResourceKey::new("0000:02:00.0")
                    .expect("synthetic PCI identity is valid"),
            },
        })
    }

    #[test]
    fn cohere_gpu_routes_are_complete_logits_and_fresh_graph() {
        for provider in [
            ExecutionProvider::Cuda,
            ExecutionProvider::Vulkan,
            ExecutionProvider::Hip,
            ExecutionProvider::Metal,
        ] {
            let resolved = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
                Some(exact_route(provider)),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            );
            assert_eq!(
                resolved.backend(),
                if provider == ExecutionProvider::Metal {
                    GgmlCpuGraphBackend::Metal
                } else {
                    GgmlCpuGraphBackend::Gpu
                }
            );
            assert_eq!(resolved.output_plan(), GgmlDecodeOutputPlan::FullLogits);
            assert_eq!(resolved.reuse_mode(), GgmlDecodeReuseMode::FreshGraph);
            assert_eq!(
                cohere_greedy_step_output_mode(resolved, false),
                DeviceGreedyStepOutputMode::FullLogits
            );
        }
    }

    #[test]
    fn cohere_request_features_cannot_authorize_compact_output() {
        use crate::ggml_runtime::GgmlDecodeLogitsConsumers;
        use crate::models::device_greedy_token::decode_logits_consumers_for_request;

        let gpu = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
            Some(exact_route(ExecutionProvider::Cuda)),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        assert_eq!(
            cohere_greedy_step_output_mode(gpu, true),
            DeviceGreedyStepOutputMode::FullLogits
        );

        for consumers in [
            decode_logits_consumers_for_request(
                COHERE_TRANSCRIBE_GGML_ADAPTER_ID,
                true,
                false,
                false,
            ),
            decode_logits_consumers_for_request(
                COHERE_TRANSCRIBE_GGML_ADAPTER_ID,
                false,
                true,
                false,
            ),
            decode_logits_consumers_for_request(
                COHERE_TRANSCRIBE_GGML_ADAPTER_ID,
                false,
                false,
                true,
            ),
            GgmlDecodeLogitsConsumers::none().with_debug_logits(true),
            GgmlDecodeLogitsConsumers::none().with_suppression(true),
        ] {
            let resolved = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve_with_output_contract_and_consumers(
                Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
                crate::ggml_runtime::GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
                consumers,
            );
            assert_eq!(
                cohere_greedy_step_output_mode(resolved, false),
                DeviceGreedyStepOutputMode::FullLogits
            );
        }
    }

    #[test]
    fn unified_runtime_system_memory_shape_is_phase_aware() {
        assert_eq!(
            cohere_unified_system_memory_shape(100, 250, 200),
            Ok((350, 300))
        );
        assert!(cohere_unified_system_memory_shape(u64::MAX, 1, 0).is_err());
        assert!(cohere_unified_system_memory_shape(u64::MAX, 0, 1).is_err());
    }

    fn sample_wav_fixture_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/jfk.wav")
            .canonicalize()
            .expect("sample wav fixture path must exist")
    }

    fn plan_request_decoder_state(
        request: &mut GgmlAsrExecutionViewRequest<'_>,
        envelope_samples: Option<usize>,
    ) {
        use std::num::NonZeroU32;

        let preflight = request.runtime_source_preflight();
        let sample_rate = NonZeroU32::new(request.prepared_audio.sample_rate_hz)
            .expect("test sample rate is non-zero");
        let invocation = crate::capacity::topology::InvocationShapeInput::new(
            sample_rate,
            request.prepared_audio.samples_f32.len(),
        )
        .expect("valid cohere test invocation");
        let envelope = crate::capacity::topology::InvocationEnvelope::new(
            sample_rate,
            envelope_samples
                .unwrap_or(invocation.samples())
                .max(invocation.samples()),
        )
        .expect("valid cohere test envelope");
        let planning_input = crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput {
            preflight,
            invocation,
            envelope,
            request_options: &request.request_options,
            backend: request.resolved_runtime.backend(),
        };
        let plan = super::super::capacity::plan_cohere_decoder_state(&planning_input)
            .expect("plan cohere decoder state");
        request.decoder_state =
            crate::models::ggml_asr_executor::GgmlAsrDecoderState::planned_for_test(plan, envelope);
    }

    pub(super) fn runtime_ready_request(
        runtime_path: PathBuf,
    ) -> GgmlAsrExecutionViewRequest<'static> {
        let runtime_source_preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index(
                &runtime_path,
            )
            .expect("cohere runtime fixture must pass preflight");
        let mut request = GgmlAsrExecutionViewRequest {
            execution_services:
                crate::models::native_execution_services::test_native_execution_services(),
            decoder_state: crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
            verified_pack: crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                runtime_source_preflight,
                crate::arch::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            ),
            selected_family: builtin_adapter_descriptor(
                crate::arch::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            ),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(
                crate::api::audio_io::load_wav_16khz_mono_f32_v0(
                    sample_wav_fixture_path(),
                    "cohere test",
                    "cohere test",
                )
                .expect("sample wav should load"),
            ),
            request_options: Default::default(),
            backend_preference: GgmlAsrBackendPreference::CpuOnly,
            resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
                (GgmlAsrBackendPreference::CpuOnly).request_backend_override(),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            ),
            execution_context: std::sync::Arc::new(crate::RequestExecutionContext::uncancellable(
                "test fixture",
            )),
        };
        plan_request_decoder_state(&mut request, None);
        request
    }

    #[test]
    fn cohere_cpu_session_pack_requires_the_target_identity_and_storage() {
        use crate::ggml_runtime::GGML_TYPE_Q4_K;
        let fp16 = [GGML_TYPE_F32, GGML_TYPE_F16];
        let q8 = [GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32];
        for (id, types, expected) in [
            (
                Some("cohere-transcribe-03-2026:fp16"),
                fp16.as_slice(),
                true,
            ),
            (Some("cohere-transcribe-03-2026:q8_0"), q8.as_slice(), true),
            (Some("cohere-transcribe-03-2026"), q8.as_slice(), true),
            (Some("cohere-transcribe-03-2026:fp16"), q8.as_slice(), false),
            (
                Some("cohere-transcribe-03-2026:q8_0"),
                fp16.as_slice(),
                false,
            ),
            (Some("cohere-transcribe-03-2026:q4_k"), q8.as_slice(), false),
            (
                Some("cohere-transcribe-03-2026"),
                &[GGML_TYPE_Q8_0, GGML_TYPE_Q4_K],
                false,
            ),
            (Some("cohere-transcribe-03-2026"), &[GGML_TYPE_F32], false),
            (Some("cohere-transcribe-2.0:q8_0"), q8.as_slice(), false),
            (None, fp16.as_slice(), false),
        ] {
            assert_eq!(
                cohere_cpu_session_pack(id, types.iter().copied()),
                expected,
                "{id:?}, {types:?}"
            );
        }
    }

    fn with_cohere_cpu_candidate<T, E>(
        request: &GgmlAsrExecutionViewRequest,
        run: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        use crate::device::execution_policy::{
            ExecutionCandidate, ExecutionDeviceSnapshot, ExecutionPlacement,
        };
        use crate::models::native_execution_services::{
            CandidateActivationQuoteSource, install_candidate_activation_quote,
            run_execution_candidate_attempt,
        };
        let _quote = install_candidate_activation_quote(CandidateActivationQuoteSource::Pack(
            request.verified_pack.clone(),
        ));
        let candidate = ExecutionCandidate {
            device: ExecutionDeviceSnapshot {
                route: ResolvedExecutionRoute::cpu(),
                ggml_kind: crate::ggml_runtime::GgmlBackendKind::Cpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: ExecutionPlacement::CpuOnly,
        };
        let outcome = run_execution_candidate_attempt(&request.execution_services, &candidate, run);
        assert!(
            outcome.candidate_failure.is_none(),
            "{:?}",
            outcome.candidate_failure
        );
        outcome.result
    }

    fn write_cohere_q8_fixture(
        path: &Path,
        source_path: &Path,
        spec: &TinyGgufFixtureSpec,
        weight: &str,
    ) {
        use crate::GgufMetadataValue;
        use crate::ggml_runtime::{
            GgufWriteTensor, GgufWriteTensorType, GgufWriteValue, quantize_f32_to_ggml_tensor_data,
            write_gguf_file_v0,
        };
        use crate::models::runtime_preflight::{
            build_runtime_tensor_reader_from_preflight,
            load_runtime_source_metadata_and_tensor_index,
        };
        // The tiny fixture writer only sizes unquantized payloads. Use the
        // production GGUF writer to serialize the Q8_0 blocks and offsets.
        write_tiny_gguf_runtime_source(source_path, spec).unwrap();
        let preflight = load_runtime_source_metadata_and_tensor_index(source_path).unwrap();
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
        let metadata = preflight
            .metadata()
            .values()
            .iter()
            .map(|(key, value)| {
                let value = match value {
                    GgufMetadataValue::String(value) => GgufWriteValue::String(value.clone()),
                    GgufMetadataValue::U32(value) => GgufWriteValue::U32(*value),
                    GgufMetadataValue::U64(value) => GgufWriteValue::U64(*value),
                    GgufMetadataValue::F32(value) => GgufWriteValue::F32(*value),
                    GgufMetadataValue::Bool(value) => GgufWriteValue::Bool(*value),
                    GgufMetadataValue::StringArray(value) => {
                        GgufWriteValue::StringArray(value.clone())
                    }
                    GgufMetadataValue::U32Array(value) => GgufWriteValue::U32Array(value.clone()),
                };
                (key.clone(), value)
            })
            .collect();
        let tensors = preflight
            .tensor_index()
            .tensors()
            .iter()
            .map(|entry| {
                assert_eq!(entry.ggml_type, GGML_TYPE_F32);
                let (tensor_type, data) = if entry.name == weight {
                    let values = reader
                        .host_tensor_f32_copy_by_name(weight, &entry.dims)
                        .unwrap();
                    let ty = GgufWriteTensorType::Q8_0;
                    (
                        ty,
                        quantize_f32_to_ggml_tensor_data(ty, &entry.dims, &values).unwrap(),
                    )
                } else {
                    (
                        GgufWriteTensorType::F32,
                        reader
                            .host_tensor_bytes_by_name(&entry.name)
                            .unwrap()
                            .bytes
                            .to_vec(),
                    )
                };
                GgufWriteTensor {
                    name: entry.name.clone(),
                    dims: entry.dims.clone(),
                    tensor_type,
                    data,
                }
            })
            .collect::<Vec<_>>();
        write_gguf_file_v0(path, &metadata, &tensors).unwrap();
    }

    #[test]
    fn cohere_cpu_session_matches_legacy_decode_and_respects_request_modes() {
        use crate::api::backend::WorkProgressObserver;
        use crate::models::serve_batch_env::ServeBatchPolicy;
        for tier in ["fp16", "q8_0"] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("cohere-runtime.gguf");
            // 32-aligned input rows work for both F16 and Q8_0.
            let weight = super::super::tensor_names::decoder_layer_tensor_names(0).ffn_down_weight;
            let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready(format!(
                "cohere-transcribe-03-2026:{tier}"
            ));
            if tier == "fp16" {
                write_tiny_gguf_runtime_source(&path, &spec.with_tensor_f16(weight)).unwrap();
            } else {
                write_cohere_q8_fixture(&path, &temp.path().join("source.gguf"), &spec, &weight);
            }
            let root = temp.path().join("models");
            let _env = crate::test_process_env::TestProcessEnvGuard::new([(
                "OPENASR_MODELS_DIR",
                Some(root.clone().into_os_string()),
            )]);
            let direct = runtime_ready_request(path.clone());
            let source = direct.runtime_source_preflight().runtime_source();
            let object = crate::content_store::object_path(
                &root,
                source.content_id().strip_prefix("sha256:").unwrap(),
            )
            .unwrap();
            std::fs::create_dir_all(object.parent().unwrap()).unwrap();
            std::fs::copy(&path, &object).unwrap();
            crate::content_store::seal_object(&object).unwrap();
            let executor = CohereTranscribeGgmlExecutor::default();
            with_cohere_cpu_candidate(&direct, || executor.execute_view(&direct)).unwrap();
            assert_eq!(executor.cpu_sessions.usage_for_test().0, 0);
            let mut request = runtime_ready_request(object);
            let legacy =
                with_cohere_cpu_candidate(&request, || executor.execute_streaming(&request))
                    .expect("legacy decode");
            assert_eq!(executor.cpu_sessions.usage_for_test().0, 0);
            request.request_options.adapter_path = Some("unsupported.oadp".into());
            let adapter = with_cohere_cpu_candidate(&request, || executor.execute_view(&request))
                .expect("unchanged adapter fallback at the model boundary");
            assert_eq!(executor.cpu_sessions.usage_for_test().0, 0);
            assert_eq!(adapter.transcription, legacy.transcription);
            request.request_options.adapter_path = None;
            request.request_options.serve_batch = ServeBatchPolicy {
                max_native_sessions: 2,
            };
            let batch = with_cohere_cpu_candidate(&request, || executor.execute_view(&request))
                .expect("serve-batch policy still falls back to the legacy CPU owner");
            assert_eq!(executor.cpu_sessions.usage_for_test().0, 0);
            assert_eq!(batch.transcription, legacy.transcription);
            request.request_options.serve_batch = ServeBatchPolicy::serial();
            let old_builds = cohere_runtime_build_counts_for_test();
            for _ in 0..2 {
                let pooled =
                    with_cohere_cpu_candidate(&request, || executor.execute_view(&request))
                        .expect("CPU session decode");
                assert_eq!(executor.cpu_sessions.usage_for_test().0, 1);
                assert_eq!(cohere_runtime_build_counts_for_test(), old_builds);
                assert_eq!(pooled.transcription, legacy.transcription);
                assert_eq!(pooled.decode_truncation, legacy.decode_truncation);
            }

            let control = Arc::new(crate::TranscriptionControl::new());
            let cancel_request = GgmlAsrExecutionViewRequest {
                execution_context: Arc::new(
                    crate::RequestExecutionContext::new(None, Arc::clone(&control))
                        .with_decode_work_progress_observer(WorkProgressObserver::new(
                            move |_, _| control.request_cancel(),
                        )),
                ),
                ..request.clone()
            };
            assert!(
                with_cohere_cpu_candidate(&cancel_request, || executor
                    .execute_view(&cancel_request))
                .is_err()
            );
            assert!(cancel_request.execution_context.is_canceled());
            assert_eq!(executor.cpu_sessions.usage_for_test().0, 0);
            let recovered = with_cohere_cpu_candidate(&request, || executor.execute_view(&request))
                .expect("CPU session recovers");
            assert_eq!(recovered.transcription, legacy.transcription);
        }
    }

    #[test]
    fn cohere_cpu_session_joins_a_failed_owner_and_keeps_the_model_charged() {
        use crate::device::execution_memory::MemoryDomainKey;
        use crate::models::graph_runtime_config::request_inference_threads_override;
        use crate::models::native_execution_services::install_native_execution_services;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("cohere-runtime.gguf");
        let spec =
            TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-transcribe-03-2026:fp16")
                .with_tensor_f16(super::super::tensor_names::DEC_HEAD_WEIGHT);
        write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let request = runtime_ready_request(path);
        let services = &request.execution_services;
        let _scope = install_native_execution_services(services);
        let executor = CohereTranscribeGgmlExecutor::default();
        assert!(!Arc::ptr_eq(
            &executor.cpu_sessions,
            &executor.unified_gpu_runtimes
        ));
        let owner = with_cohere_cpu_candidate(&request, || {
            let owner = executor.prepare_model(&request)?;
            // A second cold miss must not wait for the outer decode commit.
            executor.runtime_cache_by_path.clear();
            let control = Arc::new(crate::TranscriptionControl::new());
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let _services = install_native_execution_services(services);
                    let mut other = request.clone();
                    other.execution_context = Arc::new(crate::RequestExecutionContext::new(
                        None,
                        Arc::clone(&control),
                    ));
                    tx.send(executor.prepare_model(&other)).unwrap();
                });
                let result = rx.recv_timeout(std::time::Duration::from_secs(5));
                control.request_cancel();
                let current = result.unwrap()?;
                assert!(!Arc::ptr_eq(&current, &owner));
                Ok::<_, CohereTranscribeGgmlExecutorError>(current)
            })
        })
        .unwrap();
        let model = owner.as_ref().as_cohere_transcribe().unwrap();
        let checkout = || {
            executor
                .checkout_cpu_session(
                    &request,
                    model,
                    Arc::clone(&owner),
                    Seq2SeqDecoderState::from_request_state(
                        &request.decoder_state,
                        super::super::capacity::COHERE_DECODER_STATE_IDS,
                    )
                    .unwrap(),
                    current_execution_lane_key(GgmlCpuGraphBackend::Cpu),
                )
                .expect("CPU session checkout")
        };
        let before = Arc::strong_count(&owner);
        let owner_thread = || {
            assert!(request_inference_threads_override().is_some_and(|n| n > 0));
            std::thread::current().id()
        };
        let first = with_cohere_cpu_candidate(&request, || {
            let failed = checkout();
            assert_eq!(Arc::strong_count(&owner), before + 1);
            assert_eq!(request_inference_threads_override(), None);
            let first = failed
                .run(Stage::Encoder, move |_| Ok::<_, ()>(owner_thread()))
                .unwrap()
                .unwrap();
            assert_eq!(
                failed
                    .run(Stage::Decoder, move |_| Err::<(), _>(owner_thread()))
                    .unwrap(),
                Err(first)
            );
            assert_eq!(
                Arc::strong_count(&owner),
                before,
                "failed owner must already have joined"
            );
            Err::<(), _>(first)
        })
        .unwrap_err();

        let retained =
            owner.committed_requested_bytes() + model.preflight.runtime_source().byte_len();
        let committed = || {
            services
                .memory_broker()
                .usage(&MemoryDomainKey::SystemMemory)
                .committed_bytes
        };
        assert_eq!(
            committed(),
            retained,
            "the cached model must still own its Rust and file-backed charges"
        );
        let recovered = with_cohere_cpu_candidate(&request, || {
            checkout()
                .run(Stage::Encoder, move |_| Ok::<_, ()>(owner_thread()))
                .unwrap()
        })
        .unwrap();
        assert_ne!(recovered, first);
        executor.evict_prepared_runtime_content_id(model.preflight.runtime_source().content_id());
        // Resume a request that obtained its model before eviction but did
        // not enter the session pool until after the replacement was cached.
        let replacement = executor.prepare_model(&request).unwrap();
        assert!(!Arc::ptr_eq(&owner, &replacement));
        with_cohere_cpu_candidate(&request, || {
            checkout().run(Stage::Encoder, |_| Ok::<_, ()>(())).unwrap()
        })
        .unwrap();
        assert_eq!(executor.cpu_sessions.usage_for_test().0, 0);
        assert!(Arc::ptr_eq(
            &replacement,
            &executor.prepare_model(&request).unwrap()
        ));
        executor.evict_prepared_runtime_content_id(model.preflight.runtime_source().content_id());
        drop(replacement);
        drop(owner);
        assert_eq!(committed(), 0);
    }

    #[test]
    fn cohere_executor_reaches_decode_boundary_with_runtime_ready_fixture() {
        with_forced_cpu_backend_for_test(|| {
            let temp = tempfile::tempdir().expect("tempdir");
            let runtime_path = temp.path().join("cohere-runtime.gguf");
            let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-runtime-fixture");
            write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write fixture");

            let executor = CohereTranscribeGgmlExecutor::default();
            let result = executor
                .execute_view(&runtime_ready_request(runtime_path))
                .expect("executor should produce a best-effort transcription");
            assert!(result.transcription.text.is_ascii() || !result.transcription.text.is_empty());
            assert!(result.transcription.segments.is_empty());
        });
    }

    #[test]
    fn cohere_fixture_decode_is_invariant_to_larger_stable_resident_envelope() {
        with_forced_cpu_backend_for_test(|| {
            let temp = tempfile::tempdir().expect("tempdir");
            let runtime_path = temp.path().join("cohere-runtime.gguf");
            let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-runtime-fixture");
            write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write fixture");

            let executor = CohereTranscribeGgmlExecutor::default();
            let mut request = runtime_ready_request(runtime_path);
            plan_request_decoder_state(&mut request, Some(60 * 16_000));
            let result = executor
                .execute_view(&request)
                .expect("resident headroom must not change the active logical decode");
            assert!(result.transcription.text.is_ascii() || !result.transcription.text.is_empty());
        });
    }

    /// The family encoder/decoder TLS runtime caches key on the
    /// already-open source's content id
    /// ([`PackContentKey::for_runtime_source`]) instead of a second,
    /// weaker path-based identity. Structural proof (build counters, not
    /// timing -- see `moss_transcribe_diarize::executor`'s precedent):
    ///
    /// 1. A second `execute()` against the *same unchanged bytes* (even
    ///    through a fresh `execute()` call, which re-validates and reopens
    ///    the path into a brand new [`crate::GgmlRuntimeSource`] instance every
    ///    time -- exactly like two independent production requests) must
    ///    hit the cached encoder/decoder runtimes, not rebuild them: the
    ///    content id survives across independent opens of the same bytes.
    /// 2. Two DIFFERENT packs (distinct `model_id`, hence distinct content
    ///    and distinct content ids) are each cached under their own key:
    ///    building/using one pack's runtime must not evict or rebuild the
    ///    other's -- the healthy sibling keeps hitting its own cache slot.
    #[test]
    fn cohere_encoder_and_decoder_caches_key_on_content_id_across_independent_opens() {
        with_forced_cpu_backend_for_test(|| {
            let temp = tempfile::tempdir().expect("tempdir");
            let path_a = temp.path().join("cohere-runtime-a.gguf");
            let path_b = temp.path().join("cohere-runtime-b.gguf");
            let spec_a = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-fixture-a");
            let spec_b = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-fixture-b");
            write_tiny_gguf_runtime_source(&path_a, &spec_a).expect("write fixture a");
            write_tiny_gguf_runtime_source(&path_b, &spec_b).expect("write fixture b");

            let executor = CohereTranscribeGgmlExecutor::default();

            // First execute() against pack A builds both caches once.
            executor
                .execute_view(&runtime_ready_request(path_a.clone()))
                .expect("pack a first execute");
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (1, 1),
                "first execute against pack a must build the encoder and decoder runtimes exactly once"
            );

            // A second execute() against the SAME path -- a fresh
            // `GgmlRuntimeSource` open every time (no cached preflight on
            // the request) -- must still hit both caches: content id, not
            // source-instance identity, is what the key carries.
            executor
                .execute_view(&runtime_ready_request(path_a.clone()))
                .expect("pack a second execute");
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (1, 1),
                "a second execute against unchanged pack-a bytes must reuse the cached runtimes, \
                 not rebuild them, even though the request opened a brand new GgmlRuntimeSource"
            );

            // Pack B is a genuinely different pack (different content id).
            // Building its runtimes must not disturb pack A's cached slot.
            executor
                .execute_view(&runtime_ready_request(path_b.clone()))
                .expect("pack b first execute");
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (2, 2),
                "pack b's first execute must build its own runtimes (a distinct content id), \
                 on top of pack a's already-cached ones"
            );

            // Pack A must still be a cache hit: pack B's distinct key never
            // evicted or clobbered pack A's healthy, resident sibling entry.
            executor
                .execute_view(&runtime_ready_request(path_a))
                .expect("pack a third execute");
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (2, 2),
                "pack a must remain a cache hit after pack b was built -- a healthy sibling \
                 pack must never be evicted or rebuilt by an unrelated pack's cache activity"
            );

            // And pack B must likewise still be resident.
            executor
                .execute_view(&runtime_ready_request(path_b))
                .expect("pack b second execute");
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (2, 2),
                "pack b must remain a cache hit on its own subsequent execute"
            );
        });
    }

    #[test]
    fn cohere_cached_runtime_survives_a_rename_based_pack_replacement_at_its_path() {
        with_forced_cpu_backend_for_test(|| {
            let temp = tempfile::tempdir().expect("tempdir");
            let path = temp.path().join("cohere-runtime-replace.gguf");
            let staging_old = temp.path().join("cohere-runtime-replace-old.gguf");
            let staging_new = temp.path().join("cohere-runtime-replace-new.gguf");

            let spec_old =
                TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-fixture-replace-old");
            let spec_new =
                TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-fixture-replace-new");
            write_tiny_gguf_runtime_source(&staging_old, &spec_old).expect("write old fixture");
            write_tiny_gguf_runtime_source(&staging_new, &spec_new).expect("write new fixture");
            std::fs::rename(&staging_old, &path).expect("place initial pack at path");

            // Open (and hold) the source before the pack at `path` is ever
            // replaced -- the same shape a caller with an already-cached
            // runtime built from this exact mapping would be in.
            let old_runtime_source =
                crate::validate_ggml_runtime_source_path(&path).expect("open old source");
            let old_content_id = old_runtime_source.content_id().to_string();
            let old_preflight = crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(&old_runtime_source)
                .expect("build preflight from held old source");

            let executor = CohereTranscribeGgmlExecutor::default();

            // Build the cache entry keyed on the OLD content id by handing
            // the request an explicit preflight built from the held source,
            // instead of letting it re-resolve `path` itself.
            let mut request = runtime_ready_request(path.clone());
            request.verified_pack =
                crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                    old_preflight.clone(),
                    crate::arch::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
                );
            executor
                .execute_view(&request)
                .expect("first execute against old pack via held preflight");
            assert_eq!(cohere_runtime_build_counts_for_test(), (1, 1));

            // Replace the pack at `path` via a RENAME, not an in-place
            // `fs::write` -- an in-place write can mutate pages a live
            // `MAP_SHARED` mapping observes and would not prove that an
            // already-held mapping is untouched by a path-level replacement.
            std::fs::rename(&staging_new, &path).expect("replace pack via rename");

            // The already-held old runtime source keeps reading its own,
            // untouched mapping: its content id must not change, and reusing
            // it (the request carries the held preflight directly, without a
            // path resolver or re-open) must still hit the OLD content id's
            // cache entry.
            assert_eq!(
                old_runtime_source.content_id(),
                old_content_id,
                "an already-open mapping's content id must not change just because the path \
                 it was opened from was later replaced"
            );
            let mut old_request = runtime_ready_request(path.clone());
            old_request.verified_pack =
                crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                    old_preflight,
                    crate::arch::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
                );
            executor
                .execute_view(&old_request)
                .expect("second execute reusing the held old preflight after replacement");
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (1, 1),
                "an already-held runtime source must keep serving from -- and hitting the cache \
                 entry for -- its own mapping after the path it was opened from is replaced"
            );

            // A FRESH resolution of the same (now-replaced) path observes
            // the new bytes, gets a different content id, and is a genuine
            // cache miss that rebuilds -- without disturbing the old content
            // id's entry (the build count only grows by one, it is not
            // reset).
            let fresh_source =
                crate::validate_ggml_runtime_source_path(&path).expect("open replaced source");
            assert_ne!(
                fresh_source.content_id(),
                old_content_id,
                "the replaced pack must produce a different content id than the original"
            );
            let fresh_request = runtime_ready_request(path);
            executor
                .execute_view(&fresh_request)
                .expect("execute against freshly-resolved replaced pack");
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (2, 2),
                "resolving the replaced path fresh must observe the new content and rebuild \
                 exactly once, on top of (not instead of) the old content id's cached entry"
            );
        });
    }

    #[test]
    fn cohere_lru_eviction_targets_the_least_recently_used_pack_and_spares_siblings() {
        with_forced_cpu_backend_for_test(|| {
            assert_eq!(
                COHERE_RUNTIME_ACTOR_MAX_IDLE_ENTRIES, 4,
                "this test drives exactly capacity + 1 distinct packs; update the pack count \
                 alongside this constant if it ever changes"
            );

            let temp = tempfile::tempdir().expect("tempdir");
            let paths: Vec<PathBuf> = (1..=5)
                .map(|index| {
                    let path = temp.path().join(format!("cohere-evict-{index}.gguf"));
                    let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready(format!(
                        "cohere-fixture-evict-{index}"
                    ));
                    write_tiny_gguf_runtime_source(&path, &spec).expect("write fixture");
                    path
                })
                .collect();

            let executor = CohereTranscribeGgmlExecutor::default();

            // Fill the capacity-4 cache with packs 1..4, oldest first.
            for path in &paths[0..4] {
                executor
                    .execute_view(&runtime_ready_request(path.clone()))
                    .expect("fill cache execute");
            }
            assert_eq!(cohere_runtime_build_counts_for_test(), (4, 4));

            // Pack 5 is the 5th distinct content id: it must evict pack 1,
            // the least recently used entry (never touched since its
            // initial insert), and build its own runtimes.
            executor
                .execute_view(&runtime_ready_request(paths[4].clone()))
                .expect("fifth pack execute");
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (5, 5),
                "the fifth distinct pack must build (it cannot fit alongside the other four \
                 without an eviction)"
            );

            // The three siblings that were never evicted must still hit.
            for path in &paths[1..4] {
                executor
                    .execute_view(&runtime_ready_request(path.clone()))
                    .expect("surviving sibling execute");
            }
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (5, 5),
                "packs 2-4 must remain cache hits -- evicting pack 1 for pack 5 must not \
                 collaterally evict or rebuild a healthy sibling"
            );

            // Pack 1, the evicted entry, must be a genuine miss and rebuild.
            executor
                .execute_view(&runtime_ready_request(paths[0].clone()))
                .expect("re-request evicted pack");
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (6, 6),
                "re-requesting the evicted pack must rebuild it, proving eviction actually \
                 dropped its cache entry rather than merely reordering it"
            );

            // Packs 2-4 must still be unaffected by pack 1's return (which
            // evicts pack 5, now the least recently used).
            for path in &paths[1..4] {
                executor
                    .execute_view(&runtime_ready_request(path.clone()))
                    .expect("surviving sibling execute after evicted pack returns");
            }
            assert_eq!(
                cohere_runtime_build_counts_for_test(),
                (6, 6),
                "packs 2-4 must remain cache hits after the previously-evicted pack 1 rebuilds \
                 and takes a slot back"
            );
        });
    }

    #[test]
    fn cohere_executor_serve_batch_env_keeps_cpu_path_available() {
        // Flattened into one multi-key override rather than nesting
        // `with_forced_cpu_backend_for_test` inside `with_serve_batch_env`:
        // the process env lock is not reentrant, so two nested guards on the
        // same thread would self-deadlock on the second `lock()` call.
        crate::test_process_env::with_test_process_env(
            [
                ("OPENASR_GGML_BACKEND", Some(OsString::from("cpu"))),
                (OPENASR_SERVE_BATCH_ENV, Some(OsString::from("2"))),
            ],
            || {
                let temp = tempfile::tempdir().expect("tempdir");
                let runtime_path = temp.path().join("cohere-runtime.gguf");
                let spec =
                    TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-runtime-fixture");
                write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write fixture");

                let executor = CohereTranscribeGgmlExecutor::default();
                let result = executor
                    .execute_view(&runtime_ready_request(runtime_path))
                    .expect("CPU path should remain available when serve batch is enabled");
                assert!(
                    result.transcription.text.is_ascii() || !result.transcription.text.is_empty()
                );
            },
        );
    }

    #[test]
    fn cohere_longform_prompt_budget_truncates_history_tail() {
        let request_options = GgmlAsrExecutionOptions {
            prompt_token_ids: Some((0_u32..200_u32).collect()),
            longform: Some(LongFormOptions::default()),
            ..GgmlAsrExecutionOptions::default()
        };
        let metadata = super::super::runtime_contract::CohereTranscribeExecutionMetadata {
            vocab_size: 1024,
            encoder_layers: 2,
            encoder_d_model: 16,
            encoder_heads: 2,
            encoder_head_dim: 8,
            encoder_ffn_dim: 32,
            encoder_conv_kernel: 5,
            decoder_layers: 2,
            decoder_d_model: 16,
            decoder_heads: 2,
            decoder_head_dim: 8,
            decoder_ffn_dim: 32,
            decoder_max_context: 80,
            decoder_start_token_id: 13764,
            sample_rate_hz: 16_000,
            n_mels: 8,
            n_fft: 400,
            hop_length: 160,
            win_length: 400,
        };
        let initial =
            build_cohere_initial_prompt_token_ids(vec![100, 101, 102], &request_options, metadata)
                .expect("initial prompt should build");

        assert_eq!(initial[..3], [100, 101, 102]);
        assert_eq!(initial.len(), 67);
        assert_eq!(initial[3], 136);
        assert_eq!(initial.last().copied(), Some(199));

        let disabled = GgmlAsrExecutionOptions {
            longform: Some(LongFormOptions {
                mode: crate::LongFormMode::Off,
                ..LongFormOptions::default()
            }),
            ..request_options
        };
        let without_longform_tail =
            build_cohere_initial_prompt_token_ids(vec![100, 101, 102], &disabled, metadata)
                .expect("disabled long-form prompt should build");
        assert_eq!(without_longform_tail.len(), 79);
        assert_eq!(without_longform_tail[3], 124);
        assert_eq!(without_longform_tail.last().copied(), Some(199));
    }

    #[test]
    fn cohere_longform_carry_prompt_keeps_recent_tail() {
        let request_options = GgmlAsrExecutionOptions {
            prompt_token_ids: Some((10_u32..50_u32).collect()),
            longform: Some(LongFormOptions::default()),
            ..GgmlAsrExecutionOptions::default()
        };
        let carry = build_cohere_carry_prompt_token_ids(
            &request_options,
            &(50_u32..110_u32).collect::<Vec<_>>(),
        )
        .expect("carry tokens");

        assert_eq!(carry.len(), COHERE_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT);
        assert_eq!(carry.first().copied(), Some(46));
        assert_eq!(carry.last().copied(), Some(109));
    }

    #[test]
    fn cohere_carry_producer_honors_the_effective_carry_switch() {
        let request_options = GgmlAsrExecutionOptions {
            longform: Some(LongFormOptions {
                carry_prompt_across_slices: false,
                ..LongFormOptions::default()
            }),
            ..GgmlAsrExecutionOptions::default()
        };
        assert_eq!(
            build_cohere_carry_prompt_token_ids(&request_options, &[1, 2, 3]),
            None
        );
    }

    #[test]
    fn cohere_executor_returns_longform_carry_context_when_requested() {
        with_forced_cpu_backend_for_test(|| {
            let temp = tempfile::tempdir().expect("tempdir");
            let runtime_path = temp.path().join("cohere-runtime.gguf");
            let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-runtime-fixture");
            write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write fixture");

            let executor = CohereTranscribeGgmlExecutor::default();
            let mut request = runtime_ready_request(runtime_path);
            request.request_options.longform = Some(LongFormOptions::default());
            let result = executor
                .execute_view(&request)
                .expect("executor should produce a best-effort transcription");
            let carry = result
                .carry_context
                .and_then(|context| context.prompt_token_ids)
                .expect("longform carry tokens");
            assert!(!carry.is_empty());
            assert!(carry.len() <= COHERE_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT);
        });
    }

    #[test]
    fn cohere_executor_reuses_prepared_runtime_for_cached_preflight() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime_path = temp.path().join("cohere-runtime.gguf");
        let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-runtime-fixture");
        write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write fixture");
        let executor = CohereTranscribeGgmlExecutor::default();

        let request = runtime_ready_request(runtime_path.clone());
        let runtime_a = executor
            .prepare_model(&request)
            .expect("prepared runtime should build");
        let runtime_b = executor
            .prepare_model(&request)
            .expect("prepared runtime should reuse cache");
        assert!(Arc::ptr_eq(&runtime_a, &runtime_b));
    }

    /// Core-layer regression coverage for the shared-executor change: one
    /// service-owned executor scope is registered into both its offline and
    /// streaming dispatch tables. This test drives one scoped executor through
    /// its two real entry points (`execute`, the offline
    /// path, and `execute_streaming`, exactly what
    /// `GgmlAsrStreamingExecutor::start_streaming_session` calls per chunk)
    /// and asserts they resolve to the *same* `Arc<CoherePreparedRuntime>`,
    /// not just that both happen to succeed. A regression that reintroduced
    /// a second executor instance (or a second `runtime_cache_by_path`) would
    /// still let both calls decode successfully -- the host-materialized
    /// weights would just be duplicated in memory -- so pointer identity is
    /// the assertion that actually catches it.
    #[test]
    fn cohere_offline_and_streaming_entries_share_the_same_prepared_runtime() {
        with_forced_cpu_backend_for_test(|| {
            let temp = tempfile::tempdir().expect("tempdir");
            let runtime_path = temp.path().join("cohere-runtime.gguf");
            let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-runtime-fixture");
            write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write fixture");

            let shared = CohereTranscribeGgmlExecutor::default();
            let request = runtime_ready_request(runtime_path);
            // Capture the offline lookup directly to observe its Arc identity.
            let runtime_via_offline_style_lookup = shared
                .prepare_model(&request)
                .expect("offline-style lookup should build the prepared runtime");

            // Real streaming entry, real decode, through the same shared
            // singleton -- not a stand-in.
            shared
                .execute_streaming(&request)
                .expect("streaming entry should decode using the shared singleton's cache");

            // Now a pure cache hit if (and only if) `execute_streaming` above
            // reused `runtime_cache_by_path` rather than materializing its
            // own separate prepared runtime.
            let runtime_after_streaming_entry = shared
                .prepare_model(&request)
                .expect("post-streaming lookup should still be cached");

            assert!(
                Arc::ptr_eq(
                    &runtime_via_offline_style_lookup,
                    &runtime_after_streaming_entry
                ),
                "offline and streaming entry points on the shared executor singleton must \
                 resolve the same prepared-runtime Arc, proving the cache is actually shared"
            );
        });
    }

    #[test]
    fn decoder_cpu_preference_is_off_by_default_and_on_when_set() {
        let options = GgmlAsrExecutionOptions::default();
        assert!(!options.auto_prefer_cpu_decoder_for_multichunk_metal);

        let mut options_with_preference = options;
        options_with_preference.auto_prefer_cpu_decoder_for_multichunk_metal = true;
        assert!(options_with_preference.auto_prefer_cpu_decoder_for_multichunk_metal);
    }

    #[test]
    fn cohere_executor_rejects_non_cohere_adapter() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime_path = temp.path().join("cohere-runtime.gguf");
        let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-runtime-fixture");
        write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write fixture");
        let executor = CohereTranscribeGgmlExecutor::default();
        let mut request = runtime_ready_request(runtime_path);
        request.selected_family =
            builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);
        let error = executor
            .execute_view(&request)
            .expect_err("adapter mismatch must fail closed")
            .to_string();
        assert!(error.contains(COHERE_EXECUTOR_ID), "{error}");
        assert!(error.contains("requires adapter"), "{error}");
    }

    #[test]
    fn native_backend_selects_cohere_executor_after_registration() {
        with_forced_cpu_backend_for_test(|| {
            let temp = tempfile::tempdir().expect("tempdir");
            let runtime_path = temp.path().join("cohere-runtime.oasr");
            let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-runtime-fixture");
            write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write fixture");

            let backend = NativeBackend::new(
                crate::models::native_execution_services::test_native_execution_services(),
            );
            let request =
                TranscriptionRequest::new(sample_wav_fixture_path(), "cohere-runtime-fixture")
                    .with_model_pack_path(Some(runtime_path));
            let transcription = backend
                .transcribe(request)
                .expect("cohere runtime-ready fixture should transcribe");
            assert!(transcription.text.is_ascii() || !transcription.text.is_empty());
            assert!(!transcription.segments.is_empty());
            assert!(
                transcription
                    .segments
                    .windows(2)
                    .all(|pair| pair[0].end <= pair[1].start)
            );
        });
    }

    // Pinned to the reference decode of `fixtures/jfk.wav` on the real,
    // private dev-only `cohere-transcribe-03-2026-q4_k.oasr` pack (same
    // before/after text on `origin/main` and on this cross-KV capacity
    // refactor -- verified manually; not re-asserted per CI run since the
    // pack is a non-committed dev artifact, mirroring firered-aed's
    // `GOLDEN_JFK_TEXT` convention).
    const COHERE_GOLDEN_JFK_TEXT: &str = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";

    fn cohere_dev_pack_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/cohere-out/cohere-transcribe-03-2026-q4_k.oasr")
    }

    /// Structural regression test for the VAD/longform 0%-cache-hit bug this
    /// module fixes (mirrors firered-aed's committed
    /// `differently_sized_chunks_reuse_the_same_decoder_runtime_cache_slot`):
    /// two CPU-decoder chunks with different logical encoder frame counts but
    /// the same 60-second session envelope must land in the same resident
    /// decoder cache slot.
    #[test]
    #[ignore = "requires OPENASR_COHERE_REUSE_PACK or the local Cohere development pack"]
    fn differently_sized_chunks_reuse_the_same_decoder_runtime_cache_slot() {
        let pack_path = std::env::var_os("OPENASR_COHERE_REUSE_PACK")
            .map(PathBuf::from)
            .unwrap_or_else(cohere_dev_pack_path);
        assert!(
            pack_path.is_file(),
            "missing real pack: {}",
            pack_path.display()
        );
        let backend = crate::NativeBackend::for_pack_test();
        with_forced_cpu_backend_for_test(|| {
            let executor = CohereTranscribeGgmlExecutor::default();
            let decoder_cache_len = || executor.decoder_runtimes.usage_for_test().0;
            assert_eq!(decoder_cache_len(), 0, "cache must start empty");

            let mut req_jfk = runtime_ready_request(pack_path);
            req_jfk.execution_services = backend.execution_services().clone();
            plan_request_decoder_state(&mut req_jfk, Some(60 * 16_000));
            let jfk = {
                let _context = backend.begin_executor_fixture_request();
                executor.execute_view(&req_jfk).expect("jfk transcribe")
            };
            let first = backend.execution_services().runtime_receipts().snapshot();
            assert_eq!(jfk.transcription.text, COHERE_GOLDEN_JFK_TEXT);
            eprintln!("cohere cache slots after chunk 1: {}", decoder_cache_len());
            assert_eq!(decoder_cache_len(), 1, "first chunk must build one slot");

            let zh_samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/zh_sample.wav"),
                "cohere cache-reuse test",
                "cohere cache-reuse test",
            )
            .expect("load zh_sample.wav");
            let mut req_zh = GgmlAsrExecutionViewRequest {
                prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(zh_samples),
                ..req_jfk
            };
            plan_request_decoder_state(&mut req_zh, Some(60 * 16_000));
            // Content/language mismatch (zh_sample.wav vs cohere's English-first
            // prompt) is irrelevant here -- check successful decode and actor reuse.
            let _context = backend.begin_executor_fixture_request();
            executor.execute_view(&req_zh).expect("zh transcribe");
            backend.assert_fixture_actor_reused("openasr-cohere-decoder-owner", &first);
            eprintln!(
                "cohere cache slots after chunk 2 (different frame count): {}",
                decoder_cache_len()
            );
            assert_eq!(
                decoder_cache_len(),
                1,
                "a differently-sized second chunk must reuse the SAME decoder cache slot, not mint a second one"
            );
        });
    }

    /// A 45-second single invocation remains legal when its declared session
    /// envelope is 60 seconds; it must fit the preplanned resident span with
    /// no allocation growth and preserve the recorded transcript.
    #[test]
    #[ignore = "requires the private dev-only cohere-transcribe-03-2026-q4_k.oasr pack; see module docs"]
    fn mode_off_single_window_fits_declared_envelope_and_matches_baseline() {
        let pack_path = cohere_dev_pack_path();
        if !pack_path.exists() {
            eprintln!("skipping: {} not present", pack_path.display());
            return;
        }
        let wav_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/mode-off-regression/longform_en_zh_45s.wav");
        if !wav_path.exists() {
            eprintln!("skipping: {} not present", wav_path.display());
            return;
        }
        // Recorded on `origin/main` (pre-capacity-refactor, exact-per-call
        // cross-KV allocation) with the same pack/clip via a temporary
        // baseline test, not committed.
        const BASELINE_TEXT: &str = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country. And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country. And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
        with_forced_cpu_backend_for_test(|| {
            let executor = CohereTranscribeGgmlExecutor::default();
            let mut request = runtime_ready_request(pack_path);
            request.prepared_audio = GgmlAsrPreparedAudioView::mono_16khz(
                crate::api::audio_io::load_wav_16khz_mono_f32_v0(
                    wav_path,
                    "cohere mode=off envelope test",
                    "cohere mode=off envelope test",
                )
                .expect("load wav fixture"),
            );
            request.backend_preference = GgmlAsrBackendPreference::CpuOnly;
            plan_request_decoder_state(&mut request, Some(60 * 16_000));
            let result = executor
                .execute_view(&request)
                .expect("mode=off single-window transcribe must succeed, not fail closed");
            assert_eq!(result.transcription.text, BASELINE_TEXT);
        });
    }
}
