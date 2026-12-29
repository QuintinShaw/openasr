pub(super) mod cpu;

use super::prepared_runtime::CpuSource;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, Session, SessionPool, SessionRequest, Stage,
};
use std::sync::Arc;

#[cfg(test)]
use std::sync::{Mutex, OnceLock};

use thiserror::Error;

use super::batched_decode::{
    MoonshineServeBatchConfig, MoonshineServeBatchEngineRegistry, MoonshineServeBatchJob,
    moonshine_serve_batch_decode_config, shutdown_moonshine_serve_batch_engines,
    submit_moonshine_serve_batch_job,
};
use super::decoder_graph::{
    MoonshineDecoderGraphError, MoonshineDecoderGraphRuntime, MoonshineDecoderRuntimeInput,
    run_moonshine_decoder_short_form_with_runtime,
};
use super::encoder_graph::{MoonshineEncoderGraphRuntime, MoonshineEncoderOutput};
use super::frontend::{MoonshineFrontendError, moonshine_waveform_from_prepared_audio};
use super::graph_config::{
    MoonshineGraphConfigIdentity, moonshine_decoder_graph_config_with_placement,
    moonshine_encoder_graph_config, moonshine_graph_config_identity,
};
use super::lora::{
    MoonshineLoraError, moonshine_adapter_cache_fingerprint, resolve_moonshine_lora_adapter,
};
use super::prepared_runtime::{MoonshinePreparedRuntime, MoonshinePreparedRuntimeError, prepare};
use crate::MOONSHINE_GGML_ADAPTER_ID;
use crate::NativeAsrSession;
use crate::device::execution_policy::ExecutionPlacement;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlDecodeOutputContract, GgmlDecodeOutputPlan,
    GgmlDecodeReuseMode, GgufRuntimeSourcePreflight, RequestBackendPreference,
    ResolvedFamilyRuntimeInput,
};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPool, AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    PinnedRuntimeActorCheckout, PinnedRuntimeActorError,
};
use crate::models::device_greedy_token::DeviceGreedyStepOutputMode;
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrPreparedAudioView, GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest,
    GgmlAsrViewExecutor, OfflineBatching, OfflineWeightKey,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT, build_seq2seq_streaming_session,
};
use crate::models::lora_adapter::{
    ResolvedLoraAdapterCache, ResolvedLoraAdapterHandle, resolved_lora_adapter,
};
use crate::models::native_execution_services::ExecutionLaneKey;
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::{PackContentKey, canonical_runtime_cache_path};
use crate::models::seq2seq_decoder_state::Seq2SeqResidentCapacity;
use crate::models::system_memory_owner::SystemMemoryOwner;

const MOONSHINE_EXECUTOR_ID: &str = crate::arch::MOONSHINE_EXECUTOR_COMPONENT_ID;
const MOONSHINE_STREAMING_EXECUTOR_ID: &str = "moonshine-ggml-snapshot-streaming-executor-v1";

const MOONSHINE_RUNTIME_ACTOR_MAX_IDLE_ENTRIES: usize = 4;
const MOONSHINE_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY: usize = 2;
const MOONSHINE_CPU_SESSION_SLOTS: usize = 2;

/// (pack content id, execution lane, decoder capacity, adapter fingerprint,
/// immutable output contract, output plan, and reuse mode). The content id
/// ([`PackContentKey::for_runtime_source`]) keeps an in-place pack
/// replacement at the same path from reusing a runtime built from the old
/// bytes. The adapter fingerprint MUST stay in this key -- prepared encoder
/// graphs embed the adapter tensors, so reuse keyed only on the base pack
/// would be a correctness bug. The output topology fields keep an owner
/// built for one request proof from being reused for another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MoonshineDecodeFeatureKey {
    output_mode: DeviceGreedyStepOutputMode,
    adapter_active: bool,
    phrase_bias_active: bool,
    word_timestamps: bool,
    streaming: bool,
    serve_batch: bool,
}

impl MoonshineDecodeFeatureKey {
    fn permits_shared_cpu_owner(self) -> bool {
        !self.streaming && !self.serve_batch && !self.adapter_active
    }
}

type MoonshineEncoderRuntimeCacheKey = (
    PackContentKey,
    ExecutionLaneKey,
    MoonshineGraphConfigIdentity,
    String,
);
type MoonshineDecoderRuntimeCacheKey = (
    PackContentKey,
    // A hybrid CPU decoder does not have the CPU request's F32 self-KV budget.
    GgmlCpuGraphBackend,
    ExecutionLaneKey,
    MoonshineGraphConfigIdentity,
    crate::models::seq2seq_decoder_state::Seq2SeqResidentCapacity,
    String,
    GgmlDecodeOutputContract,
    GgmlDecodeOutputPlan,
    GgmlDecodeReuseMode,
    MoonshineDecodeFeatureKey,
);

struct MoonshineEncoderActorState {
    runtime: MoonshineEncoderGraphRuntime,
    _prepared_owner: PreparedRuntimeHandle<MoonshinePreparedRuntime>,
}

struct MoonshineDecoderActorState {
    runtime: MoonshineDecoderGraphRuntime,
    _prepared_owner: PreparedRuntimeHandle<MoonshinePreparedRuntime>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct MoonshineUnifiedRuntimeCacheKey {
    content: PackContentKey,
    generation: u64,
    source_identity: crate::StrongFileIdentity,
    lane: ExecutionLaneKey,
    encoder_config: MoonshineGraphConfigIdentity,
    decoder_config: MoonshineGraphConfigIdentity,
    resident_capacity: Seq2SeqResidentCapacity,
    adapter_fingerprint: String,
    output_contract: GgmlDecodeOutputContract,
    output_plan: GgmlDecodeOutputPlan,
    reuse_mode: GgmlDecodeReuseMode,
    feature_key: MoonshineDecodeFeatureKey,
}

struct MoonshineUnifiedActorState {
    encoder: MoonshineEncoderGraphRuntime,
    decoder: MoonshineDecoderGraphRuntime,
    prepared: Prepared,
}

#[derive(Clone)]
enum Prepared {
    Cpu(PreparedRuntimeHandle<cpu::Model>, u64),
    Direct(PreparedRuntimeHandle<MoonshinePreparedRuntime>),
}

impl std::ops::Deref for Prepared {
    type Target = MoonshinePreparedRuntime;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Cpu(model, _) => &model.0,
            Self::Direct(runtime) => runtime,
        }
    }
}

impl Prepared {
    fn direct(
        &self,
    ) -> Result<PreparedRuntimeHandle<MoonshinePreparedRuntime>, MoonshineGgmlExecutorError> {
        match self {
            Self::Direct(runtime) => Ok(Arc::clone(runtime)),
            Self::Cpu(..) => Err(MoonshineGgmlExecutorError::RuntimeOwnershipFailed {
                stage: "cpu-session",
                reason: "session weights require a unified CPU owner".into(),
            }),
        }
    }
}

type MoonshineEncoderRuntimePool = AdmittedPinnedRuntimeActorCheckoutPool<
    MoonshineEncoderRuntimeCacheKey,
    MoonshineEncoderActorState,
>;
type MoonshineDecoderRuntimePool = AdmittedPinnedRuntimeActorCheckoutPool<
    MoonshineDecoderRuntimeCacheKey,
    MoonshineDecoderActorState,
>;
type MoonshineUnifiedRuntimePool =
    SessionPool<MoonshineUnifiedRuntimeCacheKey, MoonshineUnifiedActorState>;
type MoonshineEncoderRuntimeActor =
    PinnedRuntimeActorCheckout<MoonshineEncoderRuntimeCacheKey, MoonshineEncoderActorState>;
type MoonshineDecoderRuntimeActor =
    PinnedRuntimeActorCheckout<MoonshineDecoderRuntimeCacheKey, MoonshineDecoderActorState>;
enum MoonshineUnifiedRuntimeActor {
    Direct(PinnedRuntimeActorCheckout<MoonshineUnifiedRuntimeCacheKey, MoonshineUnifiedActorState>),
    Cpu(Session<MoonshineUnifiedRuntimeCacheKey, MoonshineUnifiedActorState>),
}

impl MoonshineUnifiedRuntimeActor {
    fn run<O: Send + 'static, E: Send + 'static>(
        &self,
        stage: Stage,
        op: impl FnOnce(&mut MoonshineUnifiedActorState) -> Result<O, E> + Send + 'static,
    ) -> Result<Result<O, E>, PinnedRuntimeActorError> {
        match self {
            Self::Direct(actor) => actor.call_mut_fallible(op),
            Self::Cpu(session) => session.run(stage, op),
        }
    }
}

fn moonshine_unified_runtime_enabled(
    encoder_config: GgmlCpuGraphConfig,
    decoder_config: GgmlCpuGraphConfig,
    backend_preference: Option<&RequestBackendPreference>,
    placement: Option<ExecutionPlacement>,
    adapter_active: bool,
    serve_batch: bool,
) -> bool {
    !adapter_active
        && !serve_batch
        && encoder_config.backend == GgmlCpuGraphBackend::Gpu
        && decoder_config.backend == GgmlCpuGraphBackend::Gpu
        && !encoder_config.use_scheduler
        && !decoder_config.use_scheduler
        && matches!(
            placement,
            Some(ExecutionPlacement::FullDevice) | Some(ExecutionPlacement::Hybrid)
        )
        && crate::ggml_runtime::exact_discrete_gpu_unified_owner_is_proven(backend_preference)
}

#[cfg(test)]
static DECODER_OWNER_GRAPH_CONFIG_PROBE: OnceLock<Mutex<Option<MoonshineGraphConfigIdentity>>> =
    OnceLock::new();

#[cfg(test)]
fn record_decoder_owner_graph_config(config: GgmlCpuGraphConfig) {
    *DECODER_OWNER_GRAPH_CONFIG_PROBE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .expect("decoder owner graph config probe lock") =
        Some(moonshine_graph_config_identity(config));
}

#[derive(Debug, Error)]
enum MoonshineGgmlExecutorError {
    #[error("moonshine ggml executor requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: String,
    },
    #[error("moonshine adapter pack rejected (fail-closed): {source}")]
    AdapterRejected {
        #[source]
        source: MoonshineLoraError,
    },
    #[error("moonshine ggml executor runtime preparation failed: {reason}")]
    PreparedRuntimeFailed { reason: String },
    #[error("moonshine ggml executor frontend failed: {reason}")]
    FrontendFailed { reason: String },
    #[error("moonshine ggml executor encoder failed: {reason}")]
    EncoderFailed { reason: String },
    #[error("moonshine ggml executor decoder failed: {reason}")]
    DecoderFailed { reason: String },
    #[error("moonshine ggml executor {stage} runtime ownership failed: {reason}")]
    RuntimeOwnershipFailed { stage: &'static str, reason: String },
    /// Carries a transient serve-batch failure (queue full / owner gone / reply
    /// timeout) through to the `execute` trait boundary so it can become a
    /// retryable HTTP status instead of a generic 500.
    #[error("{reason}")]
    ServeBatchUnavailable { reason: String, retryable: bool },
}

#[derive(Clone)]
pub(crate) struct MoonshineGgmlExecutor {
    runtime_cache_by_path: PreparedRuntimeCache<MoonshinePreparedRuntime>,
    cpu_models: PreparedRuntimeCache<cpu::Model>,
    cpu_loads: Arc<cpu::Loads>,
    serve_batch_engines: MoonshineServeBatchEngineRegistry,
    encoder_runtimes: Arc<MoonshineEncoderRuntimePool>,
    decoder_runtimes: Arc<MoonshineDecoderRuntimePool>,
    unified_runtimes: Arc<MoonshineUnifiedRuntimePool>,
    cpu_sessions: Arc<MoonshineUnifiedRuntimePool>,
    lora_adapters: ResolvedLoraAdapterCache,
}

impl std::fmt::Debug for MoonshineGgmlExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoonshineGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for MoonshineGgmlExecutor {
    fn default() -> Self {
        let max_committed_requested_bytes =
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        let limits = AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
            MOONSHINE_RUNTIME_ACTOR_MAX_IDLE_ENTRIES,
            max_committed_requested_bytes,
            MOONSHINE_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
        );
        Self {
            runtime_cache_by_path: PreparedRuntimeCache::default(),
            cpu_models: PreparedRuntimeCache::default(),
            cpu_loads: Arc::default(),
            serve_batch_engines: MoonshineServeBatchEngineRegistry::default(),
            encoder_runtimes: Arc::new(AdmittedPinnedRuntimeActorCheckoutPool::new(
                "openasr-moonshine-encoder-owner",
                limits,
            )),
            decoder_runtimes: Arc::new(AdmittedPinnedRuntimeActorCheckoutPool::new(
                "openasr-moonshine-decoder-owner",
                limits,
            )),
            cpu_sessions: Arc::new(SessionPool::new(
                "openasr-moonshine-cpu",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                    MOONSHINE_RUNTIME_ACTOR_MAX_IDLE_ENTRIES,
                    max_committed_requested_bytes,
                    MOONSHINE_CPU_SESSION_SLOTS,
                ),
            )),
            unified_runtimes: Arc::new(AdmittedPinnedRuntimeActorCheckoutPool::new(
                "openasr-moonshine-unified-owner",
                limits,
            )),
            lora_adapters: ResolvedLoraAdapterCache::default(),
        }
    }
}

impl SystemMemoryMaterialization for MoonshinePreparedRuntime {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        MoonshinePreparedRuntime::retained_system_memory_bytes(self)
    }
}

impl HostNeutralPreparedRuntime for MoonshinePreparedRuntime {
    const RETAINS_SOURCE_MAPPING: bool = cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64",
        feature = "openmp"
    ));

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        pack_content_id: &str,
    ) -> Result<
        crate::models::system_memory_owner::SystemMemoryAllocationQuote,
        crate::models::system_memory_owner::SystemMemoryOwnerError,
    > {
        MoonshinePreparedRuntime::system_memory_quote(
            context.metadata,
            context.tensor_index,
            pack_content_id,
            false,
        )
    }
}

impl MoonshineGgmlExecutor {
    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        skip_serve_batch: bool,
    ) -> Result<GgmlAsrExecutionResult, MoonshineGgmlExecutorError> {
        if request.selected_family.adapter_id != MOONSHINE_GGML_ADAPTER_ID {
            return Err(MoonshineGgmlExecutorError::AdapterMismatch {
                expected: MOONSHINE_GGML_ADAPTER_ID,
                found: request.selected_family.adapter_id.to_string(),
            });
        }
        let decoder_state =
            crate::models::seq2seq_decoder_state::Seq2SeqDecoderState::from_request_state(
                &request.decoder_state,
                super::capacity::MOONSHINE_DECODER_STATE_IDS,
            )
            .map_err(|error| MoonshineGgmlExecutorError::DecoderFailed {
                reason: error.to_string(),
            })?;

        let preflight = request.runtime_source_preflight();
        // OADP Phase 0: resolve the active adapter (request-level path, env
        // fallback — if any) against THIS base pack. Any mismatch fails the
        // whole transcription — adapters are never silently ignored.
        let adapter = resolve_moonshine_lora_adapter(
            &self.lora_adapters,
            request.request_options.adapter_path.as_deref(),
            preflight,
        )
        .map_err(|source| MoonshineGgmlExecutorError::AdapterRejected { source })?;
        let resolved_runtime = request.resolved_runtime;
        // The request boundary owns the immutable backend/output/reuse decision.
        // Every owner below consumes this value instead of reconstructing a
        // route from thread-local state or provider/backend heuristics.
        let backend = resolved_runtime.backend();
        // Snapshot each stage's exact lane once. Vulkan intentionally resolves to
        // a hybrid topology: the encoder lane stays accelerated while the
        // default decoder lane is CPU. Owners and cache keys receive these
        // identities explicitly instead of consulting ambient TLS later.
        let request_lane = request
            .execution_context
            .native_execution_lane()
            .cloned()
            .ok_or_else(|| MoonshineGgmlExecutorError::RuntimeOwnershipFailed {
                stage: "request-lane",
                reason: "candidate-resolved execution lane is missing".to_string(),
            })?;
        let encoder_config = moonshine_encoder_graph_config(backend);
        let decoder_config = moonshine_decoder_graph_config_with_placement(
            backend,
            Some(request_lane.provider()),
            Some(request_lane.placement()),
        );
        let encoder_execution_lane = request_lane.for_stage(
            encoder_config.backend,
            if encoder_config.backend == GgmlCpuGraphBackend::Cpu {
                ExecutionPlacement::CpuOnly
            } else {
                ExecutionPlacement::FullDevice
            },
        );
        let decoder_execution_lane = request_lane.for_stage(
            decoder_config.backend,
            if decoder_config.backend == GgmlCpuGraphBackend::Cpu {
                ExecutionPlacement::CpuOnly
            } else {
                ExecutionPlacement::FullDevice
            },
        );

        let audio_duration = audio_duration_seconds(&request.prepared_audio);
        let serve_batch_config = MoonshineServeBatchConfig::from_policy::<
            super::batched_decode::MoonshineFamily,
        >(request.request_options.serve_batch);
        let greedy_step_output_mode =
            moonshine_greedy_step_output_mode(resolved_runtime, skip_serve_batch);
        let can_use_serve_batch = can_use_moonshine_serve_batch(
            skip_serve_batch,
            adapter.is_some(),
            decoder_config.backend,
            decoder_config.use_scheduler,
            resolved_runtime,
        );
        // Eligibility is not admission. GPU-decoder requests are serve-batch
        // eligible, but the env default leaves the worker unadmitted. Gate
        // unified on the admitted worker so encoder/decoder still share one
        // pack-wide DeviceCopied owner.
        let serve_batch_active = serve_batch_config.is_some() && can_use_serve_batch;
        let feature_key = MoonshineDecodeFeatureKey {
            output_mode: greedy_step_output_mode,
            adapter_active: adapter.is_some(),
            phrase_bias_active: request.request_options.phrase_bias.is_some(),
            word_timestamps: request.request_options.word_timestamps,
            streaming: skip_serve_batch,
            serve_batch: serve_batch_active,
        };
        // A second OpenMP team can put both stages over libgomp's spin
        // threshold even while the first team is idle. Keep stage budgets
        // independent and change only the thread that owns the two graphs.
        let shared_cpu = feature_key.permits_shared_cpu_owner()
            && crate::models::graph_runtime_config::prefer_shared_cpu_owner(
                backend,
                encoder_config,
                decoder_config,
                resolved_runtime.reuse_mode(),
            );
        let generation = if shared_cpu
            && !request.request_options.serve_batch.enabled()
            && !crate::models::native_execution_services::selection_evidence_requested()
        {
            self.cpu_loads.admit(&preflight.runtime_source)
        } else {
            None
        };
        let demand = generation.map(|_| CpuSessionDemand::preparing());
        let prepared_runtime = self.prepared_runtime_for_preflight(
            preflight,
            backend,
            generation.map(|epoch| (epoch, &*request.execution_context.control)),
        )?;
        let features = moonshine_waveform_from_prepared_audio(
            &request.prepared_audio,
            prepared_runtime.metadata.sample_rate_hz,
        )
        .map_err(map_frontend_error)?;
        let shared_cpu = prepared_runtime
            .cpu_source
            .as_ref()
            .filter(|_| shared_cpu)
            .map(CpuSource::preflight);
        let shared_gpu = moonshine_unified_runtime_enabled(
            encoder_config,
            decoder_config,
            Some(&request_lane.request_backend_preference()),
            Some(request_lane.placement()),
            adapter.is_some(),
            serve_batch_active,
        ) && resolved_runtime.reuse_mode() == GgmlDecodeReuseMode::ReusableGraph;
        let unified_runtime = if let Some(source) = shared_cpu.or(shared_gpu.then_some(preflight)) {
            Some(self.checkout_unified_runtime(
                source,
                prepared_runtime.clone(),
                adapter.clone(),
                decoder_state,
                resolved_runtime,
                encoder_config,
                decoder_config,
                encoder_execution_lane.clone(),
                greedy_step_output_mode,
                feature_key,
                demand.as_ref().map(|_| &*request.execution_context.control),
            )?)
        } else {
            None
        };
        drop(demand);
        let encoder_output = match unified_runtime.as_ref() {
            Some(runtime) => self.encode_with_unified_runtime(runtime, features)?,
            None => self.encode_with_owned_runtime(
                preflight,
                prepared_runtime.direct()?,
                features,
                adapter.clone(),
                backend,
                encoder_config,
                encoder_execution_lane.clone(),
            )?,
        };
        let decode =
            if let Some(serve_batch_config) = serve_batch_config.filter(|_| serve_batch_active) {
                let decode_config = moonshine_serve_batch_decode_config(
                    prepared_runtime.metadata,
                    decoder_state,
                    &prepared_runtime.tokenizer,
                    request.request_options.phrase_bias.as_ref(),
                )
                .map_err(|error| MoonshineGgmlExecutorError::DecoderFailed {
                    reason: error.to_string(),
                })?;
                submit_moonshine_serve_batch_job(
                    &self.serve_batch_engines,
                    serve_batch_config,
                MoonshineServeBatchJob {
                    runtime_cache_path: canonical_runtime_cache_path(
                        preflight.runtime_source.path(),
                    ),
                    runtime_preflight: preflight.clone(),
                    build_identity:
                        crate::models::ggml_asr_executor::serve_batch_build_identity_for_request(
                            &request.request_options,
                            "moonshine",
                            decoder_config.backend,
                            &preflight.runtime_source,
                        ),
                    backend: decoder_config.backend,
                    graph_config: decoder_config,
                    lane: decoder_execution_lane.clone(),
                    output_plan: resolved_runtime.output_plan(),
                    output_mode: greedy_step_output_mode,
                    reuse_mode: resolved_runtime.reuse_mode(),
                    phrase_bias_active: request.request_options.phrase_bias.is_some(),
                    uses_scheduler: decoder_config.use_scheduler,
                    prepared_runtime: prepared_runtime.direct()?,
                    decoder_state,
                    // Moved (not cloned): the direct branch below also consumes
                    // its own mutually-exclusive value, so neither path needs
                    // an extra copy of the encoder output.
                    encoder_output,
                    decode_config,
                    word_timestamps: request.request_options.word_timestamps,
                    audio_duration_seconds: audio_duration,
                    execution_context: Arc::clone(&request.execution_context),
                },
            )
            .map_err(|error| match error.unavailable_retryable() {
                Some(retryable) => MoonshineGgmlExecutorError::ServeBatchUnavailable {
                    reason: error.to_string(),
                    retryable,
                },
                None => MoonshineGgmlExecutorError::DecoderFailed {
                    reason: error.to_string(),
                },
            })?
            } else if let Some(runtime) = unified_runtime.as_ref() {
                self.decode_with_unified_runtime(
                    runtime,
                    encoder_output,
                    request.request_options.phrase_bias.clone(),
                    decoder_state,
                    request.request_options.word_timestamps,
                    audio_duration,
                    Arc::clone(&request.execution_context.control),
                    request
                        .execution_context
                        .decode_work_progress_observer()
                        .cloned(),
                    request
                        .execution_context
                        .unstable_decode_text_observer()
                        .cloned(),
                )?
            } else {
                self.decode_with_owned_runtime(
                    preflight,
                    prepared_runtime.direct()?,
                    encoder_output,
                    request.request_options.phrase_bias.clone(),
                    resolved_runtime,
                    decoder_config,
                    request.request_options.word_timestamps,
                    audio_duration,
                    adapter.clone(),
                    decoder_state,
                    decoder_execution_lane.clone(),
                    greedy_step_output_mode,
                    feature_key,
                    Arc::clone(&request.execution_context.control),
                    request
                        .execution_context
                        .decode_work_progress_observer()
                        .cloned(),
                    request
                        .execution_context
                        .unstable_decode_text_observer()
                        .cloned(),
                )?
            };

        Ok(GgmlAsrExecutionResult {
            transcription: decode.transcription,
            carry_context: None,
            // No intra-decode timestamps -- the single segment spans the whole
            // buffer -- so the cut point has no honest second to name. See
            // `DecodeTruncation::transcript_covers_up_to_seconds`.
            decode_truncation: decode.stop_reason.into_decode_truncation(None),
        })
    }

    fn prepared_runtime_for_preflight(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
        cpu_admission: Option<(u64, &crate::TranscriptionControl)>,
    ) -> Result<Prepared, MoonshineGgmlExecutorError> {
        let source = &preflight.runtime_source;
        let context = PreparedRuntimeQuoteContext {
            model_architecture: crate::MOONSHINE_GGML_ARCHITECTURE_ID,
            metadata: &preflight.metadata,
            tensor_index: &preflight.tensor_index,
            backend,
        };
        let unavailable = || MoonshineGgmlExecutorError::PreparedRuntimeFailed {
            reason: "moonshine runtime cache unavailable after lock or build failure; retry".into(),
        };
        let capacity = |error: crate::models::system_memory_owner::SystemMemoryOwnerError| {
            MoonshineGgmlExecutorError::PreparedRuntimeFailed {
                reason: error.to_string(),
            }
        };
        if let Some((generation, control)) = cpu_admission {
            self.cpu_loads
                .prepare(
                    &self.cpu_models,
                    generation,
                    source,
                    context,
                    || control.is_canceled(),
                    || {
                        let model = cpu::load(preflight).map_err(|reason| {
                            MoonshineGgmlExecutorError::RuntimeOwnershipFailed {
                                stage: "cpu-model",
                                reason,
                            }
                        })?;
                        prepare(preflight, Some(model))
                            .map(cpu::Model)
                            .map_err(map_prepared_runtime_error)
                    },
                )
                .map(|(model, generation)| Prepared::Cpu(model, generation))
        } else {
            self.runtime_cache_by_path
                .get_or_try_insert_with(
                    source,
                    context,
                    || prepare(preflight, None).map_err(map_prepared_runtime_error),
                    unavailable,
                    capacity,
                )
                .map(Prepared::Direct)
        }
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
        self.cpu_loads.invalidate(Some(pack_content_id), || {
            self.cpu_models.evict_content_id(pack_content_id);
        });
        self.cpu_sessions
            .evict_where(|key| key.content.pack_content_id == pack_content_id);
        self.unified_runtimes
            .evict_where(|key| key.content.pack_content_id == pack_content_id);
        self.lora_adapters.evict_base_content_id(pack_content_id);
        self.runtime_cache_by_path.evict_content_id(pack_content_id);
        // Engine keys contain the old build identity, but the shared registry
        // cannot safely inspect a family-private content id. Drop all idle
        // owner references so a replaced pack cannot retain decoder graphs.
        shutdown_moonshine_serve_batch_engines(&self.serve_batch_engines);
    }

    fn map_actor_error(
        stage: &'static str,
        error: PinnedRuntimeActorError,
    ) -> MoonshineGgmlExecutorError {
        MoonshineGgmlExecutorError::RuntimeOwnershipFailed {
            stage,
            reason: error.to_string(),
        }
    }

    fn checkout_encoder_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        prepared: PreparedRuntimeHandle<MoonshinePreparedRuntime>,
        adapter: Option<ResolvedLoraAdapterHandle>,
        backend: GgmlCpuGraphBackend,
        graph_config: GgmlCpuGraphConfig,
        lane: ExecutionLaneKey,
    ) -> Result<MoonshineEncoderRuntimeActor, MoonshineGgmlExecutorError> {
        let key = (
            PackContentKey::for_runtime_source(&preflight.runtime_source),
            lane,
            moonshine_graph_config_identity(graph_config),
            moonshine_adapter_cache_fingerprint(adapter.as_ref().map(resolved_lora_adapter)),
        );
        let preflight = preflight.clone();
        self.encoder_runtimes.checkout_or_try_build_with(
            key,
            move || Ok((0, (preflight, prepared, adapter))),
            move |(preflight, prepared, adapter)| {
                let runtime = MoonshineEncoderGraphRuntime::new_with_graph_config(
                    &prepared.encoder_weights,
                    prepared.metadata,
                    &preflight,
                    adapter.as_ref().map(resolved_lora_adapter),
                    backend,
                    graph_config,
                )
                .map_err(|error| MoonshineGgmlExecutorError::EncoderFailed {
                    reason: error.to_string(),
                })?;
                Ok(SystemMemoryOwner::without_allocation(
                    MoonshineEncoderActorState {
                        runtime,
                        _prepared_owner: prepared,
                    },
                ))
            },
            |error| Self::map_actor_error("encoder", error),
        )
    }

    fn checkout_decoder_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        prepared: PreparedRuntimeHandle<MoonshinePreparedRuntime>,
        adapter: Option<ResolvedLoraAdapterHandle>,
        decoder_state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        decoder_config: GgmlCpuGraphConfig,
        lane: ExecutionLaneKey,
        greedy_step_output_mode: DeviceGreedyStepOutputMode,
        feature_key: MoonshineDecodeFeatureKey,
    ) -> Result<MoonshineDecoderRuntimeActor, MoonshineGgmlExecutorError> {
        let backend = resolved_runtime.backend();
        let output_contract = resolved_runtime.output_contract();
        let output_plan = resolved_runtime.output_plan();
        let reuse_mode = resolved_runtime.reuse_mode();
        let key = (
            PackContentKey::for_runtime_source(&preflight.runtime_source),
            backend,
            lane,
            moonshine_graph_config_identity(decoder_config),
            decoder_state.resident_capacity(),
            moonshine_adapter_cache_fingerprint(adapter.as_ref().map(resolved_lora_adapter)),
            output_contract,
            output_plan,
            reuse_mode,
            feature_key,
        );
        let preflight = preflight.clone();
        self.decoder_runtimes.checkout_or_try_build_with(
            key,
            move || Ok((0, (preflight, prepared, adapter))),
            move |(preflight, prepared, adapter)| {
                #[cfg(test)]
                record_decoder_owner_graph_config(decoder_config);
                let runtime = MoonshineDecoderGraphRuntime::new_with_greedy_step_output_mode(
                    MoonshineDecoderRuntimeInput {
                        decoder_weights: &prepared.decoder_weights,
                        metadata: prepared.metadata,
                        decoder_state,
                        backend,
                        graph_config: decoder_config,
                        reuse_mode,
                    },
                    &preflight,
                    adapter.as_ref().map(resolved_lora_adapter),
                    greedy_step_output_mode,
                )
                .map_err(|error| MoonshineGgmlExecutorError::DecoderFailed {
                    reason: error.to_string(),
                })?;
                Ok(SystemMemoryOwner::without_allocation(
                    MoonshineDecoderActorState {
                        runtime,
                        _prepared_owner: prepared,
                    },
                ))
            },
            |error| Self::map_actor_error("decoder", error),
        )
    }

    fn encode_with_owned_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        prepared: PreparedRuntimeHandle<MoonshinePreparedRuntime>,
        features: super::frontend::MoonshineWaveformFeatures,
        adapter: Option<ResolvedLoraAdapterHandle>,
        backend: GgmlCpuGraphBackend,
        graph_config: GgmlCpuGraphConfig,
        lane: ExecutionLaneKey,
    ) -> Result<MoonshineEncoderOutput, MoonshineGgmlExecutorError> {
        let runtime = self.checkout_encoder_runtime(
            preflight,
            prepared,
            adapter,
            backend,
            graph_config,
            lane,
        )?;
        runtime
            .call_mut(move |state| {
                let encode_result = state.runtime.encode(&features);
                let release_result = state.runtime.release_transient_compute_memory();
                match (encode_result, release_result) {
                    (Ok(output), Ok(())) => Ok(output),
                    (Err(error), _) => Err(error),
                    (Ok(_), Err(error)) => Err(error),
                }
            })
            .map_err(|error| Self::map_actor_error("encoder", error))?
            .map_err(|error| MoonshineGgmlExecutorError::EncoderFailed {
                reason: error.to_string(),
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_owned_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        prepared: PreparedRuntimeHandle<MoonshinePreparedRuntime>,
        encoder_output: MoonshineEncoderOutput,
        phrase_bias: Option<crate::PhraseBiasConfig>,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        decoder_config: GgmlCpuGraphConfig,
        word_timestamps: bool,
        audio_duration_seconds: f32,
        adapter: Option<ResolvedLoraAdapterHandle>,
        decoder_state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
        lane: ExecutionLaneKey,
        greedy_step_output_mode: DeviceGreedyStepOutputMode,
        feature_key: MoonshineDecodeFeatureKey,
        control: Arc<crate::api::backend::TranscriptionControl>,
        decode_work_progress: Option<crate::api::backend::WorkProgressObserver>,
        unstable_decode_text: Option<crate::api::backend::UnstableDecodeTextObserver>,
    ) -> Result<super::decoder_graph::MoonshineDecodeOutput, MoonshineGgmlExecutorError> {
        let tokenizer = prepared.tokenizer.clone();
        let metadata = prepared.metadata;
        let runtime = self.checkout_decoder_runtime(
            preflight,
            prepared,
            adapter,
            decoder_state,
            resolved_runtime,
            decoder_config,
            lane,
            greedy_step_output_mode,
            feature_key,
        )?;
        runtime
            .call_mut(move |state| {
                state.runtime.activate_decoder_state(decoder_state)?;
                let decode_result = run_moonshine_decoder_short_form_with_runtime(
                    &mut state.runtime,
                    &tokenizer,
                    metadata,
                    &encoder_output,
                    phrase_bias.as_ref(),
                    word_timestamps,
                    audio_duration_seconds,
                    &control,
                    decode_work_progress.as_ref(),
                    unstable_decode_text.as_ref(),
                );
                let release_result = state.runtime.release_transient_compute_memory();
                match (decode_result, release_result) {
                    (Ok(output), Ok(())) => Ok(output),
                    (Err(error), _) => Err(error),
                    (Ok(_), Err(error)) => Err(error),
                }
            })
            .map_err(|error| Self::map_actor_error("decoder", error))?
            .map_err(map_decoder_error)
    }

    #[allow(clippy::too_many_arguments)]
    fn checkout_unified_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        prepared: Prepared,
        adapter: Option<ResolvedLoraAdapterHandle>,
        decoder_state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        encoder_config: GgmlCpuGraphConfig,
        decoder_config: GgmlCpuGraphConfig,
        lane: ExecutionLaneKey,
        greedy_step_output_mode: DeviceGreedyStepOutputMode,
        feature_key: MoonshineDecodeFeatureKey,
        cpu_control: Option<&crate::api::backend::TranscriptionControl>,
    ) -> Result<MoonshineUnifiedRuntimeActor, MoonshineGgmlExecutorError> {
        let backend = resolved_runtime.backend();
        let key = MoonshineUnifiedRuntimeCacheKey {
            generation: match &prepared {
                Prepared::Cpu(_, generation) => *generation,
                Prepared::Direct(_) => 0,
            },
            content: PackContentKey::for_runtime_source(&preflight.runtime_source),
            source_identity: preflight.runtime_source.strong_file_identity(),
            lane,
            encoder_config: moonshine_graph_config_identity(encoder_config),
            decoder_config: moonshine_graph_config_identity(decoder_config),
            resident_capacity: decoder_state.resident_capacity(),
            adapter_fingerprint: moonshine_adapter_cache_fingerprint(
                adapter.as_ref().map(resolved_lora_adapter),
            ),
            output_contract: resolved_runtime.output_contract(),
            output_plan: resolved_runtime.output_plan(),
            reuse_mode: resolved_runtime.reuse_mode(),
            feature_key,
        };
        let content_id = preflight.runtime_source.content_id();
        let metadata = prepared.metadata;
        let preflight = preflight.clone();
        let build = move || {
            let encoder = MoonshineEncoderGraphRuntime::new_with_graph_config(
                &prepared.encoder_weights,
                prepared.metadata,
                &preflight,
                adapter.as_ref().map(resolved_lora_adapter),
                backend,
                encoder_config,
            )
            .map_err(|error| MoonshineGgmlExecutorError::EncoderFailed {
                reason: error.to_string(),
            })?;
            let decoder_input = MoonshineDecoderRuntimeInput {
                decoder_weights: &prepared.decoder_weights,
                metadata: prepared.metadata,
                decoder_state,
                backend,
                graph_config: decoder_config,
                reuse_mode: resolved_runtime.reuse_mode(),
            };
            let decoder = if let Some(shared_weights) = encoder.cloned_loaded_weights() {
                MoonshineDecoderGraphRuntime::new_with_shared_pack_weights(
                    decoder_input,
                    &preflight,
                    adapter.as_ref().map(resolved_lora_adapter),
                    greedy_step_output_mode,
                    shared_weights,
                )
            } else {
                MoonshineDecoderGraphRuntime::new_with_greedy_step_output_mode(
                    decoder_input,
                    &preflight,
                    adapter.as_ref().map(resolved_lora_adapter),
                    greedy_step_output_mode,
                )
            }
            .map_err(|error| MoonshineGgmlExecutorError::DecoderFailed {
                reason: error.to_string(),
            })?;
            Ok(MoonshineUnifiedActorState {
                encoder,
                decoder,
                prepared,
            })
        };
        if let Some(control) = cpu_control {
            let session = self.cpu_sessions.checkout_session(
                key.clone(),
                SessionRequest {
                    content_id,
                    control,
                    cpu: Some([encoder_config, decoder_config]),
                    max_sessions: MOONSHINE_CPU_SESSION_SLOTS,
                },
                || cpu::quote(metadata, content_id),
                build,
                cpu::measure,
                |error| Self::map_actor_error("cpu-session", error),
            )?;
            // The shared pool captures its epoch *after* waiting for a CPU
            // permit. Detach a pre-eviction model that crossed that wait while
            // the checkout is still live, before any deferred return to idle.
            if !self.cpu_loads.current(content_id, key.generation) {
                self.cpu_sessions.evict_where(|candidate| candidate == &key);
            }
            return Ok(MoonshineUnifiedRuntimeActor::Cpu(session));
        }
        self.unified_runtimes
            .checkout_or_try_build_with(
                key,
                move || Ok((0, build)),
                |build| build().map(SystemMemoryOwner::without_allocation),
                |error| Self::map_actor_error("unified-runtime", error),
            )
            .map(MoonshineUnifiedRuntimeActor::Direct)
    }

    fn encode_with_unified_runtime(
        &self,
        runtime: &MoonshineUnifiedRuntimeActor,
        features: super::frontend::MoonshineWaveformFeatures,
    ) -> Result<MoonshineEncoderOutput, MoonshineGgmlExecutorError> {
        runtime
            .run(Stage::Encoder, move |state| {
                let encode_result = state.encoder.encode_unified(&features);
                // Release cold scratch before allocating the first KV arena.
                // Once KV is resident, keep the admitted scheduler workspace
                // for fresh-step sessions instead of fragmenting the host heap.
                if matches!(state.prepared, Prepared::Cpu(..)) && state.decoder.warm_fresh_decoder()
                {
                    return encode_result;
                }
                let release_result = state.encoder.release_transient_compute_memory();
                match (encode_result, release_result) {
                    (Ok(output), Ok(())) => Ok(output),
                    (Err(error), _) => Err(error),
                    (Ok(_), Err(error)) => Err(error),
                }
            })
            .map_err(|error| Self::map_actor_error("unified-encoder", error))?
            .map_err(|error| MoonshineGgmlExecutorError::EncoderFailed {
                reason: error.to_string(),
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_unified_runtime(
        &self,
        runtime: &MoonshineUnifiedRuntimeActor,
        encoder_output: MoonshineEncoderOutput,
        phrase_bias: Option<crate::PhraseBiasConfig>,
        decoder_state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
        word_timestamps: bool,
        audio_duration_seconds: f32,
        control: Arc<crate::api::backend::TranscriptionControl>,
        decode_work_progress: Option<crate::api::backend::WorkProgressObserver>,
        unstable_decode_text: Option<crate::api::backend::UnstableDecodeTextObserver>,
    ) -> Result<super::decoder_graph::MoonshineDecodeOutput, MoonshineGgmlExecutorError> {
        runtime
            .run(Stage::Decoder, move |state| {
                state.decoder.activate_decoder_state(decoder_state)?;
                let decode_result = run_moonshine_decoder_short_form_with_runtime(
                    &mut state.decoder,
                    &state.prepared.tokenizer,
                    state.prepared.metadata,
                    &encoder_output,
                    phrase_bias.as_ref(),
                    word_timestamps,
                    audio_duration_seconds,
                    &control,
                    decode_work_progress.as_ref(),
                    unstable_decode_text.as_ref(),
                );
                let release_result = state.decoder.release_transient_compute_memory();
                match (decode_result, release_result) {
                    (Ok(output), Ok(())) => Ok(output),
                    (Err(error), _) => Err(error),
                    (Ok(_), Err(error)) => Err(error),
                }
            })
            .map_err(|error| Self::map_actor_error("unified-decoder", error))?
            .map_err(map_decoder_error)
    }
}

/// Decide whether the moonshine decode may go through the shared serve-batch
/// worker. Dynamic adapters force the direct decode path: the serve-batch
/// worker pools runtimes per pack and would need adapter-aware job routing;
/// Phase 0 keeps that surface untouched (adapter active => always bypass).
fn can_use_moonshine_serve_batch(
    skip_serve_batch: bool,
    adapter_active: bool,
    decoder_backend: GgmlCpuGraphBackend,
    decoder_uses_scheduler: bool,
    resolved_runtime: ResolvedFamilyRuntimeInput,
) -> bool {
    !skip_serve_batch
        && !adapter_active
        && matches!(
            decoder_backend,
            GgmlCpuGraphBackend::Gpu | GgmlCpuGraphBackend::Metal
        )
        && !decoder_uses_scheduler
        && resolved_runtime.output_plan() == GgmlDecodeOutputPlan::FullLogits
        // The worker owns a persistent decode graph. Without shared evidence,
        // the request is FreshGraph and must stay on the direct executor path.
        && resolved_runtime.reuse_mode() == GgmlDecodeReuseMode::ReusableGraph
}

/// Translate the immutable request output plan into the graph-facing mode.
/// Moonshine consumes the shared planner result; request logits consumers are
/// combined once at the request boundary rather than re-OR'd here.
fn moonshine_greedy_step_output_mode(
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

fn audio_duration_seconds(prepared_audio: &GgmlAsrPreparedAudioView) -> f32 {
    prepared_audio.samples_f32.len() as f32 / prepared_audio.sample_rate_hz.max(1) as f32
}

impl GgmlAsrViewExecutor for MoonshineGgmlExecutor {
    fn offline_batching(
        &self,
        _family: &crate::GgmlFamilyAdapterDescriptor,
        _weights: Option<&OfflineWeightKey>,
    ) -> OfflineBatching {
        OfflineBatching::CapacityKeyed
    }

    fn adapter_binding_strategy(
        &self,
    ) -> crate::models::ggml_family_adapter::GgmlAdapterBindingStrategy {
        crate::models::ggml_family_adapter::GgmlAdapterBindingStrategy::MoonshineLoraV1
    }

    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        MoonshineGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        MOONSHINE_EXECUTOR_ID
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
                super::capacity::plan_moonshine_decoder_state,
                super::capacity::MOONSHINE_DECODER_STATE_STREAMS,
            ),
        )
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        // Offline decode: batch worker allowed.
        self.execute_inner(request, false)
            .map_err(|error| moonshine_execute_error_to_ggml(self, error, request))
    }

    fn unload_idle_state(&self) {
        shutdown_moonshine_serve_batch_engines(&self.serve_batch_engines);
        self.encoder_runtimes.clear();
        self.decoder_runtimes.clear();
        self.unified_runtimes.clear();
        self.cpu_loads.invalidate(None, || self.cpu_models.clear());
        self.cpu_sessions.clear();
        self.lora_adapters.clear();
        self.runtime_cache_by_path.clear();
    }
}

impl MoonshineGgmlExecutor {
    /// Streaming decode bypasses the batch worker so live sessions stay on the
    /// direct greedy loop. The FINAL transcript remains byte-identical to `execute`.
    pub(crate) fn execute_streaming(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, true)
            .map_err(|error| moonshine_execute_error_to_ggml(self, error, request))
    }
}

fn moonshine_execute_error_to_ggml(
    executor: &MoonshineGgmlExecutor,
    error: MoonshineGgmlExecutorError,
    request: &GgmlAsrExecutionViewRequest,
) -> GgmlAsrExecutionError {
    match error {
        MoonshineGgmlExecutorError::ServeBatchUnavailable { reason, retryable } => {
            GgmlAsrExecutionError::ServeBatchUnavailable { reason, retryable }
        }
        error => GgmlAsrExecutionError::ExecutorFailed {
            executor_id: GgmlAsrViewExecutor::executor_id(executor),
            adapter_id: request.selected_family.adapter_id,
            reason: error.to_string(),
        },
    }
}

impl GgmlAsrStreamingExecutor for MoonshineGgmlExecutor {
    fn adapter_binding_strategy(
        &self,
    ) -> crate::models::ggml_family_adapter::GgmlAdapterBindingStrategy {
        crate::models::ggml_family_adapter::GgmlAdapterBindingStrategy::MoonshineLoraV1
    }

    fn executor_id(&self) -> &'static str {
        MOONSHINE_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            MOONSHINE_STREAMING_EXECUTOR_ID,
            MOONSHINE_GGML_ADAPTER_ID,
            "moonshine",
            request,
            STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT,
            MoonshineGgmlExecutor::execute_streaming,
        )
    }

    fn unload_idle_state(&self) {
        GgmlAsrViewExecutor::unload_idle_state(self);
    }
}

fn map_prepared_runtime_error(error: MoonshinePreparedRuntimeError) -> MoonshineGgmlExecutorError {
    MoonshineGgmlExecutorError::PreparedRuntimeFailed {
        reason: error.to_string(),
    }
}

fn map_frontend_error(error: MoonshineFrontendError) -> MoonshineGgmlExecutorError {
    MoonshineGgmlExecutorError::FrontendFailed {
        reason: error.to_string(),
    }
}

fn map_decoder_error(error: MoonshineDecoderGraphError) -> MoonshineGgmlExecutorError {
    MoonshineGgmlExecutorError::DecoderFailed {
        reason: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::graph_config::moonshine_graph_config_identity;
    use super::super::prepared_runtime::MoonshinePreparedRuntime;
    use super::super::tokenizer::MoonshineTokenizer;
    use super::super::weights::{
        MoonshineDecoderLayerWeights, MoonshineDecoderWeights, MoonshineEncoderLayerWeights,
        MoonshineEncoderWeights, MoonshineWeight,
    };
    use super::{
        DECODER_OWNER_GRAPH_CONFIG_PROBE, ExecutionLaneKey, MoonshineDecodeFeatureKey,
        MoonshineGgmlExecutor, can_use_moonshine_serve_batch, moonshine_greedy_step_output_mode,
        moonshine_unified_runtime_enabled,
    };
    use crate::device::execution_policy::ExecutionPlacement;
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, PhysicalResourceKey, ResolvedExecutionRoute,
        RouteDeviceKind,
    };
    use crate::ggml_runtime::{
        AutoGpuPolicy, GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlDecodeOutputContract,
        GgmlDecodeOutputPlan, GgmlDecodeReuseMode, GgufMetadataValue, GgufRuntimeSourcePreflight,
        RequestBackendPreference, ResolvedFamilyRuntimeInput, validate_ggml_runtime_source_path,
        write_gguf_file_v0,
    };
    use crate::models::device_greedy_token::DeviceGreedyStepOutputMode;
    use crate::models::seq2seq_decoder_state::{Seq2SeqDecoderState, Seq2SeqStateAxis};
    use crate::models::system_memory_owner::SystemMemoryOwner;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use tempfile::tempdir;

    fn fresh_runtime() -> ResolvedFamilyRuntimeInput {
        ResolvedFamilyRuntimeInput::resolve(
            Some(RequestBackendPreference::CpuOnly),
            AutoGpuPolicy::AllBackends,
        )
    }

    fn exact_preference(provider: ExecutionProvider) -> RequestBackendPreference {
        RequestBackendPreference::Exact(ResolvedExecutionRoute {
            provider,
            stable_id: format!("{provider:?}0"),
            registry_ordinal: 0,
            kind: RouteDeviceKind::Accelerated,
            addressability: DeviceAddressability::ExactlyAddressable {
                physical_key: PhysicalResourceKey::new("0000:02:00.0")
                    .expect("synthetic PCI key is valid"),
            },
        })
    }

    fn dummy_weight(name: &str) -> MoonshineWeight {
        MoonshineWeight {
            name: name.to_string(),
            dims: vec![1],
            values: vec![0.0],
        }
    }

    fn dummy_prepared_runtime() -> MoonshinePreparedRuntime {
        let mut tokenizer_values: BTreeMap<String, GgufMetadataValue> = BTreeMap::new();
        tokenizer_values.insert(
            "tokenizer.ggml.model".to_string(),
            GgufMetadataValue::String("llama".to_string()),
        );
        tokenizer_values.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufMetadataValue::StringArray(vec![
                "<pad>".to_string(),
                "<s>".to_string(),
                "</s>".to_string(),
            ]),
        );
        let tokenizer_metadata = crate::GgufMetadata::from_values_for_test(tokenizer_values);
        let tokenizer = MoonshineTokenizer::from_gguf_metadata(&tokenizer_metadata)
            .expect("dummy tokenizer metadata");
        let metadata = super::super::runtime_contract::MoonshineExecutionMetadata {
            vocab_size: 3,
            d_model: 1,
            encoder_layers: 0,
            decoder_layers: 0,
            n_heads: 1,
            head_dim: 1,
            rotary_dim: 0,
            encoder_ffn_dim: 1,
            decoder_ffn_dim: 1,
            decoder_max_context: 1,
            bos_token_id: 1,
            eos_token_id: 2,
            sample_rate_hz: 16_000,
            rope_theta: 10_000.0,
        };
        MoonshinePreparedRuntime {
            cpu_source: None,
            metadata,
            tokenizer,
            encoder_weights: MoonshineEncoderWeights {
                conv1_weight: dummy_weight("enc.conv1.weight"),
                conv2_weight: dummy_weight("enc.conv2.weight"),
                conv2_bias: dummy_weight("enc.conv2.bias"),
                conv3_weight: dummy_weight("enc.conv3.weight"),
                conv3_bias: dummy_weight("enc.conv3.bias"),
                groupnorm_weight: dummy_weight("enc.groupnorm.weight"),
                groupnorm_bias: dummy_weight("enc.groupnorm.bias"),
                out_norm: dummy_weight("enc.out_norm.weight"),
                layers: Vec::<MoonshineEncoderLayerWeights>::new(),
            },
            decoder_weights: MoonshineDecoderWeights {
                embedding: MoonshineWeight {
                    name: "dec.emb.weight".to_string(),
                    dims: vec![3, 1],
                    values: vec![0.0; 3],
                },
                out_norm: dummy_weight("dec.out_norm.weight"),
                layers: Vec::<MoonshineDecoderLayerWeights>::new(),
            },
        }
    }

    fn empty_runtime_source_preflight() -> (tempfile::TempDir, GgufRuntimeSourcePreflight) {
        let directory = tempdir().expect("temporary runtime directory");
        let path = directory.path().join("moonshine-empty.gguf");
        write_gguf_file_v0(&path, &BTreeMap::new(), &[]).expect("write empty GGUF");
        let source = validate_ggml_runtime_source_path(&path).expect("validate empty GGUF");
        let preflight =
            GgufRuntimeSourcePreflight::from_runtime_source(&source).expect("preflight empty GGUF");
        (directory, preflight)
    }

    #[test]
    fn shared_source_keeps_one_mapping_charged_until_last_owner_drops() {
        use crate::models::native_execution_services::{
            current_native_execution_memory_broker, install_native_execution_services,
            test_native_execution_services,
        };
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let broker = current_native_execution_memory_broker().unwrap();
        let (_dir, source) = empty_runtime_source_preflight();
        let first = super::cpu::load(&source).unwrap();
        let second = super::cpu::load(&source).unwrap();
        assert!(Arc::ptr_eq(
            &source.runtime_source.backing_mmap(),
            &first.preflight().runtime_source.backing_mmap()
        ));
        assert_eq!(broker.pack_weight_residency_live_count(), 1);
        drop(first);
        assert_eq!(broker.pack_weight_residency_live_count(), 1);
        drop(second);
        assert_eq!(broker.pack_weight_residency_live_count(), 0);
    }

    #[test]
    fn unified_gpu_owner_requires_exact_cuda_hip_or_vulkan_full_device_reusable_gpu_graphs() {
        let gpu = GgmlCpuGraphConfig {
            backend: GgmlCpuGraphBackend::Gpu,
            use_scheduler: false,
            ..GgmlCpuGraphConfig::conservative_default()
        };
        let cpu = GgmlCpuGraphConfig {
            backend: GgmlCpuGraphBackend::Cpu,
            ..gpu
        };
        let scheduled = GgmlCpuGraphConfig {
            use_scheduler: true,
            ..gpu
        };
        for provider in [
            ExecutionProvider::Cuda,
            ExecutionProvider::Hip,
            ExecutionProvider::Vulkan,
        ] {
            let preference = exact_preference(provider);
            assert!(moonshine_unified_runtime_enabled(
                gpu,
                gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                false,
                false,
            ));
            assert!(
                moonshine_unified_runtime_enabled(
                    gpu,
                    gpu,
                    Some(&preference),
                    Some(ExecutionPlacement::Hybrid),
                    false,
                    false,
                ),
                "Hybrid request with both neural graphs on GPU must share one owner"
            );
            assert!(!moonshine_unified_runtime_enabled(
                gpu,
                cpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                false,
                false,
            ));
            assert!(!moonshine_unified_runtime_enabled(
                gpu,
                scheduled,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                false,
                false,
            ));
            assert!(!moonshine_unified_runtime_enabled(
                gpu,
                gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                true,
                false,
            ));
            assert!(!moonshine_unified_runtime_enabled(
                gpu,
                gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                false,
                true,
            ));
        }
        for provider in [
            ExecutionProvider::Cpu,
            ExecutionProvider::Metal,
            ExecutionProvider::Accelerator,
            ExecutionProvider::Unknown,
        ] {
            let preference = exact_preference(provider);
            assert!(!moonshine_unified_runtime_enabled(
                gpu,
                gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                false,
                false,
            ));
        }
    }

    #[test]
    fn exact_cuda_and_vulkan_without_evidence_stay_gpu_full_logits_and_fresh() {
        for provider in [ExecutionProvider::Cuda, ExecutionProvider::Vulkan] {
            let resolved = ResolvedFamilyRuntimeInput::resolve(
                Some(exact_preference(provider)),
                AutoGpuPolicy::AllBackends,
            );
            assert_eq!(resolved.backend(), GgmlCpuGraphBackend::Gpu);
            assert_eq!(resolved.output_plan(), GgmlDecodeOutputPlan::FullLogits);
            assert_eq!(resolved.reuse_mode(), GgmlDecodeReuseMode::FreshGraph);
            assert_eq!(
                moonshine_greedy_step_output_mode(resolved, false),
                DeviceGreedyStepOutputMode::FullLogits,
                "provider={provider:?}"
            );
        }
    }

    #[test]
    fn hybrid_stage_lanes_bind_gpu_encoder_and_physical_cpu_decoder() {
        let candidate = ExecutionLaneKey::unscoped_for_backend(GgmlCpuGraphBackend::Gpu);
        let encoder = candidate.for_stage(GgmlCpuGraphBackend::Gpu, ExecutionPlacement::FullDevice);
        let decoder = candidate.for_stage(GgmlCpuGraphBackend::Cpu, ExecutionPlacement::CpuOnly);
        let cpu_encoder =
            candidate.for_stage(GgmlCpuGraphBackend::Cpu, ExecutionPlacement::CpuOnly);
        assert_eq!(encoder.provider(), candidate.provider());
        assert_eq!(decoder.provider(), ExecutionProvider::Cpu);
        assert_eq!(encoder.backend(), GgmlCpuGraphBackend::Gpu);
        assert_eq!(decoder.backend(), GgmlCpuGraphBackend::Cpu);
        assert_eq!(cpu_encoder.placement(), ExecutionPlacement::CpuOnly);
        assert_eq!(cpu_encoder.provider(), ExecutionProvider::Cpu);
        assert_ne!(encoder, decoder);
    }
    #[test]
    fn streaming_context_carries_candidate_lane_without_reresolution() {
        let candidate = ExecutionLaneKey::unscoped_for_backend(GgmlCpuGraphBackend::Gpu);
        let context = crate::RequestExecutionContext::uncancellable("lane test")
            .with_native_execution_lane(candidate.clone());
        assert_eq!(context.native_execution_lane(), Some(&candidate));
    }
    #[test]
    fn checkout_owner_consumes_captured_decoder_config_after_late_overrides() {
        let captured_config = crate::test_process_env::with_test_process_env(
            [(GgmlCpuGraphConfig::THREADS_ENV, None)],
            || {
                let _request_threads =
                    crate::models::graph_runtime_config::install_request_inference_threads_override(
                        Some(2),
                    );
                super::super::graph_config::moonshine_decoder_graph_config(
                    GgmlCpuGraphBackend::Cpu,
                    None,
                )
            },
        );
        let captured_identity = moonshine_graph_config_identity(captured_config);
        *DECODER_OWNER_GRAPH_CONFIG_PROBE
            .get_or_init(|| Mutex::new(None))
            .lock()
            .expect("decoder owner graph config probe lock") = None;

        let (_directory, preflight) = empty_runtime_source_preflight();
        let prepared = Arc::new(SystemMemoryOwner::without_allocation(
            dummy_prepared_runtime(),
        ));
        let decoder_state = Seq2SeqDecoderState {
            self_attention: Seq2SeqStateAxis {
                logical_positions: 1,
                resident_positions: 1,
                hard_position_cap: 1,
            },
            cross_attention: Seq2SeqStateAxis {
                logical_positions: 1,
                resident_positions: 1,
                hard_position_cap: 1,
            },
        };
        let lane = ExecutionLaneKey::unscoped_for_backend(GgmlCpuGraphBackend::Cpu);
        let feature_key = MoonshineDecodeFeatureKey {
            output_mode: DeviceGreedyStepOutputMode::FullLogits,
            adapter_active: false,
            phrase_bias_active: false,
            word_timestamps: false,
            streaming: true,
            serve_batch: false,
        };

        let _late_request_threads =
            crate::models::graph_runtime_config::install_request_inference_threads_override(Some(
                8,
            ));
        let result = crate::test_process_env::with_test_process_env(
            [(
                GgmlCpuGraphConfig::THREADS_ENV,
                Some(std::ffi::OsString::from("64")),
            )],
            || {
                MoonshineGgmlExecutor::default().checkout_decoder_runtime(
                    &preflight,
                    prepared,
                    None,
                    decoder_state,
                    fresh_runtime(),
                    captured_config,
                    lane,
                    DeviceGreedyStepOutputMode::FullLogits,
                    feature_key,
                )
            },
        );
        assert!(
            result.is_ok(),
            "synthetic owner runtime should build through checkout"
        );
        let observed_identity = DECODER_OWNER_GRAPH_CONFIG_PROBE
            .get_or_init(|| Mutex::new(None))
            .lock()
            .expect("decoder owner graph config probe lock")
            .take()
            .expect("decoder owner build reached config consumer");
        assert_eq!(observed_identity, captured_identity);
    }

    #[test]
    fn graph_config_key_isolates_effective_thread_topology() {
        let mut one =
            GgmlCpuGraphConfig::runtime_default_for_resolved_backend(GgmlCpuGraphBackend::Cpu);
        one.n_threads = Some(1);
        let mut four = one;
        four.n_threads = Some(4);
        assert_ne!(
            moonshine_graph_config_identity(one),
            moonshine_graph_config_identity(four)
        );
    }
    #[test]
    fn feature_bits_isolate_owner_cache_topology() {
        let base = MoonshineDecodeFeatureKey {
            output_mode: DeviceGreedyStepOutputMode::FullLogits,
            adapter_active: false,
            phrase_bias_active: false,
            word_timestamps: false,
            streaming: false,
            serve_batch: false,
        };
        let mut phrase = base;
        phrase.phrase_bias_active = true;
        let mut streaming = base;
        streaming.streaming = true;
        let mut batch = base;
        batch.serve_batch = true;
        assert!(base.permits_shared_cpu_owner());
        assert!(!streaming.permits_shared_cpu_owner());
        assert!(!batch.permits_shared_cpu_owner());
        assert!(
            !MoonshineDecodeFeatureKey {
                adapter_active: true,
                ..base
            }
            .permits_shared_cpu_owner()
        );
        assert_ne!(base, phrase);
        assert_ne!(base, streaming);
        assert_ne!(base, batch);
    }
    #[test]
    fn fresh_graph_plan_disables_serve_batch_even_on_direct_gpu_path() {
        // The shared worker owns a persistent graph, while an unproven request
        // is FreshGraph. Keep it on the direct path rather than silently
        // upgrading the topology.
        assert!(!can_use_moonshine_serve_batch(
            false,
            false,
            GgmlCpuGraphBackend::Gpu,
            false,
            fresh_runtime(),
        ));
    }

    #[test]
    fn active_adapter_forces_serve_batch_bypass() {
        // OADP Phase 0 contract: an active dynamic adapter ALWAYS bypasses the
        // shared serve-batch worker (its pooled runtimes are adapter-free),
        // even when every other condition would allow serve-batch.
        assert!(!can_use_moonshine_serve_batch(
            false,
            true,
            GgmlCpuGraphBackend::Gpu,
            false,
            fresh_runtime(),
        ));
    }

    #[test]
    fn serve_batch_bypass_for_streaming_scheduler_and_cpu() {
        // Streaming decode (skip flag), CPU-class backend, and scheduler use
        // each independently force the direct path.
        assert!(!can_use_moonshine_serve_batch(
            true,
            false,
            GgmlCpuGraphBackend::Gpu,
            false,
            fresh_runtime(),
        ));
        assert!(!can_use_moonshine_serve_batch(
            false,
            false,
            GgmlCpuGraphBackend::Cpu,
            false,
            fresh_runtime(),
        ));
        assert!(!can_use_moonshine_serve_batch(
            false,
            false,
            GgmlCpuGraphBackend::Gpu,
            true,
            fresh_runtime(),
        ));
    }

    #[test]
    fn resolved_cpu_decode_plan_uses_native_first_max_without_reuse() {
        let resolved = ResolvedFamilyRuntimeInput::resolve(
            Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        assert_eq!(
            resolved.output_contract(),
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits
        );
        assert_eq!(
            resolved.output_plan(),
            GgmlDecodeOutputPlan::NativeFirstMaxToken
        );
        assert_eq!(resolved.reuse_mode(), GgmlDecodeReuseMode::FreshGraph);
        assert_eq!(
            moonshine_greedy_step_output_mode(resolved, false),
            DeviceGreedyStepOutputMode::DeviceTop1
        );
        assert_eq!(
            moonshine_greedy_step_output_mode(resolved, true),
            DeviceGreedyStepOutputMode::FullLogits
        );
    }

    #[test]
    fn request_features_keep_moonshine_on_full_logits_through_shipped_combiner() {
        use crate::MOONSHINE_GGML_ADAPTER_ID;
        use crate::ggml_runtime::GgmlDecodeLogitsConsumers;
        use crate::models::device_greedy_token::decode_logits_consumers_for_request;

        for consumers in [
            decode_logits_consumers_for_request(MOONSHINE_GGML_ADAPTER_ID, true, false, false),
            decode_logits_consumers_for_request(MOONSHINE_GGML_ADAPTER_ID, false, true, false),
            decode_logits_consumers_for_request(MOONSHINE_GGML_ADAPTER_ID, false, false, true),
            GgmlDecodeLogitsConsumers::none().with_debug_logits(true),
        ] {
            let resolved = ResolvedFamilyRuntimeInput::resolve_with_output_contract_and_consumers(
                Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
                GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
                consumers,
            );
            assert_eq!(
                moonshine_greedy_step_output_mode(resolved, false),
                DeviceGreedyStepOutputMode::FullLogits
            );
        }
    }
}
