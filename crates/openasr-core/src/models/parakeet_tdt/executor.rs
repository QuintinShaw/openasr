//! parakeet-tdt transcription core: frontend -> encoder graph (with in-graph
//! joint encoder projection) -> TDT greedy control -> detokenize. Qualified
//! offline CPU sessions, accelerated routes and explicit selection traces use
//! persistent predictor/joint graphs. Other CPU requests keep the scalar head.

use std::fmt;
use std::sync::Arc;

use crate::api::backend::WordTimestamp;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufMetadata};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPool, AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    PinnedRuntimeActorCheckout,
};
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionViewRequest, GgmlAsrStreamingExecutor,
    GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT, build_seq2seq_streaming_session,
};
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SessionPool, SessionRequest, Stage,
};
use crate::models::native_execution_services::{ExecutionLaneKey, current_execution_lane_key};
use crate::models::parakeet_ctc::frontend::ParakeetFrontend;
use crate::models::parakeet_runtime_memory::{
    FastConformerMemoryTopology, FastConformerSystemMemoryPlan, checked_sum, element_bytes,
    named_tensor_quote_bytes, plan_fastconformer_system_memory, tokenizer_quote_bytes,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryOwner, SystemMemoryOwnerError,
};
use crate::{NativeAsrSession, PARAKEET_TDT_GGML_ADAPTER_ID};

use super::device_decoder_graph::planned_retained_system_memory_bytes as device_decoder_quote_bytes;
use super::encoder_graph::{ParakeetTdtEncoderGraph, ParakeetTdtMelFeatures};
use super::encoder_weights::{
    ParakeetTdtLstmLayerWeights, load_parakeet_tdt_encoder_weights,
    load_parakeet_tdt_joint_weights, load_parakeet_tdt_predictor_weights,
};
use super::graph_config::TdtHeadPlan;
use super::greedy::{
    ParakeetTdtJoint, tdt_greedy_decode_with_backend, tdt_greedy_decode_with_progress,
};
use super::predictor::ParakeetTdtPredictor;
use super::runtime_contract::{
    ParakeetTdtExecutionMetadata, parse_parakeet_tdt_execution_metadata,
};
use super::tokenizer::ParakeetTdtTokenizer;

type ParakeetTdtRuntimeCacheKey = (PackContentKey, ExecutionLaneKey, TdtHeadPlan);
type ParakeetTdtRuntimePool =
    AdmittedPinnedRuntimeActorCheckoutPool<ParakeetTdtRuntimeCacheKey, ParakeetTdtPreparedRuntime>;
type ParakeetTdtRuntimeActor =
    PinnedRuntimeActorCheckout<ParakeetTdtRuntimeCacheKey, ParakeetTdtPreparedRuntime>;

const PARAKEET_TDT_RUNTIME_MAX_IDLE_ENTRIES: usize = 4;
const PARAKEET_TDT_RUNTIME_MAX_INSTANCES_PER_KEY: usize = 4;
// A four-way split can leave the longest encoder on a quarter team even
// after its shorter peers finish. A pair also bounds resident graph scratch.
const CPU_SESSIONS: usize = 2;

const PARAKEET_TDT_STREAMING_EXECUTOR_ID: &str = "parakeet-tdt-ggml-redecode-streaming-executor-v1";

struct ParakeetTdtPreparedRuntime {
    graph: ParakeetTdtEncoderGraph,
    resources: TdtResources,
}

struct TdtResources {
    metadata: ParakeetTdtExecutionMetadata,
    tokenizer: ParakeetTdtTokenizer,
    decoder: ParakeetTdtDecoderRuntime,
}

enum ParakeetTdtDecoderRuntime {
    Host(Box<ParakeetTdtHostDecoderRuntime>),
    Device,
}

struct ParakeetTdtHostDecoderRuntime {
    predictor: ParakeetTdtPredictor,
    joint: ParakeetTdtJoint,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParakeetTdtTranscription {
    pub text: String,
    pub words: Vec<WordTimestamp>,
}

fn pool_limits(max_instances: usize) -> AdmittedPinnedRuntimeActorCheckoutPoolLimits {
    AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
        PARAKEET_TDT_RUNTIME_MAX_IDLE_ENTRIES,
        crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
        max_instances,
    )
}

fn new_parakeet_tdt_runtime_pool() -> Arc<ParakeetTdtRuntimePool> {
    Arc::new(AdmittedPinnedRuntimeActorCheckoutPool::new(
        "openasr-parakeet-tdt-runtime-owner",
        pool_limits(PARAKEET_TDT_RUNTIME_MAX_INSTANCES_PER_KEY),
    ))
}

fn checkout_parakeet_tdt_prepared_runtime(
    pool: &ParakeetTdtRuntimePool,
    preflight: &crate::GgufRuntimeSourcePreflight,
    resolved_backend: GgmlCpuGraphBackend,
) -> Result<ParakeetTdtRuntimeActor, String> {
    let config = crate::models::parakeet_tdt::graph_config::parakeet_tdt_encoder_graph_config(
        resolved_backend,
    );
    let backend = config.backend;
    let head = TdtHeadPlan::for_request(config)?;
    let key = (
        PackContentKey::for_runtime_source(&preflight.runtime_source),
        current_execution_lane_key(backend),
        head,
    );
    let preflight = preflight.clone();
    let pack_content_id = preflight.runtime_source.content_id().to_string();
    pool.checkout_or_try_build_with(
        key,
        move || {
            let reader = build_runtime_tensor_reader_from_preflight(&preflight)
                .map_err(|error| error.to_string())?;
            let metadata = parse_parakeet_tdt_execution_metadata(&preflight.metadata)
                .map_err(|error| error.to_string())?;
            let (quote, plan) = parakeet_tdt_runtime_system_memory_quote(
                &preflight.metadata,
                &preflight.tensor_index,
                metadata,
                &pack_content_id,
                head,
            )
            .map_err(|error| error.to_string())?;
            Ok((
                quote.retained_bytes,
                (preflight, reader, metadata, quote, plan, config, head),
            ))
        },
        |(preflight, reader, metadata, quote, plan, config, head)| {
            match SystemMemoryOwner::try_allocate_transaction(quote, || {
                let tokenizer = ParakeetTdtTokenizer::from_metadata(&preflight.metadata)?;
                let tokenizer_bytes = tokenizer.retained_system_memory_bytes()?;

                let encoder_weights = load_parakeet_tdt_encoder_weights(&reader, &metadata)
                    .map_err(|error| error.to_string())?;
                let encoder_weights_bytes = encoder_weights.retained_system_memory_bytes()?;
                let mut graph = ParakeetTdtEncoderGraph::new(
                    &encoder_weights,
                    metadata,
                    &preflight,
                    config,
                    head,
                )
                .map_err(|error| error.to_string())?;
                let graph_bytes = graph.retained_system_memory_bytes()?;
                drop(encoder_weights);

                let (decoder, predictor_bytes, joint_bytes) = if head == TdtHeadPlan::Host {
                    let predictor_weights = load_parakeet_tdt_predictor_weights(&reader, &metadata)
                        .map_err(|error| error.to_string())?;
                    let predictor_bytes = predictor_weights.retained_system_memory_bytes()?;
                    let predictor = ParakeetTdtPredictor::new(
                        predictor_weights,
                        metadata.pred_hidden,
                        metadata.vocab_size,
                    );
                    let joint_weights = load_parakeet_tdt_joint_weights(&reader, &metadata)
                        .map_err(|error| error.to_string())?;
                    let joint_bytes = joint_weights.retained_system_memory_bytes()?;
                    let joint = ParakeetTdtJoint::new(joint_weights, metadata.joint_hidden);
                    (
                        ParakeetTdtDecoderRuntime::Host(Box::new(ParakeetTdtHostDecoderRuntime {
                            predictor,
                            joint,
                        })),
                        predictor_bytes,
                        joint_bytes,
                    )
                } else {
                    if graph.device_decoder_mut().is_none() {
                        return Err(
                            "parakeet-tdt accelerated runtime is missing its device decoder"
                                .to_string(),
                        );
                    }
                    (ParakeetTdtDecoderRuntime::Device, 0, 0)
                };

                let retained = checked_sum(
                    [tokenizer_bytes, graph_bytes, predictor_bytes, joint_bytes],
                    "parakeet-tdt measured runtime retained bytes",
                )
                .map_err(|error| error.to_string())?;
                let measured_encoder_peak = checked_sum(
                    [tokenizer_bytes, encoder_weights_bytes, graph_bytes],
                    "parakeet-tdt measured encoder build peak",
                )
                .map_err(|error| error.to_string())?;
                let planned_encoder_peak = tokenizer_bytes
                    .checked_add(plan.build_peak_bytes)
                    .ok_or_else(|| "parakeet-tdt measured build peak overflowed".to_string())?;
                let runtime = ParakeetTdtPreparedRuntime {
                    graph,
                    resources: TdtResources {
                        metadata,
                        tokenizer,
                        decoder,
                    },
                };
                Ok(SystemMemoryAllocationOutcome::new(
                    runtime,
                    retained
                        .max(measured_encoder_peak)
                        .max(planned_encoder_peak),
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

fn encoder_memory_plan(
    tensor_index: &crate::GgufTensorIndex,
    metadata: ParakeetTdtExecutionMetadata,
) -> Result<FastConformerSystemMemoryPlan, SystemMemoryOwnerError> {
    plan_fastconformer_system_memory(
        tensor_index,
        FastConformerMemoryTopology {
            n_layers: metadata.n_layers,
            hidden_size: metadata.hidden_size,
            ffn_dim: metadata.ffn_dim,
            checkpoint_has_projection_biases: false,
            bound_tail_weight: "enc.proj.weight",
            retained_tail_bias: "enc.proj.bias",
        },
    )
}

fn host_decoder_quote(
    tensor_index: &crate::GgufTensorIndex,
    metadata: ParakeetTdtExecutionMetadata,
) -> Result<(u64, u64), SystemMemoryOwnerError> {
    let predictor = parakeet_tdt_predictor_quote_bytes(tensor_index, metadata.pred_layers)?;
    let joint = checked_sum(
        [
            named_tensor_quote_bytes(tensor_index, "joint.pred.weight", true)?,
            named_tensor_quote_bytes(tensor_index, "joint.pred.bias", true)?,
            named_tensor_quote_bytes(tensor_index, "joint.out.weight", true)?,
            named_tensor_quote_bytes(tensor_index, "joint.out.bias", true)?,
        ],
        "parakeet-tdt quoted joint bytes",
    )?;
    Ok((predictor, joint))
}

fn parakeet_tdt_runtime_system_memory_quote(
    gguf_metadata: &GgufMetadata,
    tensor_index: &crate::GgufTensorIndex,
    metadata: ParakeetTdtExecutionMetadata,
    pack_content_id: &str,
    head: TdtHeadPlan,
) -> Result<(SystemMemoryAllocationQuote, FastConformerSystemMemoryPlan), SystemMemoryOwnerError> {
    let tokenizer_bytes = tokenizer_quote_bytes(gguf_metadata, "parakeet-tdt")?;
    let plan = encoder_memory_plan(tensor_index, metadata)?;
    let (predictor_bytes, joint_bytes, device_decoder_bytes) = match head {
        TdtHeadPlan::Host => {
            let (predictor, joint) = host_decoder_quote(tensor_index, metadata)?;
            (predictor, joint, 0)
        }
        TdtHeadPlan::Graph { resident, .. } => {
            let device = device_decoder_quote_bytes(metadata, resident).map_err(|reason| {
                SystemMemoryOwnerError::capacity_failure(
                    "parakeet_tdt_device_decoder_quote",
                    reason,
                )
            })?;
            (0, 0, device)
        }
    };
    let retained_bytes = checked_sum(
        [
            tokenizer_bytes,
            plan.graph_retained_bytes,
            predictor_bytes,
            joint_bytes,
            device_decoder_bytes,
        ],
        "parakeet-tdt quoted runtime retained bytes",
    )?;
    let peak_bytes = tokenizer_bytes
        .checked_add(plan.build_peak_bytes)
        .ok_or_else(|| {
            SystemMemoryOwnerError::capacity_failure(
                "parakeet_tdt_runtime_quote",
                "parakeet-tdt quoted encoder build peak overflowed",
            )
        })?
        .max(retained_bytes);
    let quote = SystemMemoryAllocationQuote::new(
        format!("parakeet-tdt-prepared-runtime:{pack_content_id}"),
        peak_bytes,
        retained_bytes,
    )?;
    Ok((quote, plan))
}

fn parakeet_tdt_predictor_quote_bytes(
    tensor_index: &crate::GgufTensorIndex,
    pred_layers: usize,
) -> Result<u64, SystemMemoryOwnerError> {
    let mut values = vec![named_tensor_quote_bytes(
        tensor_index,
        "dec.embed.weight",
        true,
    )?];
    values.push(element_bytes::<ParakeetTdtLstmLayerWeights>(
        pred_layers,
        "parakeet-tdt predictor layer descriptors",
    )?);
    for layer in 0..pred_layers {
        for suffix in ["w_ih", "w_hh", "b_ih", "b_hh"] {
            values.push(named_tensor_quote_bytes(
                tensor_index,
                &format!("dec.lstm.{layer}.{suffix}"),
                true,
            )?);
        }
    }
    checked_sum(values, "parakeet-tdt quoted predictor bytes")
}

impl TdtResources {
    fn transcribe(
        &self,
        graph: &mut ParakeetTdtEncoderGraph,
        samples: &[f32],
        word_timestamps: bool,
        is_canceled: &dyn Fn() -> bool,
        decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    ) -> Result<ParakeetTdtTranscription, String> {
        let frontend = ParakeetFrontend::with_n_mels(self.metadata.n_mels);
        let features = frontend
            .features_from_samples(samples)
            .map_err(|e| e.to_string())?;
        let output = graph
            .encode(&ParakeetTdtMelFeatures {
                data: features.data,
                n_frames: features.n_frames,
                n_mels: features.n_mels,
            })
            .map_err(|e| e.to_string())?;
        if output.joint_hidden != self.metadata.joint_hidden {
            return Err(format!(
                "parakeet-tdt encoder emitted joint width {}, metadata declares {}",
                output.joint_hidden, self.metadata.joint_hidden
            ));
        }
        let emitted = match &self.decoder {
            ParakeetTdtDecoderRuntime::Host(host) => tdt_greedy_decode_with_progress(
                &output.features,
                output.frame_count,
                &self.metadata,
                &host.predictor,
                &host.joint,
                is_canceled,
                decode_work_progress,
            )?,
            ParakeetTdtDecoderRuntime::Device => {
                let decoder = graph.device_decoder_mut().ok_or_else(|| {
                    "parakeet-tdt accelerated runtime lost its device decoder".to_string()
                })?;
                tdt_greedy_decode_with_backend(
                    &output.features,
                    output.frame_count,
                    &self.metadata,
                    decoder,
                    is_canceled,
                    decode_work_progress,
                )?
            }
        };
        let token_ids: Vec<u32> = emitted.iter().map(|token| token.token_id).collect();
        let text = self.tokenizer.decode(&token_ids)?;
        let words = if word_timestamps {
            self.tokenizer.word_timestamps_from_emitted(
                &emitted,
                samples.len() as f32 / 16_000.0_f32,
                output.frame_count,
            )?
        } else {
            Vec::new()
        };
        Ok(ParakeetTdtTranscription { text, words })
    }
}

/// Transcribe 16 kHz mono f32 PCM through a cached prepared runtime keyed by
/// `(pack content id, backend)`. The content id
/// ([`PackContentKey::for_runtime_source`]) keeps an in-place pack
/// replacement at the same path from reusing a runtime built from the old
/// bytes.
fn transcribe_parakeet_tdt_pcm_cached(
    runtime_pool: &ParakeetTdtRuntimePool,
    samples: &[f32],
    preflight: &crate::GgufRuntimeSourcePreflight,
    word_timestamps: bool,
    backend: GgmlCpuGraphBackend,
    control: Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<crate::api::backend::WorkProgressObserver>,
) -> Result<ParakeetTdtTranscription, String> {
    let actor = checkout_parakeet_tdt_prepared_runtime(runtime_pool, preflight, backend)?;
    let samples = samples.to_vec();
    actor
        .call_mut_fallible(move |runtime| {
            runtime.resources.transcribe(
                &mut runtime.graph,
                &samples,
                word_timestamps,
                &|| control.is_canceled(),
                decode_work_progress.as_ref(),
            )
        })
        .map_err(|error| error.to_string())?
}

// The public Q4_K and Q8_0 packs have identical sizes and tensor types.
// Only the two qualified v3 artifacts may use the offline CPU sessions.
fn qualified_cpu_pack(content_id: &str) -> bool {
    matches!(
        content_id,
        "sha256:fde514b45dbeabd17b24bd3cdcba8b65b4bbc1be4b04efe085cb43d7eebe32a9"
            | "sha256:4416134e5f4d42690ecfe6b2be8c30fcb3186eb5491434195355a1597f497454"
    )
}

type CpuModel = LoadedModel<CpuWeights>;
type CpuSessionKey = (PackContentKey, crate::StrongFileIdentity, ExecutionLaneKey);

struct CpuWeights {
    resources: TdtResources,
    // Keep the mapping charged even when the last session is retired.
    _residency: PackWeightResidencyHandle,
}
struct CpuSession {
    graph: ParakeetTdtEncoderGraph,
    model: PreparedRuntimeHandle<CpuModel>,
}

fn retain_cpu_weight_residency(
    preflight: &crate::GgufRuntimeSourcePreflight,
) -> Result<PackWeightResidencyHandle, String> {
    use crate::device::execution_memory::{
        DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
    };
    use crate::models::native_execution_services::{
        current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    };
    use crate::models::system_memory_owner::reserve_host_activation;
    let capacity_error = |reason: &str| {
        SystemMemoryOwnerError::capacity_failure("parakeet_tdt_weight_residency", reason)
            .to_string()
    };
    let broker = current_native_execution_memory_broker()
        .ok_or_else(|| capacity_error("no injected memory broker"))?;
    let snapshot = DeviceMemorySnapshot {
        free_bytes: crate::host::host_available_memory_bytes()
            .ok_or_else(|| capacity_error("host available-memory observation unavailable"))?,
        total_bytes: crate::host::host_total_memory_bytes()
            .ok_or_else(|| capacity_error("host total-memory observation unavailable"))?,
        confidence: MemoryObservationConfidence::DeviceSnapshot,
    };
    let mapping = preflight.runtime_source.backing_mmap();
    let cohort = current_memory_reservation_cohort_id();
    let (residency, _) = reserve_host_activation(snapshot, |snapshot| {
        broker.acquire_open_pack_weight_residency(
            MemoryDomainKey::SystemMemory,
            Arc::clone(&mapping),
            snapshot,
            cohort,
        )
    })?;
    Ok(residency)
}

impl HostNeutralPreparedRuntime for CpuModel {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        content_id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let capacity =
            |reason: String| SystemMemoryOwnerError::capacity_failure("parakeet_tdt_model", reason);
        let retained = checked_sum(
            [
                Self::binding_bytes(context.metadata, context.tensor_index, content_id)
                    .map_err(capacity)?,
                tokenizer_quote_bytes(context.metadata, "parakeet-tdt")?,
            ],
            "parakeet-tdt CPU model",
        )?;
        SystemMemoryAllocationQuote::new(
            format!("parakeet-tdt-cpu-model:{content_id}"),
            retained,
            retained,
        )
    }
}

impl SystemMemoryMaterialization for CpuModel {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let preflight = &self.preflight;
        checked_sum(
            [
                Self::binding_bytes(
                    &preflight.metadata,
                    &preflight.tensor_index,
                    preflight.runtime_source.content_id(),
                )?,
                self.resources.tokenizer.retained_system_memory_bytes()?,
            ],
            "parakeet-tdt measured CPU model",
        )
        .map_err(|error| error.to_string())
    }
}

impl ParakeetTdtGgmlExecutor {
    fn transcribe_cpu(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<ParakeetTdtTranscription, String> {
        let demand = CpuSessionDemand::preparing();
        let preflight = request.runtime_source_preflight();
        let source = &preflight.runtime_source;
        let backend = GgmlCpuGraphBackend::Cpu;
        let model = self.models.get_or_try_insert_with(
            source,
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: &preflight.metadata,
                tensor_index: &preflight.tensor_index,
                backend,
            },
            || {
                let residency = retain_cpu_weight_residency(preflight)?;
                let metadata = parse_parakeet_tdt_execution_metadata(&preflight.metadata)
                    .map_err(|error| error.to_string())?;
                let tokenizer = ParakeetTdtTokenizer::from_metadata(&preflight.metadata)?;
                Ok(LoadedModel {
                    preflight: preflight.clone(),
                    weights: CpuWeights {
                        resources: TdtResources {
                            metadata,
                            tokenizer,
                            decoder: ParakeetTdtDecoderRuntime::Device,
                        },
                        _residency: residency,
                    },
                })
            },
            || "parakeet-tdt CPU model cache poisoned".to_string(),
            |error| error.to_string(),
        )?;
        let config = super::graph_config::parakeet_tdt_encoder_graph_config(backend);
        let metadata = model.resources.metadata;
        let control = Arc::clone(&request.execution_context.control);
        let content_id = source.content_id();
        let session = self.sessions.checkout_session(
            (
                PackContentKey::for_runtime_source(source),
                source.strong_file_identity(),
                current_execution_lane_key(backend),
            ),
            SessionRequest {
                content_id,
                control: &control,
                cpu: Some([config; 2]),
                max_sessions: CPU_SESSIONS,
            },
            || {
                let plan = encoder_memory_plan(&preflight.tensor_index, metadata)
                    .map_err(|error| error.to_string())?;
                let decoder = device_decoder_quote_bytes(metadata, false)?;
                let total = |bytes| {
                    checked_sum([bytes, decoder], "parakeet-tdt CPU graphs")
                        .map_err(|error| error.to_string())
                };
                SystemMemoryAllocationQuote::new(
                    format!("parakeet-tdt-cpu-session:{content_id}"),
                    total(plan.build_peak_bytes)?,
                    total(plan.graph_retained_bytes)?,
                )
                .map_err(|error| error.to_string())
            },
            move || {
                // Use the cached mapping, not a fresh mapping of the same file.
                let reader = build_runtime_tensor_reader_from_preflight(&model.preflight)
                    .map_err(|error| error.to_string())?;
                let weights = load_parakeet_tdt_encoder_weights(&reader, &metadata)
                    .map_err(|error| error.to_string())?;
                let graph = ParakeetTdtEncoderGraph::new(
                    &weights,
                    metadata,
                    &model.preflight,
                    config,
                    TdtHeadPlan::Graph {
                        resident: false,
                        trace: false,
                    },
                )
                .map_err(|error| error.to_string())?;
                Ok(CpuSession { graph, model })
            },
            |session| session.graph.retained_system_memory_bytes(),
            |error| error.to_string(),
        )?;
        drop(demand);
        let samples = request.prepared_audio.samples_f32.to_vec();
        let word_timestamps = request.request_options.word_timestamps;
        let progress = request
            .execution_context
            .decode_work_progress_observer()
            .cloned();
        session
            .run(Stage::Encoder, move |session| {
                session.model.resources.transcribe(
                    &mut session.graph,
                    &samples,
                    word_timestamps,
                    &|| control.is_canceled(),
                    progress.as_ref(),
                )
            })
            .map_err(|error| error.to_string())?
    }
}

/// Dedicated GgmlAsrViewExecutor for parakeet-tdt (DedicatedRuntimeExecutorV1).
#[derive(Clone)]
pub(crate) struct ParakeetTdtGgmlExecutor {
    runtime_pool: Arc<ParakeetTdtRuntimePool>,
    models: Arc<PreparedRuntimeCache<CpuModel>>,
    sessions: Arc<SessionPool<CpuSessionKey, CpuSession>>,
}

impl fmt::Debug for ParakeetTdtGgmlExecutor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ParakeetTdtGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for ParakeetTdtGgmlExecutor {
    fn default() -> Self {
        Self {
            runtime_pool: new_parakeet_tdt_runtime_pool(),
            models: Arc::default(),
            sessions: Arc::new(SessionPool::new(
                "openasr-parakeet-tdt-cpu-session",
                pool_limits(CPU_SESSIONS),
            )),
        }
    }
}

impl ParakeetTdtGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.sessions
            .evict_where(|(key, _, _)| key.pack_content_id == pack_content_id);
        self.models.evict_content_id(pack_content_id);
        self.runtime_pool
            .evict_where(|(key, _lane, _head)| key.pack_content_id == pack_content_id);
    }
}

impl GgmlAsrViewExecutor for ParakeetTdtGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        ParakeetTdtGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        crate::arch::PARAKEET_TDT_EXECUTOR_COMPONENT_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        // The TDT greedy loop does not apply vocab-logit boosts yet (the
        // xasr transducer precedent); keep the capability honest.
        false
    }

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<
        crate::models::ggml_asr_executor::GgmlAsrExecutionResult,
        crate::models::ggml_asr_executor::GgmlAsrExecutionError,
    > {
        self.execute(request, true)
    }

    fn unload_idle_state(&self) {
        self.sessions.clear();
        self.models.clear();
        self.runtime_pool.clear();
    }
}

impl ParakeetTdtGgmlExecutor {
    fn execute(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        offline: bool,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrExecutionResult, GgmlAsrExecutionError>
    {
        use crate::api::backend::Transcription;
        use crate::models::ggml_asr_executor::GgmlAsrExecutionResult;
        let fail = |reason: String| GgmlAsrExecutionError::ExecutorFailed {
            executor_id: crate::arch::PARAKEET_TDT_EXECUTOR_COMPONENT_ID,
            adapter_id: request.selected_family.adapter_id,
            reason,
        };
        // Fail-closed: consume the already-admitted Gate-0 proof, then run the
        // cached prepared-runtime path against that same open source -- never
        // reopen or reparse a path inside the executor.
        let preflight = request.runtime_source_preflight();
        let output = if offline
            && request.resolved_runtime.backend() == GgmlCpuGraphBackend::Cpu
            && !request.request_options.serve_batch.enabled()
            && request.request_options.adapter_path.is_none()
            && !crate::models::native_execution_services::selection_evidence_requested()
            && crate::ggml_runtime::GgmlCpuGraphConfig::resolve_runtime_scheduler_usage()
            && qualified_cpu_pack(preflight.runtime_source.content_id())
        {
            self.transcribe_cpu(request)
        } else {
            transcribe_parakeet_tdt_pcm_cached(
                &self.runtime_pool,
                &request.prepared_audio.samples_f32,
                preflight,
                request.request_options.word_timestamps,
                request.resolved_runtime.backend(),
                Arc::clone(&request.execution_context.control),
                request
                    .execution_context
                    .decode_work_progress_observer()
                    .cloned(),
            )
        }
        .map_err(fail)?;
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

impl GgmlAsrStreamingExecutor for ParakeetTdtGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        PARAKEET_TDT_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        // Both partials and FINAL stay on the original streaming re-decode
        // path. The pooled CPU graph head is qualified for offline use only.
        build_seq2seq_streaming_session(
            self.clone(),
            PARAKEET_TDT_STREAMING_EXECUTOR_ID,
            PARAKEET_TDT_GGML_ADAPTER_ID,
            "parakeet-tdt",
            request,
            STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT,
            |executor, request| executor.execute(request, false),
        )
    }

    fn unload_idle_state(&self) {
        GgmlAsrViewExecutor::unload_idle_state(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source;
    use std::path::Path;

    #[test]
    fn qualified_cpu_packs_match_public_tdt_v3_catalog() {
        let catalog: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../model-registry/catalog.public.json"
        )))
        .unwrap();
        let model = catalog["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == "parakeet-tdt-0.6b-v3")
            .unwrap();
        let quants = model["quants"].as_array().unwrap();
        for (quant, expected) in [("fp16", true), ("q8_0", true), ("q4_k", false)] {
            let entry = quants.iter().find(|q| q["quant"] == quant).unwrap();
            let sha = entry["sha256"].as_str().unwrap();
            assert_eq!(
                qualified_cpu_pack(&format!("sha256:{sha}")),
                expected,
                "{quant}"
            );
            assert!(!qualified_cpu_pack(sha));
        }
        assert!(!qualified_cpu_pack(&format!("sha256:{}", "0".repeat(64))));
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

    /// The exit-signal gate: parakeet-tdt-0.6b-v3 transcribes the bundled JFK
    /// clip coherently, with native word timestamps in order. Skipped when
    /// the pack is absent (tmp/ is host-local).
    #[test]
    fn parakeet_tdt_transcribes_jfk_clip_when_pack_present() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let pack = root
            .join("tmp/models/parakeet-tdt-0.6b-v3-source/openasr/parakeet-tdt-0.6b-v3-fp16.oasr");
        let clip = root.join("fixtures/jfk.wav");
        if !pack.exists() || !clip.exists() {
            eprintln!("skipping: parakeet-tdt pack or jfk clip absent");
            return;
        }
        let samples = read_wav_mono_16k(&clip).expect("wav");
        let runtime_source =
            crate::validate_ggml_runtime_source_path(&pack).expect("validate runtime source");
        let preflight = load_runtime_source_metadata_and_tensor_index_from_source(&runtime_source)
            .expect("preflight");
        let output = transcribe_parakeet_tdt_pcm_cached(
            &new_parakeet_tdt_runtime_pool(),
            &samples,
            &preflight,
            true,
            GgmlCpuGraphBackend::Cpu,
            Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
        )
        .expect("transcribe");
        eprintln!("parakeet-tdt hypothesis: {:?}", output.text);
        eprintln!("parakeet-tdt words: {:?}", output.words);
        let lowered = output.text.to_lowercase();
        assert!(
            lowered.contains("ask not what your country can do for you"),
            "unexpected transcript: {:?}",
            output.text
        );
        assert!(!output.words.is_empty(), "native word timestamps expected");
        for pair in output.words.windows(2) {
            assert!(
                pair[0].start <= pair[1].start,
                "word starts must be monotonic: {:?}",
                output.words
            );
        }
    }

    /// Product-level acceptance for the predictor/joint migration: CPU keeps
    /// the scalar oracle while explicit Metal uses the device LSTM and joint
    /// graphs. The transcript must remain exact and every observed graph node
    /// in the accelerated route must execute on Metal.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "host-local: needs OPENASR_PARAKEET_TDT_PACK and Metal"]
    fn explicit_metal_predictor_joint_matches_cpu_transcript_and_uses_only_metal() {
        let Some(pack) =
            std::env::var_os("OPENASR_PARAKEET_TDT_PACK").map(std::path::PathBuf::from)
        else {
            eprintln!("skipping: OPENASR_PARAKEET_TDT_PACK is not set");
            return;
        };
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let clip = root.join("fixtures/jfk.wav");
        let samples = read_wav_mono_16k(&clip).expect("wav");
        let verified = crate::PackVerifier
            .verify_candidate(crate::PackCandidate::new(pack))
            .expect("verified Parakeet TDT pack");
        let _activation_pack =
            crate::models::native_execution_services::install_candidate_activation_pack(
                verified.clone(),
            );
        let transcribe = |backend| {
            transcribe_parakeet_tdt_pcm_cached(
                &new_parakeet_tdt_runtime_pool(),
                &samples,
                verified.preflight(),
                true,
                backend,
                Arc::new(crate::api::backend::TranscriptionControl::new()),
                None,
            )
            .expect("transcribe")
        };
        let cpu = transcribe(GgmlCpuGraphBackend::Cpu);
        let placement = crate::GgmlExecutionTelemetryCollector::new();
        let _placement_guard = placement.install();
        let services = crate::models::native_execution_services::test_native_execution_services();
        let candidate = crate::device::execution_policy::ExecutionCandidate {
            device: crate::device::execution_policy::ExecutionDeviceSnapshot {
                route: crate::device::execution_route::ResolvedExecutionRoute {
                    provider: crate::device::execution_route::ExecutionProvider::Metal,
                    stable_id: "MTL0".to_string(),
                    registry_ordinal: 0,
                    kind: crate::device::execution_route::RouteDeviceKind::Accelerated,
                    addressability:
                        crate::device::execution_route::DeviceAddressability::NotExactlyAddressable {
                            reason: "Metal uses the system default device",
                        },
                },
                ggml_kind: crate::ggml_runtime::GgmlBackendKind::Gpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: crate::device::execution_policy::ExecutionPlacement::FullDevice,
        };
        let attempt = crate::models::native_execution_services::run_execution_candidate_attempt(
            services.as_ref(),
            &candidate,
            || Ok::<_, String>(transcribe(GgmlCpuGraphBackend::Metal)),
        );
        assert!(
            attempt.candidate_failure.is_none(),
            "explicit Metal attempt failed placement: {:?}",
            attempt.candidate_failure
        );
        let metal = attempt.result.expect("Metal candidate operation");
        let observed = placement.snapshot();
        assert_eq!(metal.text, cpu.text);
        assert_eq!(metal.words.len(), cpu.words.len());
        let mut max_confidence_drift = 0.0_f32;
        for (metal_word, cpu_word) in metal.words.iter().zip(&cpu.words) {
            assert_eq!(metal_word.word, cpu_word.word);
            assert_eq!(metal_word.start, cpu_word.start);
            assert_eq!(metal_word.end, cpu_word.end);
            match (metal_word.confidence, cpu_word.confidence) {
                (Some(metal), Some(cpu)) => {
                    max_confidence_drift = max_confidence_drift.max((metal - cpu).abs());
                }
                (None, None) => {}
                pair => panic!("CPU/Metal confidence presence drifted: {pair:?}"),
            }
        }
        assert!(
            max_confidence_drift <= 0.01,
            "CPU/Metal confidence drift {max_confidence_drift} exceeded 0.01"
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
            "explicit Metal Parakeet-TDT observed non-Metal compute: {:?}",
            observed.observed_compute_nodes_by_backend
        );
        drop(_placement_guard);

        // Matching token IDs alone does not prove the independent TDT
        // duration head. Check the native word boundaries on both trace
        // routes against the uninstrumented scalar CPU result.
        let cpu_candidate = crate::device::execution_policy::ExecutionCandidate {
            device: crate::device::execution_policy::ExecutionDeviceSnapshot {
                route: crate::device::execution_route::ResolvedExecutionRoute::cpu(),
                ggml_kind: crate::ggml_runtime::GgmlBackendKind::Cpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: crate::device::execution_policy::ExecutionPlacement::CpuOnly,
        };
        let traced = |backend, route: &crate::device::execution_policy::ExecutionCandidate| {
            let receipt = crate::NativeExecutionReceiptCollector::new();
            receipt.enable_full_graph_trace();
            let _guard =
                crate::models::native_execution_services::install_execution_receipt_collector(
                    Some(receipt.clone()),
                );
            let attempt = crate::models::native_execution_services::run_execution_candidate_attempt(
                services.as_ref(),
                route,
                || Ok::<_, String>(transcribe(backend)),
            );
            assert!(
                attempt.candidate_failure.is_none(),
                "{:?}",
                attempt.candidate_failure
            );
            let result = attempt.result.expect("traced operation");
            assert_eq!(result.text, cpu.text);
            assert!(!result.words.is_empty());
            assert_eq!(result.words.len(), cpu.words.len());
            for (actual, expected) in result.words.iter().zip(&cpu.words) {
                assert_eq!(actual.word, expected.word);
                assert_eq!((actual.start, actual.end), (expected.start, expected.end));
            }
            let snapshot = receipt.snapshot();
            assert!(!snapshot.trace.invalid_binding && !snapshot.trace.overflowed);
            assert!(!snapshot.token_steps.is_empty());
            eprintln!(
                "{backend:?} trace matched {} word spans and recorded {} selections",
                result.words.len(),
                snapshot.token_steps.len()
            );
            snapshot
                .token_steps
                .into_iter()
                .map(|step| step.token_id)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            traced(GgmlCpuGraphBackend::Cpu, &cpu_candidate),
            traced(GgmlCpuGraphBackend::Metal, &candidate)
        );
    }
}
