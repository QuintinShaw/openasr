//! S2T offline and snapshot streaming execution over admitted packs.

use std::sync::Arc;

use thiserror::Error;

use crate::NativeAsrSession;
use crate::api::backend::Transcription;
use crate::arch::block_stack::{OpenAsrBlockKind, OpenAsrOrchestrationShape};
use crate::arch::shape_orchestrator::{
    LayerCountResolver, OpenAsrStageRole, StageBuildPlan, validate_stage_against_descriptor,
};
use crate::arch::{
    OpenAsrArchitectureRegistry, OpenAsrBlockStackStrategy, S2T_EXECUTOR_COMPONENT_ID,
    S2T_GGML_ADAPTER_ID, S2T_GGML_ARCHITECTURE_ID,
};
use crate::capacity::topology::{
    DecoderStateDemandScope, DecoderStatePlan, DecoderStateTopology, InvocationEnvelope,
    InvocationShapeInput, PositionBoundProof, StateBytes, StateDemand, StateKind, TopologyError,
    causal_prefix_positions_with_context_cap,
};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlLoadedTensor, GgufMetadata, GgufRuntimeSourcePreflight,
    GgufTensorMetadata,
};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPoolLimits, PinnedRuntimeActorError,
};
use crate::models::ggml_asr_executor::{
    GgmlAsrDecoderStateContract, GgmlAsrDecoderStatePlanningError,
    GgmlAsrDecoderStatePlanningInput, GgmlAsrDecoderStateStreamContract, GgmlAsrExecutionError,
    GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest, GgmlAsrStreamingExecutor,
    GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor, OfflineBatching, OfflineWeightKey,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT, StreamingPartialTuning,
    build_seq2seq_streaming_session,
};
use crate::models::native_execution_services::session::pool::{SessionCheckout, SessionPool};
use crate::models::native_execution_services::{ExecutionLaneKey, current_execution_lane_key};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::runtime_contract::required_u64_scalar;
use crate::models::runtime_memory::tokenizer_btree_quote_bytes;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::seq2seq_decoder_state::{
    Seq2SeqDecoderState, Seq2SeqDecoderStateError, Seq2SeqResidentCapacity, Seq2SeqStateIds,
};
use crate::models::seq2seq_greedy_decode::{Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryCapacity, SystemMemoryOwner,
};

use super::decoder_graph::{S2tDecoderError, S2tDecoderGraphRuntime};
use super::decoder_weights::load_s2t_decoder_weights;
use super::encoder_graph::{S2tEncoderGraphRuntime, S2tEncoderOutput};
use super::encoder_weights::load_s2t_encoder_weights;
use super::frontend::{S2tFbankFeatures, S2tFrontend, S2tFrontendError};
use super::runtime_contract::{
    S2T_DECODER_N_LAYERS_KEY, S2T_ENCODER_N_LAYERS_KEY, S2T_FRAME_LENGTH_MS, S2T_SAMPLE_RATE_HZ,
    S2tExecutionMetadata, S2tRuntimeContractError, parse_s2t_execution_metadata,
};
use super::tokenizer::S2tTokenizer;

#[path = "cpu_session.rs"]
mod cpu_session;
use crate::models::native_execution_services::session::{
    SealedModelCacheError, is_sealed_store_source,
};
use cpu_session::CpuSessions;

const FAMILY: &str = "s2t";
pub(crate) const S2T_STREAMING_EXECUTOR_ID: &str = "s2t-ggml-snapshot-streaming-executor-v1";
const MINIMUM_ENCODABLE_SAMPLES: usize =
    (S2T_SAMPLE_RATE_HZ * S2T_FRAME_LENGTH_MS / 1_000) as usize;
const S2T_STREAMING_TUNING: StreamingPartialTuning = STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT
    .with_minimum_encodable_samples(MINIMUM_ENCODABLE_SAMPLES);
const STATE_IDS: Seq2SeqStateIds = Seq2SeqStateIds {
    self_attention: "s2t.decoder.self_kv",
    cross_attention: "s2t.decoder.cross_kv",
};
const STATE_STREAMS: &[GgmlAsrDecoderStateStreamContract] = &[
    GgmlAsrDecoderStateStreamContract::new(STATE_IDS.self_attention, StateKind::SelfAttentionKv),
    GgmlAsrDecoderStateStreamContract::new(STATE_IDS.cross_attention, StateKind::CrossAttentionKv),
];

type RuntimeKey = (
    PackContentKey,
    ExecutionLaneKey,
    Seq2SeqResidentCapacity,
    Option<crate::StrongFileIdentity>,
);
type RuntimePool = SessionPool<RuntimeKey, S2tPreparedRuntime>;
type RuntimeCheckout = SessionCheckout<RuntimeKey, S2tPreparedRuntime>;

#[derive(Debug, Error)]
enum S2tExecutorError {
    #[error("s2t executor requires adapter '{S2T_GGML_ADAPTER_ID}', got '{0}'")]
    Adapter(&'static str),
    #[error(
        "s2t requires mono audio at {S2T_SAMPLE_RATE_HZ} Hz; got {channels} channels at {sample_rate_hz} Hz"
    )]
    AudioFormat { channels: u16, sample_rate_hz: u32 },
    #[error(transparent)]
    Metadata(#[from] S2tRuntimeContractError),
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error(transparent)]
    State(#[from] Seq2SeqDecoderStateError),
    #[error(transparent)]
    Frontend(#[from] S2tFrontendError),
    #[error("s2t frontend features do not match the planned encoder input shape")]
    FeatureShape,
    #[error("s2t encoder output does not match the planned decoder input shape")]
    EncoderShape,
    #[error("s2t runtime preparation failed: {0}")]
    Prepare(String),
    #[error("s2t encoder failed: {0}")]
    Encoder(String),
    #[error(transparent)]
    Decoder(#[from] S2tDecoderError),
    #[error(transparent)]
    Actor(#[from] PinnedRuntimeActorError),
    #[error(transparent)]
    Canceled(Seq2SeqGreedyDecodeError),
}

impl S2tExecutorError {
    fn canceled_if(condition: bool) -> Result<(), Self> {
        if condition {
            Err(Self::Canceled(Seq2SeqGreedyDecodeError::Canceled))
        } else {
            Ok(())
        }
    }

    fn into_execution_error(
        self,
        executor_id: &'static str,
        adapter_id: &'static str,
    ) -> GgmlAsrExecutionError {
        GgmlAsrExecutionError::ExecutorFailed {
            executor_id,
            adapter_id,
            reason: self.to_string(),
        }
    }
}

/// Mirror the frontend's snip-edges frame count, then the two same-padded
/// stride-2 convolutions. The same count is used for admission and execution.
fn frame_counts(
    metadata: S2tExecutionMetadata,
    samples: usize,
    sample_rate_hz: u32,
) -> Result<(usize, usize), TopologyError> {
    if sample_rate_hz != metadata.sample_rate_hz {
        return Err(TopologyError::UnsupportedSampleRate {
            expected_hz: metadata.sample_rate_hz,
            actual_hz: sample_rate_hz,
        });
    }
    let sample_count = |ms| {
        usize::try_from(u64::from(sample_rate_hz) * u64::from(ms) / 1_000)
            .ok()
            .filter(|&count| count != 0)
            .ok_or(TopologyError::Unavailable {
                reason: "s2t frontend frame geometry is invalid".to_string(),
            })
    };
    let frame_length = sample_count(metadata.frame_length_ms)?;
    let frame_shift = sample_count(metadata.frame_shift_ms)?;
    let tail = samples
        .checked_sub(frame_length)
        .ok_or_else(|| TopologyError::Unavailable {
            reason: format!(
                "s2t requires at least {frame_length} samples for a fbank frame, got {samples}"
            ),
        })?;
    let features = tail / frame_shift + 1;
    let encoded = features.div_ceil(4);
    if encoded > metadata.max_source_positions {
        return Err(TopologyError::Unavailable {
            reason: format!(
                "s2t encoder requires {encoded} positions, but the pack permits {}",
                metadata.max_source_positions
            ),
        });
    }
    Ok((features, encoded))
}

fn kv_bytes(
    metadata: S2tExecutionMetadata,
    positions: usize,
    bytes_per_value: usize,
) -> Result<StateBytes, TopologyError> {
    let resident = metadata
        .decoder_n_layers
        .checked_mul(2)
        .and_then(|count| count.checked_mul(metadata.d_model))
        .and_then(|count| count.checked_mul(positions))
        .and_then(|count| count.checked_mul(bytes_per_value))
        .and_then(|count| u64::try_from(count).ok())
        .ok_or(TopologyError::ArithmeticOverflow {
            operation: "s2t resident KV bytes",
        })?;
    Ok(StateBytes { host: 0, resident })
}

struct S2tDecoderTopology(S2tExecutionMetadata);

impl DecoderStateTopology for S2tDecoderTopology {
    fn demands(
        &self,
        scope: DecoderStateDemandScope<InvocationShapeInput, InvocationEnvelope>,
    ) -> Result<Vec<StateDemand>, TopologyError> {
        let invocation = match scope {
            DecoderStateDemandScope::ExactInvocation(invocation) => invocation,
            DecoderStateDemandScope::StableEnvelope(envelope) => envelope.maximum_invocation(),
        };
        if invocation.sequences().get() != 1 {
            return Err(TopologyError::Unavailable {
                reason: "s2t decoder state is single-sequence".to_string(),
            });
        }
        let metadata = self.0;
        let (_, cross_positions) = frame_counts(
            metadata,
            invocation.samples(),
            invocation.sample_rate_hz().get(),
        )?;
        let position_start = (metadata.pad_token_id as usize).checked_add(1).ok_or(
            TopologyError::ArithmeticOverflow {
                operation: "s2t initial decoder position",
            },
        )?;
        let self_cap = metadata
            .decoder_pe_rows
            .saturating_sub(position_start)
            .min(metadata.max_target_positions);
        let self_positions = causal_prefix_positions_with_context_cap(
            STATE_IDS.self_attention,
            1,
            metadata.max_generated_tokens,
            self_cap,
        )?;
        Ok(vec![
            StateDemand::new(
                STATE_IDS.self_attention,
                StateKind::SelfAttentionKv,
                self_positions,
                self_cap,
                kv_bytes(metadata, self_positions, size_of::<u16>())?,
                PositionBoundProof::Exact,
            )?,
            StateDemand::new(
                STATE_IDS.cross_attention,
                StateKind::CrossAttentionKv,
                cross_positions,
                metadata.max_source_positions,
                kv_bytes(metadata, cross_positions, size_of::<f32>())?,
                PositionBoundProof::Exact,
            )?,
        ])
    }
}

fn plan_decoder_state(
    input: &GgmlAsrDecoderStatePlanningInput<'_>,
) -> Result<DecoderStatePlan, GgmlAsrDecoderStatePlanningError> {
    let metadata = parse_s2t_execution_metadata(input.preflight.metadata()).map_err(|error| {
        GgmlAsrDecoderStatePlanningError::MetadataUnavailable {
            family: FAMILY,
            reason: error.to_string(),
        }
    })?;
    DecoderStatePlan::build(
        &S2tDecoderTopology(metadata),
        input.invocation,
        input.envelope,
    )
    .map_err(|source| GgmlAsrDecoderStatePlanningError::Topology {
        family: FAMILY,
        source,
    })
}

struct S2tLayerCountResolver<'a>(&'a GgufMetadata);

impl LayerCountResolver for S2tLayerCountResolver<'_> {
    fn resolve_layer_count(&self, hparam_key: &'static str) -> Option<usize> {
        match hparam_key {
            S2T_ENCODER_N_LAYERS_KEY | S2T_DECODER_N_LAYERS_KEY => {
                usize::try_from(required_u64_scalar(self.0, hparam_key).ok()?).ok()
            }
            _ => None,
        }
    }
}

fn validate_block_stacks(
    metadata: S2tExecutionMetadata,
    gguf: &GgufMetadata,
) -> Result<(), S2tExecutorError> {
    let descriptor = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(S2T_GGML_ARCHITECTURE_ID)
        .and_then(
            |descriptor| match descriptor.topology_contract.block_stack {
                OpenAsrBlockStackStrategy::Shared(stack) => Some(stack),
                OpenAsrBlockStackStrategy::ArchitectureGraph { .. } => None,
            },
        );
    let resolver = S2tLayerCountResolver(gguf);
    for (role, kind, scope, layers) in [
        (
            OpenAsrStageRole::Encoder,
            OpenAsrBlockKind::TransformerEncoderLayer,
            "enc.blk",
            metadata.encoder_n_layers,
        ),
        (
            OpenAsrStageRole::Decoder,
            OpenAsrBlockKind::Seq2SeqDecoderLayer,
            "dec.blk",
            metadata.decoder_n_layers,
        ),
    ] {
        validate_stage_against_descriptor(
            S2T_GGML_ARCHITECTURE_ID,
            descriptor.as_ref(),
            role,
            OpenAsrOrchestrationShape::Seq2SeqEncoderDecoder,
            StageBuildPlan {
                block_kind: kind,
                tensor_name_scope: scope,
                family_layer_count: layers,
            },
            &resolver,
        )
        .map_err(|error| {
            S2tExecutorError::Prepare(format!("block stack descriptor mismatch: {error:?}"))
        })?;
    }
    Ok(())
}

struct S2tPreparedRuntime {
    graphs: S2tGraphs,
    tokenizer: S2tTokenizer,
}

struct S2tGraphs {
    encoder: S2tEncoderGraphRuntime,
    decoder: S2tDecoderGraphRuntime,
}

impl S2tGraphs {
    fn load(
        preflight: &GgufRuntimeSourcePreflight,
        metadata: S2tExecutionMetadata,
        state: Seq2SeqDecoderState,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, S2tExecutorError> {
        validate_block_stacks(metadata, preflight.metadata())?;
        let reader = build_runtime_tensor_reader_from_preflight(preflight)
            .map_err(|error| S2tExecutorError::Prepare(error.to_string()))?;
        let enc_weights = load_s2t_encoder_weights(&reader, &metadata)
            .map_err(|error| S2tExecutorError::Prepare(error.to_string()))?;
        let dec_weights =
            load_s2t_decoder_weights(&reader, &metadata).map_err(S2tDecoderError::from)?;
        let encoder = S2tEncoderGraphRuntime::new(&enc_weights, metadata, preflight, backend)
            .map_err(|error| S2tExecutorError::Encoder(error.to_string()))?;
        let mut decoder = S2tDecoderGraphRuntime::new(dec_weights, metadata, preflight, backend)?;
        decoder.prepare_state(state)?;
        Ok(Self { encoder, decoder })
    }

    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        self.encoder
            .retained_system_memory_bytes()?
            .checked_add(self.decoder.retained_system_memory_bytes()?)
            .ok_or_else(|| "s2t graph byte count overflowed".to_string())
    }

    fn encode(
        &mut self,
        features: S2tFbankFeatures,
        metadata: S2tExecutionMetadata,
        expected_encoded: usize,
        context: &crate::RequestExecutionContext,
    ) -> Result<S2tEncoderOutput, S2tExecutorError> {
        S2tExecutorError::canceled_if(context.is_canceled())?;
        let encoded = self
            .encoder
            .encode(&features.data, features.n_frames)
            .map_err(|error| {
                if context.is_canceled() {
                    S2tExecutorError::Canceled(Seq2SeqGreedyDecodeError::Canceled)
                } else {
                    S2tExecutorError::Encoder(error.to_string())
                }
            })?;
        if encoded.frame_count != expected_encoded
            || encoded.hidden_size != metadata.d_model
            || encoded.frame_count.checked_mul(encoded.hidden_size) != Some(encoded.rows.len())
        {
            return Err(S2tExecutorError::EncoderShape);
        }
        Ok(encoded)
    }

    fn decode(
        &mut self,
        encoded: S2tEncoderOutput,
        tokenizer: &S2tTokenizer,
        state: Seq2SeqDecoderState,
        context: &crate::RequestExecutionContext,
        #[cfg(test)] capture_alignment: bool,
    ) -> Result<S2tRunOutput, S2tExecutorError> {
        S2tExecutorError::canceled_if(context.is_canceled())?;
        #[cfg(test)]
        {
            self.decoder.capture_alignment = capture_alignment;
        }
        let decode = self.decoder.decode(
            &encoded.rows,
            encoded.frame_count,
            state,
            |tokens| {
                tokenizer.decode_text_token_ids(tokens).map_err(|error| {
                    Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                        reason: error.to_string(),
                    }
                })
            },
            context,
        )?;
        S2tExecutorError::canceled_if(context.is_canceled())?;
        Ok(S2tRunOutput {
            decode,
            #[cfg(test)]
            alignment: self.decoder.alignment.take(),
        })
    }
}

struct S2tRuntimeMemoryQuote {
    allocation: SystemMemoryAllocationQuote,
    construction_headroom_bytes: u64,
}

fn construction_peak_bytes(retained: u64, headroom: u64) -> Result<u64, S2tExecutorError> {
    retained.checked_add(headroom).ok_or_else(|| {
        S2tExecutorError::Prepare("s2t host construction peak overflowed".to_string())
    })
}

fn runtime_system_memory_quote(
    preflight: &GgufRuntimeSourcePreflight,
    metadata: S2tExecutionMetadata,
    tokenizer_bytes: u64,
) -> Result<S2tRuntimeMemoryQuote, S2tExecutorError> {
    let quote_error = S2tExecutorError::Prepare;
    // Native tensor buffers and KV storage are separately admitted by ggml.
    // Bound the encoder handle and owned descriptor (including its heap
    // name/shape storage), not just the pointer bound to the backend tensor.
    let mut encoder = SystemMemoryCapacity::default();
    for tensor in preflight
        .tensor_index()
        .tensors()
        .iter()
        .filter(|t| t.name.starts_with("enc."))
    {
        encoder
            .add_usize(
                size_of::<GgmlLoadedTensor>() + size_of::<GgufTensorMetadata>(),
                "s2t encoder handle and descriptor",
            )
            .map_err(quote_error)?;
        encoder
            .add_string(&tensor.name, "s2t encoder tensor name")
            .map_err(quote_error)?;
        encoder
            .add_vec(&tensor.dims, "s2t encoder tensor shape")
            .map_err(quote_error)?;
        encoder
            .add_string(&tensor.type_name, "s2t encoder tensor type")
            .map_err(quote_error)?;
    }
    let encoder_bytes = encoder.finish();
    // Staged encoder descriptors can overlap the retained runtime during construction.
    let mut retained = encoder;
    retained
        .add(
            S2tDecoderGraphRuntime::quoted_handle_bytes(metadata.decoder_n_layers)
                .map_err(quote_error)?,
            "s2t decoder handles",
        )
        .map_err(quote_error)?;
    retained
        .add(tokenizer_bytes, "s2t tokenizer tables")
        .map_err(quote_error)?;
    let retained = retained.finish();
    let peak = construction_peak_bytes(retained, encoder_bytes)?;
    let allocation = SystemMemoryAllocationQuote::new(
        format!(
            "s2t-prepared-runtime:{}",
            preflight.runtime_source().content_id()
        ),
        peak,
        retained,
    )
    .map_err(|error| quote_error(error.to_string()))?;
    Ok(S2tRuntimeMemoryQuote {
        allocation,
        construction_headroom_bytes: encoder_bytes,
    })
}

struct S2tRunOutput {
    decode: Seq2SeqGreedyDecodeResult,
    #[cfg(test)]
    alignment: Option<super::decoder_graph::DecoderAlignmentCapture>,
}

#[derive(Clone)]
pub(crate) struct S2tGgmlExecutor {
    cpu_sessions: Arc<CpuSessions>,
    runtime_pool: Arc<RuntimePool>,
}

impl Default for S2tGgmlExecutor {
    fn default() -> Self {
        Self {
            cpu_sessions: Arc::new(CpuSessions::default()),
            runtime_pool: Arc::new(RuntimePool::new(
                "openasr-s2t-runtime-owner",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                    4,
                    crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
                    2,
                ),
            )),
        }
    }
}

fn cache_error(error: SealedModelCacheError) -> S2tExecutorError {
    S2tExecutorError::Prepare(error.to_string())
}

impl S2tGgmlExecutor {
    fn checkout_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        metadata: S2tExecutionMetadata,
        state: Seq2SeqDecoderState,
        backend: GgmlCpuGraphBackend,
        sealed: bool,
    ) -> Result<RuntimeCheckout, S2tExecutorError> {
        let source = preflight.runtime_source();
        let key = (
            PackContentKey::for_runtime_source(source),
            current_execution_lane_key(backend),
            state.resident_capacity(),
            sealed.then(|| source.strong_file_identity()),
        );
        let build_key = key.clone();
        let pool = Arc::clone(&self.runtime_pool);
        self.runtime_pool.checkout_or_try_build_with(
            key,
            || {
                let tokenizer_bytes = tokenizer_btree_quote_bytes(preflight.metadata(), FAMILY)
                    .map_err(|error| S2tExecutorError::Prepare(error.to_string()))?;
                let quote = runtime_system_memory_quote(preflight, metadata, tokenizer_bytes)?;
                Ok((quote.allocation.retained_bytes, (preflight.clone(), quote)))
            },
            move |(preflight, quote)| {
                let S2tRuntimeMemoryQuote {
                    allocation,
                    construction_headroom_bytes,
                } = quote;
                match SystemMemoryOwner::try_allocate_transaction(allocation, || {
                    let tokenizer = S2tTokenizer::from_metadata(preflight.metadata())
                        .map_err(|error| S2tExecutorError::Prepare(error.to_string()))?;
                    let graphs = S2tGraphs::load(&preflight, metadata, state, backend)?;
                    if !sealed
                        && (graphs.encoder.retains_source_mapping()
                            || graphs.decoder.retains_source_mapping())
                    {
                        // Detach mapped owners before publication. Copied
                        // device weights can still return to the direct pool.
                        pool.evict_where(|key| key == &build_key);
                    }
                    let retained = construction_peak_bytes(
                        graphs
                            .retained_system_memory_bytes()
                            .map_err(S2tExecutorError::Prepare)?,
                        tokenizer
                            .retained_system_memory_bytes()
                            .map_err(S2tExecutorError::Prepare)?,
                    )?;
                    // Allocator capacities can differ from their logical shape. Use
                    // the same transient bound with the capacities measured above.
                    let peak = construction_peak_bytes(retained, construction_headroom_bytes)?;
                    Ok(SystemMemoryAllocationOutcome::new(
                        S2tPreparedRuntime { graphs, tokenizer },
                        peak,
                        retained,
                    ))
                }) {
                    Ok(owner) => Ok(owner),
                    Err(SystemMemoryAllocationTransactionError::Allocation(error)) => Err(error),
                    Err(SystemMemoryAllocationTransactionError::Capacity(error)) => {
                        Err(S2tExecutorError::Prepare(error.to_string()))
                    }
                }
            },
            S2tExecutorError::Actor,
        )
    }

    fn execute_audio(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        offline: bool,
        #[cfg(test)] capture_alignment: bool,
    ) -> Result<S2tRunOutput, S2tExecutorError> {
        if request.selected_family.adapter_id != S2T_GGML_ADAPTER_ID {
            return Err(S2tExecutorError::Adapter(
                request.selected_family.adapter_id,
            ));
        }
        let context = Arc::clone(&request.execution_context);
        S2tExecutorError::canceled_if(context.is_canceled())?;
        let audio = &request.prepared_audio;
        if audio.channels != 1 || audio.sample_rate_hz != S2T_SAMPLE_RATE_HZ {
            return Err(S2tExecutorError::AudioFormat {
                channels: audio.channels,
                sample_rate_hz: audio.sample_rate_hz,
            });
        }
        let preflight = request.runtime_source_preflight();
        let ticket = self
            .cpu_sessions
            .models
            .ticket(preflight.runtime_source(), ())
            .map_err(cache_error)?;
        let sealed = is_sealed_store_source(preflight.runtime_source());
        ticket.check().map_err(cache_error)?;
        let demand = (offline && cpu_session::eligible(request, sealed))
            .then(crate::models::native_execution_services::session::CpuSessionDemand::preparing);
        let metadata = parse_s2t_execution_metadata(preflight.metadata())?;
        let state = Seq2SeqDecoderState::from_request_state(&request.decoder_state, STATE_IDS)?;
        let (expected_features, expected_encoded) =
            frame_counts(metadata, audio.samples_f32.len(), audio.sample_rate_hz)?;
        state
            .cross_attention
            .validate_exact_shape(StateKind::CrossAttentionKv, expected_encoded)?;
        let features = S2tFrontend::new().features_from_samples(&audio.samples_f32)?;
        if features.n_frames != expected_features
            || features.n_mels != metadata.n_mels
            || features.n_frames.checked_mul(features.n_mels) != Some(features.data.len())
        {
            return Err(S2tExecutorError::FeatureShape);
        }
        S2tExecutorError::canceled_if(context.is_canceled())?;
        if let Some(demand) = demand {
            use crate::models::native_execution_services::session::Stage;
            let runtime = self
                .cpu_sessions
                .checkout(request, metadata, state, &ticket)?;
            drop(demand);
            let encode_context = Arc::clone(&context);
            let encoded = runtime.run(Stage::Encoder, move |runtime| {
                runtime
                    .graphs
                    .encode(features, metadata, expected_encoded, &encode_context)
            })??;
            return runtime.run(Stage::Decoder, move |runtime| {
                runtime.graphs.decode(
                    encoded,
                    &runtime.model.tokenizer,
                    state,
                    &context,
                    #[cfg(test)]
                    capture_alignment,
                )
            })?;
        }
        let runtime = self.checkout_runtime(
            preflight,
            metadata,
            state,
            request.resolved_runtime.backend(),
            sealed,
        )?;
        runtime.call_mut_fallible(move |runtime| {
            let encoded = runtime
                .graphs
                .encode(features, metadata, expected_encoded, &context)?;
            runtime.graphs.decode(
                encoded,
                &runtime.tokenizer,
                state,
                &context,
                #[cfg(test)]
                capture_alignment,
            )
        })?
    }

    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        offline: bool,
    ) -> Result<GgmlAsrExecutionResult, S2tExecutorError> {
        let output = self.execute_audio(
            request,
            offline,
            #[cfg(test)]
            false,
        )?;
        let duration = request.prepared_audio.samples_f32.len() as f32
            / request.prepared_audio.sample_rate_hz as f32;
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription::segment_if_nonempty(
                output.decode.text.trim().to_string(),
                duration,
                Vec::new(),
                None,
            ),
            carry_context: None,
            decode_truncation: output.decode.stop_reason.into_decode_truncation(None),
        })
    }

    fn execute_streaming_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, false).map_err(|error| {
            error.into_execution_error(
                S2T_STREAMING_EXECUTOR_ID,
                request.selected_family.adapter_id,
            )
        })
    }
}

impl GgmlAsrViewExecutor for S2tGgmlExecutor {
    fn offline_batching(
        &self,
        _family: &crate::GgmlFamilyAdapterDescriptor,
        _weights: Option<&OfflineWeightKey>,
    ) -> OfflineBatching {
        OfflineBatching::CapacityKeyed
    }

    fn executor_id(&self) -> &'static str {
        S2T_EXECUTOR_COMPONENT_ID
    }
    fn supports_phrase_bias(&self) -> bool {
        false
    }

    fn decoder_state_contract(
        &self,
        _family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<GgmlAsrDecoderStateContract, GgmlAsrExecutionError> {
        Ok(GgmlAsrDecoderStateContract::planned(
            plan_decoder_state,
            STATE_STREAMS,
        ))
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, true).map_err(|error| {
            error.into_execution_error(
                S2T_EXECUTOR_COMPONENT_ID,
                request.selected_family.adapter_id,
            )
        })
    }

    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.cpu_sessions.evict(pack_content_id);
        self.runtime_pool
            .evict_where(|(content, ..)| content.pack_content_id == pack_content_id);
    }

    fn unload_idle_state(&self) {
        self.cpu_sessions.clear();
        self.runtime_pool.clear();
    }
}

impl GgmlAsrStreamingExecutor for S2tGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        S2T_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            S2T_STREAMING_EXECUTOR_ID,
            S2T_GGML_ADAPTER_ID,
            FAMILY,
            request,
            S2T_STREAMING_TUNING,
            S2tGgmlExecutor::execute_streaming_view,
        )
    }

    fn unload_idle_state(&self) {
        GgmlAsrViewExecutor::unload_idle_state(self);
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::path::PathBuf;

    use super::super::decoder_weights::tests::decoder_fixture;
    use super::*;
    use crate::arch::builtin_adapter_descriptor;
    use crate::ggml_runtime::{
        AutoGpuPolicy, ResolvedFamilyRuntimeInput, install_request_backend_override,
    };
    use crate::models::ggml_asr_executor::{
        GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrExecutionOptions,
        GgmlAsrPreparedAudioView,
    };
    use crate::models::native_execution_services::{
        install_resolved_execution_lane, test_native_execution_services,
    };
    use crate::models::pack_verifier::{PackCandidate, PackVerifier};
    use crate::models::runtime_preflight::verified_pack_from_preflight_for_test;
    use crate::testing::TinyGgufFixtureSpec;

    const RATE: NonZeroU32 = NonZeroU32::new(S2T_SAMPLE_RATE_HZ).unwrap();

    #[test]
    fn decoder_state_uses_metadata_budget_and_strided_cross_capacity() {
        let (_dir, preflight, mut meta) =
            decoder_fixture(TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-plan"));
        let invocation = InvocationShapeInput::new(RATE, 1_040).unwrap();
        let envelope = InvocationEnvelope::new(RATE, 2_320).unwrap();
        let input = GgmlAsrDecoderStatePlanningInput {
            preflight: &preflight,
            invocation,
            envelope,
            request_options: &Default::default(),
            backend: GgmlCpuGraphBackend::Cpu,
        };
        let family = builtin_adapter_descriptor(S2T_GGML_ARCHITECTURE_ID);
        let executor = S2tGgmlExecutor::default();
        assert_eq!(
            executor.offline_batching(&family, None),
            OfflineBatching::CapacityKeyed
        );
        let contract = executor.decoder_state_contract(&family).unwrap();
        let GgmlAsrDecoderStateContract::Planned { streams, .. } = contract else {
            panic!("missing decoder-state plan")
        };
        assert_eq!(streams.len(), 2);
        assert_eq!(streams[0].kind, StateKind::SelfAttentionKv);
        assert_eq!(streams[1].kind, StateKind::CrossAttentionKv);
        let planned = contract.plan(&input).unwrap();
        let state = Seq2SeqDecoderState::from_request_state(&planned, STATE_IDS).unwrap();
        assert_eq!(
            state.self_attention.logical_positions,
            meta.max_generated_tokens
        );
        assert_eq!(state.cross_attention.logical_positions, 2);
        assert_eq!(state.cross_attention.resident_positions, 4);
        assert_eq!(
            kv_bytes(meta, 4, size_of::<f32>()).unwrap().resident,
            (2 * meta.decoder_n_layers * meta.d_model * 4 * 4) as u64
        );
        meta.max_generated_tokens = meta.max_target_positions;
        assert!(matches!(
            S2tDecoderTopology(meta).demands(DecoderStateDemandScope::ExactInvocation(invocation)),
            Err(TopologyError::SemanticContextCapExceeded { .. })
        ));
    }

    #[test]
    fn runtime_memory_quote_reconciles_actual_retained_capacity() {
        let (_dir, preflight, metadata) = decoder_fixture(
            TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-host-memory"),
        );
        let tokenizer_bytes = tokenizer_btree_quote_bytes(preflight.metadata(), FAMILY).unwrap();
        let memory = runtime_system_memory_quote(&preflight, metadata, tokenizer_bytes).unwrap();
        assert_eq!(
            memory.allocation.peak_bytes - memory.allocation.retained_bytes,
            memory.construction_headroom_bytes,
        );
        let measured_retained = memory.allocation.peak_bytes + 1;
        let measured_peak =
            construction_peak_bytes(measured_retained, memory.construction_headroom_bytes).unwrap();
        assert_eq!(
            measured_peak - measured_retained,
            memory.construction_headroom_bytes
        );
        assert!(measured_peak > memory.allocation.peak_bytes);
    }

    #[test]
    fn sample_count_and_stage_hparams_are_checked_before_graph_build() {
        let (_dir, preflight, mut meta) =
            decoder_fixture(TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-stage"));
        assert_eq!(
            S2T_STREAMING_TUNING.minimum_encodable_samples(),
            Some(MINIMUM_ENCODABLE_SAMPLES)
        );
        assert_eq!(
            frame_counts(meta, MINIMUM_ENCODABLE_SAMPLES, RATE.get()).unwrap(),
            (1, 1)
        );
        assert!(frame_counts(meta, MINIMUM_ENCODABLE_SAMPLES - 1, RATE.get()).is_err());
        assert!(matches!(
            frame_counts(meta, MINIMUM_ENCODABLE_SAMPLES, 8_000),
            Err(TopologyError::UnsupportedSampleRate { .. })
        ));
        assert!(frame_counts(meta, 93_680, RATE.get()).is_err());
        validate_block_stacks(meta, preflight.metadata()).unwrap();
        meta.decoder_n_layers += 1;
        assert!(validate_block_stacks(meta, preflight.metadata()).is_err());
    }

    #[test]
    fn streaming_identity_rejects_another_adapter() {
        let executor = S2tGgmlExecutor::default();
        assert_eq!(
            GgmlAsrViewExecutor::executor_id(&executor),
            S2T_EXECUTOR_COMPONENT_ID
        );
        assert_eq!(
            GgmlAsrStreamingExecutor::executor_id(&executor),
            S2T_STREAMING_EXECUTOR_ID
        );
        assert!(!executor.supports_phrase_bias());
        let backend_preference = GgmlAsrBackendPreference::CpuOnly;
        let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
            backend_preference.request_backend_override(),
            AutoGpuPolicy::AllBackends,
        );
        let other = crate::arch::WHISPER_GGML_ARCHITECTURE_ID;
        let request = GgmlAsrStreamingSessionRequest {
            execution_services: test_native_execution_services(),
            decoder_state: GgmlAsrDecoderState::NoPersistentState,
            verified_pack: verified_pack_from_preflight_for_test(
                crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight(),
                other,
            ),
            selected_family: builtin_adapter_descriptor(other),
            request_options: Default::default(),
            configured_diarize: false,
            backend_preference,
            resolved_runtime,
            execution_lane: current_execution_lane_key(resolved_runtime.backend()),
            final_text_processor: None,
            session_context: crate::NativeAsrSessionContext::new("s2t-streaming-adapter"),
            session_config: crate::NativeAsrStreamingSessionConfig::new().into(),
        };
        assert!(
            matches!(executor.start_streaming_session(&request), Err(GgmlAsrExecutionError::ExecutorFailed { executor_id, adapter_id, reason })
            if executor_id == S2T_STREAMING_EXECUTOR_ID && adapter_id == request.selected_family.adapter_id && reason.contains(S2T_GGML_ADAPTER_ID))
        );
    }

    #[test]
    #[ignore = "requires OPENASR_S2T_REAL_PACK and OPENASR_S2T_REAL_WAV; optional OPENASR_S2T_ALIGN_DIR and OPENASR_S2T_ALIGN_BACKEND (cpu/metal)"]
    fn real_pack_librispeech_decoder_alignment() {
        let (Some(pack), Some(wav)) = (
            std::env::var_os("OPENASR_S2T_REAL_PACK"),
            std::env::var_os("OPENASR_S2T_REAL_WAV"),
        ) else {
            eprintln!("skipped: set OPENASR_S2T_REAL_PACK and OPENASR_S2T_REAL_WAV");
            return;
        };
        let (backend_preference, expected_backend) =
            match std::env::var("OPENASR_S2T_ALIGN_BACKEND").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("cpu") => {
                    (GgmlAsrBackendPreference::CpuOnly, GgmlCpuGraphBackend::Cpu)
                }
                Ok("metal") => (
                    GgmlAsrBackendPreference::Accelerated,
                    GgmlCpuGraphBackend::Metal,
                ),
                other => panic!("invalid OPENASR_S2T_ALIGN_BACKEND: {other:?}"),
            };
        let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
            backend_preference.request_backend_override(),
            AutoGpuPolicy::AllBackends,
        );
        assert_eq!(
            resolved_runtime.backend(),
            expected_backend,
            "requested alignment backend is unavailable"
        );
        let verified_pack = PackVerifier
            .verify_candidate(PackCandidate::new(PathBuf::from(pack)))
            .expect("verify S2T pack");
        let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            PathBuf::from(wav),
            "s2t real alignment",
            "s2t real alignment",
        )
        .expect("load the shared 16 kHz mono LibriSpeech WAV");
        let options = GgmlAsrExecutionOptions::default();
        let invocation = InvocationShapeInput::new(RATE, samples.len()).unwrap();
        let envelope = InvocationEnvelope::new(RATE, samples.len()).unwrap();
        let plan = plan_decoder_state(&GgmlAsrDecoderStatePlanningInput {
            preflight: verified_pack.preflight(),
            invocation,
            envelope,
            request_options: &options,
            backend: expected_backend,
        })
        .expect("plan real decoder state");
        let request = GgmlAsrExecutionViewRequest {
            execution_services: test_native_execution_services(),
            decoder_state: GgmlAsrDecoderState::planned(plan, envelope),
            verified_pack,
            selected_family: builtin_adapter_descriptor(S2T_GGML_ARCHITECTURE_ID),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(samples),
            request_options: options,
            backend_preference,
            resolved_runtime,
            execution_context: Arc::new(crate::RequestExecutionContext::uncancellable(
                "s2t real alignment",
            )),
        };
        let _backend =
            install_request_backend_override(backend_preference.request_backend_override());
        let _lane = install_resolved_execution_lane(current_execution_lane_key(expected_backend));
        let executor = S2tGgmlExecutor::default();
        let output = executor
            .execute_audio(&request, true, true)
            .expect("run real S2T pipeline");
        let capture = output
            .alignment
            .expect("first-step decoder tensors were not captured");
        let text = output.decode.text.trim();
        eprintln!(
            "s2t {expected_backend:?} transcript: {text}; stop={:?}",
            output.decode.stop_reason
        );
        for (tensor, elements) in [
            (&capture.layer_0, 256),
            (&capture.layer_5, 256),
            (&capture.logits, 10_000),
        ] {
            assert_eq!(tensor.len(), elements);
            assert!(tensor.iter().all(|value| value.is_finite()));
        }
        let dir = std::env::var_os("OPENASR_S2T_ALIGN_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("OPENASR_HOME").expect("set isolated OPENASR_HOME"))
                    .join("s2t-alignment")
            });
        std::fs::create_dir_all(&dir).expect("create alignment output directory");
        for (name, tensor) in [
            ("decoder_layer_0.f32", capture.layer_0),
            ("decoder_layer_5.f32", capture.layer_5),
            ("first_step_logits.f32", capture.logits),
        ] {
            let bytes: Vec<_> = tensor.into_iter().flat_map(f32::to_le_bytes).collect();
            std::fs::write(dir.join(name), bytes)
                .expect("write little-endian f32 alignment tensor");
        }
        std::fs::write(dir.join("transcript.txt"), format!("{text}\n"))
            .expect("write S2T transcript");
        assert_eq!(
            text,
            "mister quilter is the apostle of the middle classes and we are glad to welcome his gospel"
        );
    }
}
