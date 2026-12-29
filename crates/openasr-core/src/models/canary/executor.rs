//! Canary offline and snapshot streaming execution over admitted packs.

use std::sync::Arc;

use thiserror::Error;

use super::decoder_graph::{CanaryDecoderError, CanaryDecoderGraphRuntime};
use super::decoder_weights::load_canary_decoder_weights;
use super::encoder_graph::{CanaryEncoderGraphRuntime, CanaryEncoderOutput};
use super::encoder_weights::load_canary_encoder_weights;
use super::frontend::{CanaryFbankFeatures, CanaryFrontend, CanaryFrontendError};
use super::runtime_contract::{
    CANARY_PROMPT_LENGTH, CanaryExecutionMetadata, CanaryRuntimeContractError,
    parse_canary_execution_metadata,
};
use super::tokenizer::CanaryTokenizer;
use crate::NativeAsrSession;
use crate::api::backend::Transcription;
use crate::arch::block_stack::{OpenAsrBlockKind, OpenAsrOrchestrationShape};
use crate::arch::shape_orchestrator::{
    LayerCountResolver, OpenAsrStageRole, StageBuildPlan, validate_stage_against_descriptor,
};
use crate::arch::{
    CANARY_EXECUTOR_COMPONENT_ID, CANARY_GGML_ADAPTER_ID, CANARY_GGML_ARCHITECTURE_ID,
    OpenAsrArchitectureRegistry, OpenAsrBlockStackStrategy,
};
use crate::capacity::topology::{
    DecoderStateDemandScope, DecoderStatePlan, DecoderStateTopology, InvocationEnvelope,
    InvocationShapeInput, PositionBoundProof, StateBytes, StateDemand, StateKind, TopologyError,
    causal_prefix_positions_with_context_cap,
};
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufMetadata, GgufRuntimeSourcePreflight};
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
use crate::models::native_execution_services::session::{SessionError, SessionPoolLimits};
use crate::models::native_execution_services::session::{SessionPool, Stage};
use crate::models::native_execution_services::{ExecutionLaneKey, current_execution_lane_key};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::runtime_contract::required_u64_scalar;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::seq2seq_decoder_state::{
    Seq2SeqDecoderState, Seq2SeqDecoderStateError, Seq2SeqResidentCapacity, Seq2SeqStateIds,
};
use crate::models::seq2seq_greedy_decode::{Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult};

#[path = "cpu_session.rs"]
mod cpu_session;
use crate::models::native_execution_services::session::{
    SealedModelCacheError, is_sealed_store_source,
};
use cpu_session::CpuSessions;

const FAMILY: &str = "canary";
pub(crate) const CANARY_STREAMING_EXECUTOR_ID: &str = "canary-ggml-snapshot-streaming-executor-v1";
const CANARY_SAMPLE_RATE_HZ: u32 = 16_000;
const CANARY_STREAMING_TUNING: StreamingPartialTuning =
    STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT.with_minimum_encodable_samples(1);
const STATE_IDS: Seq2SeqStateIds = Seq2SeqStateIds {
    self_attention: "canary.decoder.self_kv",
    cross_attention: "canary.decoder.cross_kv",
};
const STATE_STREAMS: &[GgmlAsrDecoderStateStreamContract] = &[
    GgmlAsrDecoderStateStreamContract::new(STATE_IDS.self_attention, StateKind::SelfAttentionKv),
    GgmlAsrDecoderStateStreamContract::new(STATE_IDS.cross_attention, StateKind::CrossAttentionKv),
];

#[derive(Debug, Error)]
enum CanaryExecutorError {
    #[error("canary executor requires adapter '{CANARY_GGML_ADAPTER_ID}', got '{0}'")]
    Adapter(&'static str),
    #[error(
        "canary requires mono audio at {CANARY_SAMPLE_RATE_HZ} Hz; got {channels} channels at {sample_rate_hz} Hz"
    )]
    AudioFormat { channels: u16, sample_rate_hz: u32 },
    #[error(transparent)]
    Metadata(#[from] CanaryRuntimeContractError),
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error(transparent)]
    State(#[from] Seq2SeqDecoderStateError),
    #[error(transparent)]
    Frontend(#[from] CanaryFrontendError),
    #[error("canary frontend features do not match the planned encoder input shape")]
    FeatureShape,
    #[error("canary encoder output does not match the planned decoder input shape")]
    EncoderShape,
    #[error("canary runtime preparation failed: {0}")]
    Prepare(String),
    #[error("canary encoder failed: {0}")]
    Encoder(String),
    #[error(transparent)]
    Decoder(#[from] CanaryDecoderError),
    #[error(transparent)]
    Actor(#[from] SessionError),
    #[error(transparent)]
    Canceled(Seq2SeqGreedyDecodeError),
}

impl CanaryExecutorError {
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

/// NeMo pads clips shorter than one second and drops the trailing centered
/// frame. The three stride-two convolutions each round up.
fn frame_counts(
    metadata: CanaryExecutionMetadata,
    samples: usize,
    sample_rate_hz: u32,
) -> Result<(usize, usize), TopologyError> {
    if sample_rate_hz != CANARY_SAMPLE_RATE_HZ {
        return Err(TopologyError::UnsupportedSampleRate {
            expected_hz: CANARY_SAMPLE_RATE_HZ,
            actual_hz: sample_rate_hz,
        });
    }
    if samples == 0 || samples > CANARY_SAMPLE_RATE_HZ as usize * 40 {
        return Err(TopologyError::Unavailable {
            reason: format!(
                "Canary requires nonempty audio up to 40 seconds, got {samples} samples"
            ),
        });
    }
    let features = samples.max(CANARY_SAMPLE_RATE_HZ as usize) / 160;
    let encoded = features.div_ceil(8);
    if encoded > metadata.max_source_positions {
        return Err(TopologyError::Unavailable {
            reason: format!(
                "Canary needs {encoded} encoder positions, but the pack permits {}",
                metadata.max_source_positions
            ),
        });
    }
    Ok((features, encoded))
}

fn kv_bytes(
    metadata: CanaryExecutionMetadata,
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
            operation: "canary resident KV bytes",
        })?;
    Ok(StateBytes { host: 0, resident })
}

struct CanaryDecoderTopology(CanaryExecutionMetadata);

impl DecoderStateTopology for CanaryDecoderTopology {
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
                reason: "canary decoder state is single-sequence".to_string(),
            });
        }
        let metadata = self.0;
        let (_, cross_positions) = frame_counts(
            metadata,
            invocation.samples(),
            invocation.sample_rate_hz().get(),
        )?;
        let self_cap = metadata.max_target_positions;
        let self_positions = causal_prefix_positions_with_context_cap(
            STATE_IDS.self_attention,
            CANARY_PROMPT_LENGTH,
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
    let metadata =
        parse_canary_execution_metadata(input.preflight.metadata()).map_err(|error| {
            GgmlAsrDecoderStatePlanningError::MetadataUnavailable {
                family: FAMILY,
                reason: error.to_string(),
            }
        })?;
    DecoderStatePlan::build(
        &CanaryDecoderTopology(metadata),
        input.invocation,
        input.envelope,
    )
    .map_err(|source| GgmlAsrDecoderStatePlanningError::Topology {
        family: FAMILY,
        source,
    })
}

struct CanaryLayerCountResolver<'a>(&'a GgufMetadata);

impl LayerCountResolver for CanaryLayerCountResolver<'_> {
    fn resolve_layer_count(&self, hparam_key: &'static str) -> Option<usize> {
        usize::try_from(required_u64_scalar(self.0, hparam_key).ok()?).ok()
    }
}

fn validate_block_stacks(
    metadata: CanaryExecutionMetadata,
    gguf: &GgufMetadata,
) -> Result<(), CanaryExecutorError> {
    let descriptor = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(CANARY_GGML_ARCHITECTURE_ID)
        .and_then(
            |descriptor| match descriptor.topology_contract.block_stack {
                OpenAsrBlockStackStrategy::Shared(stack) => Some(stack),
                OpenAsrBlockStackStrategy::ArchitectureGraph { .. } => None,
            },
        );
    let resolver = CanaryLayerCountResolver(gguf);
    for (role, kind, scope, layers) in [
        (
            OpenAsrStageRole::Encoder,
            OpenAsrBlockKind::ConformerBlock,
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
            CANARY_GGML_ARCHITECTURE_ID,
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
            CanaryExecutorError::Prepare(format!("block stack descriptor mismatch: {error:?}"))
        })?;
    }
    Ok(())
}

struct CanaryGraphs {
    encoder: CanaryEncoderGraphRuntime,
    decoder: CanaryDecoderGraphRuntime,
}

impl CanaryGraphs {
    fn load(
        preflight: &GgufRuntimeSourcePreflight,
        metadata: CanaryExecutionMetadata,
        state: Seq2SeqDecoderState,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, CanaryExecutorError> {
        validate_block_stacks(metadata, preflight.metadata())?;
        let reader = build_runtime_tensor_reader_from_preflight(preflight)
            .map_err(|error| CanaryExecutorError::Prepare(error.to_string()))?;
        let enc_weights = load_canary_encoder_weights(&reader, &metadata)
            .map_err(|error| CanaryExecutorError::Prepare(error.to_string()))?;
        let dec_weights =
            load_canary_decoder_weights(&reader, &metadata).map_err(CanaryDecoderError::from)?;
        let encoder = CanaryEncoderGraphRuntime::new(&enc_weights, metadata, preflight, backend)
            .map_err(|error| CanaryExecutorError::Encoder(error.to_string()))?;
        let mut decoder =
            CanaryDecoderGraphRuntime::new(dec_weights, metadata, preflight, backend)?;
        decoder.prepare_state(state)?;
        Ok(Self { encoder, decoder })
    }

    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        self.encoder
            .retained_system_memory_bytes()?
            .checked_add(self.decoder.retained_system_memory_bytes()?)
            .ok_or_else(|| "canary graph byte count overflowed".to_string())
    }

    fn encode(
        &mut self,
        features: CanaryFbankFeatures,
        metadata: CanaryExecutionMetadata,
        expected_encoded: usize,
        context: &crate::RequestExecutionContext,
    ) -> Result<CanaryEncoderOutput, CanaryExecutorError> {
        CanaryExecutorError::canceled_if(context.is_canceled())?;
        let encoded = self
            .encoder
            .encode(&features.data, features.n_frames)
            .map_err(|error| {
                if context.is_canceled() {
                    CanaryExecutorError::Canceled(Seq2SeqGreedyDecodeError::Canceled)
                } else {
                    CanaryExecutorError::Encoder(error.to_string())
                }
            })?;
        if encoded.frame_count != expected_encoded
            || encoded.hidden_size != metadata.d_model
            || encoded.frame_count.checked_mul(encoded.hidden_size) != Some(encoded.rows.len())
        {
            return Err(CanaryExecutorError::EncoderShape);
        }
        Ok(encoded)
    }
}

struct CanaryRunOutput {
    decode: Seq2SeqGreedyDecodeResult,
    #[cfg(test)]
    alignment: Option<super::decoder_graph::DecoderAlignmentCapture>,
}

#[derive(Clone, Default)]
pub(crate) struct CanaryGgmlExecutor {
    cpu_sessions: Arc<CpuSessions>,
}

fn cache_error(error: SealedModelCacheError) -> CanaryExecutorError {
    CanaryExecutorError::Prepare(error.to_string())
}

impl CanaryGgmlExecutor {
    fn execute_audio(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        offline: bool,
        #[cfg(test)] capture_alignment: bool,
    ) -> Result<CanaryRunOutput, CanaryExecutorError> {
        if request.selected_family.adapter_id != CANARY_GGML_ADAPTER_ID {
            return Err(CanaryExecutorError::Adapter(
                request.selected_family.adapter_id,
            ));
        }
        let context = Arc::clone(&request.execution_context);
        CanaryExecutorError::canceled_if(context.is_canceled())?;
        let audio = &request.prepared_audio;
        if audio.channels != 1 || audio.sample_rate_hz != CANARY_SAMPLE_RATE_HZ {
            return Err(CanaryExecutorError::AudioFormat {
                channels: audio.channels,
                sample_rate_hz: audio.sample_rate_hz,
            });
        }
        let metadata =
            parse_canary_execution_metadata(request.runtime_source_preflight().metadata())?;
        let state = Seq2SeqDecoderState::from_request_state(&request.decoder_state, STATE_IDS)?;
        let (expected_features, expected_encoded) =
            frame_counts(metadata, audio.samples_f32.len(), audio.sample_rate_hz)?;
        state
            .cross_attention
            .validate_exact_shape(StateKind::CrossAttentionKv, expected_encoded)?;
        let session = self
            .cpu_sessions
            .checkout(request, metadata, state, offline)?;
        let samples = audio.samples_f32.to_owned_pcm_slice();
        let options = request.request_options.clone();
        let encode_context = Arc::clone(&context);
        let (encoded, prompt) = session.run(Stage::Encoder, move |runtime| {
            CanaryExecutorError::canceled_if(encode_context.is_canceled())?;
            let (graphs, tables) = runtime.parts();
            let prompt = tables
                .tokenizer
                .prompt(&options)
                .map_err(CanaryExecutorError::Prepare)?;
            let features = tables.frontend.features_from_samples(samples.as_slice())?;
            if features.n_frames != expected_features
                || features.n_mels != metadata.n_mels
                || features.n_frames.checked_mul(features.n_mels) != Some(features.data.len())
            {
                return Err(CanaryExecutorError::FeatureShape);
            }
            let encoded = graphs.encode(features, metadata, expected_encoded, &encode_context)?;
            Ok((encoded, prompt))
        })??;
        let resolved = request.resolved_runtime;
        session.run(Stage::Decoder, move |runtime| {
            CanaryExecutorError::canceled_if(context.is_canceled())?;
            let (graphs, tables) = runtime.parts();
            #[cfg(test)]
            {
                graphs.decoder.capture_alignment = capture_alignment;
            }
            let decode = graphs.decoder.decode(
                &encoded.rows,
                encoded.frame_count,
                state,
                &prompt,
                resolved,
                |tokens| {
                    tables
                        .tokenizer
                        .decode_text_token_ids(tokens)
                        .map_err(|reason| Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                            reason,
                        })
                },
                &context,
            )?;
            CanaryExecutorError::canceled_if(context.is_canceled())?;
            Ok(CanaryRunOutput {
                decode,
                #[cfg(test)]
                alignment: graphs.decoder.alignment.take(),
            })
        })?
    }

    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        offline: bool,
    ) -> Result<GgmlAsrExecutionResult, CanaryExecutorError> {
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
                CANARY_STREAMING_EXECUTOR_ID,
                request.selected_family.adapter_id,
            )
        })
    }
}

impl GgmlAsrViewExecutor for CanaryGgmlExecutor {
    fn offline_batching(
        &self,
        _family: &crate::GgmlFamilyAdapterDescriptor,
        _weights: Option<&OfflineWeightKey>,
    ) -> OfflineBatching {
        OfflineBatching::CapacityKeyed
    }

    fn executor_id(&self) -> &'static str {
        CANARY_EXECUTOR_COMPONENT_ID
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
                CANARY_EXECUTOR_COMPONENT_ID,
                request.selected_family.adapter_id,
            )
        })
    }

    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.cpu_sessions.evict(pack_content_id);
    }

    fn unload_idle_state(&self) {
        self.cpu_sessions.clear();
    }
}

impl GgmlAsrStreamingExecutor for CanaryGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        CANARY_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            CANARY_STREAMING_EXECUTOR_ID,
            CANARY_GGML_ADAPTER_ID,
            FAMILY,
            request,
            CANARY_STREAMING_TUNING,
            CanaryGgmlExecutor::execute_streaming_view,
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

    const RATE: NonZeroU32 = NonZeroU32::new(CANARY_SAMPLE_RATE_HZ).unwrap();

    #[test]
    fn decoder_state_counts_prompt_padding_and_stride_eight() {
        let spec = TinyGgufFixtureSpec::canary_oasr_v1_runtime_ready("canary-plan");
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("canary.oasr");
        crate::testing::write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let pack = PackVerifier
            .verify_candidate(PackCandidate::new(path))
            .unwrap();
        let preflight = pack.preflight();
        let mut meta = parse_canary_execution_metadata(preflight.metadata()).unwrap();
        let invocation = InvocationShapeInput::new(RATE, 1_040).unwrap();
        let envelope = InvocationEnvelope::new(RATE, 17_920).unwrap();
        let plan = plan_decoder_state(&GgmlAsrDecoderStatePlanningInput {
            preflight,
            invocation,
            envelope,
            request_options: &Default::default(),
            backend: GgmlCpuGraphBackend::Cpu,
        })
        .unwrap();
        let state = Seq2SeqDecoderState::from_request_state(
            &GgmlAsrDecoderState::planned(plan, envelope),
            STATE_IDS,
        )
        .unwrap();
        assert_eq!(
            state.self_attention.logical_positions,
            CANARY_PROMPT_LENGTH + meta.max_generated_tokens - 1
        );
        assert_eq!(state.cross_attention.logical_positions, 13);
        assert_eq!(state.cross_attention.resident_positions, 14);
        assert_eq!(frame_counts(meta, 1, RATE.get()).unwrap(), (100, 13));
        assert_eq!(frame_counts(meta, 16_799, RATE.get()).unwrap(), (104, 13));
        assert_eq!(frame_counts(meta, 16_800, RATE.get()).unwrap(), (105, 14));
        assert!(frame_counts(meta, 640_001, RATE.get()).is_err());
        assert!(frame_counts(meta, 16_000, 8000).is_err());
        validate_block_stacks(meta, preflight.metadata()).unwrap();
        meta.decoder_n_layers += 1;
        assert!(validate_block_stacks(meta, preflight.metadata()).is_err());
    }

    #[test]
    fn streaming_identity_rejects_another_adapter() {
        let executor = CanaryGgmlExecutor::default();
        assert_eq!(
            GgmlAsrViewExecutor::executor_id(&executor),
            CANARY_EXECUTOR_COMPONENT_ID
        );
        assert_eq!(
            GgmlAsrStreamingExecutor::executor_id(&executor),
            CANARY_STREAMING_EXECUTOR_ID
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
            session_context: crate::NativeAsrSessionContext::new("canary-streaming-adapter"),
            session_config: crate::NativeAsrStreamingSessionConfig::new().into(),
        };
        assert!(
            matches!(executor.start_streaming_session(&request), Err(GgmlAsrExecutionError::ExecutorFailed { executor_id, adapter_id, reason })
            if executor_id == CANARY_STREAMING_EXECUTOR_ID && adapter_id == request.selected_family.adapter_id && reason.contains(CANARY_GGML_ADAPTER_ID))
        );
    }

    #[test]
    #[ignore = "requires OPENASR_CANARY_REAL_PACK and OPENASR_CANARY_REAL_WAV; optional OPENASR_CANARY_ALIGN_DIR and OPENASR_CANARY_ALIGN_BACKEND (cpu/metal)"]
    fn real_pack_decoder_alignment_dump() {
        let pack =
            std::env::var_os("OPENASR_CANARY_REAL_PACK").expect("set OPENASR_CANARY_REAL_PACK");
        let wav = std::env::var_os("OPENASR_CANARY_REAL_WAV").expect("set OPENASR_CANARY_REAL_WAV");
        let (backend_preference, expected_backend) =
            match std::env::var("OPENASR_CANARY_ALIGN_BACKEND").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("cpu") => {
                    (GgmlAsrBackendPreference::CpuOnly, GgmlCpuGraphBackend::Cpu)
                }
                Ok("metal") => (
                    GgmlAsrBackendPreference::Accelerated,
                    GgmlCpuGraphBackend::Metal,
                ),
                other => panic!("invalid OPENASR_CANARY_ALIGN_BACKEND: {other:?}"),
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
            .expect("verify CANARY pack");
        let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            PathBuf::from(wav),
            "canary real alignment",
            "canary real alignment",
        )
        .expect("load the shared 16 kHz mono WAV");
        let options = GgmlAsrExecutionOptions {
            language: std::env::var("OPENASR_CANARY_LANG").ok(),
            ..Default::default()
        };
        let language_id = match options.language.as_deref().unwrap_or("en") {
            "en" => 62,
            "fr" => 69,
            "de" => 76,
            "es" => 169,
            other => panic!("unsupported language for Canary alignment: {other}"),
        };
        let tokenizer =
            CanaryTokenizer::from_metadata(verified_pack.preflight().metadata()).unwrap();
        assert_eq!(
            tokenizer.prompt(&options).unwrap(),
            [7, 4, 16, language_id, language_id, 5, 9, 11, 13]
        );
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
            selected_family: builtin_adapter_descriptor(CANARY_GGML_ARCHITECTURE_ID),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(samples),
            request_options: options,
            backend_preference,
            resolved_runtime,
            execution_context: Arc::new(crate::RequestExecutionContext::uncancellable(
                "canary real alignment",
            )),
        };
        let _backend =
            install_request_backend_override(backend_preference.request_backend_override());
        let _lane = install_resolved_execution_lane(current_execution_lane_key(expected_backend));
        let executor = CanaryGgmlExecutor::default();
        let output = executor
            .execute_audio(&request, true, true)
            .expect("run real CANARY pipeline");
        let capture = output
            .alignment
            .expect("first-step decoder tensors were not captured");
        let text = output.decode.text.trim();
        eprintln!(
            "canary {expected_backend:?} transcript: {text}; stop={:?}",
            output.decode.stop_reason
        );
        assert!(!text.is_empty());
        let dir = std::env::var_os("OPENASR_CANARY_ALIGN_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("OPENASR_HOME").expect("set isolated OPENASR_HOME"))
                    .join("canary-alignment")
            });
        std::fs::create_dir_all(&dir).expect("create alignment output directory");
        for (name, tensor, elements) in [
            ("dec.layer.0.f32", capture.layer_0, 9 * 1024),
            ("dec.layer.3.f32", capture.layer_3, 9 * 1024),
            ("logits.0.f32", capture.logits, 5248),
            ("logits.8.f32", capture.logits_8, 5248),
        ] {
            assert_eq!(tensor.len(), elements, "wrong shape for {name}");
            assert!(
                tensor.iter().all(|value| value.is_finite()),
                "invalid {name}"
            );
            let bytes: Vec<_> = tensor.into_iter().flat_map(f32::to_le_bytes).collect();
            std::fs::write(dir.join(name), bytes)
                .expect("write little-endian f32 alignment tensor");
        }
        std::fs::write(dir.join("transcript.txt"), format!("{text}\n"))
            .expect("write Canary transcript");
        std::fs::write(
            dir.join("generated_tokens.json"),
            format!("{:?}\n", output.decode.generated_tokens),
        )
        .expect("write greedy token IDs");
    }
}
