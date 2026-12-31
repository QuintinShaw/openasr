//! Legacy Cohere Transcribe's frontend, Conformer and prompted decoder.

use std::sync::Arc;

use thiserror::Error;

use crate::arch::block_stack::{OpenAsrBlockKind, OpenAsrOrchestrationShape};
use crate::arch::hparams::{
    COHERE_TRANSCRIBE_DECODER_LAYERS_KEY, COHERE_TRANSCRIBE_ENCODER_LAYERS_KEY,
};
use crate::arch::shape_orchestrator::{
    LayerCountResolver, OpenAsrStageRole, StageBuildPlan, validate_stage_against_descriptor,
};
use crate::arch::{
    COHERE_TRANSCRIBE_GGML_ADAPTER_ID, COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
    OpenAsrArchitectureRegistry, OpenAsrBlockStackStrategy,
};
use crate::audio::nemo_filterbank::{
    NemoFilterbankError, NemoFilterbankPlan, features_from_prepared_audio, load_frontend_plan,
};
use crate::ggml_runtime::{
    GgmlDecodeReuseMode, GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput,
};
use crate::models::decode_token_history::build_longform_token_history_carry;
use crate::models::device_greedy_token::{
    DeviceGreedyStepOutputMode, device_greedy_step_output_mode_for_resolved_runtime,
};
use crate::models::ggml_asr_executor::{
    GgmlAsrCarryContext, GgmlAsrExecutionError, GgmlAsrExecutionResult,
    GgmlAsrExecutionViewRequest, GgmlAsrPreparedAudioView, GgmlAsrStreamingExecutor,
    GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor, OfflineBatching, OfflineWeightKey,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ, build_seq2seq_streaming_session,
};
use crate::models::model_executor::{ModelExecutor, ModelStages};
use crate::models::native_execution_services::session::{
    LoadedModel, SessionError, SessionPoolLimits, SessionRequest,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteBuilder, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::seq2seq_decoder_state::{Seq2SeqDecoderState, Seq2SeqDecoderStateError};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryCapacity, SystemMemoryOwnerError,
};
use crate::nn::cohere_bpe::CohereTranscribeTokenizer;

use super::decoder_graph::{
    CohereDecoderGraphError, CohereDecoderGraphRuntime,
    run_cohere_decoder_graph_short_form_with_runtime,
};
use super::decoder_weights::load_cohere_transcribe_decoder_weights_for_runtime_from_reader;
use super::encoder_graph::{CohereTranscribeEncoderError, CohereTranscribeEncoderGraphRuntime};
use super::encoder_weights::load_cohere_transcribe_encoder_weights_from_reader;
use super::graph_config::{cohere_decoder_graph_config, cohere_encoder_graph_config};
use super::prompt::{
    COHERE_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT, build_cohere_initial_prompt_token_ids,
    build_cohere_transcribe_decode_prompt,
};
use super::runtime_contract::{
    CohereTranscribeExecutionMetadata, parse_cohere_transcribe_execution_metadata,
};

const EXECUTOR_ID: &str = crate::arch::COHERE_TRANSCRIBE_EXECUTOR_COMPONENT_ID;
const STREAMING_EXECUTOR_ID: &str = "cohere-transcribe-ggml-snapshot-streaming-executor-v1";

#[derive(Debug, Error)]
enum CohereError {
    #[error("cohere-transcribe requires adapter '{COHERE_TRANSCRIBE_GGML_ADAPTER_ID}', got '{0}'")]
    AdapterMismatch(&'static str),
    #[error("cohere-transcribe runtime binding failed: {0}")]
    Preparation(String),
    #[error("cohere-transcribe frontend failed: {0}")]
    Frontend(#[from] NemoFilterbankError),
    #[error("cohere-transcribe encoder failed: {0}")]
    Encoder(#[from] CohereTranscribeEncoderError),
    #[error("cohere-transcribe decoder failed: {0}")]
    Decoder(#[from] CohereDecoderGraphError),
    #[error("cohere-transcribe decoder state planning failed: {0}")]
    State(#[from] Seq2SeqDecoderStateError),
    #[error("cohere-transcribe runtime ownership failed: {0}")]
    Ownership(#[from] SessionError),
}

struct CohereAssets {
    tokenizer: CohereTranscribeTokenizer,
    frontend: NemoFilterbankPlan,
}

impl HostNeutralPreparedRuntime for LoadedModel<CohereAssets> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let mut quote = PreparedRuntimeQuoteBuilder::new::<Self>(id);
        quote.add_owned_bytes(
            Self::binding_bytes(context.metadata, context.tensor_index, id)
                .map_err(|e| SystemMemoryOwnerError::capacity_failure("cohere model binding", e))?,
            "model binding",
        )?;
        quote.add_tokenizer_metadata(context.metadata, true)?;
        for tensor in [
            crate::audio::nemo_filterbank::FE_MEL_FB,
            crate::audio::nemo_filterbank::FE_WINDOW,
        ] {
            quote.add_tensor_f32(context.tensor_index, tensor)?;
        }
        quote.finish()
    }
}

impl SystemMemoryMaterialization for LoadedModel<CohereAssets> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let proof = &self.preflight;
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add(
            Self::binding_bytes(
                proof.metadata(),
                proof.tensor_index(),
                proof.runtime_source().content_id(),
            )?,
            "cohere model binding",
        )?;
        bytes.add(
            self.weights.tokenizer.retained_system_memory_bytes()?,
            "cohere tokenizer",
        )?;
        bytes.add(
            self.weights.frontend.retained_system_memory_bytes()?,
            "cohere frontend",
        )?;
        Ok(bytes.finish())
    }
}

#[derive(Clone, Copy)]
struct CohereStages {
    metadata: CohereTranscribeExecutionMetadata,
    state: Seq2SeqDecoderState,
    resolved: ResolvedFamilyRuntimeInput,
    direct_pack: bool,
    output: DeviceGreedyStepOutputMode,
}

impl CohereStages {
    fn decoder(
        &self,
        proof: &GgufRuntimeSourcePreflight,
    ) -> Result<CohereDecoderGraphRuntime, CohereError> {
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|e| CohereError::Preparation(e.to_string()))?;
        let weights =
            load_cohere_transcribe_decoder_weights_for_runtime_from_reader(&reader, self.metadata)
                .map_err(|e| CohereError::Preparation(e.to_string()))?;
        validate_stack(
            self.metadata,
            OpenAsrStageRole::Decoder,
            weights.layers.len(),
        )?;
        let mut runtime = CohereDecoderGraphRuntime::new_from_preflight(
            &weights,
            self.metadata,
            self.state,
            self.metadata.decoder_d_model,
            self.resolved.backend(),
            false,
            proof,
            self.resolved.reuse_mode(),
        )?;
        runtime.set_output_mode(self.output);
        Ok(runtime)
    }
}

impl ModelStages for CohereStages {
    type ModelData = CohereAssets;
    type Encoder = CohereTranscribeEncoderGraphRuntime;
    type Decoder = Option<CohereDecoderGraphRuntime>;
    type Error = CohereError;

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        let metadata = parse_cohere_transcribe_execution_metadata(proof.metadata())
            .map_err(|e| CohereError::Preparation(e.to_string()))?;
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|e| CohereError::Preparation(e.to_string()))?;
        let tokenizer = CohereTranscribeTokenizer::from_gguf_metadata(proof.metadata())
            .map_err(|e| CohereError::Preparation(e.to_string()))?;
        let frontend = load_frontend_plan(
            &reader,
            metadata.n_fft,
            metadata.hop_length,
            metadata.win_length,
            metadata.sample_rate_hz,
            metadata.n_mels,
        )?;
        Ok(CohereAssets {
            tokenizer,
            frontend,
        })
    }

    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, Self::Error> {
        let proof = &model.preflight;
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|e| CohereError::Preparation(e.to_string()))?;
        let weights = load_cohere_transcribe_encoder_weights_from_reader(&reader, self.metadata)
            .map_err(|e| CohereError::Preparation(e.to_string()))?;
        validate_stack(
            self.metadata,
            OpenAsrStageRole::Encoder,
            weights.layers.len(),
        )?;
        let backend = self.resolved.backend();
        Ok(if self.direct_pack {
            CohereTranscribeEncoderGraphRuntime::new_fully_loaded(
                &weights,
                self.metadata,
                proof,
                backend,
            )?
        } else {
            CohereTranscribeEncoderGraphRuntime::new(&weights, self.metadata, proof, backend)?
        })
    }

    fn build_decoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Decoder, Self::Error> {
        let proof = &model.preflight;
        self.decoder(proof).map(Some)
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let retained =
            CohereTranscribeEncoderGraphRuntime::quoted_retained_system_memory_bytes(self.metadata)
                .map_err(CohereError::Preparation)?;
        super::prepared_runtime::stage_quote(proof, "enc.", retained, retained)
            .map_err(|e| CohereError::Preparation(e.to_string()))
    }

    fn encoder_bytes(encoder: &Self::Encoder) -> Result<u64, String> {
        encoder.retained_system_memory_bytes()
    }

    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let retained =
            CohereDecoderGraphRuntime::quoted_retained_system_memory_bytes(self.metadata)
                .map_err(CohereError::Preparation)?;
        let peak = CohereDecoderGraphRuntime::quoted_construction_peak_system_memory_bytes(
            self.metadata,
            self.output,
        )
        .map_err(CohereError::Preparation)?;
        super::prepared_runtime::stage_quote(proof, "dec.", peak, retained)
            .map_err(|e| CohereError::Preparation(e.to_string()))
    }

    fn decoder_bytes(decoder: &Self::Decoder) -> Result<u64, String> {
        decoder
            .as_ref()
            .expect("checked-out decoder")
            .retained_system_memory_bytes()
    }

    fn max_sessions(&self) -> usize {
        if self.direct_pack { 1 } else { 2 }
    }
}

impl LayerCountResolver for CohereTranscribeExecutionMetadata {
    fn resolve_layer_count(&self, hparam: &'static str) -> Option<usize> {
        match hparam {
            COHERE_TRANSCRIBE_ENCODER_LAYERS_KEY => Some(self.encoder_layers),
            COHERE_TRANSCRIBE_DECODER_LAYERS_KEY => Some(self.decoder_layers),
            _ => None,
        }
    }
}

fn validate_stack(
    metadata: CohereTranscribeExecutionMetadata,
    role: OpenAsrStageRole,
    layers: usize,
) -> Result<(), CohereError> {
    let registry = OpenAsrArchitectureRegistry::with_builtins();
    let descriptor = registry.find_by_model_architecture(COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID);
    let stack = descriptor.as_ref().and_then(|descriptor| {
        match &descriptor.topology_contract.block_stack {
            OpenAsrBlockStackStrategy::Shared(stack) => Some(stack),
            OpenAsrBlockStackStrategy::ArchitectureGraph { .. } => None,
        }
    });
    let (block_kind, tensor_name_scope) = if role == OpenAsrStageRole::Encoder {
        (OpenAsrBlockKind::ConformerBlock, "enc.blk")
    } else {
        (OpenAsrBlockKind::Seq2SeqDecoderLayer, "dec.blk")
    };
    validate_stage_against_descriptor(
        COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
        stack,
        role,
        OpenAsrOrchestrationShape::Seq2SeqEncoderDecoder,
        StageBuildPlan {
            block_kind,
            tensor_name_scope,
            family_layer_count: layers,
        },
        &metadata,
    )
    .map(|_| ())
    .map_err(|e| CohereError::Preparation(format!("block stack descriptor mismatch: {e:?}")))
}

#[derive(Clone)]
pub(crate) struct CohereTranscribeGgmlExecutor(Arc<ModelExecutor<CohereStages>>);

impl std::fmt::Debug for CohereTranscribeGgmlExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereTranscribeGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for CohereTranscribeGgmlExecutor {
    fn default() -> Self {
        let bytes = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self(Arc::new(ModelExecutor::new(
            "openasr-cohere-owner",
            SessionPoolLimits::new(4, bytes, 2),
        )))
    }
}

/// The already qualified CPU file owner did not depend on the Linux defaults.
fn qualified_cpu_file(proof: &GgufRuntimeSourcePreflight) -> bool {
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0};
    use crate::models::native_execution_services::session::is_sealed_store_source;

    let tier = match proof.metadata().get_string("openasr.model.id") {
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
    for tensor in proof.tensor_index().tensors() {
        match tensor.ggml_type {
            GGML_TYPE_Q8_0 => actual = GGML_TYPE_Q8_0,
            GGML_TYPE_F16 if actual == GGML_TYPE_F32 => actual = GGML_TYPE_F16,
            GGML_TYPE_F32 | GGML_TYPE_F16 => (),
            _ => return false,
        }
    }
    actual != GGML_TYPE_F32
        && tier.is_none_or(|tier| tier == actual)
        && is_sealed_store_source(proof.runtime_source())
}

impl CohereTranscribeGgmlExecutor {
    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        streaming: bool,
    ) -> Result<GgmlAsrExecutionResult, CohereError> {
        if request.selected_family.adapter_id != COHERE_TRANSCRIBE_GGML_ADAPTER_ID {
            return Err(CohereError::AdapterMismatch(
                request.selected_family.adapter_id,
            ));
        }
        let proof = request.runtime_source_preflight().clone();
        let metadata = parse_cohere_transcribe_execution_metadata(proof.metadata())
            .map_err(|e| CohereError::Preparation(e.to_string()))?;
        let state = Seq2SeqDecoderState::from_request_state(
            &request.decoder_state,
            super::capacity::COHERE_DECODER_STATE_IDS,
        )?;
        let resolved = request.resolved_runtime;
        let backend = resolved.backend();
        let direct_pack = resolved.reuse_mode() == GgmlDecodeReuseMode::ReusableGraph
            && request.has_proven_discrete_gpu_owner();
        let output = if direct_pack && !streaming {
            device_greedy_step_output_mode_for_resolved_runtime(resolved)
        } else {
            DeviceGreedyStepOutputMode::FullLogits
        };
        let stages = CohereStages {
            metadata,
            state,
            resolved,
            direct_pack,
            output,
        };
        let encoder = cohere_encoder_graph_config(backend);
        let decoder = cohere_decoder_graph_config(backend, false);
        let cpu = SessionRequest::cpu_stages(backend, encoder, decoder, resolved.reuse_mode())
            .or_else(|| {
                let stages = SessionRequest::cpu_file_stages(backend, [encoder, decoder])?;
                (!streaming
                    && resolved.reuse_mode() == GgmlDecodeReuseMode::FreshGraph
                    && qualified_cpu_file(&proof))
                .then_some(stages)
            });
        let audio = GgmlAsrPreparedAudioView {
            samples_f32: request
                .prepared_audio
                .samples_f32
                .to_owned_pcm_slice()
                .into(),
            sample_rate_hz: request.prepared_audio.sample_rate_hz,
            channels: request.prepared_audio.channels,
        };
        let seconds = audio.samples_f32.len() as f32 / audio.sample_rate_hz.max(1) as f32;
        let options = request.request_options.clone();
        let context = Arc::clone(&request.execution_context);
        self.0.execute(
            request,
            stages,
            cpu,
            false,
            || Ok(audio),
            |encoder, assets, audio| {
                let features = features_from_prepared_audio(&audio, &assets.frontend)?;
                let output = encoder.encode(&features);
                let released = encoder.release_transient_compute_memory();
                let output = output?;
                released?;
                Ok(output)
            },
            move |decoder, assets, audio| {
                if !decoder
                    .as_ref()
                    .expect("checked-out decoder")
                    .covers_resident_capacity(state)
                {
                    // Drop the old arena before admitting the new one. The stage's
                    // Rust-owned quote is independent of the backend KV span.
                    *decoder = None;
                    *decoder = Some(stages.decoder(&proof)?);
                }
                let runtime = decoder.as_mut().expect("checked-out decoder");
                runtime.set_output_mode(stages.output);
                let prompt = build_cohere_transcribe_decode_prompt(
                    &assets.tokenizer,
                    metadata.decoder_start_token_id,
                    options.language.as_deref(),
                    &options,
                )
                .map_err(|e| CohereError::Preparation(e.to_string()))?;
                let tokens =
                    build_cohere_initial_prompt_token_ids(prompt.token_ids, &options, metadata)
                        .map_err(|e| CohereError::Preparation(e.to_string()))?;
                let eos = prompt
                    .eos_token_id
                    .ok_or_else(|| CohereError::Preparation("prompt has no EOS token id".into()))?;
                let decoded = run_cohere_decoder_graph_short_form_with_runtime(
                    runtime,
                    &assets.tokenizer,
                    metadata,
                    &tokens,
                    eos,
                    &audio,
                    state,
                    options.phrase_bias.as_ref(),
                    options.word_timestamps,
                    seconds,
                    &context.control,
                    context.decode_work_progress_observer(),
                    context.unstable_decode_text_observer(),
                );
                let released = runtime.release_compute_memory();
                let decoded = decoded?;
                released?;
                let carry = build_longform_token_history_carry(
                    options.longform_prompt_carry_enabled(),
                    options.prompt_token_ids.unwrap_or_default(),
                    &decoded.generated_tokens,
                    COHERE_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
                );
                Ok(GgmlAsrExecutionResult {
                    transcription: decoded.transcription,
                    carry_context: carry.map(|ids| GgmlAsrCarryContext {
                        prompt_text: None,
                        prompt_token_ids: Some(ids),
                    }),
                    decode_truncation: decoded.stop_reason.into_decode_truncation(None),
                })
            },
        )
    }

    fn execute_streaming(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, true)
            .map_err(request.executor_error(STREAMING_EXECUTOR_ID))
    }
}

impl GgmlAsrViewExecutor for CohereTranscribeGgmlExecutor {
    fn offline_batching(
        &self,
        _: &crate::GgmlFamilyAdapterDescriptor,
        _: Option<&OfflineWeightKey>,
    ) -> OfflineBatching {
        OfflineBatching::CapacityKeyed
    }
    fn evict_prepared_runtime_content_id(&self, id: &str) {
        self.0.evict(id);
    }
    fn executor_id(&self) -> &'static str {
        EXECUTOR_ID
    }
    fn supports_phrase_bias(&self) -> bool {
        true
    }
    fn decoder_state_contract(
        &self,
        _: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_cohere_decoder_state,
                super::capacity::COHERE_DECODER_STATE_STREAMS,
            ),
        )
    }
    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, false)
            .map_err(request.executor_error(EXECUTOR_ID))
    }
    fn unload_idle_state(&self) {
        self.0.clear();
    }
}

impl GgmlAsrStreamingExecutor for CohereTranscribeGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        STREAMING_EXECUTOR_ID
    }
    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn crate::NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            STREAMING_EXECUTOR_ID,
            COHERE_TRANSCRIBE_GGML_ADAPTER_ID,
            "cohere-transcribe",
            request,
            STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ,
            Self::execute_streaming,
        )
    }
    fn unload_idle_state(&self) {
        self.0.clear();
    }
}

#[cfg(test)]
mod migration_behavior_tests {
    use super::*;
    use crate::ggml_runtime::{
        AutoGpuPolicy, GgmlCpuGraphBackend, RequestBackendPreference, ResolvedFamilyRuntimeInput,
    };
    use crate::models::ggml_asr_executor::{
        GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrDecoderStatePlanningInput,
        GgmlAsrExecutionDispatch, GgmlAsrExecutionOptions, GgmlAsrExecutionRequest,
        GgmlAsrPreparedAudio,
    };
    use crate::models::native_execution_services::{
        test_native_execution_services, with_test_cpu_candidate,
    };
    use crate::models::runtime_preflight::verified_pack_from_preflight_for_test;

    #[test]
    fn family_loading_quotes_registered_architecture_and_rejects_bad_tensors() {
        let dir = tempfile::tempdir().unwrap();
        for case in ["valid", "missing", "shape"] {
            let path = dir.path().join(format!("{case}.gguf"));
            let mut spec =
                crate::testing::TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-fixture");
            if case == "missing" {
                spec = spec.without_tensor("enc.proj.bias");
            } else if case == "shape" {
                spec = spec.with_tensor_shape("enc.proj.bias", [1_u64]);
            }
            crate::testing::write_tiny_gguf_runtime_source(&path, &spec).unwrap();
            let proof =
                crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&path).unwrap();
            let validation = super::super::runtime_contract::validate_runtime_pack_contract(&proof);
            if case != "valid" {
                assert!(validation.is_err(), "{case} must fail closed");
                continue;
            }
            validation.unwrap();
            let assets = CohereStages::load_model(&proof, GgmlCpuGraphBackend::Cpu).unwrap();
            assert_eq!(assets.frontend.n_mels, 32);
            assert_eq!(assets.frontend.window.len(), 400);
            assert_eq!(assets.frontend.mel_filters.len(), 32 * 201);
            assert_eq!(
                assets.tokenizer.token_id_by_content("<|endoftext|>"),
                Some(8)
            );
            let context = PreparedRuntimeQuoteContext {
                metadata: proof.metadata(),
                tensor_index: proof.tensor_index(),
                backend: GgmlCpuGraphBackend::Cpu,
            };
            assert_ne!(
                COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
                crate::arch::hparams::COHERE_TRANSCRIBE_ARCHITECTURE_VALUE
            );
            let quote = LoadedModel::<CohereAssets>::system_memory_quote(
                context,
                proof.runtime_source().content_id(),
            )
            .unwrap();
            assert!(quote.retained_bytes > 0);
        }
    }

    #[test]
    fn public_dispatch_cohere_carry_truncates_and_respects_switch() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cohere.gguf");
        let spec =
            crate::testing::TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-fixture");
        crate::testing::write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let proof =
            crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&path).unwrap();
        let services = test_native_execution_services();
        let dispatch = GgmlAsrExecutionDispatch::default().with_view_executor_for_adapter(
            COHERE_TRANSCRIBE_GGML_ADAPTER_ID,
            Arc::new(CohereTranscribeGgmlExecutor::default()),
        );
        let audio = GgmlAsrPreparedAudio::mono_16khz(vec![0.0; 16_000]);
        for enabled in [true, false] {
            let options = GgmlAsrExecutionOptions {
                prompt_token_ids: Some(vec![7; 80]),
                longform: Some(crate::LongFormOptions {
                    carry_prompt_across_slices: enabled,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let input = GgmlAsrDecoderStatePlanningInput::for_offline_request(
                &proof,
                &audio,
                &options,
                GgmlCpuGraphBackend::Cpu,
            )
            .unwrap();
            let plan = super::super::capacity::plan_cohere_decoder_state(&input).unwrap();
            let state = GgmlAsrDecoderState::planned_for_test(plan, input.envelope);
            let request = GgmlAsrExecutionRequest {
                execution_services: Arc::clone(&services),
                decoder_state: state,
                verified_pack: verified_pack_from_preflight_for_test(
                    proof.clone(),
                    COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
                ),
                selected_family: crate::arch::builtin_adapter_descriptor(
                    COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
                ),
                prepared_audio: audio.clone(),
                request_options: options,
                backend_preference: GgmlAsrBackendPreference::CpuOnly,
                resolved_runtime: ResolvedFamilyRuntimeInput::resolve(
                    Some(RequestBackendPreference::CpuOnly),
                    AutoGpuPolicy::AllBackends,
                ),
                execution_context: Arc::new(crate::RequestExecutionContext::uncancellable(
                    "fixture",
                )),
            };
            let result = with_test_cpu_candidate(&services, &request.verified_pack, || {
                dispatch.execute(&request)
            })
            .unwrap();
            let carry = result
                .carry_context
                .and_then(|context| context.prompt_token_ids);
            if enabled {
                let tokens = carry.expect("enabled carry");
                assert_eq!(tokens.len(), COHERE_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT);
                assert_eq!(tokens[0], 7);
            } else {
                assert!(carry.is_none());
            }
        }
    }
}
