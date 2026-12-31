//! SenseVoice stages for the shared CTC executor.

use std::sync::Arc;

use crate::api::backend::Transcription;
use crate::arch::block_stack::{OpenAsrBlockKind, OpenAsrOrchestrationShape};
use crate::arch::shape_orchestrator::{
    LayerCountResolver, OpenAsrStageRole, StageBuildPlan, validate_stage_against_descriptor,
};
use crate::arch::{
    OpenAsrArchitectureRegistry, OpenAsrBlockStackStrategy, SENSEVOICE_EXECUTOR_COMPONENT_ID,
    SENSEVOICE_GGML_ARCHITECTURE_ID,
};
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgufRuntimeSourcePreflight};
use crate::models::ctc_executor::{CtcStages, execute_ctc_view, new_ctc_executor};
use crate::models::ctc_greedy_decode::{CtcGreedyDecodeResult, IncrementalCtcGreedyDecoder};
use crate::models::ctc_streaming_driver::build_ctc_streaming_driver;
use crate::models::decode_policy_component_registry::{
    build_builtin_ctc_decode_policy_config, run_builtin_ctc_decode_policy,
};
use crate::models::ggml_asr_executor::{
    GgmlAsrDecoderStateContract, GgmlAsrExecutionError, GgmlAsrExecutionResult,
    GgmlAsrExecutionViewRequest, GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest,
    GgmlAsrViewExecutor,
};
use crate::models::ggml_streaming_session::GgmlAsrStreamingTranscriptSession;
use crate::models::incremental_streaming_driver::STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT;
use crate::models::model_executor::{ModelExecutor, ModelStages};
use crate::models::native_execution_services::session::{LoadedModel, SessionError};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_memory::{checked_sum, tensor_f32_bytes, tokenizer_btree_quote_bytes};
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryCapacity, SystemMemoryOwnerError,
};
use crate::nn::sanm_support::frontend::{SanmFbankFrontend, SanmLfrFeatures, apply_lfr};
use crate::{
    NativeAsrSession, PhraseBiasConfig, RequestExecutionContext, SENSEVOICE_GGML_ADAPTER_ID,
};

use super::encoder_graph::{
    SenseVoiceEncoderError, SenseVoiceEncoderGraph, SenseVoiceEncoderOutput,
};
use super::encoder_weights::{
    CMVN_INV_STDDEV, CMVN_MEAN, load_sensevoice_cmvn, load_sensevoice_encoder_weights,
    plan_sensevoice_system_memory,
};
use super::frontend::apply_cmvn;
use super::language::{SenseVoicePrompt, build_sensevoice_prompt};
use super::runtime_contract::{SenseVoiceExecutionMetadata, parse_sensevoice_execution_metadata};
use super::sanm_support::sanm_graph_config;
use super::strip_sensevoice_tag_prefix;
use super::tokenizer::SenseVoiceTokenizer;

const STREAMING_EXECUTOR_ID: &str = "sensevoice-ggml-snapshot-streaming-executor-v1";
const STREAM_HOST_LOGITS_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
enum SenseVoiceError {
    #[error("{0}")]
    Stage(String),
    #[error("{0}")]
    Ownership(#[from] SessionError),
}

#[derive(Clone, Copy)]
struct SenseVoiceStages {
    metadata: SenseVoiceExecutionMetadata,
    backend: GgmlCpuGraphBackend,
}

struct SenseVoiceModel {
    tokenizer: SenseVoiceTokenizer,
    cmvn_neg_mean: Vec<f32>,
    cmvn_inv_stddev: Vec<f32>,
}

struct SenseVoiceFeatures {
    lfr: SanmLfrFeatures,
    prompt: SenseVoicePrompt,
    phrase_bias: Option<PhraseBiasConfig>,
}

enum SenseVoiceLogits {
    Complete(SenseVoiceEncoderOutput, Option<PhraseBiasConfig>),
    Greedy(IncrementalCtcGreedyDecoder),
}

impl HostNeutralPreparedRuntime for LoadedModel<SenseVoiceModel> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let binding =
            Self::binding_bytes(context.metadata, context.tensor_index, id).map_err(|reason| {
                SystemMemoryOwnerError::capacity_failure("sensevoice binding", reason)
            })?;
        let bytes = checked_sum(
            [
                binding,
                tokenizer_btree_quote_bytes(context.metadata, "sensevoice")?,
                tensor_f32_bytes(context.tensor_index, CMVN_MEAN, "sensevoice")?,
                tensor_f32_bytes(context.tensor_index, CMVN_INV_STDDEV, "sensevoice")?,
            ],
            "sensevoice",
            "model bytes",
        )?;
        SystemMemoryAllocationQuote::new(format!("sensevoice-model:{id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for LoadedModel<SenseVoiceModel> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let proof = &self.preflight;
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add(
            Self::binding_bytes(
                proof.metadata(),
                proof.tensor_index(),
                proof.runtime_source().content_id(),
            )?,
            "sensevoice binding",
        )?;
        bytes.add(
            self.tokenizer.retained_system_memory_bytes()?,
            "sensevoice tokenizer",
        )?;
        bytes.add_vec(&self.cmvn_neg_mean, "sensevoice CMVN mean")?;
        bytes.add_vec(&self.cmvn_inv_stddev, "sensevoice CMVN stddev")?;
        Ok(bytes.finish())
    }
}

impl ModelStages for SenseVoiceStages {
    type ModelData = SenseVoiceModel;
    type Encoder = SenseVoiceEncoderGraph;
    type Decoder = ();
    type Error = SenseVoiceError;

    fn max_sessions(&self) -> usize {
        if self.backend == GgmlCpuGraphBackend::Gpu {
            1
        } else {
            usize::MAX
        }
    }

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        let metadata = parse_sensevoice_execution_metadata(proof.metadata())
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        let [cmvn_neg_mean, cmvn_inv_stddev] = load_sensevoice_cmvn(&reader, metadata.feature_dim)
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        Ok(SenseVoiceModel {
            tokenizer: SenseVoiceTokenizer::from_metadata(proof.metadata())
                .map_err(SenseVoiceError::Stage)?,
            cmvn_neg_mean,
            cmvn_inv_stddev,
        })
    }

    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, Self::Error> {
        let proof = &model.preflight;
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        let weights = load_sensevoice_encoder_weights(&reader, &self.metadata)
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        validate_sensevoice_block_stack(self.metadata, weights.enc_layers.len())
            .map_err(SenseVoiceError::Stage)?;
        SenseVoiceEncoderGraph::new(&weights, self.metadata, proof, self.backend)
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))
    }

    fn build_decoder(&self, _: &LoadedModel<Self::ModelData>) -> Result<(), Self::Error> {
        Ok(())
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let quote = || {
            let plan = plan_sensevoice_system_memory(proof.tensor_index(), self.metadata)?;
            let build = checked_sum(
                [plan.weights_stable_bytes, plan.graph_retained_bytes],
                "sensevoice",
                "quoted encoder construction peak",
            )?;
            SystemMemoryAllocationQuote::new(
                "sensevoice encoder",
                plan.weights_peak_bytes.max(build),
                plan.graph_retained_bytes,
            )
        };
        quote().map_err(|error| SenseVoiceError::Stage(error.to_string()))
    }

    fn encoder_bytes(encoder: &Self::Encoder) -> Result<u64, String> {
        encoder.retained_system_memory_bytes()
    }

    fn decoder_quote(
        &self,
        _: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        SystemMemoryAllocationQuote::new("sensevoice CTC owner", 0, 0)
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))
    }

    fn decoder_bytes(_: &()) -> Result<u64, String> {
        Ok(0)
    }
}

impl CtcStages for SenseVoiceStages {
    type Features = SenseVoiceFeatures;
    type Encoded = (SenseVoiceLogits, String);
    type Output = (CtcGreedyDecodeResult, String);

    fn from_view(request: &GgmlAsrExecutionViewRequest<'_>) -> Result<Self, Self::Error> {
        let metadata =
            parse_sensevoice_execution_metadata(request.runtime_source_preflight().metadata())
                .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        Ok(Self {
            metadata,
            backend: request.resolved_runtime.backend(),
        })
    }

    fn graph_configs(self) -> [GgmlCpuGraphConfig; 2] {
        [sanm_graph_config(self.backend); 2]
    }

    fn frontend(
        self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<Self::Features, Self::Error> {
        // The product default is with ITN, including punctuation and digit normalization.
        let prompt = build_sensevoice_prompt(request.request_options.language.as_deref(), true)
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        let fbank = SanmFbankFrontend::new()
            .compute(&request.prepared_audio.samples_f32)
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        let lfr = apply_lfr(&fbank.data, fbank.n_mels)
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        Ok(SenseVoiceFeatures {
            lfr,
            prompt,
            phrase_bias: request.request_options.phrase_bias.clone(),
        })
    }

    fn encode(
        self,
        encoder: &mut Self::Encoder,
        model: &Self::ModelData,
        features: Self::Features,
        context: &RequestExecutionContext,
    ) -> Result<Self::Encoded, Self::Error> {
        let SenseVoiceFeatures {
            mut lfr,
            prompt,
            phrase_bias,
        } = features;
        apply_cmvn(
            &mut lfr.data,
            lfr.feature_dim,
            &model.cmvn_neg_mean,
            &model.cmvn_inv_stddev,
        )
        .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
        let frame_count = prompt
            .embed_indices
            .len()
            .saturating_add(lfr.data.len() / self.metadata.feature_dim);
        // Bound host logits on long CPU utterances; preserve one bulk GPU readback.
        let logits = if phrase_bias.is_none()
            && !self.backend.is_gpu_class()
            && sensevoice_streams_host_logits(frame_count, self.metadata.vocab_size)
        {
            let config = build_builtin_ctc_decode_policy_config(
                crate::SENSEVOICE_DECODE_POLICY_ID,
                self.metadata.vocab_size,
                None,
                &(),
            )
            .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
            let mut decoder = IncrementalCtcGreedyDecoder::new(config)
                .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
            let result = encoder.encode_lfr_with_prompt_for_each_frame(
                &lfr.data,
                &prompt.embed_indices,
                |frame_index, row| {
                    decoder
                        .append_frame(row)
                        .map_err(|error| SenseVoiceEncoderError::Shape {
                            reason: error.to_string(),
                        })?;
                    if let Some(observer) = context.decode_work_progress_observer() {
                        observer.report(frame_index.saturating_add(1), frame_count);
                    }
                    Ok(())
                },
            );
            let released = encoder.release_transient_compute_memory();
            result
                .and(released)
                .map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
            SenseVoiceLogits::Greedy(decoder)
        } else {
            let result = encoder.encode_lfr_with_prompt(&lfr.data, &prompt.embed_indices);
            let released = encoder.release_transient_compute_memory();
            let output = result.map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
            released.map_err(|error| SenseVoiceError::Stage(error.to_string()))?;
            SenseVoiceLogits::Complete(output, phrase_bias)
        };
        Ok((logits, prompt.resolved_language))
    }

    fn decode(
        self,
        _: &mut (),
        model: &Self::ModelData,
        (logits, language): Self::Encoded,
        context: &RequestExecutionContext,
    ) -> Result<Self::Output, Self::Error> {
        let tokenizer = &model.tokenizer;
        let detok = |ids: &[u32]| tokenizer.decode(ids);
        let result = match logits {
            SenseVoiceLogits::Greedy(decoder) => {
                decoder.finish(detok).map_err(|error| error.to_string())
            }
            SenseVoiceLogits::Complete(output, phrase_bias) => {
                let rows: Vec<_> = (0..output.frame_count)
                    .map(|frame| {
                        &output.logits[frame * output.vocab_size..(frame + 1) * output.vocab_size]
                    })
                    .collect();
                run_builtin_ctc_decode_policy(
                    crate::SENSEVOICE_DECODE_POLICY_ID,
                    &rows,
                    output.vocab_size,
                    phrase_bias.as_ref(),
                    tokenizer,
                    &detok,
                    context.decode_work_progress_observer(),
                    output.frame_compute.as_deref(),
                )
            }
        }
        .map_err(SenseVoiceError::Stage)?;
        Ok((result, language))
    }
}

fn sensevoice_streams_host_logits(frame_count: usize, vocab_size: usize) -> bool {
    frame_count
        .saturating_mul(vocab_size)
        .saturating_mul(std::mem::size_of::<f32>())
        > STREAM_HOST_LOGITS_BYTES
}

/// Reads the named layer-count hparam, not the materialized stack length.
struct SenseVoiceLayerCountResolver(usize);

impl LayerCountResolver for SenseVoiceLayerCountResolver {
    fn resolve_layer_count(&self, hparam_key: &'static str) -> Option<usize> {
        (hparam_key == "sensevoice.n_layers").then_some(self.0)
    }
}

fn validate_sensevoice_block_stack(
    metadata: SenseVoiceExecutionMetadata,
    layers: usize,
) -> Result<(), String> {
    let block_stack = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(SENSEVOICE_GGML_ARCHITECTURE_ID)
        .and_then(
            |descriptor| match descriptor.topology_contract.block_stack {
                OpenAsrBlockStackStrategy::Shared(stack) => Some(stack),
                OpenAsrBlockStackStrategy::ArchitectureGraph { .. } => None,
            },
        );
    validate_stage_against_descriptor(
        SENSEVOICE_GGML_ARCHITECTURE_ID,
        block_stack.as_ref(),
        OpenAsrStageRole::Encoder,
        OpenAsrOrchestrationShape::Ctc,
        StageBuildPlan {
            block_kind: OpenAsrBlockKind::SanMFsmnEncoderLayer,
            tensor_name_scope: "enc.blk",
            family_layer_count: layers,
        },
        &SenseVoiceLayerCountResolver(metadata.n_layers),
    )
    .map(|_| ())
    .map_err(|error| format!("sensevoice encoder block-stack descriptor mismatch: {error:?}"))
}

/// Return only a requested language or an advertised model-detected language.
fn text_and_language(raw_text: &str, resolved_language: String) -> (String, Option<String>) {
    let (tags, text) = strip_sensevoice_tag_prefix(raw_text);
    let language = if resolved_language != "auto" {
        Some(resolved_language)
    } else {
        tags.language
            .filter(|code| super::language::SENSEVOICE_LANGUAGE_CODES.contains(&code.as_str()))
    };
    (text, language)
}

#[derive(Clone)]
pub(crate) struct SenseVoiceGgmlExecutor(Arc<ModelExecutor<SenseVoiceStages>>);

impl std::fmt::Debug for SenseVoiceGgmlExecutor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SenseVoiceGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for SenseVoiceGgmlExecutor {
    fn default() -> Self {
        Self(new_ctc_executor("openasr-sensevoice-owner", 4))
    }
}

impl SenseVoiceGgmlExecutor {
    fn execute_ctc_result(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<CtcGreedyDecodeResult, GgmlAsrExecutionError> {
        let (mut result, _) = execute_ctc_view(&self.0, request, true)
            .map_err(request.executor_error(SENSEVOICE_EXECUTOR_COMPONENT_ID))?;
        // Partial transcripts do not display the model's rich-text tag prefix.
        result.text = strip_sensevoice_tag_prefix(&result.text).1;
        Ok(result)
    }
}

impl GgmlAsrViewExecutor for SenseVoiceGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        SENSEVOICE_EXECUTOR_COMPONENT_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn decoder_state_contract(
        &self,
        _: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<GgmlAsrDecoderStateContract, GgmlAsrExecutionError> {
        Ok(GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        let (result, requested_language) = execute_ctc_view(&self.0, request, false)
            .map_err(request.executor_error(SENSEVOICE_EXECUTOR_COMPONENT_ID))?;
        let (text, language) = text_and_language(&result.text, requested_language);
        let duration = request.prepared_audio.samples_f32.len() as f32 / 16_000.0;
        // This model has no acoustic word timestamps.
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription::segment_if_nonempty(text, duration, Vec::new(), language),
            carry_context: None,
            decode_truncation: None,
        })
    }

    fn evict_prepared_runtime_content_id(&self, content_id: &str) {
        self.0.evict(content_id);
    }

    fn unload_idle_state(&self) {
        self.0.clear();
    }
}

impl GgmlAsrStreamingExecutor for SenseVoiceGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        if request.selected_family.adapter_id != SENSEVOICE_GGML_ADAPTER_ID {
            return Err(GgmlAsrExecutionError::ExecutorFailed {
                executor_id: STREAMING_EXECUTOR_ID,
                adapter_id: request.selected_family.adapter_id,
                reason: format!(
                    "sensevoice streaming executor requires adapter '{SENSEVOICE_GGML_ADAPTER_ID}', got '{}'",
                    request.selected_family.adapter_id
                ),
            });
        }
        let driver = build_ctc_streaming_driver(
            self.clone(),
            STREAMING_EXECUTOR_ID,
            SENSEVOICE_GGML_ADAPTER_ID,
            request,
            STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT,
            Self::execute_ctc_result,
            Self::execute_view,
        );
        let session =
            GgmlAsrStreamingTranscriptSession::new(STREAMING_EXECUTOR_ID, request, driver)?;
        Ok(Box::new(session))
    }

    fn unload_idle_state(&self) {
        self.0.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_ctc_logits_stream_and_short_ones_do_not() {
        assert!(!sensevoice_streams_host_logits(187, 25055));
        assert!(sensevoice_streams_host_logits(1160, 25055));
    }

    #[test]
    fn transcription_strips_tags_and_surfaces_only_advertised_languages() {
        for (raw, requested, expected) in [
            (
                "<|zh|><|NEUTRAL|><|Speech|><|withitn|>开饭。",
                "zh",
                ("开饭。", Some("zh")),
            ),
            (
                "<|en|><|NEUTRAL|><|Speech|><|woitn|>hello",
                "auto",
                ("hello", Some("en")),
            ),
            (
                "<|nospeech|><|NEUTRAL|><|Speech|><|woitn|>",
                "auto",
                ("", None),
            ),
        ] {
            let (text, language) = text_and_language(raw, requested.into());
            assert_eq!((text.as_str(), language.as_deref()), expected);
        }
    }
}
