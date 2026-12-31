//! FireRedASR2-LLM frontend, Conformer/adapter, and ChatML decode policy.

use std::sync::Arc;

use thiserror::Error;

use crate::api::backend::Transcription;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput,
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
use crate::models::model_executor::{ModelExecutor, ModelStages, ViewCpu};
use crate::models::native_execution_services::session::{
    LoadedModel, SessionError, SessionPoolLimits, SessionRequest, allocate_session,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteBuilder, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::seq2seq_greedy_decode::{Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult};
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::nn::causal_lm::{
    LlmKvCacheCapacity, LlmKvCacheCapacityError, LlmPromptTokenInput, qwen_decoder_graph_config,
};
use crate::nn::firered_encoder_support::FireRedEncoderMetadata;
use crate::nn::firered_encoder_support::frontend::{
    FireRedFbankFeatures, FireRedFbankFrontend, apply_cmvn,
};
use crate::nn::firered_encoder_support::graph::FireRedEncoderGraphRuntime;
use crate::nn::firered_encoder_support::graph_config::firered_encoder_graph_config;

use super::adapter_graph::FireRedLlmAdapterGraphRuntime;
use super::decode_prompt::build_firered_llm_decode_prompt;
use super::llm_transformer::{
    FireRedLlmDecoderRuntime, quoted_firered_llm_decoder_system_memory_bytes,
};
use super::runtime_contract::{
    FIRERED_LLM_CMVN_INV_STDDEV_TENSOR, FIRERED_LLM_CMVN_NEG_MEAN_TENSOR,
    FireRedLlmAdapterMetadata, FireRedLlmDecoderMetadata, parse_firered_llm_adapter_metadata,
    parse_firered_llm_decoder_metadata, parse_firered_llm_encoder_metadata,
};
use super::tokenizer::FireRedLlmTokenizer;

const EXECUTOR_ID: &str = crate::arch::FIRERED_LLM_EXECUTOR_COMPONENT_ID;
const STREAMING_EXECUTOR_ID: &str = "firered-llm-ggml-snapshot-streaming-executor-v1";
/// Longer recordings are handled by the shared longform slicer.
pub(crate) const FIRERED_LLM_MAX_INPUT_SECONDS: f32 = 40.0;
pub(crate) const FIRERED_LLM_MAX_GENERATED_TOKENS: usize = 512;
const SESSIONS: usize = 2;

#[derive(Debug, Error)]
enum FireRedLlmExecutorError {
    #[error("firered-llm requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: &'static str,
    },
    #[error("firered-llm runtime contract failed: {0}")]
    Contract(String),
    #[error("firered-llm audio duration {0:.1}s exceeds the upstream hard cap")]
    AudioTooLong(f32),
    #[error("firered-llm tokenizer materialization failed: {0}")]
    Tokenizer(#[from] crate::NativeAsrError),
    #[error("firered-llm CMVN materialization failed: {0}")]
    Cmvn(String),
    #[error("firered-llm frontend failed: {0}")]
    Frontend(#[from] crate::nn::firered_encoder_support::frontend::FireRedFrontendError),
    #[error("firered-llm encoder failed: {0}")]
    Encoder(String),
    #[error("firered-llm adapter failed: {0}")]
    Adapter(#[from] super::adapter_graph::FireRedLlmAdapterError),
    #[error("firered-llm decode prompt failed: {0}")]
    Prompt(String),
    #[error("firered-llm decoder state failed: {0}")]
    Capacity(#[from] LlmKvCacheCapacityError),
    #[error("firered-llm decoder failed: {0}")]
    Decoder(#[from] crate::nn::causal_lm::audio_decoder::AudioDecoderError),
    #[error("firered-llm runtime ownership failed: {0}")]
    Ownership(#[from] SessionError),
    #[error("firered-llm runtime quote failed: {0}")]
    Quote(String),
    #[error("firered-llm greedy decode failed: {0}")]
    Decode(#[from] Seq2SeqGreedyDecodeError),
}

fn contract_error(error: impl ToString) -> FireRedLlmExecutorError {
    FireRedLlmExecutorError::Contract(error.to_string())
}

struct FireRedModel {
    tokenizer: FireRedLlmTokenizer,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
}

impl HostNeutralPreparedRuntime for LoadedModel<FireRedModel> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let capacity = |e: String| SystemMemoryOwnerError::capacity_failure("firered-llm model", e);
        let mut quote = PreparedRuntimeQuoteBuilder::new::<Self>(id);
        quote.add_owned_bytes(
            Self::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?,
            "model binding",
        )?;
        quote.add_tokenizer_metadata(context.metadata, true)?;
        let encoder = parse_firered_llm_encoder_metadata(context.metadata)
            .map_err(|e| capacity(e.to_string()))?;
        let cmvn_bytes = (encoder.feature_dim as u64)
            .checked_mul(8)
            .ok_or_else(|| capacity("CMVN capacity overflow".into()))?;
        quote.add_owned_bytes(cmvn_bytes, "CMVN vectors")?;
        quote.finish()
    }
}

impl SystemMemoryMaterialization for LoadedModel<FireRedModel> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes
            .add(
                Self::binding_bytes(
                    self.preflight.metadata(),
                    self.preflight.tensor_index(),
                    self.preflight.runtime_source().content_id(),
                )?,
                "model binding",
            )
            .map_err(|e| e.to_string())?;
        bytes
            .add(self.tokenizer.retained_system_memory_bytes()?, "tokenizer")
            .map_err(|e| e.to_string())?;
        bytes
            .add_vec(&self.neg_mean, "CMVN negative mean")
            .map_err(|e| e.to_string())?;
        bytes
            .add_vec(&self.inv_stddev, "CMVN inverse stddev")
            .map_err(|e| e.to_string())?;
        Ok(bytes.finish())
    }
}

struct Encoder {
    graph: Option<FireRedEncoderGraphRuntime>,
    adapter: Option<FireRedLlmAdapterGraphRuntime>,
}

#[derive(Clone, Copy)]
struct FireRedStages {
    encoder: FireRedEncoderMetadata,
    adapter: FireRedLlmAdapterMetadata,
    decoder: FireRedLlmDecoderMetadata,
    runtime: ResolvedFamilyRuntimeInput,
    split: bool,
}

impl FireRedStages {
    fn encode(
        self,
        state: &mut Encoder,
        model: &FireRedModel,
        mut features: FireRedFbankFeatures,
        proof: &GgufRuntimeSourcePreflight,
    ) -> Result<(Vec<f32>, usize), FireRedLlmExecutorError> {
        apply_cmvn(
            &mut features.data,
            features.n_mels,
            &model.neg_mean,
            &model.inv_stddev,
        )?;
        let encoder = state.graph.as_mut().expect("checked-out encoder");
        let result = encoder.encode(&features.data, features.n_frames);
        let released = encoder.release_transient_compute_memory();
        let output = result.map_err(|e| FireRedLlmExecutorError::Encoder(e.to_string()))?;
        released.map_err(|e| FireRedLlmExecutorError::Encoder(e.to_string()))?;
        let project = |adapter: &mut FireRedLlmAdapterGraphRuntime| {
            let result = adapter.run(
                &output.rows,
                output.frame_count,
                self.encoder.d_model,
                self.adapter.downsample_rate,
                self.adapter.llm_dim,
            );
            let released = adapter.release_transient_compute_memory();
            let speech = result?;
            released?;
            Ok(speech)
        };
        if let Some(adapter) = &mut state.adapter {
            return project(adapter);
        }
        // The split policy keeps only one native stage live at a time.
        drop(state.graph.take());
        let quote = SystemMemoryAllocationQuote::new("firered-llm adapter", 0, 0)
            .map_err(|e| FireRedLlmExecutorError::Quote(e.to_string()))?;
        let mut adapter = allocate_session(
            quote,
            || {
                Ok(FireRedLlmAdapterGraphRuntime::new_from_preflight(
                    proof,
                    self.runtime.backend(),
                )?)
            },
            |a| Ok(a.retained_system_memory_bytes()),
            FireRedLlmExecutorError::from,
        )?;
        project(&mut adapter)
    }
}

/// Splitting reloads the multi-gigabyte decoder on every view, so it is limited
/// to lanes that cannot hold both stages: a discrete GPU without a proven
/// whole-model owner or serving long audio, and CPU tensor layouts outside the
/// qualified set.
fn splits_stages(
    backend: GgmlCpuGraphBackend,
    qualified_cpu_types: impl FnOnce() -> bool,
    whole_model_gpu: bool,
    chunks: Option<usize>,
) -> bool {
    match backend {
        GgmlCpuGraphBackend::Cpu => !qualified_cpu_types(),
        GgmlCpuGraphBackend::Metal => false,
        GgmlCpuGraphBackend::Gpu => !whole_model_gpu || chunks.is_some_and(|n| n > 1),
    }
}

impl ModelStages for FireRedStages {
    type ModelData = FireRedModel;
    type Encoder = Encoder;
    type Decoder = FireRedLlmDecoderRuntime;
    type Error = FireRedLlmExecutorError;

    fn max_sessions(&self) -> usize {
        if self.runtime.backend() == GgmlCpuGraphBackend::Gpu && !self.split {
            1
        } else {
            SESSIONS
        }
    }

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        let cmvn_error = |e: crate::ggml_runtime::GgufTensorDataReadError| {
            FireRedLlmExecutorError::Cmvn(e.to_string())
        };
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|e| FireRedLlmExecutorError::Cmvn(e.to_string()))?;
        let meta = parse_firered_llm_encoder_metadata(proof.metadata()).map_err(contract_error)?;
        let shape = [meta.feature_dim as u64];
        Ok(FireRedModel {
            tokenizer: FireRedLlmTokenizer::from_gguf_metadata(proof.metadata())?,
            neg_mean: reader
                .host_tensor_f32_copy_dequantized_by_name(FIRERED_LLM_CMVN_NEG_MEAN_TENSOR, &shape)
                .map_err(cmvn_error)?,
            inv_stddev: reader
                .host_tensor_f32_copy_dequantized_by_name(
                    FIRERED_LLM_CMVN_INV_STDDEV_TENSOR,
                    &shape,
                )
                .map_err(cmvn_error)?,
        })
    }

    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, Self::Error> {
        let proof = &model.preflight;
        let backend = self.runtime.backend();
        let graph = FireRedEncoderGraphRuntime::new_from_preflight(proof, self.encoder, backend)
            .map_err(|e| FireRedLlmExecutorError::Encoder(e.to_string()))?;
        let adapter = (!self.split)
            .then(|| FireRedLlmAdapterGraphRuntime::new_from_preflight(proof, backend))
            .transpose()?;
        Ok(Encoder {
            graph: Some(graph),
            adapter,
        })
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        FireRedEncoderGraphRuntime::system_memory_quote(
            self.encoder,
            proof.runtime_source().content_id(),
        )
        .map_err(FireRedLlmExecutorError::Quote)
    }

    fn encoder_bytes(encoder: &Self::Encoder) -> Result<u64, String> {
        let graph = encoder.graph.as_ref().expect("newly constructed encoder");
        graph
            .retained_system_memory_bytes()?
            .checked_add(encoder.adapter.as_ref().map_or(
                0,
                FireRedLlmAdapterGraphRuntime::retained_system_memory_bytes,
            ))
            .ok_or_else(|| "firered-llm encoder ownership size overflow".into())
    }

    fn build_decoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Decoder, Self::Error> {
        let proof = &model.preflight;
        Ok(
            FireRedLlmDecoderRuntime::new_from_preflight_with_native_gqa(
                proof,
                self.decoder,
                self.runtime,
            )?,
        )
    }

    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|e| FireRedLlmExecutorError::Quote(e.to_string()))?;
        let (peak, retained) = quoted_firered_llm_decoder_system_memory_bytes(
            &reader,
            &self.decoder,
            self.runtime.backend(),
        )
        .map_err(FireRedLlmExecutorError::Quote)?;
        SystemMemoryAllocationQuote::new(
            format!(
                "firered-llm-decoder:{}",
                proof.runtime_source().content_id()
            ),
            peak,
            retained,
        )
        .map_err(|e| FireRedLlmExecutorError::Quote(e.to_string()))
    }

    fn decoder_bytes(decoder: &Self::Decoder) -> Result<u64, String> {
        decoder.retained_system_memory_bytes()
    }
}

#[derive(Clone)]
pub(crate) struct FireRedLlmGgmlExecutor(Arc<ModelExecutor<FireRedStages>>);

impl std::fmt::Debug for FireRedLlmGgmlExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FireRedLlmGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for FireRedLlmGgmlExecutor {
    fn default() -> Self {
        let bytes = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self(Arc::new(ModelExecutor::new(
            "openasr-firered-llm-owner",
            SessionPoolLimits::new(4, bytes, SESSIONS),
        )))
    }
}

impl FireRedLlmGgmlExecutor {
    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        streaming: bool,
    ) -> Result<GgmlAsrExecutionResult, FireRedLlmExecutorError> {
        let expected = crate::arch::FIRERED_LLM_GGML_ADAPTER_ID;
        let found = request.selected_family.adapter_id;
        if expected != found {
            return Err(FireRedLlmExecutorError::AdapterMismatch { expected, found });
        }
        let proof = request.runtime_source_preflight();
        let runtime = request.resolved_runtime;
        let backend = runtime.backend();
        let qualified_cpu_types = || {
            use crate::ggml_runtime::{
                GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0,
            };
            proof.tensor_index().tensors().iter().all(|tensor| {
                matches!(
                    tensor.ggml_type,
                    GGML_TYPE_F16 | GGML_TYPE_F32 | GGML_TYPE_Q4_K | GGML_TYPE_Q8_0
                )
            })
        };
        let split = splits_stages(
            backend,
            qualified_cpu_types,
            super::firered_llm_unified_runtime_enabled(
                true,
                backend,
                crate::ggml_runtime::request_backend_override().as_ref(),
                crate::models::native_execution_services::current_execution_placement(),
            ),
            request.request_options.longform_chunk_count_hint,
        );
        let encoder = firered_encoder_graph_config(backend);
        let decoder = qwen_decoder_graph_config(backend);
        let cpu = if streaming {
            ViewCpu::Live(if split {
                None
            } else {
                SessionRequest::cpu_live_stages(backend, encoder, decoder, runtime.reuse_mode())
            })
        } else {
            ViewCpu::File([encoder, decoder])
        };
        let stages = FireRedStages {
            encoder: parse_firered_llm_encoder_metadata(proof.metadata())
                .map_err(contract_error)?,
            adapter: parse_firered_llm_adapter_metadata(proof.metadata())
                .map_err(contract_error)?,
            decoder: parse_firered_llm_decoder_metadata(proof.metadata())
                .map_err(contract_error)?,
            runtime,
            split,
        };
        let samples = &request.prepared_audio.samples_f32;
        let seconds = samples.len() as f32 / request.prepared_audio.sample_rate_hz.max(1) as f32;
        if seconds > FIRERED_LLM_MAX_INPUT_SECONDS {
            return Err(FireRedLlmExecutorError::AudioTooLong(seconds));
        }
        let proof = proof.clone();
        let state = request.decoder_state.clone();
        let context = Arc::clone(&request.execution_context);
        let result = self.0.execute(
            request,
            stages,
            cpu,
            split,
            || Ok(FireRedFbankFrontend::new().compute(samples)?),
            move |encoder, model, features| stages.encode(encoder, model, features, &proof),
            move |decoder, model, (rows, frames)| {
                let tokenizer = &model.tokenizer;
                let prompt = build_firered_llm_decode_prompt(tokenizer, frames)
                    .map_err(|e| FireRedLlmExecutorError::Prompt(e.to_string()))?;
                let stream = super::capacity::FIRERED_LLM_SELF_KV_STATE_ID;
                let positions =
                    crate::capacity::topology::causal_prefix_positions_with_context_cap(
                        stream,
                        prompt.token_ids.len(),
                        FIRERED_LLM_MAX_GENERATED_TOKENS,
                        stages.decoder.max_positions,
                    )
                    .map_err(contract_error)?;
                let capacity = LlmKvCacheCapacity::from_decoder_state(&state, stream)?
                    .validate_measured_logical_positions(positions)?;
                let end = prompt
                    .audio_pad_start_index
                    .checked_add(prompt.audio_pad_count)
                    .ok_or_else(|| {
                        FireRedLlmExecutorError::Prompt("audio pad position overflowed".into())
                    })?;
                let config = BuiltinSeq2SeqDecodePolicyConfigInput {
                    initial_prompt_tokens: prompt.token_ids.clone(),
                    eot_token_id: tokenizer.chatml_im_end_token_id,
                    vocab_size: stages.decoder.vocab_size,
                    max_generated_tokens: FIRERED_LLM_MAX_GENERATED_TOKENS,
                };
                let result: Result<Seq2SeqGreedyDecodeResult, _> = (|| {
                    let mut session = decoder.serial_session(
                        LlmPromptTokenInput {
                            token_ids: prompt.token_ids,
                            audio_rows: rows,
                            audio_positions: (prompt.audio_pad_start_index..end).collect(),
                        },
                        capacity,
                        &context.control,
                    )?;
                    run_builtin_seq2seq_decode_policy(
                        crate::arch::FIRERED_LLM_DECODE_POLICY_ID,
                        &config,
                        &(),
                        None,
                        &mut session,
                        &|ids| {
                            tokenizer.decode_text_token_ids(ids).map_err(|e| {
                                Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                                    reason: e.to_string(),
                                }
                            })
                        },
                        &context.control,
                        context.decode_work_progress_observer(),
                        context.unstable_decode_text_observer(),
                    )
                })();
                decoder.release_session_scoped_buffers();
                Ok(result?)
            },
        )?;
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription::single_segment(
                result.text.trim().to_owned(),
                seconds,
                Vec::new(),
                None,
            ),
            carry_context: None,
            decode_truncation: result.stop_reason.into_decode_truncation(None),
        })
    }

    fn execute_streaming_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request, true)
            .map_err(request.executor_error(STREAMING_EXECUTOR_ID))
    }
}

impl GgmlAsrViewExecutor for FireRedLlmGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, id: &str) {
        self.0.evict(id);
    }
    fn executor_id(&self) -> &'static str {
        EXECUTOR_ID
    }
    fn supports_phrase_bias(&self) -> bool {
        false
    }
    fn decoder_state_contract(
        &self,
        _: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_firered_llm_decoder_state,
                super::capacity::FIRERED_LLM_DECODER_STATE_STREAMS,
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

impl GgmlAsrStreamingExecutor for FireRedLlmGgmlExecutor {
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
            crate::arch::FIRERED_LLM_GGML_ADAPTER_ID,
            "firered-llm",
            request,
            STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT,
            Self::execute_streaming_view,
        )
    }
    fn unload_idle_state(&self) {
        self.0.clear();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_lanes_without_room_for_both_stages_reload_the_decoder() {
        use super::{
            GgmlCpuGraphBackend::{Cpu, Gpu, Metal},
            splits_stages,
        };
        for chunks in [None, Some(1), Some(8)] {
            assert!(!splits_stages(Metal, || false, false, chunks));
            assert!(!splits_stages(Cpu, || true, false, chunks));
            assert!(splits_stages(Cpu, || false, false, chunks));
            assert!(splits_stages(Gpu, || true, false, chunks));
        }
        assert!(!splits_stages(Gpu, || true, true, Some(1)));
        assert!(splits_stages(Gpu, || true, true, Some(2)));
    }

    #[test]
    #[ignore = "requires OPENASR_FIRERED_LLM_PACK"]
    fn reference_transcripts() {
        let pack = crate::testing::external_test_fixture_path(
            "OPENASR_FIRERED_LLM_PACK",
            "FireRed2 LLM .oasr pack",
        )
        .unwrap();
        let backend = crate::NativeBackend::for_pack_test();
        for (wav, expected) in [
            (
                "jfk.wav",
                "and so my fellow americans ask not what your country can do for you ask what you can do for your country",
            ),
            (
                "zh_sample.wav",
                "今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我通常会读书或者看一部电影放松一下",
            ),
            (
                "en_zh_mixed.wav",
                "and so my fellow americans ask not 今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开",
            ),
        ] {
            let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures")
                .join(wav);
            let (text, _, _) = backend.transcribe_pack_fixture(
                pack.clone(),
                crate::arch::FIRERED_LLM_GGML_ARCHITECTURE_ID,
                path,
                crate::models::ggml_asr_executor::GgmlAsrBackendPreference::CpuOnly,
            );
            assert_eq!(text, expected);
        }
    }
}
