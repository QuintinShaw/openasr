//! The 36L Qwen2 backbone stage: loads `blk.N.*` projections (qkv bias on, no
//! QK-norm -- the same shape `firered_llm::llm_transformer` already
//! parameterizes `crate::nn::causal_lm::load_qwen_family_llm_layer_attention_projection_generic`
//! for) and drives them through `crate::nn::causal_lm::Qwen3AsrLlmWholeDecoderGraphExecutor`
//! for prefill + single-token decode, exactly mirroring
//! `firered_llm::llm_transformer`'s shape (see that module's doc comment for
//! why GPU/HIP prefill-chunk tuning is deliberately not replicated here, and
//! for why decode DOES go through `run_step_auto`'s persistent-graph reuse on
//! Metal/single-GPU: this ~8B decoder has the same host-graph-construction-
//! bound decode profile as firered2-llm).

use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufTensorDataReader, ResolvedFamilyRuntimeInput};
use crate::nn::causal_lm::audio_decoder::{
    AudioDecoderError, AudioDecoderMetadata, LegacyAudioDecoderMetadata, QwenAudioDecoder,
};
use crate::nn::causal_lm::{
    QwenDecoderContractGeometry, QwenDecoderTail, QwenPreparedDecoderGraphCompileRequest,
    QwenWholeDecoderPlan, compile_qwen_whole_decoder_graph_from_prepared_plan_with_native_gqa,
    load_qwen_decoder_tail_from_contract, quoted_qwen_decoder_system_memory_bytes,
};

use super::runtime_contract::{MimoLlmMetadata, mimo_asr_qwen_decoder_contract};

pub(crate) fn quoted_mimo_llm_decoder_system_memory_bytes(
    reader: &GgufTensorDataReader,
    metadata: &MimoLlmMetadata,
    backend: GgmlCpuGraphBackend,
) -> Result<(u64, u64), String> {
    let contract = mimo_asr_qwen_decoder_contract(metadata).map_err(|error| error.to_string())?;
    quoted_qwen_decoder_system_memory_bytes(reader, &contract, backend)
}

pub(crate) type MimoLlmDecoderRuntime = QwenAudioDecoder<MimoLlmMetadata>;

impl AudioDecoderMetadata for MimoLlmMetadata {
    const FAMILY: &'static str = "mimo-asr";
    const COMPONENT: &'static str = "mimo-asr backbone";

    fn rope_theta(&self) -> f32 {
        self.rope_theta
    }
}

impl LegacyAudioDecoderMetadata for MimoLlmMetadata {
    const HOST_KV_LABEL: &'static str = "mimo-asr.decoder.self-kv.host";

    fn geometry(&self) -> QwenDecoderContractGeometry {
        super::runtime_contract::mimo_asr_qwen_decoder_geometry(self)
    }
}

impl MimoLlmDecoderRuntime {
    pub(crate) fn new_from_preflight(
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        metadata: MimoLlmMetadata,
        resolved_runtime: ResolvedFamilyRuntimeInput,
    ) -> Result<Self, AudioDecoderError> {
        let backend = resolved_runtime.backend();
        let reader =
            crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(preflight)
                .map_err(|error| {
                    AudioDecoderError::TensorReadFailed(
                        MimoLlmMetadata::COMPONENT,
                        error.to_string(),
                    )
                })?;
        // Bind the Qwen decoder contract exactly once for plan + tail + compile.
        let contract = mimo_asr_qwen_decoder_contract(&metadata).map_err(|error| {
            AudioDecoderError::TensorReadFailed(MimoLlmMetadata::COMPONENT, error.to_string())
        })?;
        let decoder_plan =
            QwenWholeDecoderPlan::for_qwen_family(&reader, &contract).map_err(|error| {
                AudioDecoderError::TensorReadFailed(MimoLlmMetadata::COMPONENT, error.to_string())
            })?;
        let QwenDecoderTail {
            logits_head,
            token_embedding,
        } = load_qwen_decoder_tail_from_contract(
            &reader,
            &contract,
            metadata.rms_norm_epsilon,
            backend,
        )
        .map_err(Self::map_tail_load_error)?;
        // Keep the output projection in the same static arena as the resident
        // decoder graph so Metal/GPU decode can return a device-side top-1
        // token per step instead of building a separate full-vocab logits
        // graph and reading the whole row back to the host -- mirrors
        // `moss_transcribe_diarize::llm_decoder`'s identical wiring (mimo's
        // registered policy has no suppression or phrase bias, so the shared
        // driver can always honor the hint).
        let whole_decoder = compile_qwen_whole_decoder_graph_from_prepared_plan_with_native_gqa(
            QwenPreparedDecoderGraphCompileRequest {
                plan: &decoder_plan,
                preflight,
                rms_norm_epsilon: metadata.rms_norm_epsilon,
                fused_logits_head: logits_head.fused_top1_spec(),
                token_embedding: token_embedding.device_graph_spec(),
                resolved_runtime,
            },
        )
        .map_err(|error| {
            AudioDecoderError::GraphFailed(MimoLlmMetadata::COMPONENT, error.to_string())
        })?;
        // The graph constructor has copied/bound every planned tensor handle;
        // release the heap-heavy transient plan before materializing the token
        // embedding so construction peak follows the quoted phase topology.
        // (Tail load already ran above so the peak topology is logits-then-graph;
        // dropping the plan still frees layer-plan heap before the runtime is
        // retained.)
        drop(decoder_plan);
        Self::from_graph(
            whole_decoder,
            logits_head,
            token_embedding,
            metadata,
            backend,
        )
    }
}
