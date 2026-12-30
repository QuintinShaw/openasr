use super::decoder::load_qwen3_llm_logits_head_from_reader_with_output_tensor;
use super::runtime_contract::Qwen3AsrExecutionMetadata;
use super::tensor_names::{OUTPUT_WEIGHT, llm_layer_tensor_names};
use crate::GgmlRuntimeSource;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufTensorDataReader};
use crate::nn::causal_lm::{
    DEFAULT_RMS_NORM_EPSILON, Qwen3AsrLlmLayerAttentionProjection,
    Qwen3AsrLlmLayerAttentionProjectionGeneric, Qwen3AsrLlmLogitsHead, Qwen3AsrLlmLogitsHeadError,
    Qwen3AsrLlmTransformerError, QwenFamilyLlmLayerTensorNames,
    load_qwen_family_llm_layer_attention_projection_generic,
};

pub(crate) fn load_qwen3_llm_layer_attention_projection(
    reader: &GgufTensorDataReader,
    metadata: Qwen3AsrExecutionMetadata,
    layer_index: usize,
) -> Result<Qwen3AsrLlmLayerAttentionProjection, Qwen3AsrLlmTransformerError> {
    Ok(Qwen3AsrLlmLayerAttentionProjection::Generic(
        load_qwen3_llm_layer_attention_projection_generic(reader, metadata, layer_index)?,
    ))
}

pub(crate) fn load_qwen3_llm_attention_projections_from_reader(
    reader: &GgufTensorDataReader,
    metadata: Qwen3AsrExecutionMetadata,
) -> Result<Vec<Qwen3AsrLlmLayerAttentionProjection>, Qwen3AsrLlmTransformerError> {
    let mut projections = Vec::with_capacity(metadata.llm_layers);
    for layer_index in 0..metadata.llm_layers {
        let projection = load_qwen3_llm_layer_attention_projection(reader, metadata, layer_index)?;
        projections.push(projection);
    }
    Ok(projections)
}

fn load_qwen3_llm_layer_attention_projection_generic(
    reader: &GgufTensorDataReader,
    metadata: Qwen3AsrExecutionMetadata,
    layer_index: usize,
) -> Result<Qwen3AsrLlmLayerAttentionProjectionGeneric, Qwen3AsrLlmTransformerError> {
    let names = llm_layer_tensor_names(layer_index);
    load_qwen_family_llm_layer_attention_projection_generic(
        reader,
        QwenFamilyLlmLayerTensorNames {
            attn_norm_name: names.attn_norm_weight,
            attn_q_name: names.attn_q_weight,
            attn_k_name: names.attn_k_weight,
            attn_v_name: names.attn_v_weight,
            attn_output_name: names.attn_output_weight,
            // Qwen3-ASR always has QK-norm and never has attention bias.
            q_norm_name: Some(names.attn_q_norm_weight),
            k_norm_name: Some(names.attn_k_norm_weight),
            q_bias_name: None,
            k_bias_name: None,
            v_bias_name: None,
            ffn_norm_name: names.ffn_norm_weight,
            ffn_gate_name: names.ffn_gate_weight,
            ffn_up_name: names.ffn_up_weight,
            ffn_down_name: names.ffn_down_weight,
        },
        metadata.llm_d_model,
        metadata.llm_heads,
        metadata.llm_kv_heads,
        metadata.llm_head_dim,
        false,
    )
}

pub(crate) fn load_qwen3_llm_logits_head_from_reader(
    reader: &GgufTensorDataReader,
    _runtime_source: &GgmlRuntimeSource,
    metadata: Qwen3AsrExecutionMetadata,
    backend: GgmlCpuGraphBackend,
) -> Result<Qwen3AsrLlmLogitsHead, Qwen3AsrLlmLogitsHeadError> {
    load_qwen3_llm_logits_head_from_reader_with_output_tensor(
        reader,
        _runtime_source,
        metadata,
        OUTPUT_WEIGHT,
        DEFAULT_RMS_NORM_EPSILON,
        backend,
    )
}
