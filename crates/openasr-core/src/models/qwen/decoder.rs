use super::runtime_contract::{Qwen3AsrExecutionMetadata, qwen3_asr_decoder_contract};
use super::tensor_names::OUTPUT_NORM_WEIGHT;
use crate::GgmlRuntimeSource;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufTensorDataReader};
use crate::nn::causal_lm::{
    Qwen3AsrLlmLogitsHead, Qwen3AsrLlmLogitsHeadError, Qwen3AsrLlmTransformerError,
    QwenWholeDecoderPlan, load_llm_logits_head_from_reader_with_tensor_names,
};

impl QwenWholeDecoderPlan {
    pub(crate) fn for_qwen3_asr(
        reader: &GgufTensorDataReader,
        metadata: Qwen3AsrExecutionMetadata,
    ) -> Result<Self, Qwen3AsrLlmTransformerError> {
        let contract =
            qwen3_asr_decoder_contract(reader.tensor_index(), metadata).map_err(|error| {
                Qwen3AsrLlmTransformerError::InvalidTensorShape {
                    tensor_name: "<qwen3-asr decoder contract>".to_string(),
                    shape: "[]".to_string(),
                    reason: error.to_string(),
                }
            })?;
        Self::for_qwen_family(reader, &contract)
    }
}

pub(crate) fn load_qwen3_llm_logits_head_from_reader_with_output_tensor(
    reader: &GgufTensorDataReader,
    _runtime_source: &GgmlRuntimeSource,
    metadata: Qwen3AsrExecutionMetadata,
    output_weight_tensor_name: &'static str,
    rms_norm_epsilon: f32,
    backend: GgmlCpuGraphBackend,
) -> Result<Qwen3AsrLlmLogitsHead, Qwen3AsrLlmLogitsHeadError> {
    load_llm_logits_head_from_reader_with_tensor_names(
        reader,
        metadata.llm_d_model,
        metadata.vocab_size,
        OUTPUT_NORM_WEIGHT,
        output_weight_tensor_name,
        rms_norm_epsilon,
        backend,
    )
}
