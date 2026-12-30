mod decoder;
#[cfg(test)]
mod decoder_test_support;
#[cfg(test)]
mod decoder_tests;
#[cfg(test)]
pub(crate) use decoder_test_support::{
    load_qwen3_llm_attention_projections_from_reader, load_qwen3_llm_logits_head_from_reader,
};
mod audio_encoder;
mod batched_decode;
pub(crate) mod capacity;
mod decode_budget;
mod decode_prompt;
mod forced_aligner_align_text;
mod forced_aligner_import;
pub(crate) mod forced_aligner_pack;
mod forced_aligner_runtime;
mod frontend;
mod ggml_executor;
mod graph_config;
mod greedy_decode;
mod llm_prefill;
pub(crate) mod lora;
mod package_import;
mod prepared_runtime;
pub(crate) mod rumble;
pub(crate) mod runtime_contract;
mod tensor_names;
mod token_embedding;
mod tokenizer;

pub(crate) use audio_encoder::{
    Qwen3AsrAudioEncoderWeights, load_qwen3_audio_encoder_weights_from_reader,
};
pub(crate) use forced_aligner_align_text::word_list_for_language;
pub(crate) use forced_aligner_import::forced_aligner_tensor_role;
pub use forced_aligner_import::{
    QWEN3_FORCED_ALIGNER_GGML_ARCHITECTURE_ID, QWEN3_FORCED_ALIGNER_MODEL_FAMILY,
    Qwen3ForcedAlignerLocalSourceError, Qwen3ForcedAlignerLocalSourceImportRequest,
    Qwen3ForcedAlignerLocalSourceImportRuntimeResult,
    convert_local_qwen_forced_aligner_source_to_runtime_pack,
};
pub(crate) use forced_aligner_runtime::{
    ForcedAlignItem, ForcedAlignerProgressEvent, Qwen3ForcedAlignerSession,
    validate_forced_aligner_quantization_contract, validate_forced_aligner_runtime_pack_contract,
    verify_forced_aligner_pack,
};
pub(crate) use frontend::{Qwen3AsrMelFrontendPlan, load_qwen3_mel_frontend_plan_from_reader};
pub(crate) use ggml_executor::{Qwen3AsrGgmlExecutor, qwen_serial_decoder_runtime};
pub(crate) use package_import::TENSOR_QUANTIZATION_CONTRACT;
pub use package_import::{
    Qwen3AsrLocalSourceError, Qwen3AsrLocalSourceImportRequest,
    Qwen3AsrLocalSourceImportRuntimeResult, Qwen3AsrRuntimeQuantizationMode,
    convert_local_qwen_source_to_runtime_pack,
};
pub(crate) use prepared_runtime::{
    Qwen3AsrPreparedRuntime, Qwen3AsrPreparedRuntimeError, build_qwen_prepared_runtime,
};
#[cfg(test)]
pub(crate) use token_embedding::load_qwen3_token_embedding_table_from_reader;
pub(crate) use tokenizer::Qwen3AsrTokenizer;

pub const QWEN3_ASR_MODEL_FAMILY: &str = "qwen3-asr";
