//! Cohere Transcribe 2 and Nano share the same encoder-decoder and prompt protocol.
mod graph;
pub mod package_import;
pub(crate) use package_import::TENSOR_QUANTIZATION_CONTRACT;
pub use package_import::{
    CohereV2LocalSourceError, CohereV2LocalSourceImportRequest, CohereV2LocalSourceImportResult,
    CohereV2RuntimeQuantizationMode, convert_local_cohere_v2_source_to_runtime_pack,
};
pub(crate) mod runtime_contract;

mod capacity;
mod ggml_executor;
pub(crate) mod longform;
mod prepared_runtime;
pub(crate) use ggml_executor::{ADAPTER_ID, CohereV2Executor, EXECUTOR_ID};

mod weight_owner;
