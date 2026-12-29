//! NVIDIA Canary-180M-Flash: FastConformer encoder and Transformer decoder.
//!
//! The Stage 1 runtime selects an ASR language with a nine-token Canary2
//! prompt and detokenizes through the aggregate SentencePiece vocabulary.

pub(crate) mod decoder_graph;
pub(crate) mod decoder_weights;
pub(crate) mod encoder_graph;
pub(crate) mod encoder_weights;
pub(crate) mod executor;
pub(crate) mod frontend;
pub(crate) mod graph_config;
pub(crate) mod package_import;
pub(crate) mod prompt;
pub(crate) mod runtime_contract;
pub(crate) mod tokenizer;

pub use package_import::{
    CanaryImportRequest, CanaryImportResult, CanaryQuantizationMode,
    convert_local_canary_source_to_runtime_pack,
};
