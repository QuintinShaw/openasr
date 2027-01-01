//! Parakeet TDT combines a shared FastConformer encoder with a token-and-duration transducer.

pub mod package_import;
pub use package_import::{
    ParakeetTdtImportRequest, ParakeetTdtImportResult, ParakeetTdtQuantizationMode,
    convert_local_parakeet_tdt_source_to_runtime_pack,
};
mod device_decoder_graph;
pub(crate) mod encoder_graph;
pub(crate) mod encoder_weights;
pub(crate) mod executor;
pub(crate) mod graph_config;
pub(crate) mod greedy;
pub(crate) mod predictor;
pub(crate) mod runtime_contract;
pub(crate) mod tokenizer;
