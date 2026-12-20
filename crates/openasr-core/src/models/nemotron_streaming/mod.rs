//! NVIDIA Nemotron 3.5 ASR Streaming, 320 ms cache-aware RNN-T.
mod architecture;
pub(crate) mod executor;
mod framing;
mod frontend;
mod graph;
pub(crate) mod package_import;
mod predictor;
mod runtime;
pub(crate) mod runtime_contract;
mod streaming_decoder;
mod subsampling;
mod tensors;
mod tokenizer;
pub use package_import::{
    NemotronStreamingImportRequest, NemotronStreamingImportResult,
    NemotronStreamingQuantizationMode, convert_local_nemotron_streaming_source_to_runtime_pack,
};

#[cfg(test)]
mod qualification;
