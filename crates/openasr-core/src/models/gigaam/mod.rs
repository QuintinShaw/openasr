//! GigaAM-v4 Zapformer with CTC or RNN-T and raw/E2E heads.
pub use package_import::{
    GigaamImportRequest, GigaamImportResult, GigaamQuantizationMode,
    convert_local_gigaam_source_to_runtime_pack,
};
pub(crate) mod architecture;
pub(crate) mod attention;
pub(crate) mod attention_stream;
pub(crate) mod convolution_stream;
pub(crate) mod decode;
mod encoder_bind;
mod encoder_load;
pub(crate) mod encoder_stream;
mod encoder_weights;
pub(crate) mod executor;
mod ffn_permutation;
pub(crate) mod frame_execution;
#[cfg(test)]
mod frame_execution_test;
pub(crate) mod frontend;
pub(crate) mod frontend_graph;
pub(crate) mod frontend_stream;
mod graph_host;
mod graph_readback;
pub(crate) mod head_load;
pub(crate) mod head_weights;
pub(crate) mod heads;
mod history;
mod longform;
#[cfg(test)]
mod native_matmul;
mod output;
pub(crate) mod package_import;
mod publication;
#[cfg(test)]
mod quality_test;
pub(crate) mod quantization;
pub(crate) mod runtime_contract;
mod runtime_owner;
mod runtime_stream;
pub(crate) mod stack;
pub(crate) mod stream_limit;
mod stream_masks;
pub(crate) mod stream_packet;
pub(crate) mod stream_state;
pub(crate) mod streaming_graph;
pub(crate) mod tensor_names;
pub(crate) mod tokenizer;
pub(crate) mod zapformer_graph;
