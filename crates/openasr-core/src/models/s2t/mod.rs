//! facebook/s2t-small-librispeech-asr (`speech_to_text`) model family.
//!
//! Kaldi 80-mel fbank + utterance CMVN -> 2x Conv1d (k=5, s=2) + GLU ->
//! sinusoidal positions -> 12 pre-norm ReLU transformer encoder layers ->
//! 6 pre-norm ReLU transformer decoder layers (self + cross attention, tied
//! token embedding/output projection) -> 10000-token SPM BPE detokenizer.
//!
//! The family reuses the shared Kaldi fbank engine, shared SPM detokenizer,
//! shared `nn::encoder::transformer_layer`, shared `nn::decoder::seq2seq_layer`,
//! and the shared seq2seq greedy decode driver. The shared files (descriptor,
//! inventory, CLI registration, integration tests) are owned by the main
//! integrator; worker-owned modules keep the pack+encoder and decoder+executor
//! halves disjoint.

pub(crate) mod decoder_graph;
pub(crate) mod decoder_weights;
pub(crate) mod encoder_graph;
pub(crate) mod encoder_weights;
pub(crate) mod executor;
pub(crate) mod frontend;
pub(crate) mod graph_config;
pub mod package_import;
pub(crate) mod runtime_contract;
pub(crate) mod tokenizer;

pub use package_import::{
    S2tImportRequest, S2tImportResult, S2tQuantizationMode,
    convert_local_s2t_source_to_runtime_pack,
};
