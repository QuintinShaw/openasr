//! Shared FireRed Conformer components for encoder-only and AED runtimes.

#[path = "firered_encoder_support/frontend.rs"]
pub(crate) mod frontend;
#[path = "firered_encoder_support/graph.rs"]
pub(crate) mod graph;
#[path = "firered_encoder_support/graph_config.rs"]
pub(crate) mod graph_config;
#[path = "firered_encoder_support/weights.rs"]
mod weights;

pub(crate) const FIRERED_ENCODER_N_LAYERS_KEY: &str = "firered.encoder.n_layers";
pub(crate) const FIRERED_ENCODER_D_MODEL_KEY: &str = "firered.encoder.d_model";
pub(crate) const FIRERED_ENCODER_N_HEADS_KEY: &str = "firered.encoder.n_heads";
pub(crate) const FIRERED_ENCODER_HEAD_DIM_KEY: &str = "firered.encoder.head_dim";
pub(crate) const FIRERED_ENCODER_FFN_DIM_KEY: &str = "firered.encoder.ffn_dim";
pub(crate) const FIRERED_ENCODER_CONV_KERNEL_KEY: &str = "firered.encoder.conv_kernel";
pub(crate) const FIRERED_ENCODER_SUBSAMPLE_CHANNELS_KEY: &str =
    "firered.encoder.subsample_channels";
pub(crate) const FIRERED_ENCODER_SUBSAMPLE_OUT_DIM_KEY: &str = "firered.encoder.subsample_out_dim";
pub(crate) const FIRERED_ENCODER_FEATURE_DIM_KEY: &str = "firered.encoder.feature_dim";
pub(crate) const FIRERED_ENCODER_PE_LEN_KEY: &str = "firered.encoder.pe_len";

/// Encoder geometry only; pack admission and decoder metadata stay family-owned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FireRedEncoderMetadata {
    pub encoder_n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub encoder_ffn_dim: usize,
    pub conv_kernel: usize,
    pub subsample_channels: usize,
    pub subsample_out_dim: usize,
    pub feature_dim: usize,
    /// Relative-position table rows (`2 * max_frames - 1`, odd).
    pub encoder_pe_len: usize,
}
