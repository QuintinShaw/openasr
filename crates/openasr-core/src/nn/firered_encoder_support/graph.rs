//! FireRed AED/LLM Conformer encoder graph.
//!
//! Faithfully reproduces `fireredasr/models/module/conformer_encoder.py`
//! (`ConformerEncoder` / `RelPosEmbConformerBlock`, upstream FireRedTeam/
//! FireRedASR, verified against the actual checkpoint + reference inference
//! run for this port): Conv2d 4x subsampling (context-pad 6 zero frames first)
//! -> 16x macaron-FFN + rel-pos MHSA (per-projection q/k/v LayerNorm, no
//! attention biases) + GLU depthwise-conv (LayerNorm mid-block, no conv
//! biases) + macaron-FFN -> final affine LayerNorm per block.
//!
//! This is NOT built on the shared `nn::encoder::conformer_block` composer:
//! that block assumes ONE shared pre-attention LayerNorm feeding q/k/v and
//! biased attention/conv projections, whereas firered-aed normalizes q, k, v
//! with three *independent* LayerNorms (same input, different affine params)
//! and does not use those projection biases. Keep the FireRed composition
//! here and share the lower-level attention, position, FFN, norm, and
//! convolution primitives.

use thiserror::Error;

use crate::ggml_runtime::{
    GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlLoadedWeightBindingIdentity,
    GgmlLoadedWeightContext, GgmlStaticTensor, GgmlStaticTensorArena, GgufRuntimeSourcePreflight,
};
use crate::models::native_execution_services::{
    current_execution_cache_attempt_id, current_execution_lane_key, current_runtime_receipts,
};
use crate::models::runtime_receipts::RuntimeOwnerGuard;
use crate::nn::attn::{
    AttentionHeadLayout, AttentionReshapeSteps, AttentionValueMergeSteps,
    RelativePositionAttentionInputs, RelativePositionAttentionSteps, STANDARD_HEAD_PERMUTE_AXES,
    relative_position_attention_context, reshape_projection_to_attention_heads,
};
use crate::nn::conv::{
    Conv2dParams, ConvActivation, ConvBlockSteps, apply_conv_2d_bias_activation, reshape_bias_4d,
};
use crate::nn::encoder::{
    SinusoidalChannelLayout, build_sinusoidal_position_encoding_graph,
    relative_position_inverse_timescales,
};
use crate::nn::ffn::{
    FeedForwardActivation, FeedForwardResidualSteps, apply_feed_forward_residual,
};
use crate::nn::norm::{AffineLayerNormSteps, apply_affine_layer_norm};

use super::FireRedEncoderMetadata;
use super::graph_config::firered_encoder_graph_config;
use super::weights::{
    FireRedEncoderLayerWeights, FireRedEncoderWeights, FireRedEncoderWeightsError,
};

const FIRERED_ENCODER_LAYER_NORM_EPSILON: f32 = 1.0e-5;
/// `Conv2dSubsampling.context = left_context(3) + 1 + right_context(3)`; the
/// encoder pads the time axis by `context - 1` zero frames before the stem
/// (`fireredasr` `ConformerEncoder.forward(..., pad=True)`).
const SUBSAMPLE_CONTEXT_PAD_FRAMES: usize = 6;
/// Two valid convolutions (kernel 3, stride 2) need seven original frames
/// for one unmasked encoder position: (1 - 1) * 2 + 3, then (3 - 1) * 2 + 3.
pub(crate) const MIN_ENCODER_INPUT_FRAMES: usize = 7;

/// Starts a diagnostic component owner for a FireRed graph runtime. The receipt
/// is deliberately independent of admission and carries only the keyed content
/// and exact execution-lane projections; native ownership remains with the
/// runtime's ordinary drop order.
pub(crate) fn start_firered_component_receipt(
    component: &'static str,
    content_id: &str,
    backend: crate::ggml_runtime::GgmlCpuGraphBackend,
) -> Option<RuntimeOwnerGuard> {
    let collector = current_runtime_receipts()?;
    if !collector.is_available() {
        return None;
    }
    let lane = current_execution_lane_key(backend).receipt_projection(&collector);
    let descriptor = collector.owner_descriptor(
        component,
        Some(content_id),
        Some("firered-runtime-component"),
        lane,
    )?;
    Some(collector.start_owner(descriptor, current_execution_cache_attempt_id()))
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FireRedEncoderOutput {
    pub frame_count: usize,
    #[cfg(test)]
    pub hidden_size: usize,
    /// Row-major `[frame][hidden]`, contiguous f32.
    pub rows: Vec<f32>,
}

#[derive(Debug, Error)]
pub(crate) enum FireRedEncoderError {
    #[error("firered-aed encoder weights: {0}")]
    Weights(#[from] FireRedEncoderWeightsError),
    #[error("firered-aed encoder requires at least one input frame")]
    EmptyInput,
    #[error("firered-aed encoder graph construction failed at '{step}': {source}")]
    GraphBuildFailed {
        step: &'static str,
        #[source]
        source: GgmlCpuGraphError,
    },
    #[error("firered-aed encoder graph execution failed: {reason}")]
    GraphExecutionFailed { reason: String },
    #[error("firered-aed encoder shape overflowed")]
    ShapeOverflow,
}

fn map_err(step: &'static str, source: GgmlCpuGraphError) -> FireRedEncoderError {
    FireRedEncoderError::GraphBuildFailed { step, source }
}

fn conv_out_dim(input: usize, kernel: usize, stride: usize) -> Result<usize, FireRedEncoderError> {
    input
        .checked_sub(kernel)
        .and_then(|v| v.checked_div(stride))
        .and_then(|v| v.checked_add(1))
        .ok_or(FireRedEncoderError::ShapeOverflow)
}

/// Owns the encoder's mmap'd weight context plus the ggml graph runner across
/// calls, so the executor-owned runtime actor pool can reuse the same runtime
/// across transcriptions on this pack instead of
/// re-loading the GGUF weight context from scratch each time -- the encoder
/// forward itself stays a fresh single-shot graph per call (no incremental
/// reuse across time steps, matching cohere's/parakeet's shape).
pub(crate) struct FireRedEncoderGraphRuntime {
    runner: GgmlCpuGraphRunner,
    _loaded: GgmlLoadedWeightContext,
    relative_position_arena: GgmlStaticTensorArena,
    relative_position_inverse_timescales: GgmlStaticTensor,
    weights: FireRedEncoderWeights,
    metadata: FireRedEncoderMetadata,
    /// Dropped after the native runner, loaded binding, and weight descriptors.
    _receipt_owner: Option<RuntimeOwnerGuard>,
}

impl FireRedEncoderGraphRuntime {
    /// Exact engine-requested Rust capacity retained by one prepared encoder
    /// runtime. Native ggml contexts, weight buffers, and graph workspaces are
    /// admitted by the backend allocation layer and are deliberately not
    /// charged a second time here.
    pub(crate) fn system_memory_quote(
        metadata: impl Into<FireRedEncoderMetadata>,
        pack_content_id: &str,
    ) -> Result<crate::models::system_memory_owner::SystemMemoryAllocationQuote, String> {
        let retained = FireRedEncoderWeights::quoted_retained_system_memory_bytes(
            metadata.into().encoder_n_layers,
        )?;
        crate::models::system_memory_owner::SystemMemoryAllocationQuote::new(
            format!("firered-aed-encoder-runtime:{pack_content_id}"),
            retained,
            retained,
        )
        .map_err(|error| error.to_string())
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        self.weights.retained_system_memory_bytes()
    }

    pub(crate) fn graph_lane(&self) -> (crate::ggml_runtime::GgmlCpuGraphBackend, bool) {
        (self.runner.backend_kind(), self.runner.uses_scheduler())
    }

    pub(crate) fn loaded_weight_binding_identity(&self) -> GgmlLoadedWeightBindingIdentity {
        self.runner.loaded_weight_binding_identity(&self._loaded)
    }

    #[cfg(test)]
    pub(crate) fn new(
        preflight: &GgufRuntimeSourcePreflight,
        metadata: impl Into<FireRedEncoderMetadata>,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self, FireRedEncoderError> {
        Self::new_from_preflight(preflight, metadata, backend)
    }

    pub(crate) fn new_from_preflight(
        preflight: &GgufRuntimeSourcePreflight,
        metadata: impl Into<FireRedEncoderMetadata>,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self, FireRedEncoderError> {
        let metadata = metadata.into();
        let runner = GgmlCpuGraphRunner::new(firered_encoder_graph_config(backend))
            .map_err(|source| map_err("runner_init", source))?;
        let loaded = runner
            .load_gguf_weight_context_from_preflight(preflight)
            .map_err(|source| map_err("load_gguf_weight_context", source))?;
        let weights = FireRedEncoderWeights::load(&loaded, metadata.encoder_n_layers)?;
        let mut relative_position_arena = runner
            .start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(1))
            .map_err(|source| map_err("relative_position_arena", source))?;
        let relative_position_inv = relative_position_arena
            .new_tensor_2d_f32(
                1,
                metadata.d_model / 2,
                "firered_relative_position_inverse_timescales",
            )
            .map_err(|source| map_err("relative_position_inverse_timescales", source))?;
        relative_position_arena
            .set_f32_slice(
                relative_position_inv,
                &relative_position_inverse_timescales(metadata.d_model),
                "firered_relative_position_inverse_timescales",
            )
            .map_err(|source| map_err("upload_relative_position_inverse_timescales", source))?;
        let receipt_owner = start_firered_component_receipt(
            "firered-conformer-encoder",
            preflight.runtime_source.content_id(),
            backend,
        );
        Ok(Self {
            runner,
            _loaded: loaded,
            relative_position_arena,
            relative_position_inverse_timescales: relative_position_inv,
            weights,
            metadata,
            _receipt_owner: receipt_owner,
        })
    }

    pub(crate) fn encode(
        &mut self,
        cmvn_features: &[f32],
        n_frames: usize,
    ) -> Result<FireRedEncoderOutput, FireRedEncoderError> {
        encode_firered_audio_embeddings(
            &mut self.runner,
            self.relative_position_arena
                .graph_tensor(self.relative_position_inverse_timescales),
            &self.weights,
            self.metadata,
            cmvn_features,
            n_frames,
        )
    }

    pub(crate) fn release_transient_compute_memory(&mut self) -> Result<(), FireRedEncoderError> {
        self.runner
            .release_transient_scheduler_working_set()
            .map_err(|source| map_err("release_transient_scheduler_working_set", source))
    }
}

/// Post-subsampling encoder time-frame count the 2x Conv2d(k3,s2) stem
/// produces for `n_frames` raw (pre-context-pad) fbank frames -- the same
/// time-axis arithmetic `encode_firered_audio_embeddings` runs, factored
/// out so a caller can predict the frame count a window will encode to
/// *before* building the graph (see `FireRedAedGgmlExecutor`'s PE-capacity
/// preflight check, which must reject an oversized window with a typed error
/// rather than let it reach `ggml_prepare_outputs` and fail on an opaque
/// allocation error).
pub(crate) fn predicted_encoder_time_frames(n_frames: usize) -> Result<usize, FireRedEncoderError> {
    if n_frames == 0 {
        return Err(FireRedEncoderError::EmptyInput);
    }
    let padded_frames = n_frames
        .checked_add(SUBSAMPLE_CONTEXT_PAD_FRAMES)
        .ok_or(FireRedEncoderError::ShapeOverflow)?;
    valid_encoder_time_frames(padded_frames)
}

pub(crate) fn valid_encoder_time_frames(n_frames: usize) -> Result<usize, FireRedEncoderError> {
    conv_out_dim(conv_out_dim(n_frames, 3, 2)?, 3, 2)
}

/// Run the full encoder forward pass in a single ggml graph (no incremental
/// reuse -- matches cohere's/parakeet's single-shot encoder shape) against an
/// already-loaded runner/weights pair.
fn encode_firered_audio_embeddings(
    runner: &mut GgmlCpuGraphRunner,
    relative_position_inverse_timescales: crate::ggml_runtime::GgmlCpuTensor<'_>,
    weights: &FireRedEncoderWeights,
    metadata: FireRedEncoderMetadata,
    cmvn_features: &[f32],
    n_frames: usize,
) -> Result<FireRedEncoderOutput, FireRedEncoderError> {
    if n_frames == 0 {
        return Err(FireRedEncoderError::EmptyInput);
    }
    let feature_dim = metadata.feature_dim;
    if cmvn_features.len() != n_frames * feature_dim {
        return Err(FireRedEncoderError::ShapeOverflow);
    }

    // Zero-pad the time axis by `context - 1` frames (matches
    // `F.pad(padded_input, (0,0,0,context-1))`), then run the 2x Conv2d(k3,s2)
    // stem.
    let padded_frames = n_frames
        .checked_add(SUBSAMPLE_CONTEXT_PAD_FRAMES)
        .ok_or(FireRedEncoderError::ShapeOverflow)?;
    let mut padded = vec![0.0_f32; padded_frames * feature_dim];
    padded[..cmvn_features.len()].copy_from_slice(cmvn_features);

    let conv1_freq = conv_out_dim(feature_dim, 3, 2)?;
    let conv2_freq = conv_out_dim(conv1_freq, 3, 2)?;
    if conv2_freq * metadata.subsample_channels != metadata.subsample_out_dim {
        return Err(FireRedEncoderError::ShapeOverflow);
    }
    let frame_count = valid_encoder_time_frames(padded_frames)?;
    // Valid (unpadded) frame count: computed from the ORIGINAL (pre-context-pad)
    // frame count via the same subsampling arithmetic the upstream uses for
    // `input_lengths` (`(L-3)//2+1` twice) -- NOT from `padded_frames`. Frames
    // at/after this index are context-pad artifacts and must be masked out of
    // every layer's self-attention (upstream `src_mask`), or the last couple of
    // encoder frames leak zero-padded conv output into every frame's context.
    let valid_frame_count = valid_encoder_time_frames(n_frames)?.min(frame_count);

    let mut graph = runner.start_graph();
    let mel = graph
        .new_tensor_2d_f32(feature_dim, padded_frames, "firered_enc_mel")
        .map_err(|source| map_err("ggml_new_tensor_2d(mel)", source))?;
    graph
        .set_input(mel)
        .map_err(|source| map_err("ggml_set_input(mel)", source))?;

    let relative_position_count = frame_count
        .checked_mul(2)
        .and_then(|value| value.checked_sub(1))
        .ok_or(FireRedEncoderError::ShapeOverflow)?;
    let relative_positions = (0..relative_position_count)
        .map(|index| (frame_count - 1) as f32 - index as f32)
        .collect::<Vec<_>>();
    let position = graph
        .new_tensor_2d_f32(1, relative_position_count, "firered_enc_relative_positions")
        .map_err(|source| map_err("ggml_new_tensor_2d(relative_positions)", source))?;
    graph
        .set_input(position)
        .map_err(|source| map_err("ggml_set_input(relative_positions)", source))?;
    let pos_enc = build_sinusoidal_position_encoding_graph(
        &graph,
        relative_position_inverse_timescales,
        position,
        metadata.d_model / 2,
        relative_position_count,
        SinusoidalChannelLayout::Interleaved,
    )
    .map_err(|source| map_err("ggml_relative_position_encoding", source))?;

    // Additive self-attention key mask: 0.0 for valid (unpadded) key frames,
    // -inf for context-pad frames at/after `valid_frame_count`. Broadcasts
    // over the query and head dims (ggml_add allows size-1 broadcast dims).
    let key_mask_values: Vec<f32> = (0..frame_count)
        .map(|idx| {
            if idx < valid_frame_count {
                0.0
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    let key_mask = graph
        .new_tensor_3d_f32(frame_count, 1, 1, "firered_enc_key_mask")
        .map_err(|source| map_err("ggml_new_tensor_3d(key_mask)", source))?;
    graph
        .set_input(key_mask)
        .map_err(|source| map_err("ggml_set_input(key_mask)", source))?;

    // ----- Conv2d subsampling stem -----
    let subsample_params = Conv2dParams {
        stride_x: 2,
        stride_y: 2,
        padding_x: 0,
        padding_y: 0,
        dilation_x: 1,
        dilation_y: 1,
    };
    let mut state_4d = graph
        .reshape_4d(mel, feature_dim, padded_frames, 1, 1)
        .map_err(|source| map_err("ggml_reshape_4d(mel)", source))?;
    let conv1_bias_4d = reshape_bias_4d(
        &graph,
        weights.subsample_conv1_bias.as_graph_tensor(),
        metadata.subsample_channels,
        "ggml_reshape_4d(subsample_conv1_bias)",
        map_err,
    )?;
    state_4d = apply_conv_2d_bias_activation(
        &graph,
        weights.subsample_conv1_weight.as_graph_tensor(),
        state_4d,
        conv1_bias_4d,
        subsample_params,
        ConvActivation::Relu,
        ConvBlockSteps {
            conv: "ggml_conv_2d(subsample_conv1)",
            bias: "ggml_add(subsample_conv1_bias)",
            activation: "ggml_relu(subsample_conv1)",
        },
        map_err,
    )?;
    let conv2_bias_4d = reshape_bias_4d(
        &graph,
        weights.subsample_conv2_bias.as_graph_tensor(),
        metadata.subsample_channels,
        "ggml_reshape_4d(subsample_conv2_bias)",
        map_err,
    )?;
    state_4d = apply_conv_2d_bias_activation(
        &graph,
        weights.subsample_conv2_weight.as_graph_tensor(),
        state_4d,
        conv2_bias_4d,
        subsample_params,
        ConvActivation::Relu,
        ConvBlockSteps {
            conv: "ggml_conv_2d(subsample_conv2)",
            bias: "ggml_add(subsample_conv2_bias)",
            activation: "ggml_relu(subsample_conv2)",
        },
        map_err,
    )?;
    // state_4d is [freq(conv2_freq), time(frame_count), channel, 1]. PyTorch
    // does `x.transpose(1,2).contiguous().view(N,T,C*D)` (channel-major,
    // freq-minor): permute(0,2,1,3) puts freq first (fastest), channel next,
    // time last, so the reshape_2d merge yields flat index `c*conv2_freq+d`.
    let mut state = graph
        .permute(state_4d, 0, 2, 1, 3)
        .map_err(|source| map_err("ggml_permute(subsample_flatten)", source))?;
    state = graph
        .cont(state)
        .map_err(|source| map_err("ggml_cont(subsample_flatten)", source))?;
    state = graph
        .reshape_2d(state, metadata.subsample_out_dim, frame_count)
        .map_err(|source| map_err("ggml_reshape_2d(subsample_flatten)", source))?;
    state = graph
        .mul_mat(weights.subsample_out_weight.as_graph_tensor(), state)
        .map_err(|source| map_err("ggml_mul_mat(subsample_out)", source))?;
    state = graph
        .add(state, weights.subsample_out_bias.as_graph_tensor())
        .map_err(|source| map_err("ggml_add(subsample_out_bias)", source))?;

    // ----- 16x Conformer block -----
    for layer in &weights.layers {
        state = firered_conformer_block(
            &mut graph,
            state,
            pos_enc,
            key_mask,
            metadata,
            frame_count,
            layer,
        )?;
    }

    graph
        .set_output(state)
        .map_err(|source| map_err("ggml_set_output(encoder)", source))?;
    // Peak-RSS lever (mirrors the cohere/moonshine encoder path): allocate the
    // forward graph through the scheduler's gallocr (liveness-based buffer
    // REUSE) BEFORE uploading inputs, collapsing the per-conformer-layer
    // intermediate accumulation to the working-set peak instead of giving every
    // non-view tensor its own allocation. The three inputs below are marked
    // `set_input`, so gallocr keeps them live across the whole graph.
    graph
        .prepare_outputs_for_upload(&[state])
        .map_err(|source| map_err("ggml_prepare_outputs(encoder)", source))?;
    graph
        .set_f32_slice(mel, &padded, "firered_enc_mel")
        .map_err(|source| map_err("ggml_set_f32_slice(mel)", source))?;
    graph
        .set_f32_slice(
            position,
            &relative_positions,
            "firered_enc_relative_positions",
        )
        .map_err(|source| map_err("ggml_set_f32_slice(relative_positions)", source))?;
    graph
        .set_f32_slice(key_mask, &key_mask_values, "firered_enc_key_mask")
        .map_err(|source| map_err("ggml_set_f32_slice(key_mask)", source))?;

    let expected_len = frame_count
        .checked_mul(metadata.d_model)
        .ok_or(FireRedEncoderError::ShapeOverflow)?;
    let rows = graph
        .compute_output_f32(state, expected_len)
        .map_err(|error| FireRedEncoderError::GraphExecutionFailed {
            reason: error.to_string(),
        })?;

    Ok(FireRedEncoderOutput {
        frame_count,
        #[cfg(test)]
        hidden_size: metadata.d_model,
        rows,
    })
}

#[allow(clippy::too_many_lines)]
fn firered_conformer_block<'a>(
    graph: &mut crate::ggml_runtime::GgmlCpuGraphBuilder<'a>,
    input: crate::ggml_runtime::GgmlCpuTensor<'a>,
    pos_enc: crate::ggml_runtime::GgmlCpuTensor<'a>,
    key_mask: crate::ggml_runtime::GgmlCpuTensor<'a>,
    metadata: FireRedEncoderMetadata,
    n_frames: usize,
    layer: &FireRedEncoderLayerWeights,
) -> Result<crate::ggml_runtime::GgmlCpuTensor<'a>, FireRedEncoderError> {
    let d_model = metadata.d_model;
    let heads = metadata.n_heads;
    let head_dim = metadata.head_dim;
    let epsilon = FIRERED_ENCODER_LAYER_NORM_EPSILON;

    // ----- FF1 (macaron, scale 0.5) -----
    let ff1_norm = apply_affine_layer_norm(
        graph,
        input,
        epsilon,
        layer.ffn1_norm_weight.as_graph_tensor(),
        layer.ffn1_norm_bias.as_graph_tensor(),
        AffineLayerNormSteps {
            norm: "ggml_norm(layer_norm)",
            scale: "ffn1_norm",
            bias: "ffn1_norm",
        },
        map_err,
    )?;
    let mut state = apply_feed_forward_residual(
        graph,
        ff1_norm,
        input,
        FeedForwardActivation::Silu,
        Some(0.5),
        FeedForwardResidualSteps {
            activation: "ggml_silu(ffn1)",
            scale: Some("ggml_scale(ffn1_half)"),
            residual: "ggml_add(ffn1_residual)",
        },
        |graph, value| {
            let up = graph
                .mul_mat(layer.ffn1_up_weight.as_graph_tensor(), value)
                .map_err(|source| map_err("ggml_mul_mat(ffn1_up)", source))?;
            graph
                .add(up, layer.ffn1_up_bias.as_graph_tensor())
                .map_err(|source| map_err("ggml_add(ffn1_up_bias)", source))
        },
        |graph, value| {
            let down = graph
                .mul_mat(layer.ffn1_down_weight.as_graph_tensor(), value)
                .map_err(|source| map_err("ggml_mul_mat(ffn1_down)", source))?;
            graph
                .add(down, layer.ffn1_down_bias.as_graph_tensor())
                .map_err(|source| map_err("ggml_add(ffn1_down_bias)", source))
        },
        map_err,
    )?;
    let attn_input = state;

    // ----- Rel-pos self-attention: per-projection q/k/v LayerNorm, no biases -----
    let q_in = apply_affine_layer_norm(
        graph,
        state,
        epsilon,
        layer.attn_norm_q_weight.as_graph_tensor(),
        layer.attn_norm_q_bias.as_graph_tensor(),
        AffineLayerNormSteps {
            norm: "ggml_norm(layer_norm)",
            scale: "attn_norm_q",
            bias: "attn_norm_q",
        },
        map_err,
    )?;
    let k_in = apply_affine_layer_norm(
        graph,
        state,
        epsilon,
        layer.attn_norm_k_weight.as_graph_tensor(),
        layer.attn_norm_k_bias.as_graph_tensor(),
        AffineLayerNormSteps {
            norm: "ggml_norm(layer_norm)",
            scale: "attn_norm_k",
            bias: "attn_norm_k",
        },
        map_err,
    )?;
    let v_in = apply_affine_layer_norm(
        graph,
        state,
        epsilon,
        layer.attn_norm_v_weight.as_graph_tensor(),
        layer.attn_norm_v_bias.as_graph_tensor(),
        AffineLayerNormSteps {
            norm: "ggml_norm(layer_norm)",
            scale: "attn_norm_v",
            bias: "attn_norm_v",
        },
        map_err,
    )?;
    let q = graph
        .mul_mat(layer.attn_q_weight.as_graph_tensor(), q_in)
        .map_err(|source| map_err("ggml_mul_mat(attn_q)", source))?;
    let k = graph
        .mul_mat(layer.attn_k_weight.as_graph_tensor(), k_in)
        .map_err(|source| map_err("ggml_mul_mat(attn_k)", source))?;
    let v = graph
        .mul_mat(layer.attn_v_weight.as_graph_tensor(), v_in)
        .map_err(|source| map_err("ggml_mul_mat(attn_v)", source))?;
    let r = graph
        .mul_mat(layer.attn_pos_weight.as_graph_tensor(), pos_enc)
        .map_err(|source| map_err("ggml_mul_mat(attn_pos)", source))?;
    let q_u = graph
        .add(
            q,
            graph
                .reshape_1d(layer.attn_pos_bias_u.as_graph_tensor(), d_model)
                .map_err(|source| map_err("ggml_reshape_1d(attn_pos_bias_u)", source))?,
        )
        .map_err(|source| map_err("ggml_add(attn_pos_bias_u)", source))?;
    let q_v = graph
        .add(
            q,
            graph
                .reshape_1d(layer.attn_pos_bias_v.as_graph_tensor(), d_model)
                .map_err(|source| map_err("ggml_reshape_1d(attn_pos_bias_v)", source))?,
        )
        .map_err(|source| map_err("ggml_add(attn_pos_bias_v)", source))?;

    let attention_layout = AttentionHeadLayout {
        head_dim,
        attention_heads: heads,
        sequence_len: n_frames,
    };
    let q_u = reshape_projection_to_attention_heads(
        graph,
        q_u,
        attention_layout,
        STANDARD_HEAD_PERMUTE_AXES,
        false,
        AttentionReshapeSteps {
            reshape: "ggml_reshape_3d(attn_q_u)",
            permute: "ggml_permute(attn_q_u)",
            cont: "ggml_cont(attn_q_u)",
        },
        map_err,
    )?;
    let q_v = reshape_projection_to_attention_heads(
        graph,
        q_v,
        attention_layout,
        STANDARD_HEAD_PERMUTE_AXES,
        false,
        AttentionReshapeSteps {
            reshape: "ggml_reshape_3d(attn_q_v)",
            permute: "ggml_permute(attn_q_v)",
            cont: "ggml_cont(attn_q_v)",
        },
        map_err,
    )?;
    // No `ggml_cont` on `k_heads`/`r_heads` for the naive path: both feed
    // `mul_mat` as src0, which only requires its src0 contiguous on the first
    // (head) dim -- already satisfied by the permuted reshape view. The fused
    // CPU path cont's internally before `ggml_flash_attn_rel_pos`.
    let k_heads = reshape_projection_to_attention_heads(
        graph,
        k,
        attention_layout,
        STANDARD_HEAD_PERMUTE_AXES,
        false,
        AttentionReshapeSteps {
            reshape: "ggml_reshape_3d(attn_k)",
            permute: "ggml_permute(attn_k)",
            cont: "ggml_cont(attn_k)",
        },
        map_err,
    )?;
    let r_heads = reshape_projection_to_attention_heads(
        graph,
        r,
        AttentionHeadLayout {
            sequence_len: 2 * n_frames - 1,
            ..attention_layout
        },
        STANDARD_HEAD_PERMUTE_AXES,
        false,
        AttentionReshapeSteps {
            reshape: "ggml_reshape_3d(attn_r)",
            permute: "ggml_permute(attn_r)",
            cont: "ggml_cont(attn_r)",
        },
        map_err,
    )?;
    // No `ggml_cont` here for naive: `attention_context_from_probs` immediately
    // re-permutes this tensor. Fused path cont's internally.
    let v_heads = reshape_projection_to_attention_heads(
        graph,
        v,
        attention_layout,
        STANDARD_HEAD_PERMUTE_AXES,
        false,
        AttentionReshapeSteps {
            reshape: "ggml_reshape_3d(attn_v)",
            permute: "ggml_permute(attn_v)",
            cont: "ggml_cont(attn_v)",
        },
        map_err,
    )?;
    let element = std::mem::size_of::<f32>();
    let rel_shift_nb1 = (2 * n_frames - 2) * element;
    let rel_shift_nb2 = (2 * n_frames - 1) * n_frames * element;
    let rel_shift_offset = (n_frames - 1) * element;
    let mut attn_out = relative_position_attention_context(
        graph,
        RelativePositionAttentionInputs {
            q_u,
            q_v,
            k: k_heads,
            r: r_heads,
            v: v_heads,
            mask: Some(key_mask),
            layout: attention_layout,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rel_shift_nb1,
            rel_shift_nb2,
            rel_shift_offset,
        },
        RelativePositionAttentionSteps::DEFAULT,
        AttentionValueMergeSteps {
            value_permute: "ggml_permute(attn_v_t)",
            value_cont: "ggml_cont(attn_v_t)",
            context_mul: "ggml_mul_mat(attn_ctx)",
            context_merge_permute: "ggml_permute(attn_ctx_merge)",
            context_merge_cont: "ggml_cont(attn_ctx_merge)",
            context_merge_reshape: "ggml_reshape_2d(attn_ctx_merge)",
        },
        map_err,
    )?;
    attn_out = graph
        .mul_mat(layer.attn_out_weight.as_graph_tensor(), attn_out)
        .map_err(|source| map_err("ggml_mul_mat(attn_out)", source))?;
    state = graph
        .add(attn_input, attn_out)
        .map_err(|source| map_err("ggml_add(attn_residual)", source))?;
    let conv_input = state;

    // ----- Conv module: pre-norm -> pw1(no bias) GLU -> depthwise(no bias) ->
    // LayerNorm -> swish -> pw2(no bias) -> residual -----
    let conv_norm = apply_affine_layer_norm(
        graph,
        state,
        epsilon,
        layer.conv_norm_weight.as_graph_tensor(),
        layer.conv_norm_bias.as_graph_tensor(),
        AffineLayerNormSteps {
            norm: "ggml_norm(layer_norm)",
            scale: "conv_norm",
            bias: "conv_norm",
        },
        map_err,
    )?;
    // conv.pw1.weight is already `[d_model, d_model*4]` (PointwiseConvSqueeze
    // target dims from the importer). `conv` is `[d_model*4, n_frames]`;
    // `F.glu(dim=1)` in the upstream (N,4d,T) layout splits the channel axis
    // into two (2d) halves, which is ne0 here too, so a direct ne0-range view
    // (no 3D dance) is the exact same split.
    let conv = graph
        .mul_mat(layer.conv_pw1_weight.as_graph_tensor(), conv_norm)
        .map_err(|source| map_err("ggml_mul_mat(conv_pw1)", source))?;
    let channels = d_model * 2;
    let glu = crate::nn::conv::channel_glu(graph, conv, channels, n_frames)
        .map_err(|source| map_err("conv_glu", source))?;
    let conv = crate::nn::conv::temporal_depthwise(
        graph,
        glu,
        layer.conv_dw_weight.as_graph_tensor(),
        channels,
        n_frames,
        metadata.conv_kernel,
    )
    .map_err(|source| map_err("conv_dw", source))?;
    let mut conv = apply_affine_layer_norm(
        graph,
        conv,
        epsilon,
        layer.conv_ln_weight.as_graph_tensor(),
        layer.conv_ln_bias.as_graph_tensor(),
        AffineLayerNormSteps {
            norm: "ggml_norm(layer_norm)",
            scale: "conv_ln",
            bias: "conv_ln",
        },
        map_err,
    )?;
    conv = graph
        .silu(conv)
        .map_err(|source| map_err("ggml_silu(conv_dw)", source))?;
    // conv.pw2.weight is already `[d_model*2, d_model]` (PointwiseConvSqueeze
    // target dims); no reshape needed.
    conv = graph
        .mul_mat(layer.conv_pw2_weight.as_graph_tensor(), conv)
        .map_err(|source| map_err("ggml_mul_mat(conv_pw2)", source))?;
    state = graph
        .add(conv_input, conv)
        .map_err(|source| map_err("ggml_add(conv_residual)", source))?;
    let ff2_input = state;

    // ----- FF2 (macaron, scale 0.5) -----
    let ff2_norm = apply_affine_layer_norm(
        graph,
        state,
        epsilon,
        layer.ffn2_norm_weight.as_graph_tensor(),
        layer.ffn2_norm_bias.as_graph_tensor(),
        AffineLayerNormSteps {
            norm: "ggml_norm(layer_norm)",
            scale: "ffn2_norm",
            bias: "ffn2_norm",
        },
        map_err,
    )?;
    state = apply_feed_forward_residual(
        graph,
        ff2_norm,
        ff2_input,
        FeedForwardActivation::Silu,
        Some(0.5),
        FeedForwardResidualSteps {
            activation: "ggml_silu(ffn2)",
            scale: Some("ggml_scale(ffn2_half)"),
            residual: "ggml_add(ffn2_residual)",
        },
        |graph, value| {
            let up = graph
                .mul_mat(layer.ffn2_up_weight.as_graph_tensor(), value)
                .map_err(|source| map_err("ggml_mul_mat(ffn2_up)", source))?;
            graph
                .add(up, layer.ffn2_up_bias.as_graph_tensor())
                .map_err(|source| map_err("ggml_add(ffn2_up_bias)", source))
        },
        |graph, value| {
            let down = graph
                .mul_mat(layer.ffn2_down_weight.as_graph_tensor(), value)
                .map_err(|source| map_err("ggml_mul_mat(ffn2_down)", source))?;
            graph
                .add(down, layer.ffn2_down_bias.as_graph_tensor())
                .map_err(|source| map_err("ggml_add(ffn2_down_bias)", source))
        },
        map_err,
    )?;

    // ----- Final affine LayerNorm (no residual) -----
    apply_affine_layer_norm(
        graph,
        state,
        epsilon,
        layer.out_norm_weight.as_graph_tensor(),
        layer.out_norm_bias.as_graph_tensor(),
        AffineLayerNormSteps {
            norm: "ggml_norm(layer_norm)",
            scale: "out_norm",
            bias: "out_norm",
        },
        map_err,
    )
}
