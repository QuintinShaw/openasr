use thiserror::Error;

use crate::ggml_runtime::{
    GGML_TYPE_F16, GgmlCpuGraphBuilder, GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner,
    GgmlCpuTensor, GgmlLoadedTensor, GgmlLoadedWeightContext, GgmlRopeExtParams, GgmlStaticTensor,
    GgmlStaticTensorArena, GgufRuntimeSourcePreflight,
};
use crate::nn::half::f32_to_f16_bits;

use super::frontend::MoonshineWaveformFeatures;
#[cfg(test)]
use super::graph_config::moonshine_encoder_graph_config;
use super::lora::{LoraSlot, MoonshineLoraAdapter, new_lora_slot_tensors};
use super::runtime_contract::MoonshineExecutionMetadata;
use super::weights::{MoonshineEncoderLayerWeights, MoonshineEncoderWeights, MoonshineWeight};

const MOONSHINE_LAYER_NORM_EPSILON: f32 = 1.0e-5;
const MOONSHINE_GROUP_NORM_EPSILON: f32 = 1.0e-5;

enum RuntimeWeightSource<'a> {
    Verified(&'a GgufRuntimeSourcePreflight),
    #[cfg(test)]
    Synthetic,
}

// Conv stem strides/kernels are architecture constants.
const CONV1_KERNEL: usize = 127;
const CONV1_STRIDE: usize = 64;
const CONV2_KERNEL: usize = 7;
const CONV2_STRIDE: usize = 3;
const CONV3_KERNEL: usize = 3;
const CONV3_STRIDE: usize = 2;

/// Exact encoder-frame count produced by Moonshine's three valid-convolution
/// stem layers for a raw waveform of `n_samples`.
pub(crate) fn moonshine_encoder_frame_count_for_samples(
    n_samples: usize,
) -> Result<usize, MoonshineEncoderError> {
    let l1 = conv_out_len(n_samples, CONV1_KERNEL, CONV1_STRIDE)?;
    let l2 = conv_out_len(l1, CONV2_KERNEL, CONV2_STRIDE)?;
    conv_out_len(l2, CONV3_KERNEL, CONV3_STRIDE)
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MoonshineEncoderOutput {
    pub frame_count: usize,
    pub hidden_size: usize,
    /// Layout: [frame][hidden] contiguous f32.
    pub rows: Vec<f32>,
}

#[derive(Debug, Error)]
pub(crate) enum MoonshineEncoderError {
    #[error("moonshine encoder features are invalid: {reason}")]
    InvalidFeatures { reason: String },
    #[error("moonshine encoder graph construction failed at '{step}': {source}")]
    GraphBuildFailed {
        step: &'static str,
        #[source]
        source: GgmlCpuGraphError,
    },
    #[error("moonshine encoder graph execution failed: {reason}")]
    GraphExecutionFailed { reason: String },
    #[error("moonshine encoder shape overflowed")]
    ShapeOverflow,
}

#[derive(Default, Clone, Copy)]
struct MoonshineEncoderLayerLora {
    attn_q: Option<LoraSlot>,
    attn_k: Option<LoraSlot>,
    attn_v: Option<LoraSlot>,
    attn_o: Option<LoraSlot>,
    ffn_up: Option<LoraSlot>,
    ffn_down: Option<LoraSlot>,
}

struct MoonshineEncoderLayerRuntime {
    attn_norm: GgmlStaticTensor,
    attn_q: GgmlLoadedTensor,
    attn_k: GgmlLoadedTensor,
    attn_v: GgmlLoadedTensor,
    attn_o: GgmlLoadedTensor,
    ffn_norm: GgmlStaticTensor,
    ffn_up: GgmlLoadedTensor,
    ffn_up_bias: GgmlStaticTensor,
    ffn_down: GgmlLoadedTensor,
    ffn_down_bias: GgmlStaticTensor,
    lora: MoonshineEncoderLayerLora,
}

/// Allocate (but do not yet upload) arena tensors for one optional LoRA
/// target; the f32 payloads are queued for upload after all arena tensors
/// exist (the arena cannot extend once its backend buffer is allocated).
fn new_lora_slot<'adapter>(
    arena: &GgmlStaticTensorArena,
    adapter: Option<&'adapter MoonshineLoraAdapter>,
    base_tensor_name: &str,
    pending_uploads: &mut Vec<(GgmlStaticTensor, &'adapter [f32], &'static str)>,
) -> Result<Option<LoraSlot>, MoonshineEncoderError> {
    let Some(target) = adapter.and_then(|adapter| adapter.target(base_tensor_name)) else {
        return Ok(None);
    };
    let slot = new_lora_slot_tensors(arena, target, "enc_lora_a", "enc_lora_b")
        .map_err(build_err("enc_lora_alloc"))?;
    pending_uploads.push((slot.a, target.a_values.as_slice(), "enc_lora_a"));
    pending_uploads.push((
        slot.b_scaled,
        target.b_scaled_values.as_slice(),
        "enc_lora_b",
    ));
    Ok(Some(slot))
}

pub(crate) struct MoonshineEncoderGraphRuntime {
    metadata: MoonshineExecutionMetadata,
    runner: GgmlCpuGraphRunner,
    // Owns the mmap'd pack backing every zero-copy GgmlLoadedTensor handle;
    // must outlive `layers`. Kept even when None (f32-fallback path). The
    // unified GPU owner clones this into the decoder so both stages share one
    // DeviceCopied buffer instead of loading the whole pack twice.
    loaded_weights: Option<GgmlLoadedWeightContext>,
    arena: GgmlStaticTensorArena,
    conv1_weight: GgmlStaticTensor,
    conv2_weight: GgmlStaticTensor,
    conv2_bias: GgmlStaticTensor,
    conv2_bias_len: usize,
    conv3_weight: GgmlStaticTensor,
    conv3_bias: GgmlStaticTensor,
    groupnorm_weight: GgmlStaticTensor,
    groupnorm_bias: GgmlStaticTensor,
    out_norm: GgmlStaticTensor,
    layers: Vec<MoonshineEncoderLayerRuntime>,
}

impl MoonshineEncoderGraphRuntime {
    pub(super) const LAYER_BYTES: usize = size_of::<MoonshineEncoderLayerRuntime>();

    pub(super) fn layer_capacity(&self) -> usize {
        self.layers.capacity()
    }

    #[cfg(test)]
    pub(crate) fn new(
        weights: &MoonshineEncoderWeights,
        metadata: MoonshineExecutionMetadata,
        runtime_preflight: &GgufRuntimeSourcePreflight,
        adapter: Option<&MoonshineLoraAdapter>,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self, MoonshineEncoderError> {
        Self::new_with_graph_config(
            weights,
            metadata,
            runtime_preflight,
            adapter,
            backend,
            moonshine_encoder_graph_config(backend),
        )
    }

    pub(crate) fn new_with_graph_config(
        weights: &MoonshineEncoderWeights,
        metadata: MoonshineExecutionMetadata,
        runtime_preflight: &GgufRuntimeSourcePreflight,
        adapter: Option<&MoonshineLoraAdapter>,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
        graph_config: GgmlCpuGraphConfig,
    ) -> Result<Self, MoonshineEncoderError> {
        Self::new_impl(
            weights,
            metadata,
            RuntimeWeightSource::Verified(runtime_preflight),
            adapter,
            backend,
            graph_config,
        )
    }

    pub(crate) fn cloned_loaded_weights(&self) -> Option<GgmlLoadedWeightContext> {
        self.loaded_weights.clone()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn new_synthetic(
        weights: &MoonshineEncoderWeights,
        metadata: MoonshineExecutionMetadata,
        adapter: Option<&MoonshineLoraAdapter>,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self, MoonshineEncoderError> {
        Self::new_impl(
            weights,
            metadata,
            RuntimeWeightSource::Synthetic,
            adapter,
            backend,
            moonshine_encoder_graph_config(backend),
        )
    }

    fn new_impl(
        weights: &MoonshineEncoderWeights,
        metadata: MoonshineExecutionMetadata,
        runtime_source: RuntimeWeightSource<'_>,
        adapter: Option<&MoonshineLoraAdapter>,
        _backend: crate::ggml_runtime::GgmlCpuGraphBackend,
        graph_config: GgmlCpuGraphConfig,
    ) -> Result<Self, MoonshineEncoderError> {
        let mut config = graph_config;
        // `no_alloc` metadata context: covers both the encoder's own forward
        // graph AND the arena's weight tensors (see `GgmlStaticTensorArena`
        // -- real tensor bytes land in a separately sized backend buffer,
        // independent of this context's size). Previously hardcoded to a
        // flat 512 MiB regardless of `graph_size`.
        config.context_bytes =
            config
                .context_bytes
                .max(GgmlCpuGraphConfig::metadata_context_bytes(
                    config.graph_size,
                ));
        let runner = GgmlCpuGraphRunner::new(config).map_err(build_err("runner_init"))?;
        // Goals 7+8 memory lever: bind the per-layer 2-D linears zero-copy from the
        // mmap'd pack (native q8_0 [in,out]) instead of dequantizing them to
        // resident f32 host Vecs. The weights loader supplies these meta-only
        // (empty values), so binding is mandatory (fails closed below).
        let loaded_weights = match runtime_source {
            RuntimeWeightSource::Verified(preflight) => Some(
                runner
                    .load_gguf_weight_context_from_preflight(preflight)
                    .map_err(build_err("load_gguf_weight_context"))?,
            ),
            #[cfg(test)]
            RuntimeWeightSource::Synthetic => None,
        };
        let bind_linear = |weight: &MoonshineWeight| {
            weight
                .bind_linear(loaded_weights.as_ref())
                .map_err(|reason| MoonshineEncoderError::GraphExecutionFailed { reason })
        };
        let lora_target_count = adapter
            .map(|adapter| {
                weights
                    .layers
                    .iter()
                    .flat_map(|layer| {
                        [
                            layer.attn_q.name.as_str(),
                            layer.attn_k.name.as_str(),
                            layer.attn_v.name.as_str(),
                            layer.attn_o.name.as_str(),
                            layer.ffn_up.name.as_str(),
                            layer.ffn_down.name.as_str(),
                        ]
                    })
                    .filter(|name| adapter.target(name).is_some())
                    .count()
            })
            .unwrap_or(0);
        let arena_tensor_count = weights
            .layers
            .len()
            .checked_mul(4)
            .and_then(|count| count.checked_add(8))
            .and_then(|count| {
                lora_target_count
                    .checked_mul(2)
                    .and_then(|lora| count.checked_add(lora))
            })
            .ok_or(MoonshineEncoderError::ShapeOverflow)?;
        let mut arena = runner
            .start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(
                arena_tensor_count,
            ))
            .map_err(build_err("static_tensor_arena"))?;

        let conv1_weight = new_conv_kernel_f16(&arena, &weights.conv1_weight, "enc_conv1_w")?;
        let conv2_weight = new_conv_kernel_f16(&arena, &weights.conv2_weight, "enc_conv2_w")?;
        let conv2_bias = new_vector(&arena, weights.conv2_bias.len(), "enc_conv2_b")?;
        let conv3_weight = new_conv_kernel_f16(&arena, &weights.conv3_weight, "enc_conv3_w")?;
        let conv3_bias = new_vector(&arena, weights.conv3_bias.len(), "enc_conv3_b")?;
        let groupnorm_weight = new_vector(&arena, weights.groupnorm_weight.len(), "enc_gn_w")?;
        let groupnorm_bias = new_vector(&arena, weights.groupnorm_bias.len(), "enc_gn_b")?;
        let out_norm = new_vector(&arena, weights.out_norm.len(), "enc_out_norm")?;

        let mut layers = Vec::with_capacity(weights.layers.len());
        let mut pending_lora_uploads = Vec::new();
        for layer in &weights.layers {
            layers.push(MoonshineEncoderLayerRuntime {
                attn_norm: new_vector(&arena, layer.attn_norm.len(), "enc_attn_norm")?,
                attn_q: bind_linear(&layer.attn_q)?,
                attn_k: bind_linear(&layer.attn_k)?,
                attn_v: bind_linear(&layer.attn_v)?,
                attn_o: bind_linear(&layer.attn_o)?,
                ffn_norm: new_vector(&arena, layer.ffn_norm.len(), "enc_ffn_norm")?,
                ffn_up: bind_linear(&layer.ffn_up)?,
                ffn_up_bias: new_vector(&arena, layer.ffn_up_bias.len(), "enc_ffn_up_b")?,
                ffn_down: bind_linear(&layer.ffn_down)?,
                ffn_down_bias: new_vector(&arena, layer.ffn_down_bias.len(), "enc_ffn_down_b")?,
                lora: MoonshineEncoderLayerLora {
                    attn_q: new_lora_slot(
                        &arena,
                        adapter,
                        &layer.attn_q.name,
                        &mut pending_lora_uploads,
                    )?,
                    attn_k: new_lora_slot(
                        &arena,
                        adapter,
                        &layer.attn_k.name,
                        &mut pending_lora_uploads,
                    )?,
                    attn_v: new_lora_slot(
                        &arena,
                        adapter,
                        &layer.attn_v.name,
                        &mut pending_lora_uploads,
                    )?,
                    attn_o: new_lora_slot(
                        &arena,
                        adapter,
                        &layer.attn_o.name,
                        &mut pending_lora_uploads,
                    )?,
                    ffn_up: new_lora_slot(
                        &arena,
                        adapter,
                        &layer.ffn_up.name,
                        &mut pending_lora_uploads,
                    )?,
                    ffn_down: new_lora_slot(
                        &arena,
                        adapter,
                        &layer.ffn_down.name,
                        &mut pending_lora_uploads,
                    )?,
                },
            });
        }

        upload_f16(
            &mut arena,
            conv1_weight,
            &weights.conv1_weight,
            "enc_conv1_w",
        )?;
        upload_f16(
            &mut arena,
            conv2_weight,
            &weights.conv2_weight,
            "enc_conv2_w",
        )?;
        upload(&mut arena, conv2_bias, &weights.conv2_bias, "enc_conv2_b")?;
        upload_f16(
            &mut arena,
            conv3_weight,
            &weights.conv3_weight,
            "enc_conv3_w",
        )?;
        upload(&mut arena, conv3_bias, &weights.conv3_bias, "enc_conv3_b")?;
        upload(
            &mut arena,
            groupnorm_weight,
            &weights.groupnorm_weight,
            "enc_gn_w",
        )?;
        upload(
            &mut arena,
            groupnorm_bias,
            &weights.groupnorm_bias,
            "enc_gn_b",
        )?;
        upload(&mut arena, out_norm, &weights.out_norm, "enc_out_norm")?;
        for (runtime, layer) in layers.iter().zip(&weights.layers) {
            upload_layer(&mut arena, runtime, layer)?;
        }
        for (tensor, values, name) in pending_lora_uploads {
            arena
                .set_f32_slice(tensor, values, name)
                .map_err(build_err(name))?;
        }

        Ok(Self {
            metadata,
            runner,
            loaded_weights,
            arena,
            conv1_weight,
            conv2_weight,
            conv2_bias,
            conv2_bias_len: weights.conv2_bias.len(),
            conv3_weight,
            conv3_bias,
            groupnorm_weight,
            groupnorm_bias,
            out_norm,
            layers,
        })
    }

    pub(crate) fn encode(
        &mut self,
        features: &MoonshineWaveformFeatures,
    ) -> Result<MoonshineEncoderOutput, MoonshineEncoderError> {
        self.encode_inner(features, false)
    }

    pub(super) fn encode_unified(
        &mut self,
        features: &MoonshineWaveformFeatures,
    ) -> Result<MoonshineEncoderOutput, MoonshineEncoderError> {
        self.encode_inner(
            features,
            self.runner.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
        )
    }

    fn encode_inner(
        &mut self,
        features: &MoonshineWaveformFeatures,
        bounded_nodes: bool,
    ) -> Result<MoonshineEncoderOutput, MoonshineEncoderError> {
        let n_samples = features.samples.len();
        let frame_count = moonshine_encoder_frame_count_for_samples(n_samples)?;
        if frame_count == 0 {
            return Err(MoonshineEncoderError::InvalidFeatures {
                reason: format!("audio too short: {n_samples} samples produce 0 encoder frames"),
            });
        }
        let d_model = self.metadata.d_model;
        let heads = self.metadata.n_heads;
        let head_dim = self.metadata.head_dim;

        let mut graph = self.runner.start_graph();

        // Raw waveform input as ggml conv_1d data [L, IC=1].
        let wave = graph
            .new_tensor_2d_f32(n_samples, 1, "moonshine_wave")
            .map_err(build_err("ggml_new_tensor_2d(wave)"))?;
        graph
            .set_input(wave)
            .map_err(build_err("ggml_set_input(wave)"))?;

        // Encoder self-attention positions 0..frame_count. Declared as an input up-front
        // (all inputs must exist before any op pulls allocation forward).
        let positions = graph
            .new_tensor_1d_i32(frame_count, "enc_positions")
            .map_err(build_err("ggml_new_tensor_1d(enc_pos)"))?;
        graph
            .set_input(positions)
            .map_err(build_err("ggml_set_input(enc_pos)"))?;

        // HF conv stem order (modeling_moonshine.MoonshineEncoder.forward):
        //   x = tanh(conv1(x)); x = groupnorm(x); x = gelu(conv2(x)); x = gelu(conv3(x))
        // GroupNorm(num_groups=1) reduces both time and channels per waveform.

        // conv1 (no bias) -> tanh. Output [conv1_len, d_model] (ne0=time, ne1=channels).
        let conv1_len = conv_out_len(n_samples, CONV1_KERNEL, CONV1_STRIDE)?;
        let mut state = stem_conv::<CONV1_KERNEL, CONV1_STRIDE>(
            &graph,
            self.arena.graph_tensor(self.conv1_weight),
            wave,
            n_samples,
            1,
            bounded_nodes.then_some(1536),
        )?;
        state = graph.tanh(state).map_err(build_err("conv1_tanh"))?;

        state = conv_stem_group_norm(
            &graph,
            state,
            self.arena.graph_tensor(self.groupnorm_weight),
            self.arena.graph_tensor(self.groupnorm_bias),
            conv1_len,
            d_model,
        )?;

        // conv2 + bias -> gelu (exact erf).
        state = stem_conv::<CONV2_KERNEL, CONV2_STRIDE>(
            &graph,
            self.arena.graph_tensor(self.conv2_weight),
            state,
            conv1_len,
            d_model,
            bounded_nodes.then_some(160),
        )?;
        let conv2_channels = self.conv2_bias_len;
        state = add_channel_bias(
            &graph,
            state,
            self.arena.graph_tensor(self.conv2_bias),
            conv2_channels,
        )?;
        state = graph.gelu_erf(state).map_err(build_err("conv2_gelu"))?;
        // conv3 + bias -> gelu (exact erf).
        state = stem_conv::<CONV3_KERNEL, CONV3_STRIDE>(
            &graph,
            self.arena.graph_tensor(self.conv3_weight),
            state,
            conv_out_len(conv1_len, CONV2_KERNEL, CONV2_STRIDE)?,
            conv2_channels,
            bounded_nodes.then_some(320),
        )?;
        state = add_channel_bias(
            &graph,
            state,
            self.arena.graph_tensor(self.conv3_bias),
            d_model,
        )?;
        state = graph.gelu_erf(state).map_err(build_err("conv3_gelu"))?;

        // After conv3: state is [frame_count, d_model] (ne0=frames, ne1=channels).
        // Transpose to channel-major [d_model, frame_count] sequence for the transformer.
        let mut seq = graph
            .permute(state, 1, 0, 2, 3)
            .map_err(build_err("ggml_permute(seq_channel_major)"))?;
        seq = graph
            .cont(seq)
            .map_err(build_err("ggml_cont(seq_channel_major)"))?;
        let mut hidden = graph
            .reshape_2d(seq, d_model, frame_count)
            .map_err(build_err("ggml_reshape_2d(seq_channel_major)"))?;

        // Transformer layers (pre-norm, bidirectional self-attn + partial RoPE, gelu FFN).
        let rope_params = GgmlRopeExtParams::moonshine_gptj(
            self.metadata.rotary_dim,
            self.metadata.decoder_max_context,
            self.metadata.rope_theta,
        )
        .map_err(build_err("rope_params"))?;
        for layer in &self.layers {
            hidden = run_encoder_layer(
                &mut graph,
                &self.arena,
                hidden,
                layer,
                positions,
                rope_params,
                frame_count,
                d_model,
                heads,
                head_dim,
                bounded_nodes,
            )?;
        }

        // Final weight-only LayerNorm.
        hidden = apply_weighted_norm(
            &graph,
            hidden,
            self.arena.graph_tensor(self.out_norm),
            "enc_out_norm",
        )?;
        graph
            .set_output(hidden)
            .map_err(build_err("ggml_set_output(enc)"))?;
        // Allocate the forward graph through the scheduler's gallocr (liveness-
        // based buffer reuse) before uploading inputs, same ordering as the
        // moonshine decoder graphs and the sibling cohere/firered encoders.
        graph
            .prepare_outputs_for_upload(&[hidden])
            .map_err(build_err("ggml_prepare_outputs(enc)"))?;

        // Upload inputs after the graph is fully built (deferred allocation).
        graph
            .set_f32_slice(wave, &features.samples, "moonshine_wave")
            .map_err(build_err("ggml_set_f32_slice(wave)"))?;
        let position_values: Vec<i32> = (0..frame_count as i32).collect();
        graph
            .set_i32_slice(positions, &position_values, "enc_positions")
            .map_err(build_err("ggml_set_i32_slice(enc_pos)"))?;

        let total = d_model
            .checked_mul(frame_count)
            .ok_or(MoonshineEncoderError::ShapeOverflow)?;
        let rows = graph.compute_output_f32(hidden, total).map_err(|error| {
            MoonshineEncoderError::GraphExecutionFailed {
                reason: error.to_string(),
            }
        })?;
        Ok(MoonshineEncoderOutput {
            frame_count,
            hidden_size: d_model,
            rows,
        })
    }

    pub(crate) fn release_transient_compute_memory(&mut self) -> Result<(), MoonshineEncoderError> {
        self.runner
            .release_transient_scheduler_working_set()
            .map_err(build_err("release_transient_scheduler_working_set"))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_encoder_layer<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    arena: &GgmlStaticTensorArena,
    state: GgmlCpuTensor<'a>,
    layer: &MoonshineEncoderLayerRuntime,
    positions: GgmlCpuTensor<'a>,
    rope_params: GgmlRopeExtParams,
    frame_count: usize,
    d_model: usize,
    heads: usize,
    head_dim: usize,
    bounded_nodes: bool,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    let attn_input = state;
    let normed = apply_weighted_norm(
        graph,
        state,
        arena.graph_tensor(layer.attn_norm),
        "enc_attn_norm",
    )?;
    let q = matmul(
        graph,
        arena,
        layer.attn_q,
        layer.lora.attn_q,
        normed,
        "enc_q",
    )?;
    let k = matmul(
        graph,
        arena,
        layer.attn_k,
        layer.lora.attn_k,
        normed,
        "enc_k",
    )?;
    let v = matmul(
        graph,
        arena,
        layer.attn_v,
        layer.lora.attn_v,
        normed,
        "enc_v",
    )?;

    let q = rope_heads(
        graph,
        q,
        head_dim,
        heads,
        frame_count,
        positions,
        rope_params,
        "enc_q_rope",
    )?;
    let k = rope_heads(
        graph,
        k,
        head_dim,
        heads,
        frame_count,
        positions,
        rope_params,
        "enc_k_rope",
    )?;

    // q,k are already [head_dim, heads, tokens] after rope; permute to [head_dim, tokens, heads].
    let q = roped_to_attn(graph, q, "enc_q_attn")?;
    let k = roped_to_attn(graph, k, "enc_k_attn")?;
    let v = reshape_heads_for_attn(graph, v, head_dim, heads, frame_count, "enc_v_attn")?;

    let scale = 1.0 / (head_dim as f32).sqrt();
    let context = scaled_dot_product_attention(
        graph,
        q,
        k,
        v,
        None,
        scale,
        head_dim,
        frame_count,
        heads,
        d_model,
        bounded_nodes,
    )?;
    let attn = matmul(
        graph,
        arena,
        layer.attn_o,
        layer.lora.attn_o,
        context,
        "enc_o",
    )?;
    let state = graph
        .add(attn_input, attn)
        .map_err(build_err("enc_attn_residual"))?;

    // FFN (post_attention_layernorm pre-norm, gelu, fc1 has bias, fc2 has bias).
    let ffn_input = state;
    let normed = apply_weighted_norm(
        graph,
        state,
        arena.graph_tensor(layer.ffn_norm),
        "enc_ffn_norm",
    )?;
    let mut ff = matmul(
        graph,
        arena,
        layer.ffn_up,
        layer.lora.ffn_up,
        normed,
        "enc_ffn_up",
    )?;
    ff = graph
        .add(ff, arena.graph_tensor(layer.ffn_up_bias))
        .map_err(build_err("enc_ffn_up_bias"))?;
    ff = graph.gelu_erf(ff).map_err(build_err("enc_ffn_gelu"))?;
    ff = matmul(
        graph,
        arena,
        layer.ffn_down,
        layer.lora.ffn_down,
        ff,
        "enc_ffn_down",
    )?;
    ff = graph
        .add(ff, arena.graph_tensor(layer.ffn_down_bias))
        .map_err(build_err("enc_ffn_down_bias"))?;
    let state = graph
        .add(ffn_input, ff)
        .map_err(build_err("enc_ffn_residual"))?;
    Ok(state)
}

#[allow(clippy::too_many_arguments)]
fn rope_heads<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    projection: GgmlCpuTensor<'a>,
    head_dim: usize,
    heads: usize,
    tokens: usize,
    positions: GgmlCpuTensor<'a>,
    params: GgmlRopeExtParams,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    // ggml_rope_ext wants [head_dim, n_head, n_tokens] with positions along ne2.
    let reshaped = graph
        .reshape_3d(projection, head_dim, heads, tokens)
        .map_err(build_err("ggml_reshape_3d(rope)"))?;
    graph
        .rope_ext(reshaped, positions, params)
        .map_err(build_err(step))
}

/// Scaled dot-product attention over q,k,v laid out as [head_dim, seq, heads].
/// Returns merged context as [d_model, q_len]. Optional additive mask is [kv_len, q_len, 1].
#[allow(clippy::too_many_arguments)]
fn scaled_dot_product_attention<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    q: GgmlCpuTensor<'a>,
    k: GgmlCpuTensor<'a>,
    v: GgmlCpuTensor<'a>,
    mask: Option<GgmlCpuTensor<'a>>,
    scale: f32,
    head_dim: usize,
    q_len: usize,
    heads: usize,
    d_model: usize,
    bounded_nodes: bool,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    // CPU flash attention keeps Q/K/V and accumulation in f32 without materializing
    // the quadratic scores. Metal does not support all Moonshine head widths.
    if graph.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Cpu && mask.is_none() {
        let attend = |queries, len| {
            let merged = graph
                .flash_attn_ext_with_precision(
                    queries,
                    k,
                    v,
                    None,
                    scale,
                    0.0,
                    0.0,
                    crate::ggml_runtime::GgmlFlashAttentionPrecision::F32,
                )
                .map_err(build_err("ggml_flash_attn_ext(encoder)"))?;
            graph
                .reshape_2d(merged, d_model, len)
                .map_err(build_err("ggml_reshape_2d(encoder_flash)"))
        };
        // Only slice the query axis. Every query still attends to every key,
        // and the original head stride spans the full sequence, not the tile.
        if !bounded_nodes || q_len <= 384 {
            return attend(q, q_len);
        }
        let row = head_dim
            .checked_mul(size_of::<f32>())
            .ok_or(MoonshineEncoderError::ShapeOverflow)?;
        let plane = row
            .checked_mul(q_len)
            .ok_or(MoonshineEncoderError::ShapeOverflow)?;
        let tile = 384.max(q_len.div_ceil(4));
        let mut parts = Vec::new();
        for start in (0..q_len).step_by(tile) {
            let len = tile.min(q_len - start);
            let queries = graph
                .view_3d(q, head_dim, len, heads, row, plane, start * row)
                .map_err(build_err("encoder_query_view"))?;
            parts.push(attend(queries, len)?);
        }
        return join_tiles(graph, parts, 1);
    }

    // scores = kᵀ q -> [kv_len, q_len, heads]
    let scores = graph
        .mul_mat(k, q)
        .map_err(build_err("ggml_mul_mat(attn_scores)"))?;
    let probs = graph
        .soft_max_ext(scores, mask, scale, 0.0)
        .map_err(build_err("ggml_soft_max_ext(attn_scores)"))?;
    // v as [kv_len, head_dim, heads] so mul_mat contracts over kv_len.
    let v_t = graph
        .permute(v, 1, 0, 2, 3)
        .map_err(build_err("ggml_permute(attn_v_t)"))?;
    let v_t = graph.cont(v_t).map_err(build_err("ggml_cont(attn_v_t)"))?;
    // context = vᵀ probs -> [head_dim, q_len, heads]
    let context = graph
        .mul_mat(v_t, probs)
        .map_err(build_err("ggml_mul_mat(attn_ctx)"))?;
    // merge heads: [head_dim, q_len, heads] -> [head_dim, heads, q_len] -> [d_model, q_len]
    let merged = graph
        .permute(context, 0, 2, 1, 3)
        .map_err(build_err("ggml_permute(attn_merge)"))?;
    let merged = graph
        .cont(merged)
        .map_err(build_err("ggml_cont(attn_merge)"))?;
    graph
        .reshape_2d(merged, d_model, q_len)
        .map_err(build_err("ggml_reshape_2d(attn_merge)"))
}

/// Permute a roped [head_dim, heads, tokens] tensor into flash-attn layout [head_dim, tokens, heads].
fn roped_to_attn<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    roped: GgmlCpuTensor<'a>,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    let permuted = graph
        .permute(roped, 0, 2, 1, 3)
        .map_err(build_err("ggml_permute(rope_attn)"))?;
    graph.cont(permuted).map_err(build_err(step))
}

/// Reshape a [d_model, tokens] projection into flash-attn layout [head_dim, tokens, heads].
fn reshape_heads_for_attn<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    projection: GgmlCpuTensor<'a>,
    head_dim: usize,
    heads: usize,
    tokens: usize,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    let reshaped = graph
        .reshape_3d(projection, head_dim, heads, tokens)
        .map_err(build_err("ggml_reshape_3d(attn)"))?;
    let permuted = graph
        .permute(reshaped, 0, 2, 1, 3)
        .map_err(build_err("ggml_permute(attn)"))?;
    graph.cont(permuted).map_err(build_err(step))
}

/// `y = W@x`, optionally with the dynamic LoRA side branch
/// `y = W@x + B_scaled@(A@x)` when this linear is an adapter target.
fn matmul<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    arena: &GgmlStaticTensorArena,
    weight: GgmlLoadedTensor,
    lora: Option<LoraSlot>,
    input: GgmlCpuTensor<'a>,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    let build_failed = |source| MoonshineEncoderError::GraphBuildFailed { step, source };
    let base = graph
        .mul_mat(weight.as_graph_tensor(), input)
        .map_err(build_failed)?;
    let Some(lora) = lora else {
        return Ok(base);
    };
    let ax = graph
        .mul_mat(arena.graph_tensor(lora.a), input)
        .map_err(build_failed)?;
    let delta = graph
        .mul_mat(arena.graph_tensor(lora.b_scaled), ax)
        .map_err(build_failed)?;
    graph.add(base, delta).map_err(build_failed)
}

/// Weight-only mean-centered LayerNorm: ggml_norm(x) * weight (no bias, not RMS).
fn apply_weighted_norm<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    weight: GgmlCpuTensor<'a>,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    let normed = graph
        .norm(input, MOONSHINE_LAYER_NORM_EPSILON)
        .map_err(build_err("ggml_norm(weighted_ln)"))?;
    graph.mul(normed, weight).map_err(build_err(step))
}

/// Add a per-channel conv bias. After conv_1d the data is [out_len, out_ch]; the bias
/// must broadcast over out_len, so reshape it to [1, out_ch].
fn add_channel_bias<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    state: GgmlCpuTensor<'a>,
    bias: GgmlCpuTensor<'a>,
    channels: usize,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    let bias_2d = graph
        .reshape_2d(bias, 1, channels)
        .map_err(build_err("ggml_reshape_2d(conv_bias)"))?;
    graph
        .add(state, bias_2d)
        .map_err(build_err("ggml_add(conv_bias)"))
}

// CPU cancellation is observed between graph nodes, not inside a convolution's
// matrix multiply. Partition output time, preserving every receptive field and
// keeping normalization over the entire utterance. Join in a balanced tree.
fn stem_conv<'a, const K: usize, const S: usize>(
    graph: &GgmlCpuGraphBuilder<'a>,
    kernel: GgmlCpuTensor<'a>,
    input: GgmlCpuTensor<'a>,
    frames: usize,
    channels: usize,
    tile: Option<usize>,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    let outputs = conv_out_len(frames, K, S)?;
    let Some(tile) = tile.filter(|&tile| outputs > tile) else {
        return graph
            .conv_1d(kernel, input, S, 0, 1)
            .map_err(build_err("stem_conv"));
    };
    let row = frames
        .checked_mul(size_of::<f32>())
        .ok_or(MoonshineEncoderError::ShapeOverflow)?;
    // Bound metadata even for callers supplying more than a 30 s window.
    let tile = tile.max(outputs.div_ceil(16));
    let mut parts = Vec::new();
    for start in (0..outputs).step_by(tile) {
        // Both spans are bounded by frames by construction of conv_out_len.
        let count = tile.min(outputs - start);
        let view = graph
            .view_2d(
                input,
                (count - 1) * S + K,
                channels,
                row,
                start * S * size_of::<f32>(),
            )
            .map_err(build_err("stem_view"))?;
        parts.push(
            graph
                .conv_1d(kernel, view, S, 0, 1)
                .map_err(build_err("stem_conv"))?,
        );
    }
    join_tiles(graph, parts, 0)
}

fn join_tiles<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    mut parts: Vec<GgmlCpuTensor<'a>>,
    axis: usize,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    while parts.len() > 1 {
        let mut next = Vec::new();
        for pair in parts.chunks(2) {
            next.push(if pair.len() == 2 {
                graph
                    .concat(pair[0], pair[1], axis)
                    .map_err(build_err("encoder_tile_concat"))?
            } else {
                pair[0]
            });
        }
        parts = next;
    }
    parts.pop().ok_or(MoonshineEncoderError::ShapeOverflow)
}

fn conv_out_len(
    input: usize,
    kernel: usize,
    stride: usize,
) -> Result<usize, MoonshineEncoderError> {
    if input < kernel {
        return Ok(0);
    }
    input
        .checked_sub(kernel)
        .and_then(|value| value.checked_div(stride))
        .and_then(|value| value.checked_add(1))
        .ok_or(MoonshineEncoderError::ShapeOverflow)
}

fn new_vector(
    arena: &GgmlStaticTensorArena,
    len: usize,
    name: &'static str,
) -> Result<GgmlStaticTensor, MoonshineEncoderError> {
    arena.new_tensor_1d_f32(len, name).map_err(build_err(name))
}

/// Conv kernels must be F16 because ggml's im2col conv path asserts a half-precision kernel.
fn new_conv_kernel_f16(
    arena: &GgmlStaticTensorArena,
    weight: &MoonshineWeight,
    name: &'static str,
) -> Result<GgmlStaticTensor, MoonshineEncoderError> {
    match weight.dims.as_slice() {
        [ne0, ne1, ne2] => arena
            .new_tensor_3d_typed(*ne0, *ne1, *ne2, GGML_TYPE_F16, name)
            .map_err(build_err(name)),
        _ => Err(MoonshineEncoderError::InvalidFeatures {
            reason: format!(
                "unsupported conv kernel rank for '{}': {:?}",
                weight.name, weight.dims
            ),
        }),
    }
}

fn upload(
    arena: &mut GgmlStaticTensorArena,
    tensor: GgmlStaticTensor,
    weight: &MoonshineWeight,
    name: &'static str,
) -> Result<(), MoonshineEncoderError> {
    arena
        .set_f32_slice(tensor, &weight.values, name)
        .map_err(build_err(name))
}

fn upload_f16(
    arena: &mut GgmlStaticTensorArena,
    tensor: GgmlStaticTensor,
    weight: &MoonshineWeight,
    name: &'static str,
) -> Result<(), MoonshineEncoderError> {
    let bits: Vec<u16> = weight.values.iter().copied().map(f32_to_f16_bits).collect();
    arena
        .set_f16_bits_slice(tensor, &bits, name)
        .map_err(build_err(name))
}

fn upload_layer(
    arena: &mut GgmlStaticTensorArena,
    runtime: &MoonshineEncoderLayerRuntime,
    layer: &MoonshineEncoderLayerWeights,
) -> Result<(), MoonshineEncoderError> {
    // The 2-D linears (attn_q/k/v/o, ffn_up/down) are bound zero-copy from the
    // mmap'd pack (GgmlLoadedTensor) and carry no host payload — only the
    // arena-resident norms + biases are uploaded here.
    upload(arena, runtime.attn_norm, &layer.attn_norm, "enc_attn_norm")?;
    upload(arena, runtime.ffn_norm, &layer.ffn_norm, "enc_ffn_norm")?;
    upload(
        arena,
        runtime.ffn_up_bias,
        &layer.ffn_up_bias,
        "enc_ffn_up_b",
    )?;
    upload(
        arena,
        runtime.ffn_down_bias,
        &layer.ffn_down_bias,
        "enc_ffn_down_b",
    )
}

fn build_err(step: &'static str) -> impl Fn(GgmlCpuGraphError) -> MoonshineEncoderError {
    move |source| MoonshineEncoderError::GraphBuildFailed { step, source }
}

fn conv_stem_group_norm<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    weight: GgmlCpuTensor<'a>,
    bias: GgmlCpuTensor<'a>,
    frames: usize,
    channels: usize,
) -> Result<GgmlCpuTensor<'a>, MoonshineEncoderError> {
    // ggml's GroupNorm channel axis is ne2. The conv output already stores
    // contiguous [time, channel] values, so this view needs no transpose/copy.
    let input = graph
        .reshape_3d(input, frames, 1, channels)
        .map_err(build_err("gn_shape"))?;
    let output = graph
        .group_norm(input, 1, MOONSHINE_GROUP_NORM_EPSILON)
        .map_err(build_err("gn_norm"))?;
    let output = graph
        .reshape_2d(output, frames, channels)
        .map_err(build_err("gn_output_shape"))?;
    let weight = graph
        .reshape_2d(weight, 1, channels)
        .map_err(build_err("gn_weight_shape"))?;
    let bias = graph
        .reshape_2d(bias, 1, channels)
        .map_err(build_err("gn_bias_shape"))?;
    let output = graph.mul(output, weight).map_err(build_err("gn_weight"))?;
    graph.add(output, bias).map_err(build_err("gn_bias"))
}

#[cfg(test)]
mod normalization_tests {
    use super::*;

    #[test]
    #[ignore = "requires offline PyTorch stem dump; set OPENASR_MOONSHINE_STEM_REFERENCE and OPENASR_MOONSHINE_STEM_BACKEND=cpu|metal"]
    fn moonshine_conv_stem_real_reference() {
        #[derive(serde::Deserialize)]
        struct Reference {
            frames: usize,
            channels: usize,
            input: Vec<f32>,
            weight: Vec<f32>,
            bias: Vec<f32>,
            expected: Vec<f32>,
        }
        let reference: Reference = serde_json::from_slice(
            &std::fs::read(
                std::env::var("OPENASR_MOONSHINE_STEM_REFERENCE").expect("reference path"),
            )
            .expect("reference JSON"),
        )
        .expect("valid reference");
        let backend = match std::env::var("OPENASR_MOONSHINE_STEM_BACKEND").as_deref() {
            Ok("cpu") => crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
            #[cfg(target_os = "macos")]
            Ok("metal") => crate::ggml_runtime::GgmlCpuGraphBackend::Metal,
            _ => panic!("explicit supported reference backend required"),
        };
        assert_eq!(reference.input.len(), reference.frames * reference.channels);
        assert_eq!(reference.expected.len(), reference.input.len());
        assert_eq!(reference.weight.len(), reference.channels);
        assert_eq!(reference.bias.len(), reference.channels);
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
            backend,
            ..GgmlCpuGraphConfig::conservative_default()
        })
        .unwrap();
        let mut graph = runner.start_graph();
        let input = graph
            .new_tensor_2d_f32(reference.frames, reference.channels, "input")
            .unwrap();
        let weight = graph
            .new_tensor_1d_f32(reference.channels, "weight")
            .unwrap();
        let bias = graph.new_tensor_1d_f32(reference.channels, "bias").unwrap();
        for tensor in [input, weight, bias] {
            graph.set_input(tensor).unwrap();
        }
        let output = conv_stem_group_norm(
            &graph,
            input,
            weight,
            bias,
            reference.frames,
            reference.channels,
        )
        .unwrap();
        graph.set_output(output).unwrap();
        graph
            .set_f32_slice(input, &reference.input, "input")
            .unwrap();
        graph
            .set_f32_slice(weight, &reference.weight, "weight")
            .unwrap();
        graph.set_f32_slice(bias, &reference.bias, "bias").unwrap();
        let actual = graph
            .compute_output_f32(output, reference.expected.len())
            .unwrap();
        for (index, (actual, expected)) in actual.iter().zip(reference.expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2.0e-4 + expected.abs() * 1.0e-5,
                "{backend:?} index {index}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn partial_query_tile_preserves_head_stride_and_full_key_range() {
        let compute = |bounded| {
            let mut runner =
                GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
            let mut graph = runner.start_graph();
            let q = graph.new_tensor_3d_f32(32, 389, 2, "q").unwrap();
            let k = graph.new_tensor_3d_f32(32, 389, 2, "k").unwrap();
            let v = graph.new_tensor_3d_f32(32, 389, 2, "v").unwrap();
            for t in [q, k, v] {
                graph.set_input(t).unwrap();
            }
            let output = scaled_dot_product_attention(
                &mut graph, q, k, v, None, 0.125, 32, 389, 2, 64, bounded,
            )
            .unwrap();
            graph.set_output(output).unwrap();
            for (input, name, period) in [(q, "q", 43), (k, "k", 53), (v, "v", 59)] {
                let values = (0..389 * 64)
                    .map(|i| (i % period) as f32 / 32.0)
                    .collect::<Vec<_>>();
                graph.set_f32_slice(input, &values, name).unwrap();
            }
            graph.compute_output_f32(output, 389 * 64).unwrap()
        };
        for (actual, expected) in compute(true).iter().zip(compute(false)) {
            assert!((actual - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn tiled_stem_keeps_overlap_channels_and_partial_tail() {
        let compute = |tile| {
            let mut runner =
                GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
            let mut graph = runner.start_graph();
            let input = graph.new_tensor_2d_f32(39, 2, "input").unwrap();
            let kernel = graph.new_tensor_3d_f16(7, 2, 4, "kernel").unwrap();
            graph.set_input(input).unwrap();
            graph.set_input(kernel).unwrap();
            let output = stem_conv::<7, 3>(&graph, kernel, input, 39, 2, tile).unwrap();
            graph.set_output(output).unwrap();
            let wave = std::array::from_fn::<_, 78, _>(|i| (i as f32 - 39.0) / 16.0);
            let weights =
                std::array::from_fn::<_, 56, _>(|i| f32_to_f16_bits((i % 11) as f32 / 8.0));
            graph.set_f32_slice(input, &wave, "input").unwrap();
            graph
                .set_f16_bits_slice(kernel, &weights, "kernel")
                .unwrap();
            graph.compute_output_f32(output, 11 * 4).unwrap()
        };
        assert_eq!(compute(Some(4)), compute(None));
    }

    #[test]
    fn moonshine_conv_stem_group_norm_matches_channel_time_reference() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let input = graph.new_tensor_2d_f32(3, 2, "input").unwrap();
        let weight = graph.new_tensor_1d_f32(2, "weight").unwrap();
        let bias = graph.new_tensor_1d_f32(2, "bias").unwrap();
        for tensor in [input, weight, bias] {
            graph.set_input(tensor).unwrap();
        }
        let output = conv_stem_group_norm(&graph, input, weight, bias, 3, 2).unwrap();
        graph.set_output(output).unwrap();
        let values = [1.0_f32, 2.0, 4.0, 10.0, 20.0, 40.0];
        let weights = [2.0_f32, 0.5];
        let biases = [-1.0_f32, 3.0];
        graph.set_f32_slice(input, &values, "input").unwrap();
        graph.set_f32_slice(weight, &weights, "weight").unwrap();
        graph.set_f32_slice(bias, &biases, "bias").unwrap();
        let actual = graph.compute_output_f32(output, values.len()).unwrap();
        // GroupNorm(1) reduces channels AND time for each waveform, then
        // applies one affine pair per channel (PyTorch [batch, channel, time]).
        let mean = values.iter().map(|&x| f64::from(x)).sum::<f64>() / values.len() as f64;
        let variance = values
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / values.len() as f64;
        for (index, (&value, actual)) in values.iter().zip(actual).enumerate() {
            let channel = index / 3;
            let expected = (f64::from(value) - mean) / (variance + 1.0e-5).sqrt()
                * f64::from(weights[channel])
                + f64::from(biases[channel]);
            assert!(
                (f64::from(actual) - expected).abs() < 1.0e-5,
                "index {index}: actual {actual}, expected {expected}"
            );
        }
    }
}
