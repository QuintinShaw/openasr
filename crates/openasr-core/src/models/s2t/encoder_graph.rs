//! S2T encoder graph runtime: 2x Conv1d(k=5,s=2,pad=2)+GLU -> scale+sinusoidal
//! positions -> 12 pre-norm ReLU transformer encoder layers -> affine LN.
//!
//! All persistent weights are bound zero-copy from the preflight loaded-weight
//! context (one WEIGHTS-usage buffer for the whole pack). Convolution kernels
//! and linear projections arrive in the stored F16/Q8_0 types; biases, norms,
//! and the baked sinusoidal table are F32.

#![allow(dead_code)]

use crate::arch::block_stack::{OpenAsrBlockKind, OpenAsrOrchestrationShape};
use crate::arch::shape_orchestrator::{
    LayerCountResolver, OpenAsrStageRole, StageBuildPlan, validate_stage_against_descriptor,
};
use crate::arch::{
    OpenAsrArchitectureRegistry, OpenAsrBlockStackStrategy, S2T_GGML_ARCHITECTURE_ID,
};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder, GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlCpuTensor,
    GgmlLoadedWeightContext, GgufMetadata, GgufRuntimeSourcePreflight,
};
use crate::models::runtime_contract::required_u64_scalar;
use crate::nn::encoder::{
    TransformerEncoderConfig, TransformerEncoderLayerWeights, transformer_layer,
};
use crate::nn::ffn::FeedForwardActivation;
use crate::nn::norm::{AffineLayerNormSteps, apply_affine_layer_norm};

use super::encoder_weights::{S2tEncoderLayerHandles, S2tEncoderWeightHandles, S2tEncoderWeights};
use super::graph_config::s2t_encoder_graph_config;
use super::runtime_contract::S2tExecutionMetadata;

const S2T_LAYER_NORM_EPSILON: f32 = 1.0e-5;
const S2T_CONV_KERNEL: usize = 5;
const S2T_CONV_STRIDE: usize = 2;
const S2T_CONV_PADDING: usize = 2;
const S2T_ENCODER_GRAPH_NODES_PER_LAYER: usize = 128;
const S2T_ENCODER_GRAPH_FIXED_NODES: usize = 512;
const S2T_DISABLE_ENCODER_FLASH_ATTN_ENV: &str = "OPENASR_S2T_GGML_DISABLE_ENCODER_FLASH_ATTN";

#[derive(Debug, thiserror::Error)]
pub(crate) enum S2tEncoderError {
    #[error("s2t encoder error: {reason}")]
    Failed { reason: String },
}

impl S2tEncoderError {
    fn failed(reason: impl Into<String>) -> Self {
        Self::Failed {
            reason: reason.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct S2tEncoderOutput {
    pub frame_count: usize,
    pub hidden_size: usize,
    /// Row-major `[frame][hidden]`.
    pub rows: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct S2tEncoderTaps {
    pub conv_output: Vec<f32>,
    pub layer_0_output: Vec<f32>,
    pub layer_11_output: Vec<f32>,
    pub final_layer_norm_output: Vec<f32>,
}

pub(crate) struct S2tEncoderGraphRuntime {
    metadata: S2tExecutionMetadata,
    runner: GgmlCpuGraphRunner,
    loaded_weights: GgmlLoadedWeightContext,
    weights: S2tEncoderWeights,
    handles: S2tEncoderWeightHandles,
}

struct S2tEncoderLayerCountResolver<'a> {
    metadata: &'a GgufMetadata,
}

impl LayerCountResolver for S2tEncoderLayerCountResolver<'_> {
    fn resolve_layer_count(&self, hparam_key: &'static str) -> Option<usize> {
        required_u64_scalar(self.metadata, hparam_key)
            .ok()
            .and_then(|value| usize::try_from(value).ok())
    }
}

/// Exact output length of one S2T Conv1d (`k=5, s=2, pad=2`) for `input` frames.
pub(crate) fn s2t_conv1d_output_len(
    input: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
) -> Option<usize> {
    if kernel == 0 || stride == 0 {
        return None;
    }
    let padded = input.checked_add(padding.checked_mul(2)?)?;
    if padded < kernel {
        return None;
    }
    padded
        .checked_sub(kernel)?
        .checked_div(stride)?
        .checked_add(1)
}

/// Exact encoder frame count after the two S2T strided Conv1d layers.
#[cfg(test)]
pub(crate) fn s2t_encoder_frame_count(n_mel_frames: usize, kernel: usize) -> Option<usize> {
    let t1 = s2t_conv1d_output_len(n_mel_frames, kernel, S2T_CONV_STRIDE, S2T_CONV_PADDING)?;
    if t1 == 0 {
        return None;
    }
    let t2 = s2t_conv1d_output_len(t1, kernel, S2T_CONV_STRIDE, S2T_CONV_PADDING)?;
    (t2 > 0).then_some(t2)
}

fn s2t_encoder_flash_attention_enabled() -> bool {
    std::env::var_os(S2T_DISABLE_ENCODER_FLASH_ATTN_ENV).is_none()
}

impl S2tEncoderGraphRuntime {
    pub(super) fn retains_source_mapping(&self) -> bool {
        self.loaded_weights
            .resident_host_import_capability()
            .is_some()
    }

    pub(crate) fn new(
        weights: &S2tEncoderWeights,
        metadata: S2tExecutionMetadata,
        runtime_preflight: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, S2tEncoderError> {
        if weights.layers.len() != metadata.encoder_n_layers {
            return Err(S2tEncoderError::failed(format!(
                "s2t encoder weights have {} layers but metadata declares {}",
                weights.layers.len(),
                metadata.encoder_n_layers
            )));
        }
        let descriptor = OpenAsrArchitectureRegistry::with_builtins()
            .find_by_model_architecture(S2T_GGML_ARCHITECTURE_ID);
        let block_stack = descriptor.as_ref().and_then(|descriptor| {
            match &descriptor.topology_contract.block_stack {
                OpenAsrBlockStackStrategy::Shared(stack) => Some(stack),
                OpenAsrBlockStackStrategy::ArchitectureGraph { .. } => None,
            }
        });
        let resolver = S2tEncoderLayerCountResolver {
            metadata: runtime_preflight.metadata(),
        };
        validate_stage_against_descriptor(
            S2T_GGML_ARCHITECTURE_ID,
            block_stack,
            OpenAsrStageRole::Encoder,
            OpenAsrOrchestrationShape::Seq2SeqEncoderDecoder,
            StageBuildPlan {
                block_kind: OpenAsrBlockKind::TransformerEncoderLayer,
                tensor_name_scope: "enc.blk",
                family_layer_count: weights.layers.len(),
            },
            &resolver,
        )
        .map_err(|error| {
            S2tEncoderError::failed(format!(
                "s2t encoder block-stack descriptor mismatch: {error:?}"
            ))
        })?;

        let mut config = s2t_encoder_graph_config(backend);
        let topology_nodes = weights
            .layers
            .len()
            .checked_mul(S2T_ENCODER_GRAPH_NODES_PER_LAYER)
            .and_then(|nodes| nodes.checked_add(S2T_ENCODER_GRAPH_FIXED_NODES))
            .ok_or_else(|| S2tEncoderError::failed("s2t encoder graph node capacity overflow"))?;
        config.set_graph_node_capacity(config.graph_size.max(topology_nodes));
        let runner = GgmlCpuGraphRunner::new(config).map_err(|source| {
            S2tEncoderError::failed(format!("s2t encoder runner init failed: {source}"))
        })?;
        let loaded_weights = runner
            .load_gguf_weight_context_from_preflight(runtime_preflight)
            .map_err(|source| {
                S2tEncoderError::failed(format!(
                    "s2t encoder failed to load pack weight context: {source}"
                ))
            })?;
        let handles = S2tEncoderWeightHandles::bind(weights, &loaded_weights)
            .map_err(|error| S2tEncoderError::failed(error.to_string()))?;
        Ok(Self {
            metadata,
            runner,
            loaded_weights,
            weights: weights.clone(),
            handles,
        })
    }

    pub(crate) fn backend_kind(&self) -> GgmlCpuGraphBackend {
        self.runner.backend_kind()
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let handles = self.handles.retained_system_memory_bytes()?;
        let weights = self.weights.retained_system_memory_bytes()?;
        handles
            .checked_add(weights)
            .ok_or_else(|| "s2t encoder retained system-memory byte sum overflowed".to_string())
    }

    pub(crate) fn encode(
        &mut self,
        features: &[f32],
        n_frames: usize,
    ) -> Result<S2tEncoderOutput, S2tEncoderError> {
        Ok(self.encode_impl(features, n_frames, false)?.0)
    }

    #[cfg(test)]
    pub(crate) fn encode_with_taps(
        &mut self,
        features: &[f32],
        n_frames: usize,
    ) -> Result<(S2tEncoderOutput, S2tEncoderTaps), S2tEncoderError> {
        let (output, taps) = self.encode_impl(features, n_frames, true)?;
        let taps = taps.ok_or_else(|| {
            S2tEncoderError::failed("s2t encoder tap capture did not produce taps")
        })?;
        Ok((output, taps))
    }

    fn encode_impl(
        &mut self,
        features: &[f32],
        n_frames: usize,
        capture_taps: bool,
    ) -> Result<(S2tEncoderOutput, Option<S2tEncoderTaps>), S2tEncoderError> {
        let metadata = self.metadata;
        let feature_dim = metadata.feature_dim;
        if n_frames == 0 {
            return Err(S2tEncoderError::failed(
                "s2t encoder requires at least one mel frame",
            ));
        }
        let expected_feature_count = n_frames
            .checked_mul(feature_dim)
            .ok_or_else(|| S2tEncoderError::failed("s2t encoder feature count overflowed"))?;
        if features.len() != expected_feature_count {
            return Err(S2tEncoderError::failed(format!(
                "s2t encoder expected {} feature values for {n_frames} frames x {feature_dim} mels, got {}",
                expected_feature_count,
                features.len()
            )));
        }
        if features.iter().any(|value| !value.is_finite()) {
            return Err(S2tEncoderError::failed(
                "s2t encoder input features contain a non-finite value",
            ));
        }
        let t1 =
            s2t_conv1d_output_len(n_frames, S2T_CONV_KERNEL, S2T_CONV_STRIDE, S2T_CONV_PADDING)
                .filter(|frames| *frames > 0)
                .ok_or_else(|| {
                    S2tEncoderError::failed(format!(
                        "s2t encoder input of {n_frames} mel frames is too short for the conv stem"
                    ))
                })?;
        let t2 = s2t_conv1d_output_len(t1, S2T_CONV_KERNEL, S2T_CONV_STRIDE, S2T_CONV_PADDING)
            .filter(|frames| *frames > 0)
            .ok_or_else(|| {
                S2tEncoderError::failed(format!(
                    "s2t encoder conv stem produced {t1} frames, too short for the second conv"
                ))
            })?;
        if t2 > metadata.max_source_positions || t2.saturating_add(2) > metadata.encoder_pe_rows {
            return Err(S2tEncoderError::failed(format!(
                "s2t encoder input produces {t2} encoder frames, exceeding max_source_positions {} / encoder_pe_rows {}",
                metadata.max_source_positions, metadata.encoder_pe_rows
            )));
        }
        let d_model = metadata.d_model;
        if metadata.conv_channels < 2 || !metadata.conv_channels.is_multiple_of(2) {
            return Err(S2tEncoderError::failed(format!(
                "s2t encoder conv_channels {} must be even and >= 2",
                metadata.conv_channels
            )));
        }

        let handles = &self.handles;
        let mut graph = self.runner.start_graph();

        let input_features = graph
            .new_tensor_2d_f32(n_frames, feature_dim, "s2t_enc_input_features")
            .map_err(build_err("new_tensor_2d(input_features)"))?;
        graph
            .set_input(input_features)
            .map_err(build_err("set_input(input_features)"))?;
        let positions = graph
            .new_tensor_1d_i32(t2, "s2t_enc_positions")
            .map_err(build_err("new_tensor_1d(positions)"))?;
        graph
            .set_input(positions)
            .map_err(build_err("set_input(positions)"))?;
        let mask_len = t2
            .checked_mul(t2)
            .ok_or_else(|| S2tEncoderError::failed("s2t encoder mask length overflowed"))?;
        let mask = graph
            .new_tensor_2d_f32(t2, t2, "s2t_enc_attention_mask")
            .map_err(build_err("new_tensor_2d(mask)"))?;
        graph
            .set_input(mask)
            .map_err(build_err("set_input(mask)"))?;

        // Conv1: [n_frames, 80] -> [t1, conv_channels] + bias -> GLU (channel
        // halves) -> [conv_channels/2, t1] channel-major; transpose back to
        // data layout [t1, conv_channels/2] for Conv2.
        let conv1_glu = s2t_conv_bias_glu(
            &graph,
            handles.conv0_weight.as_graph_tensor(),
            input_features,
            handles.conv0_bias.as_graph_tensor(),
            metadata.conv_channels,
            t1,
            "conv0",
        )?;
        let conv1_data_view = graph
            .transpose(conv1_glu)
            .map_err(build_err("transpose(conv0_glu)"))?;
        let conv2_input = graph
            .cont(conv1_data_view)
            .map_err(build_err("cont(conv0_glu)"))?;

        // Conv2: [t1, conv_channels/2] -> [t2, 2*d_model] + bias -> GLU ->
        // [d_model, t2] (ne0=features, ne1=tokens), directly the transformer
        // block layout (flat memory is row-major [t2][d_model]).
        let conv_output = s2t_conv_bias_glu(
            &graph,
            handles.conv1_weight.as_graph_tensor(),
            conv2_input,
            handles.conv1_bias.as_graph_tensor(),
            d_model.saturating_mul(2),
            t2,
            "conv1",
        )?;
        let conv_tap = capture_taps.then_some(conv_output);

        let embed_scale = (d_model as f64).sqrt() as f32;
        let scaled = graph
            .scale(conv_output, embed_scale)
            .map_err(build_err("scale(embed_scale)"))?;
        let position_embeddings = graph
            .get_rows(handles.pos_enc_pe.as_graph_tensor(), positions)
            .map_err(build_err("get_rows(enc.pos_enc.pe)"))?;
        let mut hidden = graph
            .add(scaled, position_embeddings)
            .map_err(build_err("add(position_embeddings)"))?;

        let use_flash_attention = s2t_encoder_flash_attention_enabled();
        let transformer_config = TransformerEncoderConfig {
            head_dim: metadata.head_dim,
            attention_heads: metadata.encoder_n_heads,
            token_count: t2,
            layer_norm_epsilon: S2T_LAYER_NORM_EPSILON,
            ffn_activation: FeedForwardActivation::Relu,
            use_flash_attention,
        };
        let mut layer0_tap = None;
        let mut layer11_tap = None;
        for (layer_index, layer) in handles.layers.iter().enumerate() {
            hidden = transformer_layer(
                &mut graph,
                hidden,
                mask,
                transformer_config,
                layer_transformer_weights(layer),
                |step, source| {
                    S2tEncoderError::failed(format!(
                        "s2t encoder layer {layer_index} build failed at {step}: {source}"
                    ))
                },
            )?;
            if capture_taps && layer_index == 0 {
                layer0_tap = Some(hidden);
            }
            if capture_taps && layer_index == 11 {
                layer11_tap = Some(hidden);
            }
        }

        let final_layer_norm = apply_affine_layer_norm(
            &graph,
            hidden,
            S2T_LAYER_NORM_EPSILON,
            handles.out_norm_weight.as_graph_tensor(),
            handles.out_norm_bias.as_graph_tensor(),
            AffineLayerNormSteps {
                norm: "ggml_norm(enc.out_norm)",
                scale: "enc.out_norm",
                bias: "enc.out_norm",
            },
            |step, source| {
                S2tEncoderError::failed(format!(
                    "s2t encoder final norm failed at {step}: {source}"
                ))
            },
        )?;
        graph
            .set_output(final_layer_norm)
            .map_err(build_err("set_output(final_layer_norm)"))?;

        if !capture_taps {
            graph
                .prepare_outputs_for_upload(&[final_layer_norm])
                .map_err(build_err("prepare_outputs_for_upload(final_layer_norm)"))?;
        }

        // Host-side transpose of [n_frames][feature_dim] into ggml data layout
        // [time, channel] (memory index time + n_frames * channel).
        let mut transposed_features = vec![0.0_f32; expected_feature_count];
        for time in 0..n_frames {
            for channel in 0..feature_dim {
                transposed_features[channel * n_frames + time] =
                    features[time * feature_dim + channel];
            }
        }
        graph
            .set_f32_slice(
                input_features,
                &transposed_features,
                "s2t_enc_input_features",
            )
            .map_err(build_err("upload(input_features)"))?;
        let position_values: Vec<i32> = (0..t2)
            .map(|index| {
                i32::try_from(index + 2)
                    .map_err(|_| S2tEncoderError::failed("s2t encoder position index exceeds i32"))
            })
            .collect::<Result<_, _>>()?;
        graph
            .set_i32_slice(positions, &position_values, "s2t_enc_positions")
            .map_err(build_err("upload(positions)"))?;
        let zero_mask = vec![0.0_f32; mask_len];
        graph
            .set_f32_slice(mask, &zero_mask, "s2t_enc_attention_mask")
            .map_err(build_err("upload(mask)"))?;

        let output_len = d_model
            .checked_mul(t2)
            .ok_or_else(|| S2tEncoderError::failed("s2t encoder output length overflowed"))?;
        if capture_taps {
            let conv_tap =
                conv_tap.ok_or_else(|| S2tEncoderError::failed("s2t encoder conv tap missing"))?;
            let layer0_tap = layer0_tap
                .ok_or_else(|| S2tEncoderError::failed("s2t encoder layer 0 tap missing"))?;
            let layer11_tap = layer11_tap.ok_or_else(|| {
                S2tEncoderError::failed(
                    "s2t encoder layer 11 tap requires at least 12 encoder layers",
                )
            })?;
            let requested_outputs = vec![
                (conv_tap, output_len),
                (layer0_tap, output_len),
                (layer11_tap, output_len),
                (final_layer_norm, output_len),
            ];
            let mut results = graph
                .compute_outputs_f32(&requested_outputs)
                .map_err(|source| {
                    S2tEncoderError::failed(format!("s2t encoder graph compute failed: {source}"))
                })?;
            let final_rows = results.pop().expect("final output present");
            let layer_11_output = results.pop().expect("layer 11 output present");
            let layer_0_output = results.pop().expect("layer 0 output present");
            let conv_output = results.pop().expect("conv output present");
            let output = S2tEncoderOutput {
                frame_count: t2,
                hidden_size: d_model,
                rows: final_rows.clone(),
            };
            let taps = S2tEncoderTaps {
                conv_output,
                layer_0_output,
                layer_11_output,
                final_layer_norm_output: final_rows,
            };
            Ok((output, Some(taps)))
        } else {
            let rows = graph
                .compute_output_f32(final_layer_norm, output_len)
                .map_err(|source| {
                    S2tEncoderError::failed(format!("s2t encoder graph compute failed: {source}"))
                })?;
            Ok((
                S2tEncoderOutput {
                    frame_count: t2,
                    hidden_size: d_model,
                    rows,
                },
                None,
            ))
        }
    }
}

fn build_err(step: &'static str) -> impl Fn(GgmlCpuGraphError) -> S2tEncoderError {
    move |source| S2tEncoderError::failed(format!("s2t encoder build failed at {step}: {source}"))
}

fn layer_transformer_weights<'a>(
    layer: &S2tEncoderLayerHandles,
) -> TransformerEncoderLayerWeights<'a> {
    // The loaded handles borrow the runtime's `GgmlLoadedWeightContext`, which
    // outlives every graph built in `encode_impl`; `as_graph_tensor` carries no
    // Rust lifetime tied to that context.
    TransformerEncoderLayerWeights {
        attn_norm_weight: layer.attn_norm_weight.as_graph_tensor(),
        attn_norm_bias: layer.attn_norm_bias.as_graph_tensor(),
        attn_q_weight: layer.attn_q_weight.as_graph_tensor(),
        attn_q_bias: layer.attn_q_bias.as_graph_tensor(),
        attn_k_weight: layer.attn_k_weight.as_graph_tensor(),
        attn_k_bias: layer.attn_k_bias.as_graph_tensor(),
        attn_v_weight: layer.attn_v_weight.as_graph_tensor(),
        attn_v_bias: layer.attn_v_bias.as_graph_tensor(),
        attn_out_weight: layer.attn_out_weight.as_graph_tensor(),
        attn_out_bias: layer.attn_out_bias.as_graph_tensor(),
        ffn_norm_weight: layer.ffn_norm_weight.as_graph_tensor(),
        ffn_norm_bias: layer.ffn_norm_bias.as_graph_tensor(),
        ffn_up_weight: layer.ffn_up_weight.as_graph_tensor(),
        ffn_up_bias: layer.ffn_up_bias.as_graph_tensor(),
        ffn_down_weight: layer.ffn_down_weight.as_graph_tensor(),
        ffn_down_bias: layer.ffn_down_bias.as_graph_tensor(),
    }
}

#[allow(clippy::too_many_arguments)]
fn s2t_conv_bias_glu<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    kernel: GgmlCpuTensor<'a>,
    data: GgmlCpuTensor<'a>,
    bias: GgmlCpuTensor<'a>,
    channels: usize,
    time_frames: usize,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, S2tEncoderError> {
    if channels < 2 || !channels.is_multiple_of(2) {
        return Err(S2tEncoderError::failed(format!(
            "s2t conv {step} channels {channels} must be even and >= 2"
        )));
    }
    let conv = graph
        .conv_1d(kernel, data, S2T_CONV_STRIDE, S2T_CONV_PADDING, 1)
        .map_err(build_err(if step == "conv0" {
            "conv_1d(conv0)"
        } else {
            "conv_1d(conv1)"
        }))?;
    let bias_2d = graph
        .reshape_2d(bias, 1, channels)
        .map_err(build_err("reshape_2d(conv_bias)"))?;
    let biased = graph
        .add(conv, bias_2d)
        .map_err(build_err("add(conv_bias)"))?;
    let transposed = graph
        .transpose(biased)
        .map_err(build_err("transpose(conv_output)"))?;
    let contiguous = graph
        .cont(transposed)
        .map_err(build_err("cont(conv_output)"))?;
    let half = channels / 2;
    let element_size = std::mem::size_of::<f32>();
    let row_stride = channels
        .checked_mul(element_size)
        .ok_or_else(|| S2tEncoderError::failed("s2t conv GLU row stride overflowed"))?;
    let gate_offset = half
        .checked_mul(element_size)
        .ok_or_else(|| S2tEncoderError::failed("s2t conv GLU gate offset overflowed"))?;
    let main = graph
        .view_2d(contiguous, half, time_frames, row_stride, 0)
        .map_err(build_err("view_2d(conv_glu_main)"))?;
    let gate = graph
        .view_2d(contiguous, half, time_frames, row_stride, gate_offset)
        .map_err(build_err("view_2d(conv_glu_gate)"))?;
    let gate_sigmoid = graph
        .sigmoid(gate)
        .map_err(build_err("sigmoid(conv_glu_gate)"))?;
    graph
        .mul(main, gate_sigmoid)
        .map_err(build_err("mul(conv_glu)"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::OpenAsrArchitectureRegistry;
    use crate::ggml_runtime::GgufRuntimeSourcePreflight;
    use crate::models::s2t::encoder_weights::load_s2t_encoder_weights;
    use crate::models::s2t::runtime_contract::{parse_s2t_execution_metadata, s2t_runtime_tensors};
    use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
    use std::path::PathBuf;

    fn tiny_encoder_fixture() -> (tempfile::TempPath, GgufRuntimeSourcePreflight) {
        let mut spec = TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-encoder-fixture");
        let metadata = parse_s2t_execution_metadata(&spec.metadata).expect("metadata");
        for (name, dims) in s2t_runtime_tensors(&metadata) {
            if !name.starts_with("enc.") {
                continue;
            }
            if (name.starts_with("enc.subsample.conv.") && name.ends_with(".weight"))
                || (dims.len() == 2 && name.ends_with(".weight"))
            {
                spec = spec.with_tensor_f16(name);
            }
        }
        let file = tempfile::NamedTempFile::new().expect("temp file");
        let persisted = file.into_temp_path();
        write_tiny_gguf_runtime_source(&persisted, &spec).expect("write fixture");
        let runtime_source =
            crate::validate_ggml_runtime_source_path(&persisted).expect("valid runtime source");
        let preflight =
            GgufRuntimeSourcePreflight::from_runtime_source(&runtime_source).expect("preflight");
        (persisted, preflight)
    }

    fn tiny_encoder_runtime() -> (
        tempfile::TempPath,
        GgufRuntimeSourcePreflight,
        S2tEncoderGraphRuntime,
    ) {
        let (path, preflight) = tiny_encoder_fixture();
        let metadata = parse_s2t_execution_metadata(preflight.metadata()).expect("parse metadata");
        let reader = crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(
            &preflight,
        )
        .expect("reader");
        let weights = load_s2t_encoder_weights(&reader, &metadata).expect("weights");
        let runtime =
            S2tEncoderGraphRuntime::new(&weights, metadata, &preflight, GgmlCpuGraphBackend::Cpu)
                .expect("runtime");
        (path, preflight, runtime)
    }

    #[test]
    fn frame_count_math_matches_two_strided_convs() {
        assert_eq!(s2t_encoder_frame_count(584, 5), Some(146));
        assert_eq!(s2t_encoder_frame_count(585, 5), Some(147));
        assert_eq!(s2t_encoder_frame_count(1, 5), Some(1));
        assert_eq!(s2t_encoder_frame_count(2, 5), Some(1));
        assert_eq!(s2t_encoder_frame_count(0, 5), None);
        assert_eq!(s2t_conv1d_output_len(0, 5, 2, 2), None);
        assert_eq!(s2t_conv1d_output_len(584, 5, 0, 2), None);
    }

    #[test]
    fn graph_config_preserves_resolved_backend() {
        for backend in [GgmlCpuGraphBackend::Cpu, GgmlCpuGraphBackend::Metal] {
            let config = s2t_encoder_graph_config(backend);
            assert_eq!(config.backend, backend);
        }
    }

    #[test]
    fn tiny_encoder_runs_on_resolved_cpu_backend() {
        let (_path, _preflight, mut runtime) = tiny_encoder_runtime();
        assert_eq!(runtime.backend_kind(), GgmlCpuGraphBackend::Cpu);
        assert!(runtime.retained_system_memory_bytes().expect("quote") > 0);
        let features = vec![0.0_f32; 8 * 80];
        let output = runtime.encode(&features, 8).expect("encode");
        assert_eq!(output.frame_count, 2);
        assert_eq!(output.hidden_size, 8);
        assert_eq!(output.rows.len(), 2 * 8);
        assert!(output.rows.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn rejects_invalid_features_and_too_long_input() {
        let (_path, _preflight, mut runtime) = tiny_encoder_runtime();
        let error = runtime
            .encode(&[0.0; 80], 2)
            .expect_err("short frame samples mismatch");
        assert!(error.to_string().contains("expected"), "{error}");
        let error = runtime.encode(&[], 0).expect_err("zero frames");
        assert!(error.to_string().contains("at least one"), "{error}");
        let mut nan = vec![0.0_f32; 8 * 80];
        nan[3] = f32::NAN;
        let error = runtime.encode(&nan, 8).expect_err("non-finite");
        assert!(error.to_string().contains("non-finite"), "{error}");
        // Tiny fixture max_source_positions=8; 34 mel frames -> 9 encoder frames.
        let too_long = vec![0.0_f32; 34 * 80];
        let error = runtime.encode(&too_long, 34).expect_err("too long");
        assert!(
            error.to_string().contains("exceeding max_source_positions"),
            "{error}"
        );
    }

    #[test]
    fn validate_stage_descriptor_gate_accepts_tiny_layer_stack() {
        let (_path, preflight) = tiny_encoder_fixture();
        let metadata = parse_s2t_execution_metadata(preflight.metadata()).expect("metadata");
        let descriptor = OpenAsrArchitectureRegistry::with_builtins()
            .find_by_model_architecture(S2T_GGML_ARCHITECTURE_ID)
            .expect("s2t descriptor");
        let stack = match &descriptor.topology_contract.block_stack {
            OpenAsrBlockStackStrategy::Shared(stack) => stack,
            _ => panic!("s2t must use shared block stack"),
        };
        let resolver = S2tEncoderLayerCountResolver {
            metadata: preflight.metadata(),
        };
        let count = validate_stage_against_descriptor(
            S2T_GGML_ARCHITECTURE_ID,
            Some(stack),
            OpenAsrStageRole::Encoder,
            OpenAsrOrchestrationShape::Seq2SeqEncoderDecoder,
            StageBuildPlan {
                block_kind: OpenAsrBlockKind::TransformerEncoderLayer,
                tensor_name_scope: "enc.blk",
                family_layer_count: metadata.encoder_n_layers,
            },
            &resolver,
        )
        .expect("descriptor gate accepts s2t encoder");
        assert_eq!(count, metadata.encoder_n_layers);
    }

    fn read_wav_pcm16_mono_16k(path: &PathBuf) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read wav");
        assert_eq!(&bytes[0..4], b"RIFF", "expected RIFF wav");
        assert_eq!(&bytes[8..12], b"WAVE", "expected WAVE wav");
        let mut index = 12_usize;
        while index + 8 <= bytes.len() {
            let id = &bytes[index..index + 4];
            let size = u32::from_le_bytes([
                bytes[index + 4],
                bytes[index + 5],
                bytes[index + 6],
                bytes[index + 7],
            ]) as usize;
            if id == b"data" {
                let start = index + 8;
                let end = (start + size).min(bytes.len());
                return bytes[start..end]
                    .chunks_exact(2)
                    .map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0)
                    .collect();
            }
            index += 8 + size + (size & 1);
        }
        panic!("wav has no data chunk");
    }

    fn assert_align_file(path: &PathBuf, expected_len: usize) {
        let bytes = std::fs::read(path).unwrap_or_else(|error| {
            panic!("read align file '{}': {error}", path.display());
        });
        assert_eq!(bytes.len(), expected_len * 4, "{}", path.display());
        assert!(bytes.len().is_multiple_of(4));
        let values: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        assert!(
            values.iter().all(|value| value.is_finite()),
            "{} contains non-finite values",
            path.display()
        );
        eprintln!(
            "align file {}: {} values, min={} max={}",
            path.display(),
            values.len(),
            values.iter().fold(f32::INFINITY, |a, b| a.min(*b)),
            values.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b))
        );
    }

    #[test]
    #[ignore = "requires OPENASR_S2T_REAL_PACK + OPENASR_S2T_REAL_WAV + OPENASR_S2T_ALIGN_DIR"]
    fn real_pack_encoder_alignment_dump_when_env_set() {
        let (Some(pack), Some(wav), Some(align_dir)) = (
            std::env::var_os("OPENASR_S2T_REAL_PACK"),
            std::env::var_os("OPENASR_S2T_REAL_WAV"),
            std::env::var_os("OPENASR_S2T_ALIGN_DIR"),
        ) else {
            eprintln!("skipping: real-pack alignment env vars are not set");
            return;
        };
        let pack = PathBuf::from(pack);
        let wav = PathBuf::from(wav);
        let align_dir = PathBuf::from(align_dir);
        let verified = crate::models::pack_verifier::PackVerifier
            .verify_candidate(crate::models::pack_verifier::PackCandidate::new(&pack))
            .expect("real s2t pack must verify");
        let preflight = verified.preflight();
        let metadata = parse_s2t_execution_metadata(preflight.metadata()).expect("s2t metadata");
        assert_eq!(metadata.encoder_n_layers, 12);
        let reader =
            crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(preflight)
                .expect("reader");
        let weights = load_s2t_encoder_weights(&reader, &metadata).expect("encoder weights");
        let mut runtime =
            S2tEncoderGraphRuntime::new(&weights, metadata, preflight, GgmlCpuGraphBackend::Cpu)
                .expect("encoder runtime");
        let samples = read_wav_pcm16_mono_16k(&wav);
        let features = crate::models::s2t::frontend::S2tFrontend::new()
            .features_from_samples(&samples)
            .expect("frontend");
        assert_eq!(features.n_frames, 584);
        assert_eq!(features.n_mels, 80);
        let (output, taps) = runtime
            .encode_with_taps(&features.data, features.n_frames)
            .expect("encoder alignment encode");
        assert_eq!(output.frame_count, 146);
        assert_eq!(output.hidden_size, 256);
        assert_eq!(output.rows.len(), 146 * 256);
        assert!(output.rows.iter().all(|value| value.is_finite()));
        let gguf_metadata = crate::read_gguf_metadata(&pack).expect("metadata read");
        crate::models::s2t::tokenizer::S2tTokenizer::from_metadata(&gguf_metadata)
            .expect("tokenizer");
        std::fs::create_dir_all(&align_dir).expect("align dir");
        let write = |name: &str, values: &[f32]| {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            let path = align_dir.join(name);
            std::fs::write(&path, bytes).expect("write align f32");
            path
        };
        let input_path = write("input_features.f32", &features.data);
        let conv_path = write("encoder_conv_out.f32", &taps.conv_output);
        let layer0_path = write("encoder_layer_00_out.f32", &taps.layer_0_output);
        let layer11_path = write("encoder_layer_11_out.f32", &taps.layer_11_output);
        let final_path = write(
            "encoder_final_layer_norm_out.f32",
            &taps.final_layer_norm_output,
        );
        assert_eq!(
            input_path.file_name().and_then(|s| s.to_str()),
            Some("input_features.f32")
        );
        assert_align_file(&input_path, 584 * 80);
        assert_align_file(&conv_path, 146 * 256);
        assert_align_file(&layer0_path, 146 * 256);
        assert_align_file(&layer11_path, 146 * 256);
        assert_align_file(&final_path, 146 * 256);
        eprintln!(
            "s2t encoder alignment dump written to {}",
            align_dir.display()
        );
    }
}
