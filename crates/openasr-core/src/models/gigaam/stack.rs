//! Single-sequence offline Zapformer convolution, layers and stacks.

use super::attention::{AttentionShape, AttentionWeights, offline_attention};
use super::zapformer_graph::{
    Activation, FeedForwardWeights, activate, attention_gate, encoder_matmul, feed_forward,
    layer_residual, output_norm, rms_norm, stack_downsample,
};
use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuTensor as Tensor,
};

#[derive(Clone, Copy)]
pub(crate) struct ConvolutionWeights<'a> {
    pub in_weight: Tensor<'a>,
    pub in_bias: Tensor<'a>,
    pub depthwise_weight: Tensor<'a>,
    pub depthwise_bias: Tensor<'a>,
    pub mean_weight: Tensor<'a>,
    pub out_weight: Tensor<'a>,
    pub out_bias: Tensor<'a>,
}

#[derive(Clone, Copy)]
pub(crate) struct ConvolutionShape {
    pub channels: usize,
    pub frames: usize,
    pub valid_frames: usize,
    pub kernel: usize,
    pub activation: Activation,
}

fn product(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::UnsupportedInputs {
        reason: "zapformer stack dimension overflow",
    })
}

/// Offline full-context convolution; valid frames are a nonempty prefix.
pub(crate) fn offline_convolution<'a>(
    graph: &Graph<'a>,
    input: Tensor<'a>,
    one: Tensor<'a>,
    w: ConvolutionWeights<'a>,
    s: ConvolutionShape,
) -> Result<Tensor<'a>, Error> {
    if s.channels == 0
        || s.frames == 0
        || s.valid_frames == 0
        || s.valid_frames > s.frames
        || s.kernel == 0
        || s.kernel.is_multiple_of(2)
    {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer convolution requires positive dimensions, odd kernel and nonempty valid prefix",
        });
    }
    let width = product(s.channels, 2)?;
    let stride = product(width, 4)?;
    let offset = product(s.channels, 4)?;
    let input = graph.reshape_2d(input, s.channels, s.frames)?;
    let bias = graph.reshape_1d(w.in_bias, width)?;
    let projected = encoder_matmul(graph, w.in_weight, input)?;
    let projected = graph.reshape_2d(projected, width, s.frames)?;
    let projected = graph.add(projected, bias)?;
    let x = graph.cont(graph.view_2d(projected, s.channels, s.valid_frames, stride, 0)?)?;
    let gate = graph.cont(graph.view_2d(projected, s.channels, s.frames, stride, offset)?)?;
    let time_major = graph.cont(graph.transpose(x)?)?;
    let mean = graph.mean_rows(time_major)?;
    let mean = graph.cont(graph.transpose(mean)?)?;
    let mean = graph.mul(mean, graph.reshape_1d(w.mean_weight, s.channels)?)?;
    let padded = if s.valid_frames == s.frames {
        time_major
    } else {
        let extra =
            i32::try_from(s.frames - s.valid_frames).map_err(|_| Error::UnsupportedInputs {
                reason: "zapformer convolution padding exceeds ggml limit",
            })?;
        graph.pad_first_axis_f32(time_major, extra)?
    };
    let padded = graph.reshape_4d(padded, s.frames, 1, s.channels, 1)?;
    let kernel = graph.reshape_4d(w.depthwise_weight, s.kernel, 1, 1, s.channels)?;
    let conv = graph.depthwise_conv_2d(kernel, padded, 1, 1, s.kernel / 2, 0, 1, 1)?;
    let bias = graph.reshape_4d(w.depthwise_bias, 1, 1, s.channels, 1)?;
    let conv = graph.add(conv, bias)?;
    let conv = graph.reshape_2d(conv, s.frames, s.channels)?;
    let conv = graph.cont(graph.transpose(conv)?)?;
    let combined = graph.add(conv, mean)?;
    let gated = attention_gate(graph, combined, gate, s.channels, s.frames)?;
    let active = activate(graph, gated, one, s.activation)?;
    let output = encoder_matmul(graph, w.out_weight, active)?;
    let output = graph.reshape_2d(output, s.channels, s.frames)?;
    graph.add(output, graph.reshape_1d(w.out_bias, s.channels)?)
}

#[derive(Clone, Copy)]
pub(crate) struct LayerWeights<'a> {
    pub ff1: FeedForwardWeights<'a>,
    pub attention: AttentionWeights<'a>,
    pub convolution: Option<ConvolutionWeights<'a>>,
    pub ff2: Option<FeedForwardWeights<'a>>,
    pub norm: Tensor<'a>,
}

#[derive(Clone, Copy)]
pub(crate) struct LayerShape {
    pub attention: AttentionShape,
    pub hidden: usize,
    pub activation: Activation,
    /// Zero means the middle stack's layer has neither convolution nor FF2.
    pub kernel: usize,
}

pub(crate) fn offline_layer<'a>(
    graph: &Graph<'a>,
    input: Tensor<'a>,
    one: Tensor<'a>,
    w: LayerWeights<'a>,
    s: LayerShape,
) -> Result<Tensor<'a>, Error> {
    let a = s.attention;
    if (s.kernel == 0) != w.convolution.is_none() || w.convolution.is_some() != w.ff2.is_some() {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer layer convolution and second feed-forward must match kernel",
        });
    }
    let ff1 = feed_forward(
        graph,
        input,
        one,
        w.ff1,
        s.activation,
        a.channels,
        s.hidden,
        a.frames,
    )?;
    let x = graph.add(input, ff1)?;
    let attention = offline_attention(graph, input, x, w.attention, a)?;
    let mut x = graph.add(x, attention)?;
    if let (Some(conv), Some(ff2)) = (w.convolution, w.ff2) {
        let conv = offline_convolution(
            graph,
            x,
            one,
            conv,
            ConvolutionShape {
                channels: a.channels,
                frames: a.frames,
                valid_frames: a.valid_frames,
                kernel: s.kernel,
                activation: s.activation,
            },
        )?;
        x = graph.add(x, conv)?;
        let ff = feed_forward(
            graph,
            x,
            one,
            ff2,
            s.activation,
            a.channels,
            s.hidden,
            a.frames,
        )?;
        x = graph.add(x, ff)?;
    }
    let x = layer_residual(graph, input, x, a.channels, a.frames)?;
    rms_norm(graph, x, w.norm, a.channels, a.frames)
}

/// The experimental pair is test-only until the converter can bind both
/// orientations to one admitted source. Independently quantized directions
/// are lossy and generally do not preserve an exact transpose.
#[derive(Clone, Copy)]
enum StackProjection<'a> {
    SharedFloat(Tensor<'a>),
    #[cfg(test)]
    NativePair {
        forward: Tensor<'a>,
        reverse: Tensor<'a>,
    },
}

fn projection_forward<'a>(
    graph: &Graph<'a>,
    projection: StackProjection<'a>,
    x: Tensor<'a>,
) -> Result<Tensor<'a>, Error> {
    match projection {
        StackProjection::SharedFloat(weight) => encoder_matmul(graph, weight, x),
        #[cfg(test)]
        StackProjection::NativePair { forward, .. } => encoder_matmul(graph, forward, x),
    }
}

fn projection_reverse<'a>(
    graph: &Graph<'a>,
    projection: StackProjection<'a>,
    x: Tensor<'a>,
) -> Result<Tensor<'a>, Error> {
    let weight = match projection {
        StackProjection::SharedFloat(w) => graph.cont(graph.transpose(w)?)?,
        #[cfg(test)]
        StackProjection::NativePair { reverse, .. } => reverse,
    };
    encoder_matmul(graph, weight, x)
}

/// Retain the original F16/F32 projection and use its exact graph transpose.
pub(crate) fn offline_stack<'a>(
    graph: &Graph<'a>,
    input: Tensor<'a>,
    one: Tensor<'a>,
    projection: Tensor<'a>,
    input_scale: Tensor<'a>,
    residual_scales: Tensor<'a>,
    input_channels: usize,
    layers: &[LayerWeights<'a>],
    shape: LayerShape,
) -> Result<Tensor<'a>, Error> {
    offline_stack_projection(
        graph,
        input,
        one,
        StackProjection::SharedFloat(projection),
        input_scale,
        residual_scales,
        input_channels,
        layers,
        shape,
    )
}

/// The native-pair branch exists only for experiments, not pack execution.
fn offline_stack_projection<'a>(
    graph: &Graph<'a>,
    input: Tensor<'a>,
    one: Tensor<'a>,
    projection: StackProjection<'a>,
    input_scale: Tensor<'a>,
    residual_scales: Tensor<'a>,
    input_channels: usize,
    layers: &[LayerWeights<'a>],
    shape: LayerShape,
) -> Result<Tensor<'a>, Error> {
    let a = shape.attention;
    if input_channels == 0 || a.channels == 0 || a.frames == 0 || layers.is_empty() {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer stack dimensions and layer count must be positive",
        });
    }
    let scale_count = layers
        .len()
        .checked_add(1)
        .ok_or(Error::UnsupportedInputs {
            reason: "zapformer stack layer count overflow",
        })?;
    let scales = graph.reshape_1d(residual_scales, scale_count)?;
    let input_scale = graph.reshape_1d(input_scale, 1)?;
    let input = graph.reshape_2d(input, input_channels, a.frames)?;
    let projected = projection_forward(graph, projection, input)?;
    let projected = graph.reshape_2d(projected, a.channels, a.frames)?;
    let weight_scale = (input_channels as f32).sqrt().recip() / 0.3;
    let projected = graph.scale(projected, weight_scale)?;
    let scale0 = graph.view_1d(scales, 1, 0)?;
    let mut bypass = graph.mul(projected, scale0)?;
    let mut x = graph.mul(projected, input_scale)?;
    for (index, layer) in layers.iter().enumerate() {
        x = offline_layer(graph, x, one, *layer, shape)?;
        let offset = product(
            index.checked_add(1).ok_or(Error::UnsupportedInputs {
                reason: "zapformer layer index overflow",
            })?,
            4,
        )?;
        let scale = graph.view_1d(scales, 1, offset)?;
        bypass = graph.add(bypass, graph.mul(x, scale)?)?;
    }
    let output = projection_reverse(graph, projection, bypass)?;
    let output = graph.reshape_2d(output, input_channels, a.frames)?;
    graph.add(input, graph.scale(output, weight_scale)?)
}

/// A stack owns one untransposed projection and its model-specific layers.
pub(crate) struct EncoderStack<'a> {
    pub projection: Tensor<'a>,
    pub input_scale: Tensor<'a>,
    pub residual_scales: Tensor<'a>,
    pub layers: &'a [LayerWeights<'a>],
    pub shape: LayerShape,
}

/// Three offline stacks after the frontend, with upstream 1/2/1 frame packing.
/// This is a graph component only: it does not perform frontend or runtime binding.
pub(crate) fn offline_encoder_from_embeddings<'a>(
    graph: &Graph<'a>,
    input: Tensor<'a>,
    one: Tensor<'a>,
    channels: usize,
    frames: usize,
    valid_frames: usize,
    stacks: [&EncoderStack<'a>; 3],
    output_scale: f32,
    output_eps: f32,
) -> Result<Tensor<'a>, Error> {
    if channels == 0 || frames == 0 || valid_frames == 0 || valid_frames > frames {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer encoder requires positive dimensions and a nonempty valid prefix",
        });
    }
    let padded_frames = frames
        .checked_add(frames % 2)
        .ok_or(Error::UnsupportedInputs {
            reason: "zapformer encoder frame padding overflow",
        })?;
    let input = graph.reshape_2d(input, channels, frames)?;
    let mut x = if padded_frames != frames {
        let time = graph.cont(graph.transpose(input)?)?;
        let time = graph.pad_first_axis_f32(time, 1)?;
        graph.cont(graph.transpose(time)?)?
    } else {
        input
    };
    for (index, stack) in stacks.iter().enumerate() {
        let factor = if index == 1 { 2 } else { 1 };
        if factor == 2 && valid_frames < padded_frames {
            let stride = product(channels, 4)?;
            let valid = graph.cont(graph.view_2d(x, channels, valid_frames, stride, 0)?)?;
            let valid = graph.cont(graph.transpose(valid)?)?;
            let extra = i32::try_from(padded_frames - valid_frames).map_err(|_| {
                Error::UnsupportedInputs {
                    reason: "zapformer encoder padding exceeds ggml limit",
                }
            })?;
            let valid = graph.pad_first_axis_f32(valid, extra)?;
            x = graph.cont(graph.transpose(valid)?)?;
        }
        let packed_channels = product(channels, factor)?;
        let stack_frames = padded_frames / factor;
        let mut shape = stack.shape;
        shape.attention.frames = stack_frames;
        shape.attention.valid_frames = valid_frames.div_ceil(factor);
        let packed = stack_downsample(graph, x, channels, padded_frames, factor)?;
        let packed = offline_stack(
            graph,
            packed,
            one,
            stack.projection,
            stack.input_scale,
            stack.residual_scales,
            packed_channels,
            stack.layers,
            shape,
        )?;
        x = graph.reshape_2d(packed, channels, padded_frames)?;
    }
    let stride = product(channels, 4)?;
    let x = graph.cont(graph.view_2d(x, channels, frames, stride, 0)?)?;
    output_norm(graph, x, channels, frames, output_scale, output_eps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
    use crate::models::local_source_import::{
        SafetensorsFile, decode_safetensors_payload_as_f16_bits, decode_safetensors_payload_as_f32,
    };
    enum Values {
        F16(Vec<u16>),
        F32(Vec<f32>),
    }
    fn test_encoder_tier() -> Option<crate::models::pack_quant::PackQuant> {
        use crate::models::pack_quant::PackQuant;
        match std::env::var("GIGAAM_ENCODER_TEST_TIER").as_deref() {
            Err(std::env::VarError::NotPresent) => None,
            Ok("q8_0") => Some(PackQuant::Q8_0),
            Ok("q4_k") => Some(PackQuant::Q4_K),
            _ => panic!("unsupported GIGAAM_ENCODER_TEST_TIER"),
        }
    }
    type StaticEncoderWeights = super::super::native_matmul::EncoderMatmulOwner;
    enum TestEncoderExecution<'a> {
        Owned(super::super::native_matmul::EncoderMatmulExecution<'a>),
        Standalone(&'a mut GgmlCpuGraphRunner),
    }
    impl TestEncoderExecution<'_> {
        fn start_graph(&mut self) -> Graph<'_> {
            match self {
                Self::Owned(execution) => execution.start_graph(),
                Self::Standalone(runner) => runner.start_graph(),
            }
        }
    }
    fn load<'a>(
        graph: &mut Graph<'a>,
        file: &SafetensorsFile,
        uploads: &mut Vec<(Tensor<'a>, Values)>,
        name: &str,
        shape: &[u64],
        matrix: bool,
        weights: Option<&'a StaticEncoderWeights>,
    ) -> Tensor<'a> {
        let entry = file
            .tensor(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(entry.shape, shape, "shape {name}");
        assert_eq!(entry.dtype, "F16", "dtype {name}");
        let bytes = file.tensor_data(entry).unwrap();
        if matrix && let Some(owner) = weights {
            return owner
                .tensor(name)
                .unwrap_or_else(|_| panic!("missing static encoder matrix {name}"));
        }
        let (tensor, values) = if matrix {
            assert_eq!(shape.len(), 2);
            (
                graph
                    .new_tensor_2d_f16(shape[1] as usize, shape[0] as usize, "matrix")
                    .unwrap(),
                Values::F16(
                    decode_safetensors_payload_as_f16_bits(name, &entry.dtype, bytes).unwrap(),
                ),
            )
        } else {
            let count = shape.iter().product::<u64>() as usize;
            (
                graph.new_tensor_1d_f32(count, "vector").unwrap(),
                Values::F32(decode_safetensors_payload_as_f32(name, &entry.dtype, bytes).unwrap()),
            )
        };
        graph.set_input(tensor).unwrap();
        uploads.push((tensor, values));
        tensor
    }
    fn layer<'a>(
        graph: &mut Graph<'a>,
        file: &SafetensorsFile,
        uploads: &mut Vec<(Tensor<'a>, Values)>,
        stack: usize,
        index: usize,
        dim: u64,
        cos: Tensor<'a>,
        sin: Tensor<'a>,
        weights: Option<&'a StaticEncoderWeights>,
    ) -> LayerWeights<'a> {
        let prefix = format!("model.encoder.encoder.encoders.{stack}.layers.{index}.");
        let hidden = dim * 4;
        let q = dim / 2;
        let mut t = |name: &str, shape: &[u64], matrix: bool| {
            load(
                graph,
                file,
                uploads,
                &format!("{prefix}{name}"),
                shape,
                matrix,
                weights,
            )
        };
        let ff1 = FeedForwardWeights {
            in_weight: t("feed_forward1.in_proj.weight", &[hidden, dim], true),
            in_bias: t("feed_forward1.in_proj.bias", &[hidden], false),
            out_weight: t("feed_forward1.out_proj.weight", &[dim, hidden], true),
            out_bias: t("feed_forward1.out_proj.bias", &[dim], false),
        };
        let attention = AttentionWeights {
            norm: t("self_attn.in_norm.weight", &[dim], false),
            qk_weight: t("self_attn.qk_in_proj.weight", &[2 * q, dim], true),
            qk_bias: t("self_attn.qk_in_proj.bias", &[2 * q], false),
            vg_weight: t("self_attn.vg_in_proj.weight", &[3 * q, dim], true),
            vg_bias: t("self_attn.vg_in_proj.bias", &[3 * q], false),
            out_weight: t("self_attn.out_proj.weight", &[dim, q], true),
            out_bias: t("self_attn.out_proj.bias", &[dim], false),
            cos,
            sin,
        };
        let (convolution, ff2) = if stack == 1 {
            (None, None)
        } else {
            let conv = ConvolutionWeights {
                in_weight: t("conv_module.in_proj.weight", &[2 * dim, dim], true),
                in_bias: t("conv_module.in_proj.bias", &[2 * dim], false),
                depthwise_weight: t("conv_module.depthwise_conv.weight", &[dim, 1, 5], false),
                depthwise_bias: t("conv_module.depthwise_conv.bias", &[dim], false),
                mean_weight: t("conv_module.weighted_mean.weights", &[dim], false),
                out_weight: t("conv_module.out_proj.weight", &[dim, dim], true),
                out_bias: t("conv_module.out_proj.bias", &[dim], false),
            };
            let ff = FeedForwardWeights {
                in_weight: t("feed_forward2.in_proj.weight", &[hidden, dim], true),
                in_bias: t("feed_forward2.in_proj.bias", &[hidden], false),
                out_weight: t("feed_forward2.out_proj.weight", &[dim, hidden], true),
                out_bias: t("feed_forward2.out_proj.bias", &[dim], false),
            };
            (Some(conv), Some(ff))
        };
        LayerWeights {
            ff1,
            attention,
            convolution,
            ff2,
            norm: t("norm.weight", &[dim], false),
        }
    }

    fn seq(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + salt) % 17) as i32 - 8) as f32 / 10.0)
            .collect()
    }
    fn tensor<'a>(
        graph: &mut Graph<'a>,
        inputs: &mut Vec<(Tensor<'a>, Vec<f32>)>,
        width: usize,
        rows: usize,
        data: Vec<f32>,
    ) -> Tensor<'a> {
        let t = graph.new_tensor_2d_f32(width, rows, "fixture").unwrap();
        graph.set_input(t).unwrap();
        inputs.push((t, data));
        t
    }
    fn fixture_layer<'a>(
        graph: &mut Graph<'a>,
        inputs: &mut Vec<(Tensor<'a>, Vec<f32>)>,
        cos: Tensor<'a>,
        sin: Tensor<'a>,
    ) -> LayerWeights<'a> {
        let mut t = |w, r, s| tensor(graph, inputs, w, r, seq(w * r, s));
        let ff1 = FeedForwardWeights {
            in_weight: t(4, 8, 1),
            in_bias: t(8, 1, 2),
            out_weight: t(8, 4, 3),
            out_bias: t(4, 1, 4),
        };
        let attention = AttentionWeights {
            norm: t(4, 1, 5),
            qk_weight: t(4, 8, 6),
            qk_bias: t(8, 1, 7),
            vg_weight: t(4, 12, 8),
            vg_bias: t(12, 1, 9),
            out_weight: t(4, 4, 10),
            out_bias: t(4, 1, 11),
            cos,
            sin,
        };
        let convolution = ConvolutionWeights {
            in_weight: t(4, 8, 12),
            in_bias: t(8, 1, 13),
            depthwise_weight: t(3, 4, 14),
            depthwise_bias: t(4, 1, 15),
            mean_weight: t(4, 1, 16),
            out_weight: t(4, 4, 17),
            out_bias: t(4, 1, 18),
        };
        let ff2 = FeedForwardWeights {
            in_weight: t(4, 8, 19),
            in_bias: t(8, 1, 20),
            out_weight: t(8, 4, 21),
            out_bias: t(4, 1, 22),
        };
        LayerWeights {
            ff1,
            attention,
            convolution: Some(convolution),
            ff2: Some(ff2),
            norm: t(4, 1, 23),
        }
    }
    fn close(name: &str, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 0.000_01, "{name} index {i}: {a} != {b}");
        }
    }
    #[test]
    fn offline_convolution_layer_and_stack_match_upstream() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let mut inputs = Vec::new();
        let one = tensor(&mut graph, &mut inputs, 1, 1, vec![1.]);
        let cos = tensor(
            &mut graph,
            &mut inputs,
            1,
            3,
            vec![1., 0.540_302_34, -0.416_146_84],
        );
        let sin = tensor(
            &mut graph,
            &mut inputs,
            1,
            3,
            vec![0., 0.841_470_96, 0.909_297_4],
        );
        let x = tensor(&mut graph, &mut inputs, 4, 3, seq(12, 25));
        let stack_input = tensor(&mut graph, &mut inputs, 3, 3, seq(9, 26));
        let projection_values = seq(12, 24);
        let projection = tensor(&mut graph, &mut inputs, 3, 4, projection_values.clone());
        let mut reverse_values = vec![0.; 12];
        for row in 0..4 {
            for col in 0..3 {
                reverse_values[col * 4 + row] = projection_values[row * 3 + col];
            }
        }
        let projection_reverse = tensor(&mut graph, &mut inputs, 4, 3, reverse_values);
        let input_scale = tensor(&mut graph, &mut inputs, 1, 1, vec![0.7]);
        let residual_scales = tensor(&mut graph, &mut inputs, 3, 1, vec![-0.4, 0.3, 0.6]);
        let weights = fixture_layer(&mut graph, &mut inputs, cos, sin);
        let shape = LayerShape {
            attention: AttentionShape {
                channels: 4,
                frames: 3,
                valid_frames: 2,
                heads: 2,
                query_dim: 2,
                value_dim: 2,
            },
            hidden: 8,
            activation: Activation::SwishRight,
            kernel: 3,
        };
        let ff =
            feed_forward(&graph, x, one, weights.ff1, Activation::SwishRight, 4, 8, 3).unwrap();
        let conv = offline_convolution(
            &graph,
            x,
            one,
            weights.convolution.unwrap(),
            ConvolutionShape {
                channels: 4,
                frames: 3,
                valid_frames: 2,
                kernel: 3,
                activation: Activation::SwishRight,
            },
        )
        .unwrap();
        let layer = offline_layer(&graph, x, one, weights, shape).unwrap();
        let middle_weights = LayerWeights {
            convolution: None,
            ff2: None,
            ..weights
        };
        let middle = offline_layer(
            &graph,
            x,
            one,
            middle_weights,
            LayerShape { kernel: 0, ..shape },
        )
        .unwrap();
        assert!(offline_layer(&graph, x, one, weights, LayerShape { kernel: 0, ..shape }).is_err());
        let stack = offline_stack(
            &graph,
            stack_input,
            one,
            projection,
            input_scale,
            residual_scales,
            3,
            &[weights, weights],
            shape,
        )
        .unwrap();
        let stack_pair = offline_stack_projection(
            &graph,
            stack_input,
            one,
            StackProjection::NativePair {
                forward: projection,
                reverse: projection_reverse,
            },
            input_scale,
            residual_scales,
            3,
            &[weights, weights],
            shape,
        )
        .unwrap();
        assert!(
            offline_stack_projection(
                &graph,
                stack_input,
                one,
                StackProjection::NativePair {
                    forward: projection,
                    reverse: projection
                },
                input_scale,
                residual_scales,
                3,
                &[weights, weights],
                shape
            )
            .is_err()
        );
        for t in [ff, conv, layer, stack, middle, stack_pair] {
            graph.set_output(t).unwrap();
        }
        for (t, data) in inputs {
            graph.set_f32_slice(t, &data, "fixture").unwrap();
        }
        let out = graph
            .compute_outputs_f32(&[
                (ff, 12),
                (conv, 12),
                (layer, 12),
                (stack, 9),
                (middle, 12),
                (stack_pair, 9),
            ])
            .unwrap();
        close("dual projection stack", &out[5], &out[3]);
        // Frozen PyTorch results from the upstream modules with the same fixtures.
        close(
            "ff",
            &out[0],
            &[
                -0.635_281_44,
                0.035_854_46,
                -0.597_321_75,
                0.403_363_47,
                -0.453_286_98,
                0.360_910_24,
                -0.921_172,
                -0.078_107_52,
                -0.059_344_53,
                0.557_316_54,
                -1.009_424_6,
                0.180_050_61,
            ],
        );
        close(
            "convolution",
            &out[1],
            &[
                -0.773_921_67,
                0.037_822_697,
                0.631_884_9,
                -0.150_782_14,
                -0.694_754_9,
                -0.001_964_279_7,
                0.580_803,
                -0.102_786_034,
                -0.752_772_33,
                -0.030_656_768,
                0.682_018_4,
                -0.222_103_24,
            ],
        );
        close(
            "layer",
            &out[2],
            &[
                0.110_366_37,
                0.505_943_54,
                0.394_082_78,
                0.286_380_8,
                0.357_808_3,
                0.082_033_16,
                -0.425_738_3,
                0.043_535_914,
                -0.205_013_63,
                -0.585_657_84,
                0.205_003_08,
                -0.237_412_29,
            ],
        );
        close(
            "middle layer",
            &out[4],
            &[
                0.033_585_206,
                0.529_730_6,
                0.452_197_05,
                0.285_054_3,
                0.306_833_83,
                0.071_172_7,
                -0.637_122_75,
                0.009_671_003,
                -0.255_655_8,
                -0.513_085_8,
                0.120_507_86,
                -0.224_041_63,
            ],
        );
        close(
            "stack",
            &out[3],
            &[
                0.077_251_98,
                0.592_293_86,
                0.637_264_13,
                -0.096_637_43,
                0.064_237_654,
                0.156_982_2,
                -0.074_915_35,
                0.161_106_2,
                0.046_831_608,
            ],
        );
    }

    #[test]
    fn three_stack_encoder_matches_upstream_odd_length_and_padding() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let mut inputs = Vec::new();
        let one = tensor(&mut graph, &mut inputs, 1, 1, vec![1.]);
        let cos4 = tensor(
            &mut graph,
            &mut inputs,
            1,
            4,
            vec![1., 0.540_302_3, -0.416_146_84, -0.989_992_5],
        );
        let sin4 = tensor(
            &mut graph,
            &mut inputs,
            1,
            4,
            vec![0., 0.841_470_96, 0.909_297_4, 0.141_12],
        );
        let cos2 = tensor(&mut graph, &mut inputs, 1, 2, vec![1., 0.540_302_3]);
        let sin2 = tensor(&mut graph, &mut inputs, 1, 2, vec![0., 0.841_470_96]);
        let x = tensor(&mut graph, &mut inputs, 4, 3, seq(12, 25));
        let proj = tensor(&mut graph, &mut inputs, 4, 4, seq(16, 24));
        let proj_middle = tensor(&mut graph, &mut inputs, 8, 4, seq(32, 27));
        let scale = tensor(&mut graph, &mut inputs, 1, 1, vec![0.7]);
        let residual = tensor(&mut graph, &mut inputs, 2, 1, vec![-0.4, 0.6]);
        let outer = fixture_layer(&mut graph, &mut inputs, cos4, sin4);
        let middle = fixture_layer(&mut graph, &mut inputs, cos2, sin2);
        let middle = LayerWeights {
            convolution: None,
            ff2: None,
            ..middle
        };
        let shape = LayerShape {
            attention: AttentionShape {
                channels: 4,
                frames: 4,
                valid_frames: 2,
                heads: 2,
                query_dim: 2,
                value_dim: 2,
            },
            hidden: 8,
            activation: Activation::SwishRight,
            kernel: 3,
        };
        let outer_layers = [outer];
        let middle_layers = [middle];
        let a = EncoderStack {
            projection: proj,
            input_scale: scale,
            residual_scales: residual,
            layers: &outer_layers,
            shape,
        };
        let b = EncoderStack {
            projection: proj_middle,
            input_scale: scale,
            residual_scales: residual,
            layers: &middle_layers,
            shape: LayerShape { kernel: 0, ..shape },
        };
        let out = offline_encoder_from_embeddings(&graph, x, one, 4, 3, 2, [&a, &b, &a], 0.2, 0.1)
            .unwrap();
        graph.set_output(out).unwrap();
        for (t, data) in inputs {
            graph.set_f32_slice(t, &data, "fixture").unwrap();
        }
        let actual = graph.compute_output_f32(out, 12).unwrap();
        close(
            "three stack encoder",
            &actual,
            &[
                0.007_384_346_3,
                -0.344_664_5,
                -0.068_640_63,
                0.170_864_67,
                0.051_986_016,
                0.377_160_34,
                -0.052_104_55,
                -0.083_575_06,
                0.064_367,
                -0.297_261_27,
                -0.058_691_334,
                0.233_976_19,
            ],
        );
    }

    #[test]
    fn convolution_rejects_invalid_shapes() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let graph = runner.start_graph();
        let t = graph.new_tensor_1d_f32(1, "x").unwrap();
        let w = ConvolutionWeights {
            in_weight: t,
            in_bias: t,
            depthwise_weight: t,
            depthwise_bias: t,
            mean_weight: t,
            out_weight: t,
            out_bias: t,
        };
        for s in [
            ConvolutionShape {
                channels: 4,
                frames: 3,
                valid_frames: 0,
                kernel: 3,
                activation: Activation::Silu,
            },
            ConvolutionShape {
                channels: 4,
                frames: 3,
                valid_frames: 4,
                kernel: 3,
                activation: Activation::Silu,
            },
            ConvolutionShape {
                channels: 4,
                frames: 3,
                valid_frames: 2,
                kernel: 2,
                activation: Activation::Silu,
            },
            ConvolutionShape {
                channels: usize::MAX,
                frames: 3,
                valid_frames: 2,
                kernel: 3,
                activation: Activation::Silu,
            },
        ] {
            assert!(offline_convolution(&graph, t, t, w, s).is_err());
        }
    }

    #[test]
    #[ignore = "requires official RNNT checkpoint and upstream stack references"]
    fn official_rnnt_stack0_and_each_layer_match_pytorch() {
        let file =
            SafetensorsFile::open(std::env::var("GIGAAM_ATTENTION_CHECKPOINT").unwrap()).unwrap();
        let reference =
            std::path::PathBuf::from(std::env::var("GIGAAM_STACK_REFERENCE_DIR").unwrap());
        let mut config = GgmlCpuGraphConfig::conservative_default();
        config.set_graph_node_capacity(16384);
        let mut runner = GgmlCpuGraphRunner::new(config).unwrap();
        let mut graph = runner.start_graph();
        let mut uploads = Vec::new();
        let mut make = |data: Vec<f32>| {
            let t = graph.new_tensor_1d_f32(data.len(), "input").unwrap();
            graph.set_input(t).unwrap();
            uploads.push((t, Values::F32(data)));
            t
        };
        let one = make(vec![1.]);
        let x = make(seq(768 * 3, 8));
        let table = "model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.";
        let mut read_table = |name: &str| {
            let name = format!("{table}{name}");
            let t = file.tensor(&name).unwrap();
            assert_eq!(t.shape, &[1, 1, 10000, 16]);
            let data =
                decode_safetensors_payload_as_f32(&name, &t.dtype, file.tensor_data(t).unwrap())
                    .unwrap();
            make(data[..48].to_vec())
        };
        let cos = read_table("cos");
        let sin = read_table("sin");
        let p = "model.encoder.encoder.encoders.0.";
        let projection = load(
            &mut graph,
            &file,
            &mut uploads,
            &format!("{p}proj.weight"),
            &[768, 768],
            true,
            None,
        );
        let input_scale = load(
            &mut graph,
            &file,
            &mut uploads,
            &format!("{p}input_scale"),
            &[1],
            false,
            None,
        );
        let residual_scales = load(
            &mut graph,
            &file,
            &mut uploads,
            &format!("{p}residual_scales"),
            &[5],
            false,
            None,
        );
        let weights: Vec<_> = (0..4)
            .map(|i| layer(&mut graph, &file, &mut uploads, 0, i, 768, cos, sin, None))
            .collect();
        let shape = LayerShape {
            attention: AttentionShape {
                channels: 768,
                frames: 3,
                valid_frames: 2,
                heads: 12,
                query_dim: 32,
                value_dim: 32,
            },
            hidden: 3072,
            activation: Activation::Silu,
            kernel: 5,
        };
        let ff = feed_forward(
            &graph,
            x,
            one,
            weights[0].ff1,
            Activation::Silu,
            768,
            3072,
            3,
        )
        .unwrap();
        let conv = offline_convolution(
            &graph,
            x,
            one,
            weights[0].convolution.unwrap(),
            ConvolutionShape {
                channels: 768,
                frames: 3,
                valid_frames: 2,
                kernel: 5,
                activation: Activation::Silu,
            },
        )
        .unwrap();
        let stack = offline_stack(
            &graph,
            x,
            one,
            projection,
            input_scale,
            residual_scales,
            768,
            &weights,
            shape,
        )
        .unwrap();
        let x2 = graph.reshape_2d(x, 768, 3).unwrap();
        let mut current = encoder_matmul(&graph, projection, x2).unwrap();
        current = graph
            .scale(current, (768_f32).sqrt().recip() / 0.3)
            .unwrap();
        current = graph.mul(current, input_scale).unwrap();
        let mut layer_outputs = Vec::new();
        for weight in &weights {
            current = offline_layer(&graph, current, one, *weight, shape).unwrap();
            layer_outputs.push(current);
        }
        for output in [ff, conv, stack]
            .into_iter()
            .chain(layer_outputs.iter().copied())
        {
            graph.set_output(output).unwrap();
        }
        for (t, v) in uploads {
            match v {
                Values::F16(v) => graph.set_f16_bits_slice(t, &v, "fixture").unwrap(),
                Values::F32(v) => graph.set_f32_slice(t, &v, "fixture").unwrap(),
            }
        }
        let outputs = graph
            .compute_outputs_f32(&[
                (ff, 2304),
                (conv, 2304),
                (stack, 2304),
                (layer_outputs[0], 2304),
                (layer_outputs[1], 2304),
                (layer_outputs[2], 2304),
                (layer_outputs[3], 2304),
            ])
            .unwrap();
        for (actual, name) in outputs.iter().zip([
            "feed-forward",
            "convolution",
            "stack",
            "layer-0",
            "layer-1",
            "layer-2",
            "layer-3",
        ]) {
            let bytes = std::fs::read(reference.join(format!("{name}.f32"))).unwrap();
            assert_eq!(bytes.len(), actual.len() * 4);
            let expected: Vec<_> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert!(actual.iter().all(|x| x.is_finite()) && expected.iter().all(|x| x.is_finite()));
            let max = actual
                .iter()
                .zip(expected)
                .map(|(&a, b)| (a - b).abs())
                .fold(0_f32, f32::max);
            eprintln!("official RNNT stack0 {name} max_abs_error={max}");
            assert!(max < 0.000_2, "{name} max error {max}");
        }
        drop(graph);
        drop(runner);

        // Repeat with all 19 layers and the real 1/2/1 frame-packing path.
        let reference =
            std::path::PathBuf::from(std::env::var("GIGAAM_ENCODER_REFERENCE_DIR").unwrap());
        let mut config = GgmlCpuGraphConfig::conservative_default();
        config.set_graph_node_capacity(32768);
        let mut runner = GgmlCpuGraphRunner::new(config).unwrap();
        let mut graph = runner.start_graph();
        let mut uploads = Vec::new();
        let mut make = |data: Vec<f32>| {
            let t = graph.new_tensor_1d_f32(data.len(), "input").unwrap();
            graph.set_input(t).unwrap();
            uploads.push((t, Values::F32(data)));
            t
        };
        let one = make(vec![1.]);
        let input = make(seq(768 * 3, 8));
        let mut table = |name: &str, n: usize| {
            let name = format!("model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.{name}");
            let t = file.tensor(&name).unwrap();
            let values =
                decode_safetensors_payload_as_f32(&name, &t.dtype, file.tensor_data(t).unwrap())
                    .unwrap();
            make(values[..n * 16].to_vec())
        };
        let cos4 = table("cos", 4);
        let sin4 = table("sin", 4);
        let cos2 = table("cos", 2);
        let sin2 = table("sin", 2);
        struct TestStack<'a> {
            projection: Tensor<'a>,
            input_scale: Tensor<'a>,
            residual: Tensor<'a>,
            layers: Vec<LayerWeights<'a>>,
            shape: LayerShape,
        }
        let mut stacks = Vec::new();
        for (i, dim, count, heads, kernel, inc, cos, sin) in [
            (0, 768_u64, 4, 12, 5, 768, cos4, sin4),
            (1, 1024, 11, 16, 0, 1536, cos2, sin2),
            (2, 768, 4, 12, 5, 768, cos4, sin4),
        ] {
            let prefix = format!("model.encoder.encoder.encoders.{i}.");
            let projection = load(
                &mut graph,
                &file,
                &mut uploads,
                &format!("{prefix}proj.weight"),
                &[dim, inc],
                true,
                None,
            );
            let input_scale = load(
                &mut graph,
                &file,
                &mut uploads,
                &format!("{prefix}input_scale"),
                &[1],
                false,
                None,
            );
            let residual = load(
                &mut graph,
                &file,
                &mut uploads,
                &format!("{prefix}residual_scales"),
                &[(count + 1) as u64],
                false,
                None,
            );
            let layers = (0..count)
                .map(|j| layer(&mut graph, &file, &mut uploads, i, j, dim, cos, sin, None))
                .collect();
            let shape = LayerShape {
                attention: AttentionShape {
                    channels: dim as usize,
                    frames: if i == 1 { 2 } else { 4 },
                    valid_frames: if i == 1 { 1 } else { 2 },
                    heads,
                    query_dim: 32,
                    value_dim: 32,
                },
                hidden: 4 * dim as usize,
                activation: Activation::Silu,
                kernel,
            };
            stacks.push(TestStack {
                projection,
                input_scale,
                residual,
                layers,
                shape,
            });
        }
        let scalar = |name: &str| {
            let t = file.tensor(name).unwrap();
            assert!(t.shape.is_empty());
            decode_safetensors_payload_as_f32(name, &t.dtype, file.tensor_data(t).unwrap()).unwrap()
                [0]
        };
        let output_scale = scalar("model.encoder.encoder.out_norm.scale");
        let output_eps = scalar("model.encoder.encoder.out_norm.eps");
        fn build<'a>(s: &'a TestStack<'a>) -> EncoderStack<'a> {
            EncoderStack {
                projection: s.projection,
                input_scale: s.input_scale,
                residual_scales: s.residual,
                layers: &s.layers,
                shape: s.shape,
            }
        }
        let a = build(&stacks[0]);
        let b = build(&stacks[1]);
        let c = build(&stacks[2]);
        let encoder = offline_encoder_from_embeddings(
            &graph,
            input,
            one,
            768,
            3,
            2,
            [&a, &b, &c],
            output_scale,
            output_eps,
        )
        .unwrap();
        let initial = graph.reshape_2d(input, 768, 3).unwrap();
        let initial = graph.cont(graph.transpose(initial).unwrap()).unwrap();
        let initial = graph.pad_first_axis_f32(initial, 1).unwrap();
        let mut x = graph.cont(graph.transpose(initial).unwrap()).unwrap();
        let mut named = vec![(encoder, "encoder".to_string(), 768 * 3)];
        for (i, stack) in stacks.iter().enumerate() {
            let factor = if i == 1 { 2 } else { 1 };
            if i == 1 {
                let valid = graph
                    .cont(graph.view_2d(x, 768, 2, 768 * 4, 0).unwrap())
                    .unwrap();
                let valid = graph.cont(graph.transpose(valid).unwrap()).unwrap();
                let valid = graph.pad_first_axis_f32(valid, 2).unwrap();
                x = graph.cont(graph.transpose(valid).unwrap()).unwrap();
            }
            let packed = stack_downsample(&graph, x, 768, 4, factor).unwrap();
            let mut current = encoder_matmul(&graph, stack.projection, packed).unwrap();
            current = graph
                .scale(current, ((768 * factor) as f32).sqrt().recip() / 0.3)
                .unwrap();
            current = graph.mul(current, stack.input_scale).unwrap();
            for (j, weights) in stack.layers.iter().enumerate() {
                current = offline_layer(&graph, current, one, *weights, stack.shape).unwrap();
                named.push((
                    current,
                    format!("stack-{i}-layer-{j}"),
                    stack.shape.attention.channels * stack.shape.attention.frames,
                ));
            }
            let result = offline_stack(
                &graph,
                packed,
                one,
                stack.projection,
                stack.input_scale,
                stack.residual,
                768 * factor,
                &stack.layers,
                stack.shape,
            )
            .unwrap();
            x = graph.reshape_2d(result, 768, 4).unwrap();
            named.push((x, format!("stack-{i}"), 768 * 4));
        }
        for (t, _, _) in &named {
            graph.set_output(*t).unwrap();
        }
        for (t, v) in uploads {
            match v {
                Values::F16(v) => graph.set_f16_bits_slice(t, &v, "fixture").unwrap(),
                Values::F32(v) => graph.set_f32_slice(t, &v, "fixture").unwrap(),
            }
        }
        let specs: Vec<_> = named.iter().map(|(t, _, n)| (*t, *n)).collect();
        let results = graph.compute_outputs_f32(&specs).unwrap();
        for (actual, (_, name, _)) in results.iter().zip(&named) {
            let bytes = std::fs::read(reference.join(format!("{name}.f32"))).unwrap();
            assert_eq!(bytes.len(), actual.len() * 4);
            let expected: Vec<_> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert!(actual.iter().all(|x| x.is_finite()) && expected.iter().all(|x| x.is_finite()));
            let max = actual
                .iter()
                .zip(expected)
                .map(|(&a, b)| (a - b).abs())
                .fold(0_f32, f32::max);
            eprintln!("official RNNT {name} max_abs_error={max}");
            assert!(max < 0.000_5, "{name} max error {max}");
        }
    }

    fn assert_direct_placement(
        collector: &crate::ggml_runtime::GgmlExecutionTelemetryCollector,
        device: &str,
        expected_graphs: usize,
    ) {
        let placement = collector.snapshot();
        eprintln!("encoder placement={placement:?}");
        assert!(expected_graphs > 0);
        assert_eq!(placement.direct_graph_computes, expected_graphs as u64);
        assert_eq!(placement.scheduler_graph_computes, 0);
        assert!(placement.fallback_node_samples_by_backend.is_empty());
        let nodes = placement.observed_compute_nodes_by_backend;
        assert_eq!(nodes.len(), 1);
        let (_, backend) = device.split_once(':').unwrap();
        assert!(nodes[backend] > 0);
    }

    #[test]
    #[ignore = "requires official checkpoint and real-audio reference"]
    fn official_audio_logmel_to_encoder_and_each_layer_match_pytorch() {
        use super::super::frontend_graph::{
            Conv2d, FrontendWeights, causal_frontend, offline_logmel_encoder,
        };
        let file =
            SafetensorsFile::open(std::env::var("GIGAAM_FRONTEND_CHECKPOINT").unwrap()).unwrap();
        let reference =
            std::path::PathBuf::from(std::env::var("GIGAAM_AUDIO_REFERENCE_DIR").unwrap());
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reference.join("shape.json")).unwrap()).unwrap();
        let frames = meta["frames"].as_u64().unwrap() as usize;
        let valid_frames = meta["valid_frames"].as_u64().unwrap_or(frames as u64) as usize;
        let embed_valid = meta["encoder_frames"].as_u64().unwrap() as usize;
        let embed_frames = frames.div_ceil(4);
        let padded = embed_frames + embed_frames % 2;
        let mut config = GgmlCpuGraphConfig::conservative_default();
        let backend = match std::env::var("GIGAAM_ENCODER_TEST_BACKEND").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("cpu") => {
                crate::ggml_runtime::GgmlCpuGraphBackend::Cpu
            }
            Ok("metal") => crate::ggml_runtime::GgmlCpuGraphBackend::Metal,
            _ => panic!("unsupported encoder backend"),
        };
        config.backend = backend;
        config.use_scheduler = false;
        config.set_graph_node_capacity(32768);
        let runner = GgmlCpuGraphRunner::new(config).unwrap();
        assert_eq!(runner.backend_kind(), backend);
        assert!(!runner.uses_scheduler());
        let device = runner.backend_label();
        let collector = crate::ggml_runtime::GgmlExecutionTelemetryCollector::new();
        let _guard = collector.install();
        eprintln!(
            "encoder graph requested={backend:?} actual={:?} device={} scheduler=false tier={:?}",
            runner.backend_kind(),
            runner.backend_label(),
            test_encoder_tier()
        );
        let (static_weights, mut standalone_runner) = match test_encoder_tier() {
            Some(tier) => (
                Some(
                    super::super::native_matmul::real_weight_tests::prepare_static_encoder(
                        runner, &file, tier,
                    ),
                ),
                None,
            ),
            None => (None, Some(runner)),
        };
        let mut runner = match &static_weights {
            Some(owner) => TestEncoderExecution::Owned(owner.execution().unwrap()),
            None => TestEncoderExecution::Standalone(standalone_runner.as_mut().unwrap()),
        };
        if let Some(owner) = &static_weights {
            assert_eq!(owner.len(), 131);
            eprintln!("encoder static WEIGHTS bindings count=131 (see diagnostic group counts)");
        }
        let mut graph = runner.start_graph();
        let mut uploads = Vec::new();
        let bytes = std::fs::read(reference.join("logmel.f32")).unwrap();
        assert_eq!(bytes.len(), frames * 64 * 4);
        let values: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let x = graph.new_tensor_2d_f32(64, frames, "logmel").unwrap();
        graph.set_input(x).unwrap();
        uploads.push((x, Values::F32(values)));
        let one = graph.new_tensor_1d_f32(1, "one").unwrap();
        graph.set_input(one).unwrap();
        uploads.push((one, Values::F32(vec![1.])));
        let prefix = "model.encoder.encoder_embed.";
        let mut t = |name: &str, shape: &[u64], matrix: bool| {
            load(
                &mut graph,
                &file,
                &mut uploads,
                &format!("{prefix}{name}"),
                shape,
                matrix,
                static_weights.as_ref(),
            )
        };
        let conv1 = Conv2d {
            weight: t("conv1.weight", &[16, 1, 3, 3], false),
            bias: t("conv1.bias", &[16], false),
        };
        let conv2 = Conv2d {
            weight: t("conv2.weight", &[32, 16, 3, 3], false),
            bias: t("conv2.bias", &[32], false),
        };
        let conv3 = Conv2d {
            weight: t("conv3.weight", &[64, 32, 3, 3], false),
            bias: t("conv3.bias", &[64], false),
        };
        let depthwise = Conv2d {
            weight: t("convnext.depthwise_conv.weight", &[64, 1, 3, 3], false),
            bias: t("convnext.depthwise_conv.bias", &[64], false),
        };
        let pointwise1 = Conv2d {
            weight: t("convnext.pointwise_conv1.weight", &[192, 64, 1, 1], false),
            bias: t("convnext.pointwise_conv1.bias", &[192], false),
        };
        let pointwise2 = Conv2d {
            weight: t("convnext.pointwise_conv2.weight", &[64, 192, 1, 1], false),
            bias: t("convnext.pointwise_conv2.bias", &[64], false),
        };
        let frontend = FrontendWeights {
            conv1,
            conv2,
            conv3,
            depthwise,
            pointwise1,
            pointwise2,
            out_weight: t("out.weight", &[768, 960], true),
            out_bias: t("out.bias", &[768], false),
        };
        let mut table = |name: &str, n: usize| {
            let name = format!("model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.{name}");
            let entry = file.tensor(&name).unwrap();
            let data = decode_safetensors_payload_as_f32(
                &name,
                &entry.dtype,
                file.tensor_data(entry).unwrap(),
            )
            .unwrap();
            let t = graph.new_tensor_1d_f32(n * 16, "table").unwrap();
            graph.set_input(t).unwrap();
            uploads.push((t, Values::F32(data[..n * 16].to_vec())));
            t
        };
        let cos = table("cos", padded);
        let sin = table("sin", padded);
        let cos2 = table("cos", padded / 2);
        let sin2 = table("sin", padded / 2);
        struct TestStack<'a> {
            projection: Tensor<'a>,
            scale: Tensor<'a>,
            residual: Tensor<'a>,
            layers: Vec<LayerWeights<'a>>,
            shape: LayerShape,
        }
        fn build<'a>(s: &'a TestStack<'a>) -> EncoderStack<'a> {
            EncoderStack {
                projection: s.projection,
                input_scale: s.scale,
                residual_scales: s.residual,
                layers: &s.layers,
                shape: s.shape,
            }
        }
        let mut stacks = Vec::new();
        for (i, dim, count, heads, kernel, inc, c, s) in [
            (0, 768_u64, 4, 12, 5, 768, cos, sin),
            (1, 1024, 11, 16, 0, 1536, cos2, sin2),
            (2, 768, 4, 12, 5, 768, cos, sin),
        ] {
            let p = format!("model.encoder.encoder.encoders.{i}.");
            let projection = load(
                &mut graph,
                &file,
                &mut uploads,
                &format!("{p}proj.weight"),
                &[dim, inc],
                true,
                static_weights.as_ref(),
            );
            let scale = load(
                &mut graph,
                &file,
                &mut uploads,
                &format!("{p}input_scale"),
                &[1],
                false,
                static_weights.as_ref(),
            );
            let residual = load(
                &mut graph,
                &file,
                &mut uploads,
                &format!("{p}residual_scales"),
                &[(count + 1) as u64],
                false,
                static_weights.as_ref(),
            );
            let layers = (0..count)
                .map(|j| {
                    layer(
                        &mut graph,
                        &file,
                        &mut uploads,
                        i,
                        j,
                        dim,
                        c,
                        s,
                        static_weights.as_ref(),
                    )
                })
                .collect();
            let factor = if i == 1 { 2 } else { 1 };
            let shape = LayerShape {
                attention: AttentionShape {
                    channels: dim as usize,
                    frames: padded / factor,
                    valid_frames: embed_valid.div_ceil(factor),
                    heads,
                    query_dim: 32,
                    value_dim: 32,
                },
                hidden: 4 * dim as usize,
                activation: Activation::Silu,
                kernel,
            };
            stacks.push(TestStack {
                projection,
                scale,
                residual,
                layers,
                shape,
            });
        }
        let scalar = |name: &str| {
            let entry = file.tensor(name).unwrap();
            decode_safetensors_payload_as_f32(name, &entry.dtype, file.tensor_data(entry).unwrap())
                .unwrap()[0]
        };
        let a = build(&stacks[0]);
        let b = build(&stacks[1]);
        let c = build(&stacks[2]);
        let encoder = offline_logmel_encoder(
            &graph,
            x,
            one,
            frontend,
            frames,
            valid_frames,
            [&a, &b, &c],
            scalar("model.encoder.encoder.out_norm.scale"),
            scalar("model.encoder.encoder.out_norm.eps"),
        )
        .unwrap();
        let final_only = std::env::var_os("GIGAAM_ENCODER_FINAL_ONLY").is_some();
        let named = if final_only {
            assert!(std::env::var_os("GIGAAM_LAYER0_DIAG").is_none());
            eprintln!("encoder-only output frames={embed_frames} valid={embed_valid} channels=768");
            vec![(encoder, "encoder".to_string(), embed_frames * 768)]
        } else {
            let embed = causal_frontend(&graph, x, frontend, frames, valid_frames).unwrap();
            assert_eq!(embed.frames, embed_frames);
            assert_eq!(embed.valid_frames, embed_valid);
            let mut current = graph
                .cont(graph.transpose(embed.embeddings).unwrap())
                .unwrap();
            if padded != embed_frames {
                current = graph.pad_first_axis_f32(current, 1).unwrap();
            }
            let mut x = graph.cont(graph.transpose(current).unwrap()).unwrap();
            let proj_input = graph
                .reshape_2d(
                    graph
                        .cont(graph.permute(embed.convnext, 0, 2, 1, 3).unwrap())
                        .unwrap(),
                    960,
                    embed_frames,
                )
                .unwrap();
            let mut named = vec![
                (
                    proj_input,
                    "frontend-projection-input".to_string(),
                    embed_frames * 960,
                ),
                (
                    embed.embeddings,
                    "embeddings".to_string(),
                    embed_frames * 768,
                ),
                (encoder, "encoder".to_string(), embed_frames * 768),
            ];
            for (i, stack) in stacks.iter().enumerate() {
                let factor = if i == 1 { 2 } else { 1 };
                if factor == 2 && embed_valid < padded {
                    let valid = graph
                        .cont(graph.view_2d(x, 768, embed_valid, 768 * 4, 0).unwrap())
                        .unwrap();
                    let valid = graph.cont(graph.transpose(valid).unwrap()).unwrap();
                    let valid = graph
                        .pad_first_axis_f32(valid, (padded - embed_valid) as i32)
                        .unwrap();
                    x = graph.cont(graph.transpose(valid).unwrap()).unwrap();
                }
                let packed = stack_downsample(&graph, x, 768, padded, factor).unwrap();
                let mut layer_input = encoder_matmul(&graph, stack.projection, packed).unwrap();
                layer_input = graph
                    .scale(layer_input, ((768 * factor) as f32).sqrt().recip() / 0.3)
                    .unwrap();
                layer_input = graph.mul(layer_input, stack.scale).unwrap();
                if i == 0 && std::env::var_os("GIGAAM_LAYER0_DIAG").is_some() {
                    let size = stack.shape.attention.channels * stack.shape.attention.frames;
                    named.push((layer_input, "diag-projection".into(), size));
                    let diag_input = if let Some(path) = std::env::var_os("GIGAAM_LAYER0_INPUT") {
                        let raw = std::fs::read(path).unwrap();
                        assert_eq!(raw.len(), size * 4);
                        let vals: Vec<f32> = raw
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                            .collect();
                        assert!(vals.iter().all(|v| v.is_finite()));
                        let t = graph
                            .new_tensor_2d_f32(
                                stack.shape.attention.channels,
                                stack.shape.attention.frames,
                                "layer0_fixed_input",
                            )
                            .unwrap();
                        graph.set_input(t).unwrap();
                        uploads.push((t, Values::F32(vals)));
                        t
                    } else {
                        layer_input
                    };
                    named.push((diag_input, "diag-input".into(), size));
                    let w = stack.layers[0];
                    let a = stack.shape.attention;
                    let ff_pre = encoder_matmul(&graph, w.ff1.in_weight, diag_input).unwrap();
                    let ff_pre = graph
                        .add(
                            ff_pre,
                            graph.reshape_1d(w.ff1.in_bias, stack.shape.hidden).unwrap(),
                        )
                        .unwrap();
                    let ff_active = activate(&graph, ff_pre, one, stack.shape.activation).unwrap();
                    named.push((ff_pre, "diag-ff1-pre".into(), stack.shape.hidden * a.frames));
                    named.push((
                        ff_active,
                        "diag-ff1-activation".into(),
                        stack.shape.hidden * a.frames,
                    ));
                    let ff = feed_forward(
                        &graph,
                        diag_input,
                        one,
                        w.ff1,
                        stack.shape.activation,
                        a.channels,
                        stack.shape.hidden,
                        a.frames,
                    )
                    .unwrap();
                    let post_ff = graph.add(diag_input, ff).unwrap();
                    let att =
                        offline_attention(&graph, diag_input, post_ff, w.attention, a).unwrap();
                    let post_att = graph.add(post_ff, att).unwrap();
                    let cv = offline_convolution(
                        &graph,
                        post_att,
                        one,
                        w.convolution.unwrap(),
                        ConvolutionShape {
                            channels: a.channels,
                            frames: a.frames,
                            valid_frames: a.valid_frames,
                            kernel: stack.shape.kernel,
                            activation: stack.shape.activation,
                        },
                    )
                    .unwrap();
                    let post_cv = graph.add(post_att, cv).unwrap();
                    let ff2 = feed_forward(
                        &graph,
                        post_cv,
                        one,
                        w.ff2.unwrap(),
                        stack.shape.activation,
                        a.channels,
                        stack.shape.hidden,
                        a.frames,
                    )
                    .unwrap();
                    let post_ff2 = graph.add(post_cv, ff2).unwrap();
                    let residual =
                        layer_residual(&graph, diag_input, post_ff2, a.channels, a.frames).unwrap();
                    let norm = rms_norm(&graph, residual, w.norm, a.channels, a.frames).unwrap();
                    let direct = offline_layer(&graph, diag_input, one, w, stack.shape).unwrap();
                    for (name, value) in [
                        ("ff1", ff),
                        ("post-ff1", post_ff),
                        ("attention", att),
                        ("post-attention", post_att),
                        ("convolution", cv),
                        ("post-convolution", post_cv),
                        ("ff2", ff2),
                        ("residual", residual),
                        ("norm", norm),
                        ("direct", direct),
                    ] {
                        named.push((value, format!("diag-{name}"), size));
                    }
                }
                for (j, w) in stack.layers.iter().enumerate() {
                    layer_input = offline_layer(&graph, layer_input, one, *w, stack.shape).unwrap();
                    named.push((
                        layer_input,
                        format!("stack-{i}-layer-{j}"),
                        stack.shape.attention.channels * stack.shape.attention.frames,
                    ));
                }
                let result = offline_stack(
                    &graph,
                    packed,
                    one,
                    stack.projection,
                    stack.scale,
                    stack.residual,
                    768 * factor,
                    &stack.layers,
                    stack.shape,
                )
                .unwrap();
                x = graph.reshape_2d(result, 768, padded).unwrap();
            }
            named
        };
        for (t, _, _) in &named {
            graph.set_output(*t).unwrap();
        }
        for (t, v) in uploads {
            match v {
                Values::F16(v) => graph.set_f16_bits_slice(t, &v, "fixture").unwrap(),
                Values::F32(v) => graph.set_f32_slice(t, &v, "fixture").unwrap(),
            }
        }
        let specs: Vec<_> = named.iter().map(|(t, _, n)| (*t, *n)).collect();
        let actual = graph.compute_outputs_f32(&specs).unwrap();
        assert_eq!(actual.len(), named.len());
        let mut f16_failures = Vec::new();
        for (values, (_, name, _)) in actual.iter().zip(&named) {
            if let Ok(dir) = std::env::var("GIGAAM_DIAG_OUTPUT_DIR") {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(
                    std::path::Path::new(&dir).join(format!("{name}.f32")),
                    bytes,
                )
                .unwrap();
            }
            if name.starts_with("diag-") {
                assert!(values.iter().all(|v| v.is_finite()));
                continue;
            }
            if name == "frontend-projection-input" {
                assert!(values.iter().all(|v| v.is_finite()));
                continue;
            }
            let bytes = std::fs::read(reference.join(format!("{name}.f32"))).unwrap();
            assert_eq!(bytes.len(), values.len() * 4);
            let expected: Vec<_> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert!(values.iter().all(|x| x.is_finite()) && expected.iter().all(|x| x.is_finite()));
            let max = values
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0_f32, f32::max);
            let squared_error: f64 = values
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum();
            let squared_reference: f64 = expected.iter().map(|&a| (a as f64).powi(2)).sum();
            let relative_rms = (squared_error / squared_reference.max(1e-30)).sqrt();
            eprintln!("official audio {name} max_abs_error={max} relative_rms={relative_rms}");
            if test_encoder_tier().is_some() {
                // This detects a broken graph; it is not an acoustic-quality gate.
                assert!(relative_rms < 1.0, "{name} unbounded error {relative_rms}");
            } else {
                if max >= 0.000_5 {
                    f16_failures.push((name.clone(), max));
                }
            }
        }
        if std::env::var_os("GIGAAM_LAYER0_DIAG").is_some() {
            let find = |name: &str| {
                actual
                    .iter()
                    .zip(&named)
                    .find(|(_, (_, n, _))| n == name)
                    .unwrap()
                    .0
            };
            let max = find("diag-norm")
                .iter()
                .zip(find("diag-direct"))
                .map(|(a, b)| (a - b).abs())
                .fold(0_f32, f32::max);
            eprintln!("layer0 diagnostic duplicate max_abs={max}");
            assert!(max < 0.00001);
        }
        assert_direct_placement(&collector, &device, 1);
        assert!(
            f16_failures.is_empty(),
            "F16 stages exceeded existing 0.0005 bound: {f16_failures:?}"
        );
    }

    /// Exploratory stack-level effect of dual quantization, not qualification.
    #[test]
    #[ignore = "requires checkpoint and real-audio frontend reference"]
    fn real_audio_stack0_dual_quantized_projection_compared_with_f16() {
        use crate::ggml_runtime::{
            GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GgmlCpuGraphBackend, GgufWriteTensorType,
            quantize_f32_to_ggml_tensor_data,
        };
        use crate::nn::half::f16_bits_to_f32;
        let file =
            SafetensorsFile::open(std::env::var("GIGAAM_PROJECTION_CHECKPOINT").unwrap()).unwrap();
        let reference =
            std::path::PathBuf::from(std::env::var("GIGAAM_AUDIO_REFERENCE_DIR").unwrap());
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reference.join("shape.json")).unwrap()).unwrap();
        let frames = meta["encoder_frames"].as_u64().unwrap() as usize;
        let padded = frames + frames % 2;
        let read_f32 = |name: &str| {
            let bytes = std::fs::read(reference.join(format!("{name}.f32"))).unwrap();
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let embeddings = read_f32("embeddings");
        assert_eq!(embeddings.len(), frames * 768);
        let name = "model.encoder.encoder.encoders.0.proj.weight";
        let entry = file.tensor(name).unwrap();
        assert_eq!(entry.shape, &[768, 768]);
        let bits = decode_safetensors_payload_as_f16_bits(
            name,
            &entry.dtype,
            file.tensor_data(entry).unwrap(),
        )
        .unwrap();
        let weight: Vec<_> = bits.iter().copied().map(f16_bits_to_f32).collect();
        let mut reverse = vec![0.; weight.len()];
        for row in 0..768 {
            for col in 0..768 {
                reverse[col * 768 + row] = weight[row * 768 + col];
            }
        }
        let q8f = quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q8_0, &[768, 768], &weight)
            .unwrap();
        let q8r =
            quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q8_0, &[768, 768], &reverse)
                .unwrap();
        let q4f = quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q4_K, &[768, 768], &weight)
            .unwrap();
        let q4r =
            quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q4_K, &[768, 768], &reverse)
                .unwrap();
        let backend = match std::env::var("GIGAAM_PROJECTION_BACKEND").as_deref() {
            Ok("cpu") => GgmlCpuGraphBackend::Cpu,
            Ok("metal") => GgmlCpuGraphBackend::Metal,
            _ => panic!("set backend"),
        };
        let mut config = GgmlCpuGraphConfig::conservative_default();
        config.backend = backend;
        config.set_graph_node_capacity(16384);
        let mut runner = GgmlCpuGraphRunner::new(config).unwrap();
        assert_eq!(runner.backend_kind(), backend);
        let mut graph = runner.start_graph();
        let mut uploads = Vec::new();
        let x = graph.new_tensor_2d_f32(768, frames, "embedding").unwrap();
        graph.set_input(x).unwrap();
        uploads.push((x, Values::F32(embeddings)));
        let one = graph.new_tensor_1d_f32(1, "one").unwrap();
        graph.set_input(one).unwrap();
        uploads.push((one, Values::F32(vec![1.])));
        let mut table = |name: &str| {
            let name = format!("model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.{name}");
            let t = file.tensor(&name).unwrap();
            let data =
                decode_safetensors_payload_as_f32(&name, &t.dtype, file.tensor_data(t).unwrap())
                    .unwrap();
            let out = graph.new_tensor_1d_f32(padded * 16, "table").unwrap();
            graph.set_input(out).unwrap();
            uploads.push((out, Values::F32(data[..padded * 16].to_vec())));
            out
        };
        let cos = table("cos");
        let sin = table("sin");
        let p = "model.encoder.encoder.encoders.0.";
        let fp = load(
            &mut graph,
            &file,
            &mut uploads,
            &format!("{p}proj.weight"),
            &[768, 768],
            true,
            None,
        );
        let input_scale = load(
            &mut graph,
            &file,
            &mut uploads,
            &format!("{p}input_scale"),
            &[1],
            false,
            None,
        );
        let scales = load(
            &mut graph,
            &file,
            &mut uploads,
            &format!("{p}residual_scales"),
            &[5],
            false,
            None,
        );
        let layers: Vec<_> = (0..4)
            .map(|i| layer(&mut graph, &file, &mut uploads, 0, i, 768, cos, sin, None))
            .collect();
        let w8f = graph
            .new_matmul_weight_2d_typed(768, 768, GGML_TYPE_Q8_0, "q8_forward")
            .unwrap();
        let w8r = graph
            .new_matmul_weight_2d_typed(768, 768, GGML_TYPE_Q8_0, "q8_reverse")
            .unwrap();
        let w4f = graph
            .new_matmul_weight_2d_typed(768, 768, GGML_TYPE_Q4_K, "q4_forward")
            .unwrap();
        let w4r = graph
            .new_matmul_weight_2d_typed(768, 768, GGML_TYPE_Q4_K, "q4_reverse")
            .unwrap();
        for t in [w8f, w8r, w4f, w4r] {
            graph.set_input(t).unwrap();
        }
        let time = graph.cont(graph.transpose(x).unwrap()).unwrap();
        let time = if padded != frames {
            graph.pad_first_axis_f32(time, 1).unwrap()
        } else {
            time
        };
        let x = graph.cont(graph.transpose(time).unwrap()).unwrap();
        let shape = LayerShape {
            attention: AttentionShape {
                channels: 768,
                frames: padded,
                valid_frames: frames,
                heads: 12,
                query_dim: 32,
                value_dim: 32,
            },
            hidden: 3072,
            kernel: 5,
            activation: Activation::Silu,
        };
        let out16 =
            offline_stack(&graph, x, one, fp, input_scale, scales, 768, &layers, shape).unwrap();
        let out8 = offline_stack_projection(
            &graph,
            x,
            one,
            StackProjection::NativePair {
                forward: w8f,
                reverse: w8r,
            },
            input_scale,
            scales,
            768,
            &layers,
            shape,
        )
        .unwrap();
        let out4 = offline_stack_projection(
            &graph,
            x,
            one,
            StackProjection::NativePair {
                forward: w4f,
                reverse: w4r,
            },
            input_scale,
            scales,
            768,
            &layers,
            shape,
        )
        .unwrap();
        for t in [out16, out8, out4] {
            graph.set_output(t).unwrap();
        }
        for (t, v) in uploads {
            match v {
                Values::F16(v) => graph.set_f16_bits_slice(t, &v, "fixture").unwrap(),
                Values::F32(v) => graph.set_f32_slice(t, &v, "fixture").unwrap(),
            }
        }
        for (t, v) in [(w8f, &q8f), (w8r, &q8r), (w4f, &q4f), (w4r, &q4r)] {
            graph.set_bytes_slice(t, v, "quant").unwrap();
        }
        let out = graph
            .compute_outputs_f32(&[
                (out16, 768 * padded),
                (out8, 768 * padded),
                (out4, 768 * padded),
            ])
            .unwrap();
        for (name, values) in [("q8", &out[1]), ("q4", &out[2])] {
            assert!(values.iter().all(|v| v.is_finite()) && out[0].iter().all(|v| v.is_finite()));
            let max = values
                .iter()
                .zip(&out[0])
                .map(|(&a, &b)| (a - b).abs())
                .fold(0_f32, f32::max);
            let error: f64 = values
                .iter()
                .zip(&out[0])
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum();
            let signal: f64 = out[0].iter().map(|&v| (v as f64).powi(2)).sum();
            let rel = (error / signal).sqrt();
            eprintln!(
                "real audio stack0 backend={backend:?} {name} max_abs={max} relative_rms={rel}"
            );
            assert!(rel.is_finite(), "non-finite relative RMS error");
        }
    }

    #[test]
    #[ignore = "requires official chunkwise real-audio references and checkpoint"]
    fn official_stream_encoder_all_chunks_all_layer_caches_match() {
        use super::super::attention_stream::{AttentionCache, ChunkGeometry};
        use super::super::convolution_stream::ConvolutionCache;
        use super::super::encoder_stream::{ChunkMask, LayerCache};
        use super::super::frontend_graph::{Conv2d, FrontendWeights};
        use super::super::frontend_stream::FrontendCache;
        use super::super::stream_limit::StreamBatchLimit;
        use super::super::stream_packet::FeaturePacketizer;
        use super::super::stream_state::{LayerHostCache, NextStreamCaches, StreamState};
        use super::super::streaming_graph::streaming_graph;
        use crate::capacity::topology::InvocationEnvelope;
        use std::num::NonZeroU32;
        let file =
            SafetensorsFile::open(std::env::var("GIGAAM_FRONTEND_CHECKPOINT").unwrap()).unwrap();
        let root =
            std::path::PathBuf::from(std::env::var("GIGAAM_STREAM_ENCODER_REFERENCE_DIR").unwrap());
        let front_root = std::path::PathBuf::from(
            std::env::var("GIGAAM_STREAM_FRONTEND_REFERENCE_DIR").unwrap(),
        );
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("shape.json")).unwrap()).unwrap();
        let chunk = metadata["chunk"].as_u64().unwrap() as usize;
        let steps = metadata["steps"].as_array().unwrap();
        let read = |path: &std::path::Path| {
            let bytes = std::fs::read(path).unwrap();
            assert_eq!(bytes.len() % 4, 0);
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let batched = metadata.get("packets").is_some();
        let features = read(&if batched {
            root.join("logmel.f32")
        } else {
            front_root.join("logmel.f32")
        });
        let ready_limit = std::env::var("GIGAAM_TEST_READY_FEATURE_LIMIT")
            .ok()
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(chunk * 4);
        let limit = StreamBatchLimit::from_invocation(
            chunk,
            InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), ready_limit * 160).unwrap(),
        )
        .unwrap();
        let mut packetizer = FeaturePacketizer::new_for_test::<()>(limit).unwrap();
        let pattern = [1_usize];
        let mut blocks = Vec::new();
        let mut offset = 0;
        let mut pattern_index = 0;
        if let Some(packets) = metadata.get("packets").and_then(|x| x.as_array()) {
            for packet in packets {
                let end = offset + packet["frames"].as_u64().unwrap() as usize;
                let final_packet = packet["final"].as_bool().unwrap();
                packetizer
                    .push(
                        &features[offset * 64..end * 64],
                        final_packet,
                        |block, valid, final_block| {
                            blocks.push((block.to_vec(), valid, final_block));
                            Ok::<(), ()>(())
                        },
                    )
                    .unwrap();
                offset = end;
            }
        } else {
            while offset < features.len() / 64 {
                let end =
                    (offset + pattern[pattern_index % pattern.len()]).min(features.len() / 64);
                packetizer
                    .push(
                        &features[offset * 64..end * 64],
                        false,
                        |block, valid, final_block| {
                            blocks.push((block.to_vec(), valid, final_block));
                            Ok::<(), ()>(())
                        },
                    )
                    .unwrap();
                offset = end;
                pattern_index += 1;
            }
            packetizer
                .push(&[], true, |block, valid, final_block| {
                    blocks.push((block.to_vec(), valid, final_block));
                    Ok::<(), ()>(())
                })
                .unwrap();
        }
        assert_eq!(offset, features.len() / 64);
        assert_eq!(blocks.len(), steps.len());
        let mut state = StreamState::new_for_test(limit).unwrap();
        let mut config = GgmlCpuGraphConfig::conservative_default();
        let backend = match std::env::var("GIGAAM_ENCODER_TEST_BACKEND").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("cpu") => {
                crate::ggml_runtime::GgmlCpuGraphBackend::Cpu
            }
            Ok("metal") => crate::ggml_runtime::GgmlCpuGraphBackend::Metal,
            _ => panic!("unsupported encoder backend"),
        };
        config.backend = backend;
        config.use_scheduler = false;
        config.set_graph_node_capacity(32768);
        let runner = GgmlCpuGraphRunner::new(config).unwrap();
        assert_eq!(runner.backend_kind(), backend);
        assert!(!runner.uses_scheduler());
        let device = runner.backend_label();
        let collector = crate::ggml_runtime::GgmlExecutionTelemetryCollector::new();
        let _guard = collector.install();
        eprintln!(
            "stream graph requested={backend:?} actual={:?} device={} scheduler=false tier={:?}",
            runner.backend_kind(),
            runner.backend_label(),
            test_encoder_tier()
        );
        let (static_weights, mut standalone_runner) = match test_encoder_tier() {
            Some(tier) => (
                Some(
                    super::super::native_matmul::real_weight_tests::prepare_static_encoder(
                        runner, &file, tier,
                    ),
                ),
                None,
            ),
            None => (None, Some(runner)),
        };
        let mut runner = match &static_weights {
            Some(owner) => TestEncoderExecution::Owned(owner.execution().unwrap()),
            None => TestEncoderExecution::Standalone(standalone_runner.as_mut().unwrap()),
        };
        if let Some(owner) = &static_weights {
            assert_eq!(owner.len(), 131);
            eprintln!("stream static WEIGHTS bindings quantized=128 tied_f16=3");
        }
        let mut maxima = [0_f32; 5];
        for (step_index, step) in steps.iter().enumerate() {
            let position = step["position"].as_u64().unwrap() as usize;
            let valid_input = step["valid_input"].as_u64().unwrap() as usize;
            let valid = step["valid_output"].as_u64().unwrap() as usize;
            let batch_input = blocks[step_index].0.len() / 64;
            let batch = batch_input / 4;
            if batched {
                assert_eq!(batch_input, step["batch_input"].as_u64().unwrap() as usize);
            }
            assert_eq!(position, state.position());
            assert_eq!(blocks[step_index].1, valid_input);
            let final_block = blocks[step_index].2;
            let front_history = state.frontend();
            let history = state.layers();
            let bytes = std::fs::read(root.join(format!("{step_index:04}.f32"))).unwrap();
            assert_eq!(bytes.len() % 4, 0);
            let expected: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let fields = step["fields"].as_object().unwrap();
            let mut graph = runner.start_graph();
            let mut uploads = Vec::new();
            let mut inp = |data: Vec<f32>| {
                let t = graph.new_tensor_1d_f32(data.len(), "input").unwrap();
                graph.set_input(t).unwrap();
                uploads.push((t, Values::F32(data)));
                t
            };
            let features = inp(blocks[step_index].0.clone());
            let one = inp(vec![1.]);
            let front_cache = FrontendCache {
                conv1: inp(front_history[0].clone()),
                conv2: inp(front_history[1].clone()),
                conv3: inp(front_history[2].clone()),
                convnext: inp(front_history[3].clone()),
            };
            let mut layer_cache = Vec::new();
            for h in history {
                let attention = match (&h.query, &h.value) {
                    (Some(q), Some(v)) => Some(AttentionCache {
                        query: inp(q.clone()),
                        value: inp(v.clone()),
                    }),
                    (None, None) => None,
                    _ => panic!("cache mismatch"),
                };
                let convolution = h.convolution.as_ref().map(|conv| ConvolutionCache {
                    mean: h.mean.as_ref().map(|v| inp(v.clone())),
                    convolution: inp(conv.clone()),
                });
                layer_cache.push(LayerCache {
                    attention,
                    convolution,
                });
            }
            let mut masks = Vec::new();
            let mut cos = Vec::new();
            let mut sin = Vec::new();
            for stack in 0..3 {
                let ds = if stack == 1 { 2 } else { 1 };
                let past = (position / ds).min(32 / ds);
                let geometry = ChunkGeometry {
                    position,
                    chunk,
                    batch,
                    limit,
                    downsample: ds,
                    past,
                    valid: valid.div_ceil(ds),
                };
                let count = past + batch / ds;
                masks.push(ChunkMask {
                    attention: inp(geometry.additive_mask().unwrap()),
                    context: inp(geometry.binary_context().unwrap()),
                    future: [
                        inp(geometry.future_mask(1).unwrap()),
                        inp(geometry.future_mask(2).unwrap()),
                    ],
                });
                let table = |name: &str| {
                    let name =
                        format!("model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.{name}");
                    let t = file.tensor(&name).unwrap();
                    let values = decode_safetensors_payload_as_f32(
                        &name,
                        &t.dtype,
                        file.tensor_data(t).unwrap(),
                    )
                    .unwrap();
                    values[..count * 16].to_vec()
                };
                cos.push(inp(table("cos")));
                sin.push(inp(table("sin")));
            }
            let mut ft = |name: &str, shape: &[u64], matrix: bool| {
                load(
                    &mut graph,
                    &file,
                    &mut uploads,
                    &format!("model.encoder.encoder_embed.{name}"),
                    shape,
                    matrix,
                    static_weights.as_ref(),
                )
            };
            let front = FrontendWeights {
                conv1: Conv2d {
                    weight: ft("conv1.weight", &[16, 1, 3, 3], false),
                    bias: ft("conv1.bias", &[16], false),
                },
                conv2: Conv2d {
                    weight: ft("conv2.weight", &[32, 16, 3, 3], false),
                    bias: ft("conv2.bias", &[32], false),
                },
                conv3: Conv2d {
                    weight: ft("conv3.weight", &[64, 32, 3, 3], false),
                    bias: ft("conv3.bias", &[64], false),
                },
                depthwise: Conv2d {
                    weight: ft("convnext.depthwise_conv.weight", &[64, 1, 3, 3], false),
                    bias: ft("convnext.depthwise_conv.bias", &[64], false),
                },
                pointwise1: Conv2d {
                    weight: ft("convnext.pointwise_conv1.weight", &[192, 64, 1, 1], false),
                    bias: ft("convnext.pointwise_conv1.bias", &[192], false),
                },
                pointwise2: Conv2d {
                    weight: ft("convnext.pointwise_conv2.weight", &[64, 192, 1, 1], false),
                    bias: ft("convnext.pointwise_conv2.bias", &[64], false),
                },
                out_weight: ft("out.weight", &[768, 960], true),
                out_bias: ft("out.bias", &[768], false),
            };
            struct TestStack<'a> {
                projection: Tensor<'a>,
                scale: Tensor<'a>,
                residual: Tensor<'a>,
                layers: Vec<LayerWeights<'a>>,
                shape: LayerShape,
            }
            fn view<'a>(s: &'a TestStack<'a>) -> EncoderStack<'a> {
                EncoderStack {
                    projection: s.projection,
                    input_scale: s.scale,
                    residual_scales: s.residual,
                    layers: &s.layers,
                    shape: s.shape,
                }
            }
            let mut stacks = Vec::new();
            for (i, dim, count, heads, kernel, inc) in [
                (0, 768_u64, 4, 12, 5, 768),
                (1, 1024, 11, 16, 0, 1536),
                (2, 768, 4, 12, 5, 768),
            ] {
                let p = format!("model.encoder.encoder.encoders.{i}.");
                let projection = load(
                    &mut graph,
                    &file,
                    &mut uploads,
                    &format!("{p}proj.weight"),
                    &[dim, inc],
                    true,
                    static_weights.as_ref(),
                );
                let scale = load(
                    &mut graph,
                    &file,
                    &mut uploads,
                    &format!("{p}input_scale"),
                    &[1],
                    false,
                    static_weights.as_ref(),
                );
                let residual = load(
                    &mut graph,
                    &file,
                    &mut uploads,
                    &format!("{p}residual_scales"),
                    &[(count + 1) as u64],
                    false,
                    static_weights.as_ref(),
                );
                let layers = (0..count)
                    .map(|j| {
                        layer(
                            &mut graph,
                            &file,
                            &mut uploads,
                            i,
                            j,
                            dim,
                            cos[i],
                            sin[i],
                            static_weights.as_ref(),
                        )
                    })
                    .collect();
                let ds = if i == 1 { 2 } else { 1 };
                let shape = LayerShape {
                    attention: AttentionShape {
                        channels: dim as usize,
                        frames: batch / ds,
                        valid_frames: valid.div_ceil(ds),
                        heads,
                        query_dim: 32,
                        value_dim: 32,
                    },
                    hidden: 4 * dim as usize,
                    kernel,
                    activation: Activation::Silu,
                };
                stacks.push(TestStack {
                    projection,
                    scale,
                    residual,
                    layers,
                    shape,
                });
            }
            let scalar = |name: &str| {
                let t = file.tensor(name).unwrap();
                decode_safetensors_payload_as_f32(name, &t.dtype, file.tensor_data(t).unwrap())
                    .unwrap()[0]
            };
            let a = view(&stacks[0]);
            let b = view(&stacks[1]);
            let c = view(&stacks[2]);
            let result = streaming_graph(
                &graph,
                features,
                one,
                chunk,
                batch,
                limit,
                valid_input,
                position,
                front,
                front_cache,
                [&a, &b, &c],
                &layer_cache,
                [masks[0], masks[1], masks[2]],
                scalar("model.encoder.encoder.out_norm.scale"),
                scalar("model.encoder.encoder.out_norm.eps"),
            )
            .unwrap();
            let encoded = result.encoder;
            assert_eq!(encoded.valid_frames, valid);
            let mut named: Vec<(Tensor<'_>, String, usize, usize)> = vec![
                (result.embeddings, "embeddings".into(), batch * 768, 0),
                (encoded.output, "encoded".into(), valid * 768, 0),
            ];
            let front_next = [
                result.frontend.conv1,
                result.frontend.conv2,
                result.frontend.conv3,
                result.frontend.convnext,
            ];
            for (i, t) in front_next.into_iter().enumerate() {
                named.push((t, format!("frontend-{i}"), front_history[i].len(), 4));
            }
            for (i, next) in encoded.layers.iter().enumerate() {
                let (stack, layer_index) = if i < 4 {
                    (0, i)
                } else if i < 15 {
                    (1, i - 4)
                } else {
                    (2, i - 15)
                };
                let dim = if stack == 1 { 1024 } else { 768 };
                let ds = if stack == 1 { 2 } else { 1 };
                let keep = ((position / ds).min(32 / ds) + batch / ds).min(32 / ds);
                let prefix = format!("layer-{stack}-{layer_index}");
                named.push((
                    encoded.layer_outputs[i],
                    format!("{prefix}-output"),
                    batch / ds * dim,
                    0,
                ));
                let a = next.attention.unwrap();
                named.push((a.query, format!("{prefix}-query"), keep * dim, 1));
                named.push((a.value, format!("{prefix}-value"), keep * dim, 2));
                if let Some(conv) = next.convolution {
                    named.push((conv.mean.unwrap(), format!("{prefix}-mean"), keep * dim, 3));
                    named.push((conv.convolution, format!("{prefix}-conv"), 2 * dim, 3));
                }
            }
            for (t, _, _, _) in &named {
                graph.set_output(*t).unwrap();
            }
            for (t, value) in uploads {
                match value {
                    Values::F16(v) => graph.set_f16_bits_slice(t, &v, "weight").unwrap(),
                    Values::F32(v) => graph.set_f32_slice(t, &v, "input").unwrap(),
                }
            }
            let specs: Vec<_> = named.iter().map(|(t, _, n, _)| (*t, *n)).collect();
            let values = graph.compute_outputs_f32(&specs).unwrap();
            let mut layer_index = 0_usize;
            let mut next_front: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
            let mut next_layers: Vec<LayerHostCache> =
                (0..19).map(|_| LayerHostCache::default()).collect();
            for (actual, (_, name, _, category)) in values.iter().zip(&named) {
                let expected_values = if name.starts_with("frontend-") && !batched {
                    let i = name
                        .strip_prefix("frontend-")
                        .unwrap()
                        .parse::<usize>()
                        .unwrap();
                    read(&front_root.join(format!("{step_index:04}-cache-{i}.f32")))
                } else {
                    let span = fields[name].as_array().unwrap();
                    let start = span[0].as_u64().unwrap() as usize;
                    let n = span[1].as_u64().unwrap() as usize;
                    expected[start..start + n].to_vec()
                };
                assert_eq!(
                    actual.len(),
                    expected_values.len(),
                    "step {step_index} {name}"
                );
                assert!(
                    actual.iter().all(|v| v.is_finite())
                        && expected_values.iter().all(|v| v.is_finite())
                );
                let error = actual
                    .iter()
                    .zip(expected_values)
                    .map(|(&a, b)| (a - b).abs())
                    .fold(0_f32, f32::max);
                maxima[*category] = maxima[*category].max(error);
                // Quantized differences are diagnostic here, not a quality qualification.
                if test_encoder_tier().is_none() {
                    assert!(error < 0.003, "step {step_index} {name} max error {error}");
                }
                if let Some(n) = name.strip_prefix("frontend-") {
                    next_front[n.parse::<usize>().unwrap()] = actual.clone();
                } else if name.starts_with("layer-") {
                    if name.ends_with("-query") {
                        next_layers[layer_index].query = Some(actual.clone());
                    } else if name.ends_with("-value") {
                        next_layers[layer_index].value = Some(actual.clone());
                        if history[layer_index].convolution.is_none() {
                            layer_index += 1;
                        }
                    } else if name.ends_with("-mean") {
                        next_layers[layer_index].mean = Some(actual.clone());
                    } else if name.ends_with("-conv") {
                        next_layers[layer_index].convolution = Some(actual.clone());
                        layer_index += 1;
                    }
                }
            }
            assert_eq!(layer_index, 19);
            state
                .commit(
                    batch_input,
                    valid_input,
                    final_block,
                    NextStreamCaches {
                        frontend: next_front,
                        layers: next_layers,
                    },
                )
                .unwrap();
        }
        if !state.finished() {
            state.finish_empty().unwrap();
        }
        assert!(state.finished());
        assert_direct_placement(&collector, &device, steps.len());
        eprintln!(
            "stream encoder chunk={chunk} steps={} max_abs_output_q_v_conv_front={maxima:?}",
            steps.len()
        );
    }
}

#[cfg(test)]
#[path = "projection_test.rs"]
mod projection_test;
