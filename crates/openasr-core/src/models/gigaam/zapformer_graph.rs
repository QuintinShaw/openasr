//! Inference-only Zapformer graph primitives, with channel-major ggml rows.
//!
//! These are building blocks, not a complete encoder. In particular attention,
//! convolution, stack projection and frontend still require parity validation.

use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error,
    GgmlCpuTensor as Tensor,
};

// The Metal default may round F32 activations through F16 even for F16 weights.
// Keep CPU and other backend defaults unchanged; Q8 weights remain native.
pub(super) fn encoder_matmul<'a>(
    graph: &Graph<'a>,
    lhs: Tensor<'a>,
    rhs: Tensor<'a>,
) -> Result<Tensor<'a>, Error> {
    if graph.backend_kind() == GgmlCpuGraphBackend::Metal {
        graph.mul_mat_with_f32_rhs(lhs, rhs)
    } else {
        graph.mul_mat(lhs, rhs)
    }
}

#[derive(Clone, Copy)]
#[cfg(test)]
pub(crate) enum Swish {
    Left,
    Right,
}

#[derive(Clone, Copy)]
pub(crate) enum Activation {
    Silu,
    #[cfg(test)]
    SwishRight,
}

pub(crate) fn activate<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    _one: Tensor<'a>,
    activation: Activation,
) -> Result<Tensor<'a>, Error> {
    match activation {
        Activation::Silu => graph.silu(x),
        #[cfg(test)]
        Activation::SwishRight => swish(graph, x, _one, Swish::Right),
    }
}

#[cfg(test)]
impl Swish {
    fn coefficients(self) -> (f32, f32, f32, f32) {
        match self {
            Self::Left => (0.639_521_6, -2.087_040_7, 0.021_007_253, 0.230_331_64),
            Self::Right => (0.683_202_86, -0.316_02, 0.012_898_006, 0.133_248_58),
        }
    }
}

/// `one` is a scalar F32 tensor containing 1.0, uploaded by the graph owner.
/// Supplying it explicitly lets a resident graph reuse the same constant.
#[cfg(test)]
pub(crate) fn swish<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    one: Tensor<'a>,
    variant: Swish,
) -> Result<Tensor<'a>, Error> {
    // Reject a nonscalar constant rather than silently broadcasting a vector.
    let one = graph.reshape_1d(one, 1)?;
    let (slope, offset, linear, shift) = variant.coefficients();
    let affine = graph.scale(x, slope)?;
    let offset = graph.scale(one, offset)?;
    let affine = graph.add(affine, offset)?;
    let activated = graph.silu(affine)?;
    let linear = graph.scale(x, linear)?;
    let output = graph.sub(activated, linear)?;
    let shift = graph.scale(one, shift)?;
    graph.add(output, shift)
}

/// Standard affine RMSNorm over the channel dimension, with the upstream epsilon.
pub(crate) fn rms_norm<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    weight: Tensor<'a>,
    channels: usize,
    frames: usize,
) -> Result<Tensor<'a>, Error> {
    if channels == 0 || frames == 0 {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer RMSNorm dimensions must be positive",
        });
    }
    let x = graph.reshape_2d(x, channels, frames)?;
    let weight = graph.reshape_1d(weight, channels)?;
    graph.mul(graph.rms_norm(x, 1e-6)?, weight)
}

/// Encoder output normalization uses learned scalar epsilon squared, unlike
/// the per-layer RMSNorm's fixed epsilon and channel-wise learned weight.
pub(crate) fn output_norm<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    channels: usize,
    frames: usize,
    scale: f32,
    eps: f32,
) -> Result<Tensor<'a>, Error> {
    let variance_eps = eps * eps;
    if channels == 0
        || frames == 0
        || !scale.is_finite()
        || !variance_eps.is_finite()
        || variance_eps <= 0.0
    {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer output norm requires positive dimensions and finite nonzero epsilon",
        });
    }
    let x = graph.reshape_2d(x, channels, frames)?;
    graph.scale(graph.rms_norm(x, variance_eps)?, scale)
}

/// Zapformer layer's final interpolation, before its RMSNorm.
pub(crate) fn layer_residual<'a>(
    graph: &Graph<'a>,
    residual: Tensor<'a>,
    current: Tensor<'a>,
    channels: usize,
    frames: usize,
) -> Result<Tensor<'a>, Error> {
    if channels == 0 || frames == 0 {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer residual dimensions must be positive",
        });
    }
    let residual = graph.reshape_2d(residual, channels, frames)?;
    let current = graph.reshape_2d(current, channels, frames)?;
    let delta = graph.sub(current, residual)?;
    graph.add(residual, graph.scale(delta, 0.25)?)
}

/// Both attention gates multiply by sigmoid, but act at different graph sites.
pub(crate) fn attention_gate<'a>(
    graph: &Graph<'a>,
    value: Tensor<'a>,
    gate: Tensor<'a>,
    width: usize,
    frames: usize,
) -> Result<Tensor<'a>, Error> {
    if width == 0 || frames == 0 {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer gate dimensions must be positive",
        });
    }
    let value = graph.reshape_2d(value, width, frames)?;
    let gate = graph.reshape_2d(gate, width, frames)?;
    graph.mul(value, graph.sigmoid(gate)?)
}

/// Linear projections remain native ggml weights, including quantized matrices.
#[derive(Clone, Copy)]
pub(crate) struct FeedForwardWeights<'a> {
    pub in_weight: Tensor<'a>,
    pub in_bias: Tensor<'a>,
    pub out_weight: Tensor<'a>,
    pub out_bias: Tensor<'a>,
}

pub(crate) fn feed_forward<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    one: Tensor<'a>,
    weights: FeedForwardWeights<'a>,
    activation: Activation,
    channels: usize,
    hidden: usize,
    frames: usize,
) -> Result<Tensor<'a>, Error> {
    if channels == 0 || hidden == 0 || frames == 0 {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer feed-forward dimensions must be positive",
        });
    }
    let x = graph.reshape_2d(x, channels, frames)?;
    let in_bias = graph.reshape_1d(weights.in_bias, hidden)?;
    let projected = encoder_matmul(graph, weights.in_weight, x)?;
    let projected = graph.reshape_2d(projected, hidden, frames)?;
    let projected = graph.add(projected, in_bias)?;
    let activated = activate(graph, projected, one, activation)?;
    let out_bias = graph.reshape_1d(weights.out_bias, channels)?;
    let projected = encoder_matmul(graph, weights.out_weight, activated)?;
    let projected = graph.reshape_2d(projected, channels, frames)?;
    graph.add(projected, out_bias)
}

/// Concatenate adjacent already-masked, already-padded frames as the upstream
/// offline stack does. The caller must supply the padded frame count, and mask
/// invalid frames before invoking this operation.
pub(crate) fn stack_downsample<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    channels: usize,
    frames: usize,
    factor: usize,
) -> Result<Tensor<'a>, Error> {
    if channels == 0 || frames == 0 || factor == 0 || !frames.is_multiple_of(factor) {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer downsample requires positive, divisible dimensions",
        });
    }
    let width = channels
        .checked_mul(factor)
        .ok_or(Error::UnsupportedInputs {
            reason: "zapformer downsample width overflow",
        })?;
    let x = graph.reshape_2d(x, channels, frames)?;
    graph.reshape_2d(x, width, frames / factor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 2e-6, "actual {a}, expected {b}");
        }
    }

    #[test]
    fn swish_variants_match_upstream_formula() {
        let values = [-8.0_f32, -2.0, 0.0, 0.5, 3.0, 10.0];
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let x = graph.new_tensor_2d_f32(3, 2, "x").unwrap();
        let one = graph.new_tensor_1d_f32(1, "one").unwrap();
        graph.set_input(x).unwrap();
        graph.set_input(one).unwrap();
        let left = swish(&graph, x, one, Swish::Left).unwrap();
        let right = swish(&graph, x, one, Swish::Right).unwrap();
        graph.set_output(left).unwrap();
        graph.set_output(right).unwrap();
        graph.set_f32_slice(x, &values, "x").unwrap();
        graph.set_f32_slice(one, &[1.0], "one").unwrap();
        let actual = graph
            .compute_outputs_f32(&[(left, values.len()), (right, values.len())])
            .unwrap();
        // Frozen upstream SwishL/SwishR executed with PyTorch F32 on these inputs.
        close(
            &actual[0],
            &[
                0.393_033_1,
                0.160_011_83,
                0.0,
                -0.037_984_416,
                0.090_151_25,
                4.271_224,
            ],
        );
        close(
            &actual[1],
            &[
                0.218_658_91,
                -0.104_716_9,
                0.000_000_014_9,
                0.139_753_88,
                1.567_881_1,
                6.510_650_6,
            ],
        );
    }

    #[test]
    fn residual_rms_and_attention_gate_follow_row_semantics() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let a = graph.new_tensor_2d_f32(2, 2, "a").unwrap();
        let b = graph.new_tensor_2d_f32(2, 2, "b").unwrap();
        let w = graph.new_tensor_1d_f32(2, "w").unwrap();
        for t in [a, b, w] {
            graph.set_input(t).unwrap();
        }
        let residual = layer_residual(&graph, a, b, 2, 2).unwrap();
        let norm = rms_norm(&graph, residual, w, 2, 2).unwrap();
        let gated = attention_gate(&graph, a, b, 2, 2).unwrap();
        let out_norm = output_norm(&graph, a, 2, 2, 0.2, 0.1).unwrap();
        for t in [residual, norm, gated, out_norm] {
            graph.set_output(t).unwrap();
        }
        graph.set_f32_slice(a, &[1., 2., -3., 4.], "a").unwrap();
        graph.set_f32_slice(b, &[5., -2., 1., 0.], "b").unwrap();
        graph.set_f32_slice(w, &[2., 0.5], "w").unwrap();
        let outputs = graph
            .compute_outputs_f32(&[(residual, 4), (norm, 4), (gated, 4), (out_norm, 4)])
            .unwrap();
        let expected = [2.0_f32, 1., -2., 3.];
        close(&outputs[0], &expected);
        let n0 = ((4.0_f32 + 1.0) / 2.0 + 1e-6).sqrt();
        let n1 = ((4.0_f32 + 9.0) / 2.0 + 1e-6).sqrt();
        close(&outputs[1], &[4. / n0, 0.5 / n0, -4. / n1, 1.5 / n1]);
        close(
            &outputs[3],
            &[
                0.2 / 2.51_f32.sqrt(),
                0.4 / 2.51_f32.sqrt(),
                -0.6 / 12.51_f32.sqrt(),
                0.8 / 12.51_f32.sqrt(),
            ],
        );
        close(
            &outputs[2],
            &[
                1. / (1. + (-5.0_f32).exp()),
                2. / (1. + 2.0_f32.exp()),
                -3. / (1. + (-1.0_f32).exp()),
                2.,
            ],
        );
    }

    #[test]
    fn feed_forward_and_stack_reshape_match_reference() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let x = graph.new_tensor_2d_f32(2, 2, "x").unwrap();
        let one = graph.new_tensor_1d_f32(1, "one").unwrap();
        let iw = graph.new_tensor_2d_f32(2, 2, "iw").unwrap();
        let ow = graph.new_tensor_2d_f32(2, 2, "ow").unwrap();
        let ib = graph.new_tensor_1d_f32(2, "ib").unwrap();
        let ob = graph.new_tensor_1d_f32(2, "ob").unwrap();
        for t in [x, one, iw, ow, ib, ob] {
            graph.set_input(t).unwrap();
        }
        let ff = feed_forward(
            &graph,
            x,
            one,
            FeedForwardWeights {
                in_weight: iw,
                in_bias: ib,
                out_weight: ow,
                out_bias: ob,
            },
            Activation::SwishRight,
            2,
            2,
            2,
        )
        .unwrap();
        let down = stack_downsample(&graph, ff, 2, 2, 2).unwrap();
        graph.set_output(ff).unwrap();
        graph.set_output(down).unwrap();
        graph.set_f32_slice(x, &[1., 2., -1., 3.], "x").unwrap();
        graph.set_f32_slice(one, &[1.], "one").unwrap();
        graph.set_f32_slice(iw, &[1., 0., 0., 1.], "iw").unwrap();
        graph.set_f32_slice(ow, &[1., 0., 0., 1.], "ow").unwrap();
        graph.set_f32_slice(ib, &[0.5, -0.5], "ib").unwrap();
        graph.set_f32_slice(ob, &[1., -1.], "ob").unwrap();
        let out = graph.compute_outputs_f32(&[(ff, 4), (down, 4)]).unwrap();
        let (a, b, c, d) = Swish::Right.coefficients();
        let activate = |v: f32| {
            let z = a * v + b;
            z / (1. + (-z).exp()) - c * v + d
        };
        let expected = [
            activate(1.5) + 1.,
            activate(1.5) - 1.,
            activate(-0.5) + 1.,
            activate(2.5) - 1.,
        ];
        close(&out[0], &expected);
        close(&out[1], &expected);
    }

    #[test]
    fn rejects_bad_dimensions_and_non_scalar_constant() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let graph = runner.start_graph();
        let x = graph.new_tensor_2d_f32(2, 2, "x").unwrap();
        let wrong = graph.new_tensor_1d_f32(2, "wrong").unwrap();
        assert!(swish(&graph, x, wrong, Swish::Left).is_err());
        assert!(rms_norm(&graph, x, wrong, 0, 2).is_err());
        assert!(output_norm(&graph, x, 2, 2, 0.2, f32::INFINITY).is_err());
        assert!(output_norm(&graph, x, 2, 2, 0.2, 0.0).is_err());
        assert!(rms_norm(&graph, x, wrong, 3, 2).is_err());
        assert!(layer_residual(&graph, x, wrong, 2, 2).is_err());
        assert!(attention_gate(&graph, x, wrong, usize::MAX, 2).is_err());
        assert!(stack_downsample(&graph, x, 2, 3, 2).is_err());
        assert!(stack_downsample(&graph, x, usize::MAX, 2, 2).is_err());
    }
}
