//! GigaAM-v4 head graph primitives. The caller binds each head's own weights
//! and state; these primitives do not own a decoder or a streaming session.
//!
//! Projection matrices use ggml's `[input, output]` orientation. In particular,
//! the official CTC `[classes, channels, 1]` kernel must be bound as a 2-D
//! `[channels, classes]` matrix without changing its underlying values.

use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuTensor as Tensor,
};

type Result<T> = std::result::Result<T, Error>;

pub(crate) struct Linear<'a> {
    pub(crate) weight: Tensor<'a>,
    pub(crate) bias: Tensor<'a>,
}

fn linear<'a>(g: &Graph<'a>, x: Tensor<'a>, weights: &Linear<'a>) -> Result<Tensor<'a>> {
    g.add(g.mul_mat(weights.weight, x)?, weights.bias)
}

/// CTC pre-softmax scores; the omitted log-softmax does not change argmax.
pub(crate) fn ctc_logits<'a>(
    g: &Graph<'a>,
    encoded: Tensor<'a>,
    projection: &Linear<'a>,
) -> Result<Tensor<'a>> {
    linear(g, encoded, projection)
}

/// Select a non-blank label embedding. Initial prediction must bypass this
/// operation and pass an explicit zero vector to `predictor_step` instead.
pub(crate) fn predictor_embedding<'a>(
    g: &Graph<'a>,
    embedding: Tensor<'a>,
    token: Tensor<'a>,
) -> Result<Tensor<'a>> {
    g.get_rows(embedding, token)
}

pub(crate) struct PredictorWeights<'a> {
    pub(crate) input: Linear<'a>,
    pub(crate) recurrent: Linear<'a>,
}

/// One PyTorch LSTM step. `input` is the embedding for a label, or a zero
/// vector on the very first step (not the blank embedding). Both bias vectors
/// are included, and the gate order is input, forget, cell, output.
/// The shared sequence LSTM cannot be used here: it takes only f32 weights and
/// has no initial hidden/cell inputs, whereas this step must retain both state
/// and the native matrix weight type.
pub(crate) fn predictor_step<'a>(
    g: &Graph<'a>,
    input: Tensor<'a>,
    hidden: Tensor<'a>,
    cell: Tensor<'a>,
    width: usize,
    weights: &PredictorWeights<'a>,
) -> Result<(Tensor<'a>, Tensor<'a>)> {
    let stride = width
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(Error::UnsupportedInputs {
            reason: "GigaAM predictor width overflow",
        })?;
    let gates = g.add(
        linear(g, input, &weights.input)?,
        linear(g, hidden, &weights.recurrent)?,
    )?;
    let gate = |i: usize| -> Result<Tensor<'a>> {
        let offset = stride.checked_mul(i).ok_or(Error::UnsupportedInputs {
            reason: "GigaAM predictor gate offset overflow",
        })?;
        g.view_1d(gates, width, offset)
    };
    let next_cell = g.add(
        g.mul(g.sigmoid(gate(1)?)?, cell)?,
        g.mul(g.sigmoid(gate(0)?)?, g.tanh(gate(2)?)?)?,
    )?;
    let next_hidden = g.mul(g.sigmoid(gate(3)?)?, g.tanh(next_cell)?)?;
    Ok((next_hidden, next_cell))
}

pub(crate) struct JointWeights<'a> {
    pub(crate) encoder: Linear<'a>,
    pub(crate) predictor: Linear<'a>,
    pub(crate) output: Linear<'a>,
}

/// Joint pre-softmax scores. Each head has its own three projections.
pub(crate) fn joint_logits<'a>(
    g: &Graph<'a>,
    encoded: Tensor<'a>,
    prediction: Tensor<'a>,
    weights: &JointWeights<'a>,
) -> Result<Tensor<'a>> {
    let sum = g.add(
        linear(g, encoded, &weights.encoder)?,
        linear(g, prediction, &weights.predictor)?,
    )?;
    linear(g, g.relu(sum)?, &weights.output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};

    #[test]
    fn predictor_uses_ifgo_both_biases_and_initial_state() {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
        let mut g = runner.start_graph();
        let x = g.new_tensor_1d_f32(1, "x").unwrap();
        let h = g.new_tensor_1d_f32(1, "h").unwrap();
        let c = g.new_tensor_1d_f32(1, "c").unwrap();
        let wi = g.new_tensor_2d_f32(1, 4, "wi").unwrap();
        let wh = g.new_tensor_2d_f32(1, 4, "wh").unwrap();
        let bi = g.new_tensor_1d_f32(4, "bi").unwrap();
        let bh = g.new_tensor_1d_f32(4, "bh").unwrap();
        let weights = PredictorWeights {
            input: Linear {
                weight: wi,
                bias: bi,
            },
            recurrent: Linear {
                weight: wh,
                bias: bh,
            },
        };
        let (out_h, out_c) = predictor_step(&g, x, h, c, 1, &weights).unwrap();
        for tensor in [x, h, c, wi, wh, bi, bh] {
            g.set_input(tensor).unwrap();
        }
        for tensor in [out_h, out_c] {
            g.set_output(tensor).unwrap();
        }
        g.prepare_one_shot_outputs_for_upload(&[out_h, out_c])
            .unwrap();
        for (tensor, data) in [
            (x, &[0.7][..]),
            (h, &[0.2]),
            (c, &[-0.3]),
            (wi, &[0.3, -0.5, 0.9, 0.7]),
            (wh, &[0.4, 0.1, -0.2, 0.3]),
            (bi, &[0.1, 0.2, -0.1, 0.3]),
            (bh, &[-0.2, 0.3, 0.4, -0.1]),
        ] {
            g.set_f32_slice(tensor, data, "test input").unwrap();
        }
        let actual = g.compute_outputs_f32(&[(out_h, 1), (out_c, 1)]).unwrap();
        let sig = |v: f32| 1. / (1. + (-v).exp());
        let gates = [0.19_f32, 0.17, 0.89, 0.75];
        let expected_c = sig(gates[1]) * -0.3 + sig(gates[0]) * gates[2].tanh();
        let expected_h = sig(gates[3]) * expected_c.tanh();
        assert!((actual[0][0] - expected_h).abs() < 1e-6);
        assert!((actual[1][0] - expected_c).abs() < 1e-6);
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};

    #[test]
    fn ctc_and_joint_use_separate_affine_projections_and_relu() {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
        let mut g = runner.start_graph();
        let x = g.new_tensor_1d_f32(1, "encoded").unwrap();
        let p = g.new_tensor_1d_f32(1, "prediction").unwrap();
        let cw = g.new_tensor_2d_f32(1, 2, "ctc weight").unwrap();
        let cb = g.new_tensor_1d_f32(2, "ctc bias").unwrap();
        let ew = g.new_tensor_2d_f32(1, 1, "enc weight").unwrap();
        let eb = g.new_tensor_1d_f32(1, "enc bias").unwrap();
        let pw = g.new_tensor_2d_f32(1, 1, "pred weight").unwrap();
        let pb = g.new_tensor_1d_f32(1, "pred bias").unwrap();
        let ow = g.new_tensor_2d_f32(1, 2, "out weight").unwrap();
        let ob = g.new_tensor_1d_f32(2, "out bias").unwrap();
        let ctc = ctc_logits(
            &g,
            x,
            &Linear {
                weight: cw,
                bias: cb,
            },
        )
        .unwrap();
        let joint = joint_logits(
            &g,
            x,
            p,
            &JointWeights {
                encoder: Linear {
                    weight: ew,
                    bias: eb,
                },
                predictor: Linear {
                    weight: pw,
                    bias: pb,
                },
                output: Linear {
                    weight: ow,
                    bias: ob,
                },
            },
        )
        .unwrap();
        let inputs = [
            (x, &[2.0][..]),
            (p, &[3.0]),
            (cw, &[1.0, -2.0]),
            (cb, &[0.5, -0.5]),
            (ew, &[1.0]),
            (eb, &[0.5]),
            (pw, &[-2.0]),
            (pb, &[0.5]),
            (ow, &[2.0, -3.0]),
            (ob, &[0.25, -0.25]),
        ];
        for &(tensor, _) in &inputs {
            g.set_input(tensor).unwrap();
        }
        for tensor in [ctc, joint] {
            g.set_output(tensor).unwrap();
        }
        g.prepare_one_shot_outputs_for_upload(&[ctc, joint])
            .unwrap();
        for &(tensor, data) in &inputs {
            g.set_f32_slice(tensor, data, "projection test").unwrap();
        }
        let outputs = g.compute_outputs_f32(&[(ctc, 2), (joint, 2)]).unwrap();
        assert_eq!(outputs[0], [2.5, -4.5]);
        assert_eq!(outputs[1], [0.25, -0.25]);
    }
}

#[cfg(test)]
#[path = "heads_parity.rs"]
mod heads_parity;
