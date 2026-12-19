//! RNN-T prediction is advanced only by labels. Blank frames reuse the
//! previous projection without touching either recurrent state.
use super::architecture::{BLANK, HIDDEN as D};
use super::graph::{linear, run, weight};
use crate::ggml_runtime::{
    GgmlCpuGraphError as Error, GgmlCpuGraphRunner as Runner, GgmlLoadedWeightContext as Weights,
};
use crate::models::seq2seq_greedy_decode::token_softmax_probability;
#[derive(Default)]
pub(super) struct Predictor {
    state: Vec<f32>,
    projection: Vec<f32>,
}
impl Predictor {
    pub(super) fn update(
        &mut self,
        r: &mut Runner,
        w: &Weights,
        label: usize,
    ) -> Result<(), Error> {
        let mut g = r.start_graph();
        let id = g.new_tensor_1d_i32(1, "token")?;
        let mut x = g.get_rows(weight(w, "decoder.embedding.weight")?, id)?;
        let input = g.new_tensor_2d_f32(D, 4, "lstm")?;
        let mut outputs = Vec::new();
        for layer in 0..2 {
            let prev = |i| g.view_1d(input, D, i * D * 4);
            let matrix = |suffix: &str, a| {
                let get = |part| weight(w, &format!("decoder.lstm.{part}_{suffix}_l{layer}"));
                g.add(g.mul_mat(get("weight")?, a)?, get("bias")?)
            };
            let gates = g.add(matrix("ih", x)?, matrix("hh", prev(layer * 2)?)?)?;
            let gate = |i| g.view_1d(gates, D, i * D * 4);
            let c = g.add(
                g.mul(g.sigmoid(gate(1)?)?, prev(layer * 2 + 1)?)?,
                g.mul(g.sigmoid(gate(0)?)?, g.tanh(gate(2)?)?)?,
            )?;
            x = g.mul(g.sigmoid(gate(3)?)?, g.tanh(c)?)?;
            outputs.extend([(x, D), (c, D)]);
        }
        outputs.push((linear(&g, w, x, "decoder.decoder_projector")?, D));
        g.set_input(id)?;
        g.set_input(input)?;
        for &(out, _) in &outputs {
            g.set_output(out)?;
        }
        g.prepare_one_shot_outputs_for_upload(&outputs.iter().map(|p| p.0).collect::<Vec<_>>())?;
        g.set_i32_slice(id, &[label as i32], "token")?;
        self.state.resize(D * 4, 0.);
        g.set_f32_slice(input, &self.state, "lstm")?;
        let mut states = g.compute_outputs_f32(&outputs)?;
        self.projection = states.remove(4);
        self.state.clear();
        self.state.extend(states.into_iter().flatten());
        Ok(())
    }
    pub(super) fn next(
        &mut self,
        r: &mut Runner,
        w: &Weights,
        frame: &[f32],
    ) -> Result<(usize, f32), Error> {
        if self.projection.is_empty() {
            self.update(r, w, BLANK)?;
        }
        let mut joint = [0.; D];
        for j in 0..D {
            let value = frame[j] + self.projection[j];
            if !value.is_finite() {
                return Err(Error::UnsupportedInputs {
                    reason: "non-finite RNN-T state",
                });
            }
            joint[j] = value.max(0.);
        }
        let mut g = r.start_graph();
        let a = g.new_tensor_2d_f32(D, 1, "joint")?;
        let logits = linear(&g, w, a, "joint.head")?;
        let scores = run(&mut g, &[(a, &joint)], &[(logits, BLANK + 1)])?.remove(0);
        let mut best = 0;
        for (i, &score) in scores.iter().enumerate() {
            if !score.is_finite() {
                return Err(Error::UnsupportedInputs {
                    reason: "non-finite RNN-T logits",
                });
            }
            if score > scores[best] {
                best = i;
            }
        }
        Ok((
            best,
            if best == BLANK {
                0.
            } else {
                token_softmax_probability(&scores, best)
            },
        ))
    }
}
