//! Cache-aware FastConformer. Each submission advances exactly four encoder
//! frames. Mapped weights belong to the runtime, all history to a single stream.
use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuGraphRunner as Runner,
    GgmlCpuTensor as T, GgmlLoadedWeightContext as Weights,
};
type R<A> = Result<A, Error>;
const H: usize = 1024;
const LEFT: usize = 56;
const STEP: usize = 4;
const KEYS: usize = LEFT + STEP;
const REL: usize = KEYS + STEP - 1;
const LAYERS: usize = 24;
const CACHE: usize = H * (2 * LEFT + 8);

pub(super) fn weight<'a>(w: &Weights, name: &str) -> R<T<'a>> {
    w.tensor(name)
        .map(|v| v.as_graph_tensor())
        .ok_or(Error::UnsupportedInputs {
            reason: "missing Nemotron weight",
        })
}
pub(super) fn linear<'a>(g: &Graph<'a>, w: &Weights, x: T<'a>, name: &str) -> R<T<'a>> {
    g.add(
        g.mul_mat(weight(w, &format!("{name}.weight"))?, x)?,
        weight(w, &format!("{name}.bias"))?,
    )
}
pub(super) fn run<'a>(
    g: &mut Graph<'a>,
    inputs: &[(T<'a>, &[f32])],
    outputs: &[(T<'a>, usize)],
) -> R<Vec<Vec<f32>>> {
    for &(x, _) in inputs {
        g.set_input(x)?;
    }
    for &(x, _) in outputs {
        g.set_output(x)?;
    }
    g.prepare_one_shot_outputs_for_upload(&outputs.iter().map(|p| p.0).collect::<Vec<_>>())?;
    for &(x, data) in inputs {
        g.set_f32_slice(x, data, "stream input")?;
    }
    g.compute_outputs_f32(outputs)
}

fn positions(runner: &mut Runner, w: &Weights) -> R<Vec<Vec<f32>>> {
    let mut table = Vec::with_capacity(H * REL);
    for i in 0..REL {
        for j in 0..H / 2 {
            let angle = (KEYS as f32 - 1. - i as f32) * 10000f32.powf(-2. * j as f32 / H as f32);
            let (s, c) = angle.sin_cos();
            table.extend([s, c]);
        }
    }
    let mut g = runner.start_graph();
    let x = g.new_tensor_2d_f32(H, REL, "positions")?;
    let mut out = Vec::new();
    for i in 0..LAYERS {
        let p = g.mul_mat(
            weight(
                w,
                &format!("encoder.layers.{i}.self_attn.relative_k_proj.weight"),
            )?,
            x,
        )?;
        out.push((heads(&g, p, REL)?, H * REL));
    }
    run(&mut g, &[(x, &table)], &out)
}

fn heads<'a>(g: &Graph<'a>, x: T<'a>, n: usize) -> R<T<'a>> {
    g.cont(g.permute(g.reshape_3d(x, 128, 8, n)?, 0, 2, 1, 3)?)
}

struct Block<'b, 'a> {
    g: &'b Graph<'a>,
    w: &'b Weights,
    base: String,
}
impl<'a> Block<'_, 'a> {
    fn w(&self, key: &str) -> R<T<'a>> {
        weight(self.w, &format!("{}.{key}", self.base))
    }
    fn norm(&self, x: T<'a>, layer: &str) -> R<T<'a>> {
        let g = self.g;
        g.add(
            g.mul(g.norm(x, 1e-5)?, self.w(&format!("{layer}.weight"))?)?,
            self.w(&format!("{layer}.bias"))?,
        )
    }
    fn ff(&self, x: T<'a>, branch: usize) -> R<T<'a>> {
        let g = self.g;
        let a = self.norm(x, &format!("norm_feed_forward{branch}"))?;
        let b = g.silu(g.mul_mat(self.w(&format!("feed_forward{branch}.linear1.weight"))?, a)?)?;
        let c = g.mul_mat(self.w(&format!("feed_forward{branch}.linear2.weight"))?, b)?;
        g.add(x, g.scale(c, 0.5)?)
    }
    fn attention(
        &self,
        x: T<'a>,
        cache: T<'a>,
        relative: T<'a>,
        mask: T<'a>,
    ) -> R<(T<'a>, T<'a>, T<'a>)> {
        let g = self.g;
        let a = self.norm(x, "norm_self_att")?;
        let project = |p| g.mul_mat(self.w(&format!("self_attn.{p}_proj.weight"))?, a);
        let q = project("q")?;
        let k = project("k")?;
        let v = project("v")?;
        let history = |offset| g.view_2d(cache, H, LEFT, H * 4, offset * H * 4);
        let key = heads(g, g.concat(history(0)?, k, 1)?, KEYS)?;
        let value = heads(g, g.concat(history(LEFT)?, v, 1)?, KEYS)?;
        let query = |bias| heads(g, g.add(q, g.reshape_2d(self.w(bias)?, H, 1)?)?, STEP);
        let content = g.mul_mat(key, query("self_attn.bias_u")?)?;
        let positional = g.mul_mat(relative, query("self_attn.bias_v")?)?;
        // Query i uses relative distances LEFT+i down to i-(STEP-1).
        let shifted = g.cont(g.view_3d(
            positional,
            KEYS,
            STEP,
            8,
            (REL - 1) * 4,
            REL * STEP * 4,
            (STEP - 1) * 4,
        )?)?;
        let scores = g.scale(g.add(content, shifted)?, 1. / 128f32.sqrt())?;
        let prob = g.soft_max(g.add(scores, mask)?)?;
        let ctx = g.mul_mat(g.cont(g.permute(value, 1, 0, 2, 3)?)?, prob)?;
        let flat = g.reshape_2d(g.cont(g.permute(ctx, 0, 2, 1, 3)?)?, H, STEP)?;
        Ok((
            g.add(x, g.mul_mat(self.w("self_attn.o_proj.weight")?, flat)?)?,
            k,
            v,
        ))
    }
    fn conv(&self, x: T<'a>, cache: T<'a>) -> R<(T<'a>, T<'a>)> {
        let g = self.g;
        let p = g.mul_mat(
            self.w("conv.pointwise_conv1.weight")?,
            self.norm(x, "norm_conv")?,
        )?;
        let half = |off| g.cont(g.view_2d(p, H, STEP, 2 * H * 4, off)?);
        let glu = g.mul(half(0)?, g.sigmoid(half(H * 4)?)?)?;
        let before = g.view_2d(cache, H, 8, H * 4, 2 * LEFT * H * 4)?;
        let seq = g.cont(g.transpose(g.concat(before, glu, 1)?)?)?;
        let kernel = g.reshape_2d(self.w("conv.depthwise_conv.weight")?, 9, H)?;
        let dw = g.reshape_2d(g.ssm_conv(seq, kernel)?, H, STEP)?;
        let out = g.mul_mat(
            self.w("conv.pointwise_conv2.weight")?,
            g.silu(self.norm(dw, "conv.norm")?)?,
        )?;
        Ok((g.add(x, out)?, glu))
    }
}

pub(super) struct History(Vec<Vec<f32>>);
impl Default for History {
    fn default() -> Self {
        Self(vec![vec![0.; CACHE]; LAYERS])
    }
}

// Fixed-shape graph. The owning runtime drops this before the weight map.
// All per-stream inputs are overwritten on every submission, including
// after a session reset or a switch between interleaved clients.
pub(super) struct Encoder {
    session: crate::ggml_runtime::GgmlPersistentGraphSession,
    refresh_positions: Option<Vec<Vec<f32>>>,
    inputs: Vec<T<'static>>,
    outputs: Vec<(T<'static>, usize)>,
}
impl Encoder {
    pub(super) fn build(runner: &mut Runner, w: &Weights) -> R<Self> {
        let positions = positions(runner, w)?;
        let scheduled = runner.uses_scheduler();
        let mut session = runner.start_capacity_sized_persistent_graph_session()?;
        let g = session.builder();
        let input = g.new_tensor_2d_f32(4352, STEP, "subsampled")?;
        let mut x = linear(g, w, input, "encoder.subsampling.linear")?;
        let onehot = g.new_tensor_2d_f32(128, STEP, "language")?;
        let mask = g.new_tensor_2d_f32(KEYS, 1, "mask")?;
        let mut inputs = vec![input, onehot, mask];
        let mut outputs = Vec::new();
        for i in 0..LAYERS {
            let cache = g.new_tensor_2d_f32(H, CACHE / H, "history")?;
            let rel = g.new_tensor_3d_f32(128, REL, 8, "relative")?;
            inputs.push(cache);
            // Pin constant inputs across executions. An input flag alone
            // lets the graph allocator recycle their storage after last use.
            if !scheduled {
                g.set_output(rel)?;
            }
            inputs.push(rel);
            let layer = Block {
                g,
                w,
                base: format!("encoder.layers.{i}"),
            };
            let (attn, k, v) = layer.attention(layer.ff(x, 1)?, cache, rel, mask)?;
            let (conv, c) = layer.conv(attn, cache)?;
            x = layer.norm(layer.ff(conv, 2)?, "norm_out")?;
            outputs.extend([(k, H * STEP), (v, H * STEP), (c, H * STEP)]);
        }
        let fused = g.relu(linear(
            g,
            w,
            g.concat(x, onehot, 0)?,
            "prompt_projector.linear_1",
        )?)?;
        let projected = linear(g, w, fused, "prompt_projector.linear_2")?;
        outputs.push((linear(g, w, projected, "encoder_projector")?, 640 * STEP));

        for &t in &inputs {
            g.set_input(t)?;
        }
        for &(t, _) in &outputs {
            g.set_output(t)?;
        }
        g.prepare_outputs_for_upload(&outputs.iter().map(|p| p.0).collect::<Vec<_>>())?;
        // A transient graph resets the shared scheduler. Its next allocation
        // may have different contents even for tensors flagged as outputs.
        let refresh_positions = if scheduled {
            Some(positions)
        } else {
            for (layer, pos) in positions.iter().enumerate() {
                g.set_f32_slice(inputs[4 + 2 * layer], pos, "relative")?;
            }
            None
        };
        Ok(Self {
            session,
            refresh_positions,
            inputs,
            outputs,
        })
    }
    #[cfg(test)]
    pub(super) fn check_position_sensitivity(
        &mut self,
        expected: &[f32],
        encode: &impl Fn(&mut Self) -> Vec<f32>,
    ) {
        let positions = self.refresh_positions.take().expect("scheduled encoder");
        let g = self.session.builder();
        let zeros = vec![0.; H * REL];
        for i in 0..LAYERS {
            g.set_f32_slice(self.inputs[4 + 2 * i], &zeros, "relative")
                .unwrap();
        }
        assert!(
            encode(self) != expected,
            "missing positions went undetected"
        );
        self.refresh_positions = Some(positions);
    }

    pub(super) fn encode(
        &mut self,
        history: &mut History,
        features: &[f32],
        prompt: usize,
        seen: usize,
    ) -> R<Vec<f32>> {
        let mut languages = [0.; 128 * STEP];
        for row in languages.chunks_exact_mut(128) {
            row[prompt] = 1.;
        }
        let mut values = [0.; KEYS];
        values[..LEFT.saturating_sub(seen)].fill(f32::NEG_INFINITY);
        let g = self.session.builder();
        g.set_f32_slice(self.inputs[0], features, "subsampled")?;
        g.set_f32_slice(self.inputs[1], &languages, "language")?;
        g.set_f32_slice(self.inputs[2], &values, "mask")?;
        for (i, cache) in history.0.iter().enumerate() {
            g.set_f32_slice(self.inputs[3 + 2 * i], cache, "history")?;
            if let Some(pos) = &self.refresh_positions {
                g.set_f32_slice(self.inputs[4 + 2 * i], &pos[i], "relative")?;
            }
        }
        let mut out = g.compute_outputs_f32(&self.outputs)?;
        let result = out.pop().ok_or(Error::UnsupportedInputs {
            reason: "missing encoder output",
        })?;
        for (history, rows) in history.0.iter_mut().zip(out.chunks_exact(3)) {
            let (key, rest) = history.split_at_mut(LEFT * H);
            let (value, conv) = rest.split_at_mut(LEFT * H);
            for (buf, tail) in [key, value, conv].into_iter().zip(rows) {
                buf.copy_within(STEP * H.., 0);
                let start = buf.len() - STEP * H;
                buf[start..].copy_from_slice(tail);
            }
        }
        Ok(result)
    }
}
