//! Offline Sortformer encoder and subpixel speaker head. Positions are local
//! to each invocation, including the compressed speaker history and FIFO.
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error,
    GgmlCpuTensor as Tensor, GgmlLoadedWeightContext, GgmlRopeExtParams,
};

type Result<T> = std::result::Result<T, Error>;

pub(super) struct Encoder<'g, 'a> {
    pub g: &'g Graph<'a>,
    pub weights: &'g GgmlLoadedWeightContext,
}

impl<'a> Encoder<'_, 'a> {
    fn w(&self, name: &str) -> Result<Tensor<'a>> {
        self.weights
            .tensor(name)
            .map(|t| t.as_graph_tensor())
            .ok_or_else(|| Error::LoadedWeightContextFailed {
                reason: format!("missing Nemotron diarization tensor '{name}'"),
            })
    }

    fn norm(&self, x: Tensor<'a>, prefix: &str) -> Result<Tensor<'a>> {
        let x = self.g.norm(x, 1e-5)?;
        self.g.add(
            self.g.mul(x, self.w(&format!("{prefix}.weight"))?)?,
            self.w(&format!("{prefix}.bias"))?,
        )
    }

    fn linear(&self, x: Tensor<'a>, prefix: &str) -> Result<Tensor<'a>> {
        let x = self.g.mul_mat(self.w(&format!("{prefix}.weight"))?, x)?;
        self.g.add(x, self.w(&format!("{prefix}.bias"))?)
    }

    fn attention(
        &self,
        x: Tensor<'a>,
        positions: Tensor<'a>,
        len: usize,
        prefix: &str,
    ) -> Result<Tensor<'a>> {
        let g = self.g;
        let packed = g.mul_mat(self.w(&format!("{prefix}.w_qkv.weight"))?, x)?;
        let part = |i: usize| g.view_3d(packed, 64, 8, len, 64 * 4, 1536 * 4, i * 512 * 4);
        let rotate = |i| {
            let y = g.rope_ext(
                part(i)?,
                positions,
                GgmlRopeExtParams::qwen_neox(64, 5000, 10000.0)?,
            )?;
            g.permute(y, 0, 2, 1, 3)
        };
        let (q, k, v) = (rotate(0)?, rotate(1)?, part(2)?);
        let context = if g.backend_kind() == GgmlCpuGraphBackend::Metal {
            g.flash_attn_ext(q, k, g.permute(v, 0, 2, 1, 3)?, None, 0.125, 0., 0.)?
        } else {
            // The CPU BLAS backend accepts contiguous operands. A view of
            // transposed heads would send both quadratic products to scalar kernels.
            let (k, q) =
                if cfg!(target_os = "macos") && g.backend_kind() == GgmlCpuGraphBackend::Cpu {
                    (g.cont(k)?, g.cont(q)?)
                } else {
                    (k, q)
                };
            let scores = g.scale(g.mul_mat(k, q)?, 0.125)?;
            let probabilities = g.soft_max(scores)?;
            let values = g.cont(g.permute(v, 1, 2, 0, 3)?)?;
            g.cont(g.permute(g.mul_mat(values, probabilities)?, 0, 2, 1, 3)?)?
        };
        self.linear(
            g.reshape_2d(context, 512, len)?,
            &format!("{prefix}.out_proj"),
        )
    }

    pub fn build(
        &self,
        mel: Tensor<'a>,
        history: Option<Tensor<'a>>,
        positions: Tensor<'a>,
        len: usize,
    ) -> Result<(Tensor<'a>, Tensor<'a>)> {
        let g = self.g;
        let embeddings = g.mul_mat(self.w("encoder.pre_encode.proj.weight")?, mel)?;
        let input = match history {
            Some(past) => g.concat(past, embeddings, 1)?,
            None => embeddings,
        };
        let mut x = self.norm(input, "encoder.embed_norm")?;
        for layer in 0..31 {
            let prefix = format!("encoder.layers.{layer}");
            let n = self.norm(x, &format!("{prefix}.norm1"))?;
            x = g.add(
                x,
                self.attention(n, positions, len, &format!("{prefix}.attn"))?,
            )?;
            let n = self.norm(x, &format!("{prefix}.norm2"))?;
            let expanded = g.gelu_erf(self.linear(n, &format!("{prefix}.ffn.net.0"))?)?;
            x = g.add(x, self.linear(expanded, &format!("{prefix}.ffn.net.3"))?)?;
        }
        let projected = self.linear(self.norm(x, "encoder.final_norm")?, "encoder_proj")?;
        let temporal = g.cont(g.transpose(projected)?)?;
        let up = g.conv_1d(self.w("subpixel_upsample.weight")?, temporal, 1, 1, 1)?;
        let up = g.cont(g.transpose(g.reshape_2d(up, len, 1536)?)?)?;
        let up = g.add(up, self.w("subpixel_upsample.bias")?)?;
        let frames = g.relu(g.reshape_2d(up, 192, len * 8)?)?;
        let hidden = g.relu(self.linear(frames, "head.first_hidden_to_hidden")?)?;
        let logits = self.linear(hidden, "head.single_hidden_to_spks")?;
        Ok((embeddings, g.sigmoid(logits)?))
    }
}
