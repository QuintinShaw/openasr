//! Shared GGML graph for the two Cohere ASR v2 checkpoint sizes.
use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuGraphRunner,
    GgmlCpuTensor as Tensor, GgmlLoadedWeightContext, GgmlRopeExtParams, GgmlStaticTensor,
    GgmlStaticTensorArena,
};
use crate::nn::decoder::Seq2SeqReusableDecodeGraph;
use crate::nn::norm::{RmsNormSteps, apply_rms_norm};

use super::runtime_contract::VOCAB_SIZE;

type Result<T> = std::result::Result<T, Error>;
const EPS: f32 = 2.441_406_3e-10;

struct Ops<'g, 'a> {
    g: &'g Graph<'a>,
    weights: &'g GgmlLoadedWeightContext,
    fused: bool,
}

impl<'a> Ops<'_, 'a> {
    fn w(&self, name: &str) -> Result<Tensor<'a>> {
        self.weights
            .tensor(name)
            .map(|t| t.as_graph_tensor())
            .ok_or_else(|| Error::LoadedWeightContextFailed {
                reason: format!("missing validated Cohere v2 tensor '{name}'"),
            })
    }

    // The first projection reads a single input channel and the next
    // convolution is depthwise. Keep half the full-resolution activation
    // live at a time and join after downsampling, before channels mix.
    fn cpu_subsample(&self, input: Tensor<'a>) -> Result<Tensor<'a>> {
        let g = self.g;
        let half = |start: usize| -> Result<_> {
            const N: usize = 128;
            let kernel = |name| {
                let w = g.view_1d(self.w(name)?, 9 * N, start * 9 * size_of::<u16>())?;
                g.reshape_4d(w, 3, 3, 1, N)
            };
            let bias = |name| {
                let b = g.view_1d(self.w(name)?, N, start * size_of::<f32>())?;
                g.reshape_4d(b, 1, 1, N, 1)
            };
            let x = g.conv_2d(kernel("enc.pre.conv.0.weight")?, input, 2, 2, 1, 1, 1, 1)?;
            let x = g.silu(g.add(x, bias("enc.pre.conv.0.bias")?)?)?;
            let x = g.depthwise_conv_2d(kernel("enc.pre.conv.2.weight")?, x, 2, 2, 1, 1, 1, 1)?;
            g.add(x, bias("enc.pre.conv.2.bias")?)
        };
        g.concat(half(0)?, half(128)?, 2)
    }

    fn norm(&self, x: Tensor<'a>, prefix: &str) -> Result<Tensor<'a>> {
        apply_rms_norm(
            self.g,
            x,
            EPS,
            self.w(&format!("{prefix}.weight"))?,
            RmsNormSteps {
                norm: "cohere v2 RMSNorm",
                scale: "cohere v2 RMSNorm gain",
            },
            |_, e| e,
        )
    }

    fn linear(&self, x: Tensor<'a>, prefix: &str, bias: bool) -> Result<Tensor<'a>> {
        let y = self
            .g
            .mul_mat_preserving_f32_range(self.w(&format!("{prefix}.weight"))?, x)?;
        if bias {
            self.g.add(y, self.w(&format!("{prefix}.bias"))?)
        } else {
            Ok(y)
        }
    }

    fn ffn(&self, x: Tensor<'a>, prefix: &str, bias: bool) -> Result<Tensor<'a>> {
        if self.fused {
            let projected = self.linear(x, &format!("{prefix}.gate_up"), bias)?;
            return self.linear(self.g.swiglu(projected)?, &format!("{prefix}.down"), bias);
        }
        let gate = self
            .g
            .silu(self.linear(x, &format!("{prefix}.gate"), bias)?)?;
        let up = self.linear(x, &format!("{prefix}.up"), bias)?;
        self.linear(self.g.mul(gate, up)?, &format!("{prefix}.down"), bias)
    }

    fn project_heads(
        &self,
        x: Tensor<'a>,
        len: usize,
        dim: usize,
        heads: usize,
        name: &str,
    ) -> Result<Tensor<'a>> {
        self.g
            .reshape_3d(self.linear(x, name, false)?, dim, heads, len)
    }

    fn rotate(
        &self,
        x: Tensor<'a>,
        positions: Option<Tensor<'a>>,
        dim: usize,
    ) -> Result<Tensor<'a>> {
        match positions {
            Some(pos) => self
                .g
                .rope_ext(x, pos, GgmlRopeExtParams::qwen_neox(dim, 4096, 10000.0)?),
            None => Ok(x),
        }
    }

    fn project_kv(
        &self,
        x: Tensor<'a>,
        len: usize,
        dim: usize,
        heads: usize,
        prefix: &str,
        positions: Option<Tensor<'a>>,
    ) -> Result<(Tensor<'a>, Tensor<'a>)> {
        let k = self.project_heads(x, len, dim, heads, &format!("{prefix}.k"))?;
        let k = self.rotate(self.norm(k, &format!("{prefix}.k_norm"))?, positions, dim)?;
        let v = self.project_heads(x, len, dim, heads, &format!("{prefix}.v"))?;
        Ok((k, v))
    }

    // GGML broadcasts query groups over their corresponding KV head.
    fn attention(&self, a: Attention<'a, '_>) -> Result<Tensor<'a>> {
        let g = self.g;
        let d = a.width / 8;
        let (q, k, v) = match a.context {
            Context::Project(x) if self.fused => {
                let packed = self.linear(x, &format!("{}.qkv", a.prefix), false)?;
                let part =
                    |i| g.view_3d(packed, d, 8, a.nq, d * 4, 3 * a.width * 4, i * a.width * 4);
                let k = self.rotate(
                    self.norm(part(1)?, &format!("{}.k_norm", a.prefix))?,
                    a.positions,
                    d,
                )?;
                (part(0)?, k, part(2)?)
            }
            Context::Project(x) => {
                let q = self.project_heads(a.query, a.nq, d, 8, &format!("{}.q", a.prefix))?;
                let (k, v) = self.project_kv(x, a.nk, d, a.kv_heads, a.prefix, a.positions)?;
                (q, k, v)
            }
            Context::Projected(k, v) => (
                self.project_heads(a.query, a.nq, d, 8, &format!("{}.q", a.prefix))?,
                k,
                v,
            ),
            Context::AllProjected(k, v) => (a.query, k, v),
        };
        let q = self.rotate(
            self.norm(q, &format!("{}.q_norm", a.prefix))?,
            a.positions,
            d,
        )?;
        // Project all lanes together, then separate the attention axes so
        // a query can only see keys and values belonging to the same slice.
        let q = if a.lanes == 1 {
            q
        } else {
            g.reshape_4d(q, d, 8, a.nq / a.lanes, a.lanes)?
        };
        let q = g.permute(q, 0, 2, 1, 3)?;
        let k = g.permute(k, 0, 2, 1, 3)?;
        let scale = (d as f32).sqrt().recip();
        // Metal implements the 96- and 128-wide heads used by Nano and
        // both decoders. The full encoder uses 160-wide heads.
        let context = if g.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Metal
            && matches!(d, 96 | 128)
        {
            let v = g.permute(v, 0, 2, 1, 3)?;
            g.flash_attn_ext(q, k, v, a.mask, scale, 0.0, 0.0)?
        } else if a.encoder
            && d == 160
            && g.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Metal
        {
            // The full encoder has 160-wide heads. Thirty-two zero lanes
            // preserve QK's dot product and let Metal use its 192-wide
            // attention kernel. Keep the scale based on the real width.
            let v = g.permute(v, 0, 2, 1, 3)?;
            let ctx = g.flash_attn_ext(
                g.pad_first_axis_f32(q, 32)?,
                g.pad_first_axis_f32(k, 32)?,
                g.pad_first_axis_f32(v, 32)?,
                None,
                scale,
                0.,
                0.,
            )?;
            g.cont(g.view_3d(ctx, d, 8, a.nq, 192 * 4, 192 * 8 * 4, 0)?)?
        } else {
            let scores = g.scale(g.mul_mat(k, q)?, scale)?;
            let scores = match a.mask {
                Some(mask) => g.add(scores, mask)?,
                None => scores,
            };
            let probs = g.soft_max(scores)?;
            let v = g.cont(g.permute(v, 1, 2, 0, 3)?)?;
            let context = g.mul_mat(v, probs)?;
            g.cont(g.permute(context, 0, 2, 1, 3)?)?
        };
        let context = g.reshape_2d(context, a.width, a.nq)?;
        let output = if a.encoder { "out" } else { "o" };
        self.linear(context, &format!("{}.{output}", a.prefix), a.encoder)
    }

    fn conformer_conv(
        &self,
        x: Tensor<'a>,
        prefix: &str,
        d: usize,
        t: usize,
        epsilon: Option<Tensor<'a>>,
    ) -> Result<Tensor<'a>> {
        let g = self.g;
        let pointwise = |input, name, cin, cout| {
            let w = g.reshape_2d(self.w(&format!("{prefix}.{name}.weight"))?, cin, cout)?;
            g.add(
                g.mul_mat(w, input)?,
                self.w(&format!("{prefix}.{name}.bias"))?,
            )
        };
        let x = pointwise(x, "pw1", d, 2 * d)?;
        let stride = 2 * d * 4;
        let value = g.view_2d(x, d, t, stride, 0)?;
        let gate = g.view_2d(x, d, t, stride, d * 4)?;
        let x = if g.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Metal {
            // Per-frame halves retain a contiguous feature axis. The Metal
            // elementwise kernels take row strides for both inputs.
            g.mul(value, g.sigmoid(gate)?)?
        } else {
            g.mul(g.cont(value)?, g.sigmoid(g.cont(gate)?)?)?
        };
        let x = g.reshape_4d(g.cont(g.transpose(x)?)?, t, 1, d, 1)?;
        let dw = g.reshape_4d(self.w(&format!("{prefix}.dw.weight"))?, 9, 1, 1, d)?;
        let x = g.depthwise_conv_2d(dw, x, 1, 1, 4, 0, 1, 1)?;
        let x = g.cont(g.transpose(g.reshape_2d(x, t, d)?)?)?;
        let bn = |name| self.w(&format!("{prefix}.bn.{name}"));
        let x = if let Some(epsilon) = epsilon {
            let x = g.add(x, self.w(&format!("{prefix}.dw.bias"))?)?;
            let x = g.sub(x, bn("mean")?)?;
            let gain = g.div(bn("weight")?, g.sqrt(g.add(bn("var")?, epsilon)?)?)?;
            g.add(g.mul(x, gain)?, bn("bias")?)?
        } else {
            g.add(g.mul(x, bn("scale")?)?, bn("offset")?)?
        };
        let x = g.silu(x)?;
        pointwise(x, "pw2", d, d)
    }
}

enum Context<'a> {
    Project(Tensor<'a>),
    Projected(Tensor<'a>, Tensor<'a>),
    AllProjected(Tensor<'a>, Tensor<'a>),
}

struct Attention<'a, 'p> {
    query: Tensor<'a>,
    context: Context<'a>,
    nq: usize,
    nk: usize,
    width: usize,
    kv_heads: usize,
    prefix: &'p str,
    positions: Option<Tensor<'a>>,
    mask: Option<Tensor<'a>>,
    encoder: bool,
    lanes: usize,
}

pub(super) fn encode(
    runner: &mut GgmlCpuGraphRunner,
    weights: &GgmlLoadedWeightContext,
    mel: &[f32],
    frames: usize,
    width: usize,
    layers: usize,
    fused: bool,
) -> Result<Vec<f32>> {
    let mut g = runner.start_graph();
    let input = g.new_tensor_2d_f32(128, frames, "cohere_v2_mel")?;
    let t = frames.div_ceil(8);
    let pos = g.new_tensor_1d_i32(t, "cohere_v2_positions")?;
    let epsilon = if fused {
        None
    } else {
        let value = g.new_tensor_1d_f32(1, "cohere_v2_bn_epsilon")?;
        g.set_input(value)?;
        Some(value)
    };
    for x in [input, pos] {
        g.set_input(x)?;
    }
    let op = Ops {
        g: &g,
        weights,
        fused,
    };
    let mut x = g.reshape_4d(input, 128, frames, 1, 1)?;
    let layers_pre = [
        (0, 2, false),
        (2, 2, true),
        (3, 1, false),
        (5, 2, true),
        (6, 1, false),
    ];
    let remaining = if g.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Cpu {
        x = op.cpu_subsample(x)?;
        &layers_pre[2..]
    } else {
        &layers_pre[..]
    };
    for &(layer, stride, depthwise) in remaining {
        let prefix = format!("enc.pre.conv.{layer}");
        let w = op.w(&format!("{prefix}.weight"))?;
        let p = stride - 1;
        x = if depthwise {
            g.depthwise_conv_2d(w, x, stride, stride, p, p, 1, 1)?
        } else if g.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Metal {
            if stride == 1 {
                // Each location has the same 1x1 projection. A single GEMM
                // lets Metal tile the full 256x256 weight matrix.
                let factor = if layer == 3 { 4 } else { 8 };
                let (f, t) = (128 / factor, frames.div_ceil(factor));
                let locations = f * t;
                let channels = g.cont(g.transpose(g.reshape_2d(x, locations, 256)?)?)?;
                let projected = g.mul_mat(g.reshape_2d(w, 256, 256)?, channels)?;
                g.reshape_4d(g.cont(g.transpose(projected)?)?, f, t, 256, 1)?
            } else {
                g.conv_3x3_single_channel_stride2_mm(w, x)?
            }
        } else {
            g.conv_2d(w, x, stride, stride, p, p, 1, 1)?
        };
        let bias = g.reshape_4d(op.w(&format!("{prefix}.bias"))?, 1, 1, 256, 1)?;
        x = g.add(x, bias)?;
        if !depthwise {
            x = g.silu(x)?;
        }
    }
    x = g.reshape_2d(g.cont(g.permute(x, 0, 2, 1, 3)?)?, 4096, t)?;
    x = op.linear(x, "enc.pre.out", true)?;
    for i in 0..layers {
        let p = format!("enc.blk.{i}");
        let ffn = |x, n| {
            let norm = op.norm(x, &format!("{p}.ff{n}.norm"))?;
            g.add(x, g.scale(op.ffn(norm, &format!("{p}.ff{n}"), true)?, 0.5)?)
        };
        x = ffn(x, 1)?;
        let q = op.norm(x, &format!("{p}.attn.norm"))?;
        x = g.add(
            x,
            op.attention(Attention {
                query: q,
                context: Context::Project(q),
                nq: t,
                nk: t,
                width,
                kv_heads: 8,
                prefix: &format!("{p}.attn"),
                positions: Some(pos),
                mask: None,
                encoder: true,
                lanes: 1,
            })?,
        )?;
        let cnn = op.conformer_conv(
            op.norm(x, &format!("{p}.conv.norm"))?,
            &format!("{p}.conv"),
            width,
            t,
            epsilon,
        )?;
        x = ffn(g.add(x, cnn)?, 2)?;
    }
    x = op.linear(op.norm(x, "enc.final_norm")?, "dec.bridge", false)?;
    g.set_output(x)?;
    g.prepare_one_shot_outputs_for_upload(&[x])?;
    g.set_f32_slice(input, mel, "cohere_v2_mel")?;
    g.set_i32_slice(
        pos,
        &(0..t as i32).collect::<Vec<_>>(),
        "cohere_v2_positions",
    )?;
    if let Some(epsilon) = epsilon {
        g.set_f32_slice(epsilon, &[1e-5], "cohere_v2_bn_epsilon")?;
    }
    g.compute_output_f32(x, 1024 * t)
}

/// The cross projections stay fixed for an utterance. Self keys and values
/// are appended as the greedy decoder accepts tokens and are dropped with it.
struct LayerCache {
    cross_key: GgmlStaticTensor,
    cross_value: GgmlStaticTensor,
    self_key: GgmlStaticTensor,
    self_value: GgmlStaticTensor,
}

// Both official generation_config.json files specify max_length=512, including the prompt.
pub(super) const MAX_POSITIONS: usize = 512;
pub(super) const MAX_LANES: usize = 8;

pub(super) type BatchLogits = (
    Vec<f32>,
    Option<Vec<crate::ggml_runtime::GgmlSelectionEvidenceRef>>,
);
pub(super) type StepLogits = (
    Vec<f32>,
    Option<crate::ggml_runtime::GgmlSelectionEvidenceRef>,
);
struct BlockGraph {
    session: crate::ggml_runtime::GgmlPersistentGraphSession,
    span: usize,
    positions: Vec<Tensor<'static>>,
    masks: Vec<Tensor<'static>>,
    token: Tensor<'static>,
    logits: Tensor<'static>,
    used_tokens: Tensor<'static>,
}

pub(super) struct AttentionCache {
    // Both persistent sessions borrow the arena below.
    block: Option<BlockGraph>,
    pending: std::collections::VecDeque<(i32, StepLogits)>,
    // Drop the graph before its borrowed KV storage.
    step: Option<Seq2SeqReusableDecodeGraph>,
    _arena: GgmlStaticTensorArena,
    layers: Vec<LayerCache>,
    lanes: usize,
    element_bytes: usize,
    cross_mask: Option<GgmlStaticTensor>,
    positions: usize,
    frames: usize,
    fused: bool,
    fused_decoder_attention: bool,
}

impl AttentionCache {
    pub(super) fn prepare(
        runner: &mut GgmlCpuGraphRunner,
        weights: &GgmlLoadedWeightContext,
        encoded: &[Vec<f32>],
        shape: super::capacity::CacheShape,
    ) -> Result<Self> {
        let layers = shape.model.decoder_layers;
        let resident_frames = shape.max_frames;
        let fused = shape.model.fused_projections;
        let fused_decoder_attention = shape.model.fused_decoder_attention;
        let lanes = encoded.len();
        let frames = encoded
            .iter()
            .map(|slice| slice.len() / 1024)
            .max()
            .unwrap_or(0);
        if !(1..=MAX_LANES).contains(&lanes)
            || frames > resident_frames
            || encoded
                .iter()
                .any(|slice| slice.is_empty() || !slice.len().is_multiple_of(1024))
        {
            return Err(Error::UnsupportedInputs {
                reason: "invalid Cohere v2 audio batch",
            });
        }
        let resident = resident_frames
            .checked_mul(lanes)
            .ok_or(Error::UnsupportedInputs {
                reason: "Cohere v2 audio batch exceeds decoder capacity",
            })?;
        let columns = frames * lanes;
        let padding = cross_padding(encoded, frames);
        let mut arena = runner.start_state_tensor_arena(
            crate::ggml_runtime::GgmlCpuGraphConfig::metadata_context_bytes(
                4 * layers + usize::from(padding.is_some()),
            ),
        )?;
        let bytes = shape.element_bytes;
        let tensor = if bytes == size_of::<u16>() {
            GgmlStaticTensorArena::new_tensor_3d_f16
        } else {
            GgmlStaticTensorArena::new_tensor_3d_f32
        };
        let mut cache = Vec::with_capacity(layers);
        for _ in 0..layers {
            cache.push(LayerCache {
                cross_key: tensor(&arena, 128, 8, resident, "cohere_v2_cross_k")?,
                cross_value: tensor(&arena, 128, 8, resident, "cohere_v2_cross_v")?,
                self_key: tensor(&arena, 128, 4, MAX_POSITIONS * lanes, "cohere_v2_self_k")?,
                self_value: tensor(&arena, 128, 4, MAX_POSITIONS * lanes, "cohere_v2_self_v")?,
            });
        }
        let cross_mask = padding
            .as_ref()
            .map(|_| arena.new_tensor_4d_f32(frames, 1, 1, lanes, "cohere_v2_cross_mask"))
            .transpose()?;
        arena.allocate_backend_buffer()?;
        if let (Some(mask), Some(values)) = (cross_mask, padding) {
            arena.set_f32_slice(mask, &values, "cohere_v2_cross_mask")?;
        }
        // Masked future values participate in floating-point products and must be finite.
        let zeros = vec![0u8; MAX_POSITIONS * 128 * 4 * bytes * lanes];
        for layer in &cache {
            arena.set_bytes_slice(layer.self_key, &zeros, "cohere_v2_self_k")?;
            arena.set_bytes_slice(layer.self_value, &zeros, "cohere_v2_self_v")?;
        }
        let mut g = runner.start_graph();
        let audio = g.new_tensor_2d_f32(1024, columns, "cohere_v2_context")?;
        g.set_input(audio)?;
        for (i, layer) in cache.iter().enumerate() {
            let op = Ops {
                g: &g,
                weights,
                fused,
            };
            let prefix = format!("dec.blk.{i}.cross");
            let (k, v) = if fused_decoder_attention {
                let kv = op.linear(audio, &format!("{prefix}.kv"), false)?;
                let k = g.view_3d(kv, 128, 8, columns, 128 * 4, 2048 * 4, 0)?;
                let v = g.view_3d(kv, 128, 8, columns, 128 * 4, 2048 * 4, 1024 * 4)?;
                (op.norm(k, &format!("{prefix}.k_norm"))?, g.cont(v)?)
            } else {
                op.project_kv(audio, columns, 128, 8, &prefix, None)?
            };
            let write_cross = |projected, store| {
                let target = cross_frames(&g, store, frames, lanes)?;
                let projected = if lanes == 1 {
                    projected
                } else {
                    g.reshape_4d(projected, 128, 8, frames, lanes)?
                };
                if g.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Metal {
                    // Write each head's full time axis contiguously once. Flash
                    // attention then reads it directly on every decoder step.
                    let transposed = g.cont(g.permute(projected, 0, 2, 1, 3)?)?;
                    g.cpy(transposed, g.permute(target, 0, 2, 1, 3)?)
                } else {
                    g.cpy(projected, target)
                }
            };
            let write_k = write_cross(k, layer.cross_key)?;
            let write_v = write_cross(v, layer.cross_value)?;
            g.add_kv_write_root(write_k)?;
            g.add_kv_write_root(write_v)?;
        }
        // The write roots already retain the cross KV. Reuse temporary
        // projections after each layer's copies instead of reserving their
        // combined size for the lifetime of the entire batch.
        g.prepare_one_shot_outputs_for_upload(&[])?;
        if lanes == 1 {
            g.set_f32_slice(audio, &encoded[0], "cohere_v2_context")?;
        } else {
            let mut stacked = vec![0f32; columns * 1024];
            for (row, slice) in stacked.chunks_exact_mut(frames * 1024).zip(encoded) {
                row[..slice.len()].copy_from_slice(slice);
            }
            g.set_f32_slice(audio, &stacked, "cohere_v2_context")?;
        }
        g.compute_side_effects()?;
        Ok(Self {
            step: None,
            block: None,
            pending: Default::default(),
            _arena: arena,
            layers: cache,
            lanes,
            element_bytes: bytes,
            cross_mask,
            positions: 0,
            frames,
            fused,
            fused_decoder_attention,
        })
    }
}

fn self_rows(past: usize) -> [i32; MAX_LANES] {
    std::array::from_fn(|lane| (past + lane * MAX_POSITIONS) as i32)
}

// Each slice reserves a full self-attention history. Only expose its live
// prefix, keeping the physical stride between independent histories.
fn self_prefix<'a>(
    g: &Graph<'a>,
    updated: Tensor<'a>,
    total: usize,
    lanes: usize,
    bytes: usize,
) -> Result<Tensor<'a>> {
    if lanes == 1 {
        g.reshape_3d(g.view_1d(updated, 512 * total, 0)?, 128, 4, total)
    } else {
        g.view_4d(
            updated,
            128,
            4,
            total,
            lanes,
            128 * bytes,
            512 * bytes,
            512 * MAX_POSITIONS * bytes,
            0,
        )
    }
}

fn cross_padding(encoded: &[Vec<f32>], frames: usize) -> Option<Vec<f32>> {
    if encoded.iter().all(|slice| slice.len() == frames * 1024) {
        return None;
    }
    let mut values = vec![f32::NEG_INFINITY; frames * encoded.len()];
    for (row, slice) in values.chunks_exact_mut(frames).zip(encoded) {
        row[..slice.len() / 1024].fill(0.);
    }
    Some(values)
}

fn cross_frames<'a>(
    g: &Graph<'a>,
    tensor: GgmlStaticTensor,
    frames: usize,
    lanes: usize,
) -> Result<Tensor<'a>> {
    let storage = g.view_1d(tensor.as_graph_tensor(), 1024 * frames * lanes, 0)?;
    if g.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Metal {
        let heads = g.reshape_4d(storage, 128, frames, 8, lanes)?;
        g.permute(heads, 0, 2, 1, 3)
    } else {
        g.reshape_4d(storage, 128, 8, frames, lanes)
    }
}

// Stored layout [head_dim, kv_heads, position] makes each new token a
// contiguous append. The write roots run before attention reads the prefix.
fn append_self_kv<'a>(
    g: &Graph<'a>,
    store: GgmlStaticTensor,
    projected: Tensor<'a>,
    previous: usize,
    count: usize,
    bytes: usize,
    writes: &mut Vec<Tensor<'a>>,
) -> Result<Tensor<'a>> {
    const WIDTH: usize = 128 * 4;
    let store = store.as_graph_tensor();
    let append = g.view_1d(store, WIDTH * count, WIDTH * previous * bytes)?;
    let src = g.view_1d(g.cont(projected)?, WIDTH * count, 0)?;
    writes.push(g.cpy(src, append)?);
    let live = previous + count;
    g.reshape_3d(g.view_1d(store, WIDTH * live, 0)?, 128, 4, live)
}

pub(super) fn decode(
    runner: &mut GgmlCpuGraphRunner,
    weights: &GgmlLoadedWeightContext,
    cache: &mut AttentionCache,
    tokens: &[i32],
) -> Result<StepLogits> {
    let n = tokens.len();
    let past = cache.positions;
    let total = past + n;
    if n == 0 || total > MAX_POSITIONS || cache.lanes != 1 {
        return Err(Error::UnsupportedInputs {
            reason: "Cohere v2 decoder positions exceed the model context",
        });
    }
    if n == 1 && past != 0 {
        let output = if runner.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Metal {
            decode_block(runner, weights, cache, tokens[0], past)?
        } else {
            decode_incremental(runner, weights, cache, tokens, past)?.into_parts()
        };
        cache.positions = total;
        return Ok(output);
    }
    let mut g = runner.start_graph();
    let positions = g.new_tensor_1d_i32(n, "cohere_v2_positions")?;
    let ids = g.new_tensor_1d_i32(n, "cohere_v2_token_ids")?;
    let mask = if n > 1 {
        let m = g.new_tensor_2d_f32(total, n, "cohere_v2_causal")?;
        g.set_input(m)?;
        Some(m)
    } else {
        None
    };
    for x in [positions, ids] {
        g.set_input(x)?;
    }
    let logits = decoder_logits(&mut g, weights, cache, ids, positions, mask, n, total, None)?;
    g.set_output(logits)?;
    g.prepare_one_shot_outputs_for_upload(&[logits])?;
    g.set_i32_slice(ids, tokens, "cohere_v2_token_ids")?;
    g.set_i32_slice(
        positions,
        &(past as i32..total as i32).collect::<Vec<_>>(),
        "cohere_v2_positions",
    )?;
    if let Some(mask) = mask {
        let causal = (0..n * total)
            .map(|i| {
                if i % total > past + i / total {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        g.set_f32_slice(mask, &causal, "cohere_v2_causal")?;
    }
    let output = g.compute_output_f32_with_evidence(logits, VOCAB_SIZE)?;
    cache.positions = total;
    Ok(output.into_parts())
}

#[allow(clippy::too_many_arguments)]
fn decoder_logits<'a>(
    g: &mut Graph<'a>,
    weights: &GgmlLoadedWeightContext,
    cache: &AttentionCache,
    ids: Tensor<'a>,
    positions: Tensor<'a>,
    mask: Option<Tensor<'a>>,
    n: usize,
    total: usize,
    rows: Option<Tensor<'a>>,
) -> Result<Tensor<'a>> {
    let t = cache.frames;
    // Every decoder layer uses the same causal mask. Metal flash attention
    // consumes FP16, so share one cast across the entire decoder step.
    let cross_mask = cache.cross_mask.map(|m| m.as_graph_tensor());
    let (mask, cross_mask) = if g.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Metal
    {
        (
            mask.map(|m| g.cast_to_f16(m)).transpose()?,
            cross_mask.map(|m| g.cast_to_f16(m)).transpose()?,
        )
    } else {
        (mask, cross_mask)
    };
    let past = cache.positions;
    let mut writes = Vec::with_capacity(2 * cache.layers.len());
    let op = Ops {
        g,
        weights,
        fused: cache.fused,
    };
    let emb = op.w("dec.emb.weight")?;
    let mut x = g.get_rows(emb, ids)?;
    for (i, layer) in cache.layers.iter().enumerate() {
        let p = format!("dec.blk.{i}");
        let q = op.norm(x, &format!("{p}.self.norm"))?;
        let (q, k, v) = if cache.fused_decoder_attention {
            let qkv = op.linear(q, &format!("{p}.self.qkv"), false)?;
            let part =
                |offset: usize, heads| g.view_3d(qkv, 128, heads, n, 128 * 4, 2048 * 4, offset * 4);
            let k = op.rotate(
                op.norm(part(1024, 4)?, &format!("{p}.self.k_norm"))?,
                Some(positions),
                128,
            )?;
            (part(0, 8)?, k, part(1536, 4)?)
        } else {
            let (k, v) = op.project_kv(q, n, 128, 4, &format!("{p}.self"), Some(positions))?;
            (
                op.project_heads(q, n, 128, 8, &format!("{p}.self.q"))?,
                k,
                v,
            )
        };
        let mut write = |store: GgmlStaticTensor, projected| {
            if let Some(index) = rows {
                let rows =
                    g.reshape_2d(store.as_graph_tensor(), 512, MAX_POSITIONS * cache.lanes)?;
                let src = g.reshape_2d(g.cont(projected)?, 512, n)?;
                let updated = g.set_rows(rows, src, index)?;
                writes.push(updated);
                self_prefix(g, updated, total, cache.lanes, cache.element_bytes)
            } else {
                append_self_kv(
                    g,
                    store,
                    projected,
                    past,
                    n,
                    cache.element_bytes,
                    &mut writes,
                )
            }
        };
        let k = write(layer.self_key, k)?;
        let v = write(layer.self_value, v)?;
        x = g.add(
            x,
            op.attention(Attention {
                query: q,
                context: Context::AllProjected(k, v),
                nq: n,
                nk: total,
                width: 1024,
                kv_heads: 4,
                prefix: &format!("{p}.self"),
                positions: Some(positions),
                mask,
                encoder: false,
                lanes: cache.lanes,
            })?,
        )?;
        let q = op.norm(x, &format!("{p}.cross.norm"))?;
        x = g.add(
            x,
            op.attention(Attention {
                query: q,
                context: Context::Projected(
                    cross_frames(g, layer.cross_key, t, cache.lanes)?,
                    cross_frames(g, layer.cross_value, t, cache.lanes)?,
                ),
                nq: n,
                nk: t,
                width: 1024,
                kv_heads: 8,
                prefix: &format!("{p}.cross"),
                positions: None,
                mask: cross_mask,
                encoder: false,
                lanes: cache.lanes,
            })?,
        )?;
        let norm = op.norm(x, &format!("{p}.ffn.norm"))?;
        x = g.add(x, op.ffn(norm, &format!("{p}.ffn"), false)?)?;
    }
    let last = if cache.lanes == 1 {
        g.view_1d(x, 1024, (n - 1) * 1024 * 4)?
    } else {
        x
    };
    let logits = g.mul_mat(emb, op.norm(last, "dec.final_norm")?)?;
    for write in writes {
        g.add_kv_write_root(write)?;
    }
    Ok(logits)
}

fn decode_incremental(
    runner: &mut GgmlCpuGraphRunner,
    weights: &GgmlLoadedWeightContext,
    cache: &mut AttentionCache,
    tokens: &[i32],
    past: usize,
) -> Result<crate::ggml_runtime::GgmlComputeOutput<Vec<f32>>> {
    let step = prepare_incremental(runner, weights, cache, tokens, past)?;
    let logits = step.logits;
    step.builder()
        .compute_output_f32_with_evidence(logits, VOCAB_SIZE)
}

fn prepare_incremental<'a>(
    runner: &mut GgmlCpuGraphRunner,
    weights: &GgmlLoadedWeightContext,
    cache: &'a mut AttentionCache,
    tokens: &[i32],
    past: usize,
) -> Result<&'a mut Seq2SeqReusableDecodeGraph> {
    let lanes = cache.lanes;
    let span = (past + 1).next_multiple_of(32);
    if cache
        .step
        .as_ref()
        .is_none_or(|step| step.max_positions != span)
    {
        // Release the old graph before binding the next shape to this runner.
        cache.step = None;
        let mut session = runner.start_persistent_graph_session_with_node_capacity(2048)?;
        let g = session.builder();
        let ids = g.new_tensor_1d_i32(lanes, "cohere_v2_token_ids")?;
        let positions = g.new_tensor_1d_i32(lanes, "cohere_v2_positions")?;
        let rows = if lanes == 1 {
            positions
        } else {
            let rows = g.new_tensor_1d_i32(lanes, "cohere_v2_rows")?;
            g.set_input(rows)?;
            rows
        };
        let mask = g.new_tensor_2d_f32(span, 1, "cohere_v2_causal")?;
        for input in [ids, positions, mask] {
            g.set_input(input)?;
        }
        let logits = decoder_logits(
            g,
            weights,
            cache,
            ids,
            positions,
            Some(mask),
            lanes,
            span,
            Some(rows),
        )?;
        g.set_output(logits)?;
        g.prepare_outputs_for_upload(&[logits])?;
        cache.step = Some(Seq2SeqReusableDecodeGraph::new_with_borrowed_kv_arena(
            session, span, lanes, ids, rows, positions, mask, logits,
        ));
    }
    let step = cache.step.as_mut().expect("incremental graph prepared");
    let rows = step.row_index;
    let (ids, positions, mask) = (step.token_id, step.position, step.attention_mask);
    let g = step.builder();
    g.set_i32_slice(ids, tokens, "cohere_v2_token_ids")?;
    g.set_i32_slice(
        positions,
        &[past as i32; MAX_LANES][..lanes],
        "cohere_v2_positions",
    )?;
    if lanes > 1 {
        g.set_i32_slice(rows, &self_rows(past)[..lanes], "cohere_v2_rows")?;
    }
    let mut causal = vec![f32::NEG_INFINITY; span];
    causal[..=past].fill(0.0);
    g.set_f32_slice(mask, &causal, "cohere_v2_causal")?;
    Ok(step)
}

/// One input per independent slice. Host policies retain their own token
/// history, stop conditions and cancellation state.
pub(super) fn decode_batch(
    runner: &mut GgmlCpuGraphRunner,
    weights: &GgmlLoadedWeightContext,
    cache: &mut AttentionCache,
    tokens: &[i32],
) -> Result<BatchLogits> {
    if cache.positions >= MAX_POSITIONS
        || tokens.len() != cache.lanes
        || tokens.iter().any(|id| !(0..VOCAB_SIZE as i32).contains(id))
    {
        return Err(Error::UnsupportedInputs {
            reason: "invalid Cohere v2 decoder batch",
        });
    }
    let step = prepare_incremental(runner, weights, cache, tokens, cache.positions)?;
    let logits = step.logits;
    let output =
        step.builder()
            .compute_output_f32_rows_with_evidence(logits, VOCAB_SIZE, tokens.len())?;
    cache.positions += 1;
    Ok(output.into_parts())
}

/// Metal proposes subsequent inputs in the same submit. The host decode
/// policy remains authoritative, including ties, stopping, and cancellation.
/// A disagreement invalidates all later rows; the retry overwrites their KV
/// positions before they can enter the logical prefix.
fn decode_block(
    runner: &mut GgmlCpuGraphRunner,
    weights: &GgmlLoadedWeightContext,
    cache: &mut AttentionCache,
    token: i32,
    past: usize,
) -> Result<StepLogits> {
    if let Some((input, row)) = cache.pending.pop_front() {
        if input == token {
            return Ok(row);
        }
        cache.pending.clear();
    }
    let count = 4;
    if MAX_POSITIONS - past < count {
        cache.block = None;
        return Ok(decode_incremental(runner, weights, cache, &[token], past)?.into_parts());
    }
    let span = (past + count).next_multiple_of(32);
    if cache
        .block
        .as_ref()
        .is_none_or(|b| b.span != span || b.positions.len() != count)
    {
        cache.block = None;
        let mut session = runner.start_persistent_graph_session_with_node_capacity(2048 * count)?;
        let g = session.builder();
        let token = g.new_tensor_1d_i32(1, "cohere_v2_token_ids")?;
        g.set_input(token)?;
        let mut ids = token;
        let mut positions = Vec::with_capacity(count);
        let mut masks = Vec::with_capacity(count);
        let mut logits = None;
        let mut used_tokens = token;
        for i in 0..count {
            let pos = g.new_tensor_1d_i32(1, "cohere_v2_positions")?;
            let mask = g.new_tensor_2d_f32(span, 1, "cohere_v2_causal")?;
            g.set_input(pos)?;
            g.set_input(mask)?;
            if i > 0 {
                used_tokens = g.concat(used_tokens, ids, 0)?;
            }
            let row = decoder_logits(g, weights, cache, ids, pos, Some(mask), 1, span, Some(pos))?;
            if i + 1 < count {
                ids = g.greedy_proposal_index(row)?;
            }
            logits = Some(match logits {
                Some(previous) => g.concat(previous, row, 1)?,
                None => row,
            });
            positions.push(pos);
            masks.push(mask);
        }
        let logits = logits.expect("block within the generation limit");
        g.set_output(logits)?;
        g.set_output(used_tokens)?;
        g.prepare_outputs_for_upload(&[logits, used_tokens])?;
        cache.block = Some(BlockGraph {
            session,
            span,
            positions,
            masks,
            token,
            logits,
            used_tokens,
        });
    }
    let block = cache.block.as_mut().expect("greedy block prepared");
    let g = block.session.builder();
    g.set_i32_slice(block.token, &[token], "cohere_v2_token_ids")?;
    let mut mask = vec![f32::NEG_INFINITY; span];
    mask[..past].fill(0.);
    for i in 0..count {
        mask[past + i] = 0.;
        g.set_i32_slice(
            block.positions[i],
            &[(past + i) as i32],
            "cohere_v2_positions",
        )?;
        g.set_f32_slice(block.masks[i], &mask, "cohere_v2_causal")?;
    }
    let (rows, inputs) =
        g.compute_greedy_block(block.logits, block.used_tokens, VOCAB_SIZE, count)?;
    if inputs.first() != Some(&token)
        || inputs
            .iter()
            .any(|&id| !(0..VOCAB_SIZE as i32).contains(&id))
    {
        return Err(Error::UnsupportedInputs {
            reason: "greedy block produced an invalid decoder input",
        });
    }
    let (values, witnesses) = rows.into_parts();
    let mut witnesses = witnesses.unwrap_or_default().into_iter();
    for (row, id) in values.chunks_exact(VOCAB_SIZE).zip(inputs) {
        cache
            .pending
            .push_back((id, (row.to_vec(), witnesses.next())));
    }
    let (_, first) = cache
        .pending
        .pop_front()
        .expect("block includes the requested position");
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::GgmlCpuGraphConfig;

    #[test]
    fn batched_cross_attention_masks_only_the_missing_frames_in_each_lane() {
        let encoded = [vec![0.; 1024], vec![0.; 3072], vec![0.; 2048]];
        assert_eq!(cross_padding(&encoded[1..2], 3), None);
        let padding = cross_padding(&encoded, 3).unwrap();
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
        let mut g = runner.start_graph();
        let mask = g.new_tensor_4d_f32(3, 1, 1, 3, "mask").unwrap();
        let scores = g.new_tensor_4d_f32(3, 1, 8, 3, "scores").unwrap();
        g.set_input(mask).unwrap();
        g.set_input(scores).unwrap();
        let probs = g.soft_max(g.add(scores, mask).unwrap()).unwrap();
        g.set_output(probs).unwrap();
        g.prepare_one_shot_outputs_for_upload(&[probs]).unwrap();
        g.set_f32_slice(mask, &padding, "mask").unwrap();
        g.set_f32_slice(scores, &[0.0; 72], "scores").unwrap();
        let rows = g.compute_output_f32(probs, 72).unwrap();
        for (lane, length) in rows.chunks_exact(24).zip([1, 3, 2]) {
            for head in lane.chunks_exact(3) {
                assert!(
                    head[..length]
                        .iter()
                        .all(|p| (*p - 1. / length as f32).abs() < 1e-5)
                );
                assert!(head[length..].iter().all(|p| *p == 0.0));
            }
        }
    }

    #[test]
    fn batched_self_attention_never_reads_or_overwrites_a_neighboring_lane() {
        for bytes in [size_of::<u16>(), size_of::<f32>()] {
            check_history(bytes);
        }
    }

    fn check_history(bytes: usize) {
        const WIDTH: usize = 512;
        const N: usize = MAX_LANES;
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
        let mut arena = runner.start_state_tensor_arena(32 * 1024).unwrap();
        let half = bytes == size_of::<u16>();
        let store = if half {
            arena.new_tensor_3d_f16(128, 4, MAX_POSITIONS * N, "history")
        } else {
            arena.new_tensor_3d_f32(128, 4, MAX_POSITIONS * N, "history")
        }
        .unwrap();
        arena.allocate_backend_buffer().unwrap();
        arena
            .set_bytes_slice(
                store,
                &vec![0; bytes * WIDTH * MAX_POSITIONS * N],
                "history",
            )
            .unwrap();
        let mut expected = vec![0.; WIDTH * MAX_POSITIONS * N];
        for (attempt, past) in [0, 31, 32, MAX_POSITIONS - 1].into_iter().enumerate() {
            let mut g = runner.start_graph();
            let rows = g
                .reshape_2d(store.as_graph_tensor(), WIDTH, MAX_POSITIONS * N)
                .unwrap();
            let index = g.new_tensor_1d_i32(N, "index").unwrap();
            let projected = g.new_tensor_2d_f32(WIDTH, N, "projected").unwrap();
            g.set_input(index).unwrap();
            g.set_input(projected).unwrap();
            let updated = g.set_rows(rows, projected, index).unwrap();
            g.add_kv_write_root(updated).unwrap();
            let live = past + 1;
            let readback = g
                .cont(self_prefix(&g, updated, live, N, bytes).unwrap())
                .unwrap();
            let readback = if half {
                g.cast(readback, crate::ggml_runtime::GGML_TYPE_F32)
                    .unwrap()
            } else {
                readback
            };
            g.set_output(readback).unwrap();
            g.prepare_one_shot_outputs_for_upload(&[readback]).unwrap();
            let mut inputs = [0.; WIDTH * N];
            for (lane, row) in inputs.chunks_exact_mut(WIDTH).enumerate() {
                // Distinct lane/position values exactly representable in either layout.
                row.fill((1 + attempt * N + lane) as f32);
                let start = (lane * MAX_POSITIONS + past) * WIDTH;
                expected[start..start + WIDTH].copy_from_slice(row);
            }
            g.set_i32_slice(index, &self_rows(past), "index").unwrap();
            g.set_f32_slice(projected, &inputs, "projected").unwrap();
            let data = g.compute_output_f32(readback, WIDTH * live * N).unwrap();
            for (actual, reference) in data
                .chunks_exact(WIDTH * live)
                .zip(expected.chunks_exact(WIDTH * MAX_POSITIONS))
            {
                assert!(
                    actual == &reference[..WIDTH * live],
                    "lane contaminated at {past}"
                );
            }
        }
    }

    #[test]
    fn kv_append_preserves_the_prefix_at_the_last_generated_position() {
        const WIDTH: usize = 128 * 4;
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
        let mut arena = runner.start_state_tensor_arena(32 * 1024).unwrap();
        let store = arena
            .new_tensor_3d_f32(128, 4, MAX_POSITIONS, "self_k")
            .unwrap();
        arena.allocate_backend_buffer().unwrap();
        for (past, count, value) in [(0, MAX_POSITIONS - 1, 1.0), (MAX_POSITIONS - 1, 1, 2.0)] {
            let mut graph = runner.start_graph();
            let input = graph.new_tensor_3d_f32(128, 4, count, "projected").unwrap();
            graph.set_input(input).unwrap();
            let mut writes = Vec::new();
            let live = append_self_kv(
                &graph,
                store,
                input,
                past,
                count,
                size_of::<f32>(),
                &mut writes,
            )
            .unwrap();
            for write in writes {
                graph.add_kv_write_root(write).unwrap();
            }
            let readback = graph.scale(live, 1.0).unwrap();
            graph.set_output(readback).unwrap();
            graph
                .prepare_one_shot_outputs_for_upload(&[readback])
                .unwrap();
            graph
                .set_f32_slice(input, &vec![value; WIDTH * count], "projected")
                .unwrap();
            let values = graph
                .compute_output_f32(readback, WIDTH * (past + count))
                .unwrap();
            assert!(values[..past * WIDTH].iter().all(|v| *v == 1.0));
            assert!(values[past * WIDTH..].iter().all(|v| *v == value));
        }
    }
}
