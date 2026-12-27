//! Borrow static encoder weights as the graph's typed parameter structures.
use super::attention::{AttentionShape, AttentionWeights};
use super::encoder_weights::EncoderWeights;
use super::frontend_graph::{Conv2d, FrontendWeights};
use super::stack::{ConvolutionWeights, EncoderStack, LayerShape, LayerWeights};
use super::tensor_names::TensorName;
use super::zapformer_graph::{Activation, FeedForwardWeights};
use crate::ggml_runtime::{GgmlCpuGraphBuilder, GgmlCpuTensor};
use std::fmt;

pub(super) struct BoundStack<'a> {
    projection: GgmlCpuTensor<'a>,
    input_scale: GgmlCpuTensor<'a>,
    residual_scales: GgmlCpuTensor<'a>,
    layers: crate::models::system_memory_owner::SystemMemoryOwner<Vec<LayerWeights<'a>>>,
    shape: LayerShape,
}
impl<'a> BoundStack<'a> {
    pub(super) fn view(&'a self) -> EncoderStack<'a> {
        EncoderStack {
            projection: self.projection,
            input_scale: self.input_scale,
            residual_scales: self.residual_scales,
            layers: &self.layers,
            shape: self.shape,
        }
    }
}

impl EncoderWeights {
    fn formatted_tensor(&self, args: fmt::Arguments<'_>) -> Result<GgmlCpuTensor<'_>, String> {
        let name = TensorName::new(args)?;
        self.tensor(name.as_str()?)
    }

    pub(super) fn frontend(&self) -> Result<FrontendWeights<'_>, String> {
        let t = |suffix: &str| {
            self.formatted_tensor(format_args!("model.encoder.encoder_embed.{suffix}"))
        };
        let conv = |name: &str| -> Result<Conv2d<'_>, String> {
            Ok(Conv2d {
                weight: self
                    .formatted_tensor(format_args!("model.encoder.encoder_embed.{name}.weight"))?,
                bias: self
                    .formatted_tensor(format_args!("model.encoder.encoder_embed.{name}.bias"))?,
            })
        };
        Ok(FrontendWeights {
            conv1: conv("conv1")?,
            conv2: conv("conv2")?,
            conv3: conv("conv3")?,
            depthwise: conv("convnext.depthwise_conv")?,
            pointwise1: conv("convnext.pointwise_conv1")?,
            pointwise2: conv("convnext.pointwise_conv2")?,
            out_weight: t("out.weight")?,
            out_bias: t("out.bias")?,
        })
    }

    /// Both outer stacks run at full rate and share the same RoPE views.
    pub(super) fn stacks<'a>(
        &'a self,
        graph: &GgmlCpuGraphBuilder<'a>,
        counts: [usize; 3],
    ) -> Result<[BoundStack<'a>; 3], String> {
        if counts[0] != counts[2] || counts.iter().any(|&n| !(1..=10_000).contains(&n)) {
            return Err("invalid GigaAM RoPE extents".into());
        }
        let table = |name: &str, count: usize| {
            graph
                .view_1d(
                    self.tensor(name)?,
                    count.checked_mul(16).ok_or("RoPE size overflow")?,
                    0,
                )
                .map_err(|e| e.to_string())
        };
        const COS: &str = "model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.cos";
        const SIN: &str = "model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.sin";
        let cos = table(COS, counts[0])?;
        let sin = table(SIN, counts[0])?;
        Ok([
            self.stack(0, cos, sin)?,
            self.stack(1, table(COS, counts[1])?, table(SIN, counts[1])?)?,
            self.stack(2, cos, sin)?,
        ])
    }

    fn stack<'a>(
        &'a self,
        index: usize,
        cos: GgmlCpuTensor<'a>,
        sin: GgmlCpuTensor<'a>,
    ) -> Result<BoundStack<'a>, String> {
        let (channels, heads, count, kernel) = match index {
            0 | 2 => (768, 12, 4, 5),
            1 => (1024, 16, 11, 0),
            _ => return Err("invalid GigaAM stack index".into()),
        };
        let t = |name: &str| {
            self.formatted_tensor(format_args!(
                "model.encoder.encoder.encoders.{index}.{name}"
            ))
        };
        let mut layers =
            super::graph_host::admit_graph_host_vec("gigaam.graph.layer-bindings", count)?;
        for i in 0..count {
            let l = |name: &str| {
                self.formatted_tensor(format_args!(
                    "model.encoder.encoder.encoders.{index}.layers.{i}.{name}"
                ))
            };
            let ff = |name: &str| -> Result<FeedForwardWeights<'a>, String> {
                let f = |suffix: &str| {
                    self.formatted_tensor(format_args!(
                        "model.encoder.encoder.encoders.{index}.layers.{i}.{name}.{suffix}"
                    ))
                };
                Ok(FeedForwardWeights {
                    in_weight: f("in_proj.weight")?,
                    in_bias: f("in_proj.bias")?,
                    out_weight: f("out_proj.weight")?,
                    out_bias: f("out_proj.bias")?,
                })
            };
            let attention = AttentionWeights {
                norm: l("self_attn.in_norm.weight")?,
                qk_weight: l("self_attn.qk_in_proj.weight")?,
                qk_bias: l("self_attn.qk_in_proj.bias")?,
                vg_weight: l("self_attn.vg_in_proj.weight")?,
                vg_bias: l("self_attn.vg_in_proj.bias")?,
                out_weight: l("self_attn.out_proj.weight")?,
                out_bias: l("self_attn.out_proj.bias")?,
                cos,
                sin,
            };
            let convolution = if kernel == 0 {
                None
            } else {
                Some(ConvolutionWeights {
                    in_weight: l("conv_module.in_proj.weight")?,
                    in_bias: l("conv_module.in_proj.bias")?,
                    depthwise_weight: l("conv_module.depthwise_conv.weight")?,
                    depthwise_bias: l("conv_module.depthwise_conv.bias")?,
                    mean_weight: l("conv_module.weighted_mean.weights")?,
                    out_weight: l("conv_module.out_proj.weight")?,
                    out_bias: l("conv_module.out_proj.bias")?,
                })
            };
            super::graph_host::push_admitted(
                &mut layers,
                LayerWeights {
                    ff1: ff("feed_forward1")?,
                    attention,
                    convolution,
                    ff2: if kernel == 0 {
                        None
                    } else {
                        Some(ff("feed_forward2")?)
                    },
                    norm: l("norm.weight")?,
                },
                count,
            )?;
        }
        Ok(BoundStack {
            projection: t("proj.weight")?,
            input_scale: t("input_scale")?,
            residual_scales: t("residual_scales")?,
            layers,
            shape: LayerShape {
                attention: AttentionShape {
                    channels,
                    frames: 1,
                    valid_frames: 1,
                    heads,
                    query_dim: 32,
                    value_dim: 32,
                },
                hidden: channels * 4,
                activation: Activation::Silu,
                kernel,
            },
        })
    }
}
