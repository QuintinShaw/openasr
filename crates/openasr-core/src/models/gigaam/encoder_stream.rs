//! Per-call ready-batch 19-layer encoder graph. Runtime/cache ownership is not wired here.
use super::attention_stream::{AttentionCache, ChunkGeometry, streaming_attention};
use super::convolution_stream::{ConvolutionCache, streaming_convolution};
use super::stack::{EncoderStack, LayerShape, LayerWeights};
use super::stream_limit::StreamBatchLimit;
use super::zapformer_graph::encoder_matmul;
use super::zapformer_graph::{
    feed_forward, layer_residual, output_norm, rms_norm, stack_downsample,
};
use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuTensor as Tensor,
};

#[derive(Clone, Copy)]
pub(crate) struct LayerCache<'a> {
    pub attention: Option<AttentionCache<'a>>,
    pub convolution: Option<ConvolutionCache<'a>>,
}
#[derive(Clone, Copy)]
pub(crate) struct ChunkMask<'a> {
    pub attention: Tensor<'a>,
    pub context: Tensor<'a>,
    pub future: [Tensor<'a>; 2],
}
pub(crate) struct EncoderChunk<'a> {
    pub output: Tensor<'a>,
    pub layers: crate::models::system_memory_owner::SystemMemoryOwner<Vec<LayerCache<'a>>>,
    pub valid_frames: usize,
    #[cfg(test)]
    pub layer_outputs: Vec<Tensor<'a>>,
}
fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::UnsupportedInputs {
        reason: "gigaam streaming encoder dimension overflow",
    })
}

fn layer<'a>(
    graph: &Graph<'a>,
    input: Tensor<'a>,
    one: Tensor<'a>,
    weights: LayerWeights<'a>,
    shape: LayerShape,
    cache: LayerCache<'a>,
    geometry: ChunkGeometry,
    mask: ChunkMask<'a>,
) -> Result<(Tensor<'a>, LayerCache<'a>), Error> {
    let a = shape.attention;
    if (shape.kernel == 0) != weights.convolution.is_none()
        || weights.convolution.is_some() != weights.ff2.is_some()
        || weights.convolution.is_some() != cache.convolution.is_some()
    {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming layer convolution cache does not match topology",
        });
    }
    let ff = feed_forward(
        graph,
        input,
        one,
        weights.ff1,
        shape.activation,
        a.channels,
        shape.hidden,
        a.frames,
    )?;
    let x = graph.add(input, ff)?;
    let attn = streaming_attention(
        graph,
        input,
        x,
        cache.attention,
        weights.attention,
        a,
        geometry,
        mask.attention,
    )?;
    let mut x = graph.add(x, attn.output)?;
    let next_conv = if let (Some(w), Some(cache), Some(ff2)) =
        (weights.convolution, cache.convolution, weights.ff2)
    {
        if shape.kernel != 5 {
            return Err(Error::UnsupportedInputs {
                reason: "gigaam streaming convolution expects checkpoint kernel 5",
            });
        }
        let conv = streaming_convolution(
            graph,
            x,
            one,
            w,
            a.channels,
            geometry,
            cache,
            mask.context,
            mask.future,
            shape.activation,
        )?;
        x = graph.add(x, conv.output)?;
        let ff = feed_forward(
            graph,
            x,
            one,
            ff2,
            shape.activation,
            a.channels,
            shape.hidden,
            a.frames,
        )?;
        x = graph.add(x, ff)?;
        Some(conv.next)
    } else {
        None
    };
    let x = layer_residual(graph, input, x, a.channels, a.frames)?;
    Ok((
        rms_norm(graph, x, weights.norm, a.channels, a.frames)?,
        LayerCache {
            attention: Some(attn.next),
            convolution: next_conv,
        },
    ))
}

/// Build one upstream ready batch after the cached frontend. `position`
/// is on the 40 ms grid; only a final batch may have a shorter valid prefix.
/// Each mask must be generated from the corresponding ChunkGeometry. The
/// caller owns graph allocations and must atomically commit all returned caches.
pub(super) fn streaming_encoder_chunk<'a>(
    graph: &Graph<'a>,
    input: Tensor<'a>,
    one: Tensor<'a>,
    chunk: usize,
    batch: usize,
    limit: StreamBatchLimit,
    valid: usize,
    position: usize,
    stacks: [&EncoderStack<'a>; 3],
    cache: &[LayerCache<'a>],
    masks: [ChunkMask<'a>; 3],
    output_scale: f32,
    output_eps: f32,
) -> Result<EncoderChunk<'a>, Error> {
    if !matches!(chunk, 4 | 8 | 16)
        || batch == 0
        || !batch.is_multiple_of(chunk)
        || valid == 0
        || valid > batch
        || !position.is_multiple_of(chunk)
    {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming encoder invalid chunk geometry",
        });
    }
    if limit.chunk() != chunk || batch > limit.encoder_frames() {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming request batch limit exceeded",
        });
    }
    position
        .checked_add(batch)
        .ok_or(Error::UnsupportedInputs {
            reason: "gigaam streaming position overflow",
        })?;
    for (index, stack) in stacks.iter().enumerate() {
        let (count, channels, hidden, heads, kernel) = match index {
            0 | 2 => (4, 768, 3072, 12, 5),
            1 => (11, 1024, 4096, 16, 0),
            _ => {
                return Err(Error::UnsupportedInputs {
                    reason: "gigaam streaming stack index out of range",
                });
            }
        };
        if stack.layers.len() != count
            || stack.shape.attention.channels != channels
            || stack.shape.hidden != hidden
            || stack.shape.attention.heads != heads
            || stack.shape.attention.query_dim != 32
            || stack.shape.attention.value_dim != 32
            || stack.shape.kernel != kernel
            || !matches!(
                stack.shape.activation,
                super::zapformer_graph::Activation::Silu
            )
        {
            return Err(Error::UnsupportedInputs {
                reason: "gigaam streaming encoder stack topology mismatch",
            });
        }
    }
    let total = stacks
        .iter()
        .try_fold(0_usize, |n, s| n.checked_add(s.layers.len()))
        .ok_or(Error::UnsupportedInputs {
            reason: "gigaam streaming layer count overflow",
        })?;
    if total != cache.len() {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming layer cache count mismatch",
        });
    }
    #[cfg(test)]
    let mut layer_outputs = Vec::new();
    let mut next =
        super::graph_host::admit_graph_host_vec("gigaam.graph.next-cache-handles", total).map_err(
            |reason| Error::MemoryAdmission {
                operation: "gigaam-next-cache-handles",
                reason,
            },
        )?;
    let mut x = graph.reshape_2d(input, 768, batch)?;
    let mut index = 0;
    for (stack_index, stack) in stacks.into_iter().enumerate() {
        let ds = if stack_index == 1 { 2 } else { 1 };
        let stack_frames = batch / ds;
        let stack_valid = valid.div_ceil(ds);
        let past = (position / ds).min(32 / ds);
        if ds == 2 && valid < batch {
            let valid_input = graph.cont(graph.view_2d(x, 768, valid, mul(768, 4)?, 0)?)?;
            let time = graph.cont(graph.transpose(valid_input)?)?;
            let time = graph.pad_first_axis_f32(
                time,
                i32::try_from(batch - valid).map_err(|_| Error::UnsupportedInputs {
                    reason: "gigaam streaming encoder pad overflow",
                })?,
            )?;
            x = graph.cont(graph.transpose(time)?)?;
        }
        let input_dim = mul(768, ds)?;
        let packed = stack_downsample(graph, x, 768, batch, ds)?;
        let mut shape = stack.shape;
        shape.attention.frames = stack_frames;
        shape.attention.valid_frames = stack_valid;
        let scales = graph.reshape_1d(
            stack.residual_scales,
            stack
                .layers
                .len()
                .checked_add(1)
                .ok_or(Error::UnsupportedInputs {
                    reason: "gigaam streaming layer count overflow",
                })?,
        )?;
        let input_scale = graph.reshape_1d(stack.input_scale, 1)?;
        let projected = encoder_matmul(graph, stack.projection, packed)?;
        let projected = graph.reshape_2d(projected, shape.attention.channels, stack_frames)?;
        let weight_scale = (input_dim as f32).sqrt().recip() / 0.3;
        let projected = graph.scale(projected, weight_scale)?;
        let mut bypass = graph.mul(projected, graph.view_1d(scales, 1, 0)?)?;
        let mut y = graph.mul(projected, input_scale)?;
        let geometry = ChunkGeometry {
            position,
            chunk,
            batch,
            limit,
            downsample: ds,
            past,
            valid: stack_valid,
        };
        for (j, weights) in stack.layers.iter().enumerate() {
            let (out, new_cache) = layer(
                graph,
                y,
                one,
                *weights,
                shape,
                cache[index],
                geometry,
                masks[stack_index],
            )?;
            y = out;
            #[cfg(test)]
            layer_outputs.push(out);
            super::graph_host::push_admitted(&mut next, new_cache, total).map_err(|reason| {
                Error::MemoryAdmission {
                    operation: "gigaam-next-cache-handles",
                    reason,
                }
            })?;
            index += 1;
            let offset = mul(
                j.checked_add(1).ok_or(Error::UnsupportedInputs {
                    reason: "gigaam streaming layer index overflow",
                })?,
                4,
            )?;
            bypass = graph.add(bypass, graph.mul(y, graph.view_1d(scales, 1, offset)?)?)?;
        }
        let transpose = graph.cont(graph.transpose(stack.projection)?)?;
        let reverse = encoder_matmul(graph, transpose, bypass)?;
        let reverse = graph.reshape_2d(reverse, input_dim, stack_frames)?;
        x = graph.add(packed, graph.scale(reverse, weight_scale)?)?;
        x = graph.reshape_2d(x, 768, batch)?;
    }
    let x = output_norm(graph, x, 768, batch, output_scale, output_eps)?;
    let x = graph.cont(graph.view_2d(x, 768, valid, mul(768, 4)?, 0)?)?;
    Ok(EncoderChunk {
        output: x,
        layers: next,
        valid_frames: valid,
        #[cfg(test)]
        layer_outputs,
    })
}
