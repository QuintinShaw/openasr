//! Native ready-batch frontend and encoder composition; no runtime integration.
use super::encoder_stream::{ChunkMask, EncoderChunk, LayerCache, streaming_encoder_chunk};
use super::frontend_graph::FrontendWeights;
use super::frontend_stream::{FrontendCache, streaming_frontend};
use super::stack::EncoderStack;
use super::stream_limit::StreamBatchLimit;
use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuTensor as Tensor,
};

pub(crate) struct StreamingGraphOutput<'a> {
    #[cfg(test)]
    pub embeddings: Tensor<'a>,
    pub frontend: FrontendCache<'a>,
    pub encoder: EncoderChunk<'a>,
}

/// Inputs are one padded ready batch of frame-major 64-bin log-mel rows.
/// The caller must derive masks from the position and atomically commit all
/// returned caches only after successful graph execution; a partial block ends
/// the stream. This component does not implement PCM feature extraction.
pub(crate) fn streaming_graph<'a>(
    graph: &Graph<'a>,
    features: Tensor<'a>,
    one: Tensor<'a>,
    chunk: usize,
    batch: usize,
    limit: StreamBatchLimit,
    valid_input: usize,
    position: usize,
    frontend_weights: FrontendWeights<'a>,
    frontend_cache: FrontendCache<'a>,
    stacks: [&EncoderStack<'a>; 3],
    layer_cache: &[LayerCache<'a>],
    masks: [ChunkMask<'a>; 3],
    output_scale: f32,
    output_eps: f32,
) -> Result<StreamingGraphOutput<'a>, Error> {
    if !matches!(chunk, 4 | 8 | 16)
        || batch == 0
        || !batch.is_multiple_of(chunk)
        || limit.chunk() != chunk
    {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming graph requires 4, 8, or 16 encoder frames",
        });
    }
    if batch > limit.encoder_frames() {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming request batch limit exceeded",
        });
    }
    if !position.is_multiple_of(chunk)
        || position.checked_add(batch).is_none()
        || position
            .min(32)
            .checked_add(batch)
            .is_none_or(|history| history > 10_000)
    {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming position or RoPE history exceeds bounds",
        });
    }
    let input_frames = batch.checked_mul(4).ok_or(Error::UnsupportedInputs {
        reason: "gigaam streaming feature count overflow",
    })?;
    if valid_input == 0 || valid_input > input_frames || input_frames - valid_input >= chunk * 4 {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming final padding exceeds one chunk",
        });
    }
    let front = streaming_frontend(
        graph,
        features,
        frontend_weights,
        frontend_cache,
        input_frames,
        valid_input,
    )?;
    let encoder = streaming_encoder_chunk(
        graph,
        front.embeddings,
        one,
        chunk,
        batch,
        limit,
        front.valid_frames,
        position,
        stacks,
        layer_cache,
        masks,
        output_scale,
        output_eps,
    )?;
    Ok(StreamingGraphOutput {
        #[cfg(test)]
        embeddings: front.embeddings,
        frontend: front.next,
        encoder,
    })
}

#[cfg(test)]
mod tests {
    use super::super::attention::AttentionShape;
    use super::super::encoder_stream::ChunkMask;
    use super::super::frontend_graph::Conv2d;
    use super::super::stack::LayerShape;
    use super::super::zapformer_graph::Activation;
    use super::*;
    use crate::capacity::topology::InvocationEnvelope;
    use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
    use std::num::NonZeroU32;
    #[test]
    fn rejects_request_and_rope_limits_before_frontend_graph() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let graph = runner.start_graph();
        let t = graph.new_tensor_1d_f32(1, "x").unwrap();
        let c = Conv2d { weight: t, bias: t };
        let front = FrontendWeights {
            conv1: c,
            conv2: c,
            conv3: c,
            depthwise: c,
            pointwise1: c,
            pointwise2: c,
            out_weight: t,
            out_bias: t,
        };
        let cache = FrontendCache {
            conv1: t,
            conv2: t,
            conv3: t,
            convnext: t,
        };
        let mask = ChunkMask {
            attention: t,
            context: t,
            future: [t, t],
        };
        let shape = LayerShape {
            attention: AttentionShape {
                channels: 768,
                frames: 4,
                valid_frames: 4,
                heads: 12,
                query_dim: 32,
                value_dim: 32,
            },
            hidden: 3072,
            kernel: 5,
            activation: Activation::Silu,
        };
        let stack = EncoderStack {
            projection: t,
            input_scale: t,
            residual_scales: t,
            layers: &[],
            shape,
        };
        let envelope = InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), 16 * 160).unwrap();
        let limit = StreamBatchLimit::from_invocation(4, envelope).unwrap();
        let err = streaming_graph(
            &graph,
            t,
            t,
            4,
            8,
            limit,
            32,
            0,
            front,
            cache,
            [&stack, &stack, &stack],
            &[],
            [mask; 3],
            0.2,
            0.1,
        )
        .err()
        .unwrap();
        assert!(matches!(
            err,
            Error::UnsupportedInputs {
                reason: "gigaam streaming request batch limit exceeded"
            }
        ));
        let envelope = InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), 32 * 160).unwrap();
        let limit = StreamBatchLimit::from_invocation(4, envelope).unwrap();
        let err = streaming_graph(
            &graph,
            t,
            t,
            4,
            8,
            limit,
            1,
            0,
            front,
            cache,
            [&stack, &stack, &stack],
            &[],
            [mask; 3],
            0.2,
            0.1,
        )
        .err()
        .unwrap();
        assert!(matches!(
            err,
            Error::UnsupportedInputs {
                reason: "gigaam streaming final padding exceeds one chunk"
            }
        ));
        let envelope =
            InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), 40_000 * 160).unwrap();
        let limit = StreamBatchLimit::from_invocation(4, envelope).unwrap();
        let err = streaming_graph(
            &graph,
            t,
            t,
            4,
            10_000,
            limit,
            40_000,
            4,
            front,
            cache,
            [&stack, &stack, &stack],
            &[],
            [mask; 3],
            0.2,
            0.1,
        )
        .err()
        .unwrap();
        assert!(matches!(
            err,
            Error::UnsupportedInputs {
                reason: "gigaam streaming position or RoPE history exceeds bounds"
            }
        ));
    }
}
