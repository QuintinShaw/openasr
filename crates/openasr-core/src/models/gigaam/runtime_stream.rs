//! Actor-local acoustic graph and consuming PCM-to-dual-head transitions.
use super::decode::DualHeads;
use super::frame_execution::StreamHeads;
use super::frontend::{GigaamFrontend, PcmTail, admitted_frontend};
use super::publication::Emissions;
use super::stream_packet::{FeaturePacketizer, PacketError};
use crate::models::system_memory_owner::SystemMemoryOwner;

use super::attention_stream::{AttentionCache, ChunkGeometry};
use super::convolution_stream::ConvolutionCache;
use super::encoder_stream::{ChunkMask, LayerCache};
use super::frontend_stream::FrontendCache;
use super::graph_host::{admit_graph_host_copy, admit_graph_host_vec, push_admitted};
use super::runtime_owner::RuntimeOwner;
use super::stream_limit::StreamBatchLimit;
use super::stream_state::{LayerHostCache, NextStreamCaches, StreamState};
use super::streaming_graph::streaming_graph;

impl RuntimeOwner {
    /// Commit caches only after the complete graph and cancellation fence have
    /// succeeded. The caller retains the actor checkout for the whole session,
    /// admits session/graph allocations separately, and discards state on error.
    pub(super) fn encode_stream_batch(
        &mut self,
        state: &mut StreamState,
        limit: StreamBatchLimit,
        features: &[f32],
        valid_input: usize,
        final_block: bool,
    ) -> Result<crate::models::system_memory_owner::SystemMemoryOwner<Vec<f32>>, String> {
        if crate::models::native_execution_services::current_native_execution_memory_broker()
            .is_none()
        {
            return Err("GigaAM streaming requires an injected broker".into());
        }
        let chunk = limit.chunk();
        if state.finished() || state.chunk() != chunk || !features.len().is_multiple_of(64) {
            return Err("invalid GigaAM streaming state or features".into());
        }
        let batch_input = features.len() / 64;
        let block = chunk.checked_mul(4).ok_or("stream chunk overflow")?;
        if batch_input == 0
            || batch_input > limit.feature_frames()
            || !batch_input.is_multiple_of(block)
            || valid_input == 0
            || valid_input > batch_input
            || batch_input - valid_input >= block
            || (!final_block && valid_input != batch_input)
            || features.iter().any(|v| !v.is_finite())
        {
            return Err("invalid GigaAM streaming input envelope".into());
        }
        let batch = batch_input / 4;
        let position = state.position();
        if !position.is_multiple_of(chunk)
            || position.checked_add(batch).is_none()
            || position
                .min(32)
                .checked_add(batch)
                .is_none_or(|n| n > 10_000)
        {
            return Err("GigaAM streaming position or RoPE limit exceeded".into());
        }
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM encode canceled".into());
        }
        let valid = valid_input.div_ceil(4);
        let geometries = std::array::from_fn(|i| {
            let downsample = if i == 1 { 2 } else { 1 };
            ChunkGeometry {
                position,
                chunk,
                batch,
                limit,
                downsample,
                past: (position / downsample).min(32 / downsample),
                valid: valid.div_ceil(downsample),
            }
        });
        // The mask owner outlives graph upload and compute. Native GGML graph
        // buffers have separate backend-owned broker reservations.
        let admitted_masks = super::stream_masks::admit_stream_masks(geometries)?;
        let (encoder, mut graph) = self.encoder_graph()?;
        // 6 frontend inputs plus 2 attention caches per 19 layers and
        // 2 convolution caches per 8 outer layers.
        const MAX_INPUTS: usize = 6 + 19 * 2 + 8 * 2;
        const MAX_OUTPUTS: usize = 1 + 4 + 19 * 2 + 8 * 2;
        let mut uploads = admit_graph_host_vec("gigaam.graph.upload-descriptors", MAX_INPUTS)?;
        let mut input = |values: &[f32]| -> Result<_, String> {
            let values = admit_graph_host_copy(values)?;
            let t = graph
                .new_tensor_1d_f32(values.len(), "GigaAM stream input")
                .map_err(|e| e.to_string())?;
            graph.set_input(t).map_err(|e| e.to_string())?;
            push_admitted(&mut uploads, (t, values), MAX_INPUTS)?;
            Ok(t)
        };
        let feature_tensor = input(features)?;
        let one = input(&[1.])?;
        let front = state.frontend();
        let front_cache = FrontendCache {
            conv1: input(&front[0])?,
            conv2: input(&front[1])?,
            conv3: input(&front[2])?,
            convnext: input(&front[3])?,
        };
        let mut cache = admit_graph_host_vec("gigaam.graph.cache-descriptors", 19)?;
        for layer in state.layers() {
            let attention = match (&layer.query, &layer.value) {
                (Some(q), Some(v)) => Some(AttentionCache {
                    query: input(q)?,
                    value: input(v)?,
                }),
                (None, None) => None,
                _ => return Err("invalid GigaAM attention cache".into()),
            };
            let convolution = match (&layer.mean, &layer.convolution) {
                (mean, Some(conv)) => Some(ConvolutionCache {
                    mean: mean.as_ref().map(|v| input(v)).transpose()?,
                    convolution: input(conv)?,
                }),
                (None, None) => None,
                _ => return Err("invalid GigaAM convolution cache".into()),
            };
            push_admitted(
                &mut cache,
                LayerCache {
                    attention,
                    convolution,
                },
                19,
            )?;
        }
        drop(input);
        let mut mask_uploads = admit_graph_host_vec("gigaam.graph.mask-upload-descriptors", 12)?;
        let mut masks = admit_graph_host_vec("gigaam.graph.mask-descriptors", 3)?;
        let mut rope_counts = [0_usize; 3];
        for (index, (geometry, host)) in geometries.iter().zip(&admitted_masks.stacks).enumerate() {
            let mut mask_tensor = |slot: usize, values: &Vec<f32>| -> Result<_, String> {
                let tensor = graph
                    .new_tensor_1d_f32(values.len(), "GigaAM stream mask")
                    .map_err(|e| e.to_string())?;
                graph.set_input(tensor).map_err(|e| e.to_string())?;
                push_admitted(&mut mask_uploads, (tensor, index, slot), 12)?;
                Ok(tensor)
            };
            let mask = ChunkMask {
                attention: mask_tensor(0, &host.attention)?,
                context: mask_tensor(1, &host.context)?,
                future: [
                    mask_tensor(2, &host.future[0])?,
                    mask_tensor(3, &host.future[1])?,
                ],
            };
            push_admitted(&mut masks, mask, 3)?;
            rope_counts[index] = geometry.past + batch / geometry.downsample;
        }
        let [s0, s1, s2] = encoder.stacks(&graph, rope_counts)?;
        let a = s0.view();
        let b = s1.view();
        let c = s2.view();
        let result = streaming_graph(
            &graph,
            feature_tensor,
            one,
            chunk,
            batch,
            limit,
            valid_input,
            position,
            encoder.frontend()?,
            front_cache,
            [&a, &b, &c],
            &cache,
            [masks[0], masks[1], masks[2]],
            encoder.output_scale,
            encoder.output_eps,
        )
        .map_err(|e| e.to_string())?;
        if result.encoder.valid_frames != valid || result.encoder.layers.len() != 19 {
            return Err("invalid GigaAM stream output shape".into());
        }
        let mut outputs = admit_graph_host_vec("gigaam.graph.output-descriptors", MAX_OUTPUTS)?;
        push_admitted(
            &mut outputs,
            (
                result.encoder.output,
                valid.checked_mul(768).ok_or("output overflow")?,
            ),
            MAX_OUTPUTS,
        )?;
        for (tensor, old) in [
            result.frontend.conv1,
            result.frontend.conv2,
            result.frontend.conv3,
            result.frontend.convnext,
        ]
        .into_iter()
        .zip(front)
        {
            push_admitted(&mut outputs, (tensor, old.len()), MAX_OUTPUTS)?;
        }
        for (i, layer) in result.encoder.layers.iter().enumerate() {
            let ds = if (4..15).contains(&i) { 2 } else { 1 };
            let dim = if ds == 2 { 1024 } else { 768 };
            let keep = ((position / ds).min(32 / ds) + batch / ds).min(32 / ds);
            let n = keep.checked_mul(dim).ok_or("cache overflow")?;
            let attention = layer.attention.ok_or("missing next attention cache")?;
            push_admitted(&mut outputs, (attention.query, n), MAX_OUTPUTS)?;
            push_admitted(&mut outputs, (attention.value, n), MAX_OUTPUTS)?;
            if ds == 1 {
                let conv = layer.convolution.ok_or("missing next convolution cache")?;
                push_admitted(
                    &mut outputs,
                    (conv.mean.ok_or("missing next mean cache")?, n),
                    MAX_OUTPUTS,
                )?;
                push_admitted(&mut outputs, (conv.convolution, dim * 2), MAX_OUTPUTS)?;
            } else if layer.convolution.is_some() {
                return Err("unexpected convolution cache".into());
            }
        }
        for &(tensor, _) in outputs.iter() {
            graph.set_output(tensor).map_err(|e| e.to_string())?;
        }
        for (tensor, values) in uploads.drain(..) {
            graph
                .set_f32_slice(tensor, &values, "GigaAM stream input")
                .map_err(|e| e.to_string())?;
        }
        for (tensor, index, slot) in mask_uploads.drain(..) {
            let host = &admitted_masks.stacks[index];
            let values = match slot {
                0 => &host.attention,
                1 => &host.context,
                2 => &host.future[0],
                3 => &host.future[1],
                _ => return Err("invalid GigaAM mask slot".into()),
            };
            graph
                .set_f32_slice(tensor, values, "GigaAM stream mask")
                .map_err(|e| e.to_string())?;
        }
        let mut encoded = super::graph_readback::admit_graph_readback(outputs[0].1)?;
        let mut lengths = admit_graph_host_vec("gigaam.graph.readback-lengths", MAX_OUTPUTS - 1)?;
        for (_, len) in &outputs[1..] {
            push_admitted(&mut lengths, *len, MAX_OUTPUTS - 1)?;
        }
        let mut cache_readbacks = super::graph_readback::admit_graph_cache_readbacks(&lengths)?;
        let mut targets = admit_graph_host_vec("gigaam.graph.readback-targets", MAX_OUTPUTS)?;
        push_admitted(
            &mut targets,
            (outputs[0].0, encoded.as_mut_slice()),
            MAX_OUTPUTS,
        )?;
        for ((tensor, _), values) in outputs[1..].iter().zip(cache_readbacks.iter_mut()) {
            push_admitted(&mut targets, (*tensor, values.as_mut_slice()), MAX_OUTPUTS)?;
        }
        graph
            .compute_outputs_into_f32(&mut targets)
            .map_err(|e| e.to_string())?;
        drop(targets);
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM encode canceled".into());
        }
        // Keep cache_readbacks' lease until all buffers either become the
        // session's admitted state or are destroyed on failure.
        let mut values = std::mem::take(&mut *cache_readbacks).into_iter();
        if encoded.iter().any(|v| !v.is_finite()) {
            return Err("non-finite GigaAM encoder output".into());
        }
        let frontend = [
            values.next().ok_or("missing frontend cache")?,
            values.next().ok_or("missing frontend cache")?,
            values.next().ok_or("missing frontend cache")?,
            values.next().ok_or("missing frontend cache")?,
        ];
        let mut layers = admit_graph_host_vec("gigaam.graph.next-layer-descriptors", 19)?;
        for i in 0..19 {
            let query = Some(values.next().ok_or("missing query cache")?);
            let value = Some(values.next().ok_or("missing value cache")?);
            let (mean, convolution) = if (4..15).contains(&i) {
                (None, None)
            } else {
                (
                    Some(values.next().ok_or("missing mean cache")?),
                    Some(values.next().ok_or("missing convolution cache")?),
                )
            };
            push_admitted(
                &mut layers,
                LayerHostCache {
                    query,
                    value,
                    mean,
                    convolution,
                },
                19,
            )?;
        }
        if values.next().is_some() {
            return Err("unexpected GigaAM cache output".into());
        }
        state
            .commit(
                batch_input,
                valid_input,
                final_block,
                NextStreamCaches {
                    frontend,
                    layers: std::mem::take(&mut *layers),
                },
            )
            .map_err(|e| format!("invalid GigaAM next state: {e:?}"))?;
        Ok(encoded)
    }
}

pub(super) fn check_cancellation() -> Result<(), String> {
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return Err("GigaAM inference canceled".into());
    }
    Ok(())
}

fn extract(
    tail: &mut PcmTail,
    frontend: &GigaamFrontend,
    samples: &[f32],
    limit: StreamBatchLimit,
) -> Result<SystemMemoryOwner<Vec<f32>>, String> {
    check_cancellation()?;
    let len = tail.output_len(samples.len()).map_err(|e| e.to_string())?;
    if len / 64 > limit.feature_frames() {
        return Err("GigaAM PCM exceeds invocation envelope".into());
    }
    let mut features = if len == 0 {
        SystemMemoryOwner::without_allocation(Vec::new())
    } else {
        super::graph_readback::admit_graph_readback(len)?
    };
    *tail = tail
        .extract_into(frontend, samples, &mut features)
        .map_err(|e| e.to_string())?;
    check_cancellation()?;
    Ok(features)
}

impl RuntimeOwner {
    pub(super) fn offline_pcm<T, O>(
        &mut self,
        samples: &[f32],
        limit: StreamBatchLimit,
        tokens: DualHeads<T>,
        finish: impl FnOnce(DualHeads<Emissions<'_, T>>) -> Result<O, String>,
    ) -> Result<O, String> {
        let frontend = admitted_frontend()?;
        let features = extract(&mut PcmTail::new(), &frontend, samples, limit)?;
        let frames = features.len() / 64;
        // An incomplete FFT window emits nothing, even at end of input.
        if frames == 0 {
            let heads = StreamHeads::new(self.head_parts().0, tokens)?;
            let output = finish(heads.emissions())?;
            check_cancellation()?;
            return Ok(output);
        }
        self.offline_dual(&features, frames, frames, limit, tokens, finish)
    }
}

pub(super) struct PcmStream<T> {
    frontend: SystemMemoryOwner<GigaamFrontend>,
    tail: PcmTail,
    packetizer: SystemMemoryOwner<FeaturePacketizer>,
    encoder: SystemMemoryOwner<StreamState>,
    heads: StreamHeads<T>,
    limit: StreamBatchLimit,
    samples: usize,
}

impl<T> PcmStream<T> {
    pub(super) fn new(
        runtime: &RuntimeOwner,
        limit: StreamBatchLimit,
        tokens: DualHeads<T>,
    ) -> Result<Self, String> {
        check_cancellation()?;
        Ok(Self {
            frontend: admitted_frontend()?,
            tail: PcmTail::new(),
            packetizer: FeaturePacketizer::new::<String>(limit)
                .map_err(|e| format!("GigaAM packetizer initialization: {e:?}"))?,
            encoder: StreamState::new(limit)
                .map_err(|e| format!("GigaAM stream initialization: {e:?}"))?,
            heads: StreamHeads::new(runtime.head_parts().0, tokens)?,
            limit,
            samples: 0,
        })
    }

    // Consuming self also destroys the newly committed encoder caches if
    // either decoder, the output conversion, or the cancellation fence fails.
    pub(super) fn advance<O>(
        mut self,
        runtime: &mut RuntimeOwner,
        samples: &[f32],
        final_packet: bool,
        publish: impl FnOnce(DualHeads<Emissions<'_, T>>, usize) -> Result<O, String>,
    ) -> Result<(Option<Self>, O), String> {
        self.samples = self
            .samples
            .checked_add(samples.len())
            .ok_or("GigaAM sample count overflow")?;
        let features = extract(&mut self.tail, &self.frontend, samples, self.limit)?;
        let mut encoded = None;
        self.packetizer
            .push(&features, final_packet, |batch, valid, last| {
                encoded = Some(runtime.encode_stream_batch(
                    &mut self.encoder,
                    self.limit,
                    batch,
                    valid,
                    last,
                )?);
                Ok::<_, String>(())
            })
            .map_err(|e| match e {
                PacketError::Process(reason) => reason,
                other => format!("GigaAM packet rejected: {other:?}"),
            })?;
        if let Some(rows) = encoded {
            self.heads = self.heads.append(runtime, &rows)?;
        } else if final_packet {
            self.encoder
                .finish_empty()
                .map_err(|e| format!("GigaAM flush: {e:?}"))?;
        }
        check_cancellation()?;
        let output = publish(self.heads.emissions(), self.samples)?;
        check_cancellation()?;
        Ok(((!final_packet).then_some(self), output))
    }
}

#[cfg(test)]
mod tests {
    use super::super::stream_limit::test_limit;
    use super::*;

    #[test]
    fn pcm_ready_batch_and_final_padding_preserve_the_unpadded_fft_prefix() {
        let frontend = GigaamFrontend::new();
        let limit = test_limit(8, 80);
        let samples: Vec<_> = (0..(160 * 68 + 37))
            .map(|i| (i as f32 * 0.013).sin())
            .collect();
        let expected = extract(&mut PcmTail::new(), &frontend, &samples, limit).unwrap();
        let mut packetizer = FeaturePacketizer::new_for_test::<()>(limit).unwrap();
        let mut tail = PcmTail::new();
        let mut calls = Vec::new();
        let mut actual = Vec::new();
        for (pcm, last) in [
            (&samples[..1777], false),
            (&samples[1777..2418], false),
            (&samples[2418..], false),
            (&[][..], true),
        ] {
            let rows = extract(&mut tail, &frontend, pcm, limit).unwrap();
            packetizer
                .push(&rows, last, |batch, valid, final_block| {
                    calls.push((batch.len() / 64, valid, final_block));
                    actual.extend_from_slice(&batch[..valid * 64]);
                    assert!(batch[valid * 64..].iter().all(|v| *v == 0.));
                    Ok::<_, ()>(())
                })
                .unwrap();
        }
        assert_eq!(calls, [(64, 64, false), (32, 3, true)]);
        assert_eq!(actual.as_slice(), expected.as_slice());
    }

    #[test]
    fn cancellation_stops_even_sub_window_packets() {
        let frontend = GigaamFrontend::new();
        let limit = test_limit(8, 8);
        let mut tail = PcmTail::new();
        let canceled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&canceled);
        assert!(extract(&mut tail, &frontend, &[0.; 319], limit).is_err());
        assert_eq!(tail.output_len(1).unwrap(), 0);
    }

    #[test]
    fn pcm_limit_and_invalid_sample_fail_before_tail_changes() {
        let frontend = GigaamFrontend::new();
        let limit = test_limit(4, 4);
        let mut tail = PcmTail::new();
        assert!(
            extract(&mut tail, &frontend, &[0.; 319], limit)
                .unwrap()
                .is_empty()
        );
        assert!(extract(&mut tail, &frontend, &[0.; 160 * 17], limit).is_err());
        assert!(extract(&mut tail, &frontend, &[f32::NAN], limit).is_err());
        assert_eq!(
            extract(&mut tail, &frontend, &[0.], limit).unwrap().len(),
            64
        );
    }
}
