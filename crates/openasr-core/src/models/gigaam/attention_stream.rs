//! Bounded-cache ready-batch Zapformer attention graph, not a complete stream runtime.
use super::attention::{AttentionShape, AttentionWeights, rope, slice_projection};
use super::stream_limit::StreamBatchLimit;
use super::zapformer_graph::encoder_matmul;
use super::zapformer_graph::{attention_gate, rms_norm};
use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuTensor as Tensor,
};

#[derive(Clone, Copy)]
pub(crate) struct ChunkGeometry {
    /// Position in the original 40 ms encoder-frame grid.
    pub position: usize,
    /// 4, 8, or 16 original encoder frames.
    pub chunk: usize,
    /// Number of original-grid frames in this call, a positive chunk multiple.
    pub batch: usize,
    /// Caller-provided request/admission bound in original-grid frames.
    pub limit: StreamBatchLimit,
    /// Stack factor 1 or 2.
    pub downsample: usize,
    pub past: usize,
    pub valid: usize,
}
impl ChunkGeometry {
    pub(super) fn dimensions(self) -> Result<(usize, usize), Error> {
        if !matches!(self.chunk, 4 | 8 | 16)
            || !matches!(self.downsample, 1 | 2)
            || !self.position.is_multiple_of(self.chunk)
            || self.batch == 0
            || !self.batch.is_multiple_of(self.chunk)
            || self.past > 32 / self.downsample
            || self.past > self.position / self.downsample
        {
            return Err(Error::UnsupportedInputs {
                reason: "gigaam streaming attention invalid chunk geometry",
            });
        }
        if self.limit.chunk() != self.chunk || self.batch > self.limit.encoder_frames() {
            return Err(Error::UnsupportedInputs {
                reason: "gigaam streaming request batch limit exceeded",
            });
        }
        let frames = self.batch / self.downsample;
        if self.valid == 0 || self.valid > frames {
            return Err(Error::UnsupportedInputs {
                reason: "gigaam streaming attention valid length must be nonzero and within chunk",
            });
        }
        let history = self
            .past
            .checked_add(frames)
            .ok_or(Error::UnsupportedInputs {
                reason: "gigaam streaming attention history overflow",
            })?;
        if history > 10_000 {
            return Err(Error::UnsupportedInputs {
                reason: "gigaam streaming RoPE table capacity exceeded",
            });
        }
        self.position
            .checked_add(self.batch)
            .ok_or(Error::UnsupportedInputs {
                reason: "gigaam streaming attention position overflow",
            })?;
        Ok((frames, history))
    }
    /// Exact single-sequence upstream chunk/window key mask, in [key,query]
    /// layout; past contains only valid frames from non-final chunks.
    pub(crate) fn binary_context(self) -> Result<Vec<f32>, Error> {
        let mut mask = self.additive_mask()?;
        for value in &mut mask {
            *value = if *value == 0.0 { 1.0 } else { 0.0 };
        }
        Ok(mask)
    }
    /// Visibility for the 1st or 2nd future convolution tap.
    pub(crate) fn future_mask(self, tap: usize) -> Result<Vec<f32>, Error> {
        let (frames, _) = self.dimensions()?;
        if !(1..=2).contains(&tap) {
            return Err(Error::UnsupportedInputs {
                reason: "gigaam convolution future tap invalid",
            });
        }
        let block = self.chunk / self.downsample;
        let phase = (self.position / self.downsample) % block;
        let mut mask = Vec::new();
        mask.try_reserve_exact(frames)
            .map_err(|_| Error::AllocationFailed)?;
        for i in 0..frames {
            mask.push(if (phase + i % block) % block + tap < block {
                1.0
            } else {
                0.0
            });
        }
        Ok(mask)
    }
    pub(crate) fn additive_mask(self) -> Result<Vec<f32>, Error> {
        let (frames, history) = self.dimensions()?;
        let n = frames
            .checked_mul(history)
            .ok_or(Error::UnsupportedInputs {
                reason: "gigaam streaming mask overflow",
            })?;
        n.checked_mul(std::mem::size_of::<f32>())
            .ok_or(Error::UnsupportedInputs {
                reason: "gigaam streaming mask byte size overflow",
            })?;
        let mut mask = Vec::new();
        mask.try_reserve_exact(n)
            .map_err(|_| Error::AllocationFailed)?;
        let position = self.position as i128;
        let ds = self.downsample as i128;
        let past = self.past as i128;
        let chunk = self.chunk as i128;
        for q in 0..frames {
            if crate::ggml_runtime::thread_job_cancel_requested() {
                return Err(Error::Aborted);
            }
            for k in 0..history {
                let qpos = position + q as i128 * ds;
                let kpos = position - past * ds + k as i128 * ds;
                let valid = k < self.past + self.valid;
                let same = qpos.div_euclid(chunk) == kpos.div_euclid(chunk);
                let causal = kpos >= qpos - 32 && kpos <= qpos;
                mask.push(if valid && (same || causal) {
                    0.0
                } else {
                    f32::NEG_INFINITY
                });
            }
        }
        Ok(mask)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AttentionCache<'a> {
    pub query: Tensor<'a>,
    pub value: Tensor<'a>,
}
pub(crate) struct AttentionChunk<'a> {
    pub output: Tensor<'a>,
    pub next: AttentionCache<'a>,
    #[cfg(test)]
    pub cache_frames: usize,
}
fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::UnsupportedInputs {
        reason: "gigaam streaming attention dimension overflow",
    })
}

/// `mask` must be the uploaded result of `ChunkGeometry::additive_mask`.
/// The cache stores the pre-FF query input and post-FF value input, not K/V.
/// A padded partial batch is terminal: it must never be followed by another.
pub(super) fn streaming_attention<'a>(
    graph: &Graph<'a>,
    x_qk: Tensor<'a>,
    x_vg: Tensor<'a>,
    cache: Option<AttentionCache<'a>>,
    w: AttentionWeights<'a>,
    shape: AttentionShape,
    geometry: ChunkGeometry,
    mask: Tensor<'a>,
) -> Result<AttentionChunk<'a>, Error> {
    let (frames, history) = geometry.dimensions()?;
    if shape.frames != frames
        || shape.valid_frames != geometry.valid
        || shape.channels == 0
        || shape.heads == 0
        || shape.query_dim == 0
        || !shape.query_dim.is_multiple_of(2)
        || shape.value_dim == 0
        || cache.is_some() != (geometry.past > 0)
    {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming attention invalid tensor geometry",
        });
    }
    let x_qk = graph.reshape_2d(x_qk, shape.channels, frames)?;
    let x_vg = graph.reshape_2d(x_vg, shape.channels, frames)?;
    let (hq, hv) = if let Some(cache) = cache {
        (
            graph.concat(
                graph.reshape_2d(cache.query, shape.channels, geometry.past)?,
                x_qk,
                1,
            )?,
            graph.concat(
                graph.reshape_2d(cache.value, shape.channels, geometry.past)?,
                x_vg,
                1,
            )?,
        )
    } else {
        (x_qk, x_vg)
    };
    let keep = history.min(32 / geometry.downsample);
    let offset = mul(history - keep, mul(shape.channels, 4)?)?;
    let next = AttentionCache {
        query: graph.cont(graph.view_2d(
            hq,
            shape.channels,
            keep,
            mul(shape.channels, 4)?,
            offset,
        )?)?,
        value: graph.cont(graph.view_2d(
            hv,
            shape.channels,
            keep,
            mul(shape.channels, 4)?,
            offset,
        )?)?,
    };
    let qwidth = mul(shape.heads, shape.query_dim)?;
    let vwidth = mul(shape.heads, shape.value_dim)?;
    let qkwidth = mul(qwidth, 2)?;
    let vgwidth = mul(vwidth, 3)?;
    let qk = encoder_matmul(
        graph,
        w.qk_weight,
        rms_norm(graph, hq, w.norm, shape.channels, history)?,
    )?;
    let qk = graph.add(
        graph.reshape_2d(qk, qkwidth, history)?,
        graph.reshape_1d(w.qk_bias, qkwidth)?,
    )?;
    let vg = encoder_matmul(graph, w.vg_weight, hv)?;
    let vg = graph.add(
        graph.reshape_2d(vg, vgwidth, history)?,
        graph.reshape_1d(w.vg_bias, vgwidth)?,
    )?;
    let q = slice_projection(graph, qk, qwidth, 2, 0, history)?;
    let k = slice_projection(graph, qk, qwidth, 2, 1, history)?;
    let v = slice_projection(graph, vg, vwidth, 3, 0, history)?;
    let gate_in = slice_projection(graph, vg, vwidth, 3, 1, history)?;
    let gate_out = slice_projection(graph, vg, vwidth, 3, 2, history)?;
    let history_shape = AttentionShape {
        frames: history,
        ..shape
    };
    let q = rope(graph, q, w.cos, w.sin, history_shape)?;
    let k = rope(graph, k, w.cos, w.sin, history_shape)?;
    let q = graph.reshape_2d(q, qwidth, history)?;
    let q = graph.cont(graph.view_2d(
        q,
        qwidth,
        frames,
        mul(qwidth, 4)?,
        mul(geometry.past, mul(qwidth, 4)?)?,
    )?)?;
    let q = graph.reshape_3d(q, shape.query_dim, shape.heads, frames)?;
    let q = graph.cont(graph.permute(q, 0, 2, 1, 3)?)?;
    let k = graph.cont(graph.permute(k, 0, 2, 1, 3)?)?;
    let scores = encoder_matmul(graph, k, q)?;
    let mask = graph.reshape_2d(mask, history, frames)?;
    let probs = graph.soft_max_ext(
        scores,
        Some(mask),
        1.0 / (shape.query_dim as f32).sqrt(),
        0.0,
    )?;
    let v = attention_gate(graph, v, gate_in, vwidth, history)?;
    let v = graph.reshape_3d(v, shape.value_dim, shape.heads, history)?;
    let v = graph.cont(graph.permute(v, 1, 2, 0, 3)?)?;
    let output = encoder_matmul(graph, v, probs)?;
    let output = graph.cont(graph.permute(output, 0, 2, 1, 3)?)?;
    let output = graph.reshape_2d(output, vwidth, frames)?;
    let gate = graph.cont(graph.view_2d(
        gate_out,
        vwidth,
        frames,
        mul(vwidth, 4)?,
        mul(geometry.past, mul(vwidth, 4)?)?,
    )?)?;
    let output = attention_gate(graph, output, gate, vwidth, frames)?;
    let output = encoder_matmul(graph, w.out_weight, output)?;
    let output = graph.reshape_2d(output, shape.channels, frames)?;
    let output = graph.add(output, graph.reshape_1d(w.out_bias, shape.channels)?)?;
    Ok(AttentionChunk {
        output,
        next,
        #[cfg(test)]
        cache_frames: keep,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
    use crate::models::local_source_import::{
        SafetensorsFile, decode_safetensors_payload_as_f16_bits, decode_safetensors_payload_as_f32,
    };
    fn read(path: &std::path::Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    #[test]
    fn mask_honors_chunk_future_left_window_and_padding() {
        let g = ChunkGeometry {
            position: 8,
            chunk: 4,
            batch: 4,
            limit: super::super::stream_limit::test_limit(4, 4),
            downsample: 1,
            past: 8,
            valid: 3,
        };
        let mask = g.additive_mask().unwrap();
        assert_eq!(mask.len(), 12 * 4);
        assert_eq!(mask[0], 0.);
        assert_eq!(mask[10], 0.);
        assert!(mask[11].is_infinite());
        let g = ChunkGeometry {
            position: usize::MAX,
            chunk: 4,
            batch: 4,
            limit: super::super::stream_limit::test_limit(4, 4),
            downsample: 1,
            past: 0,
            valid: 1,
        };
        assert!(g.additive_mask().is_err());
        let g = ChunkGeometry {
            position: 0,
            chunk: 4,
            batch: 4,
            limit: super::super::stream_limit::test_limit(4, 4),
            downsample: 2,
            past: 1,
            valid: 1,
        };
        assert!(g.additive_mask().is_err());
        let multi = ChunkGeometry {
            position: 0,
            chunk: 4,
            batch: 8,
            limit: super::super::stream_limit::test_limit(4, 8),
            downsample: 1,
            past: 0,
            valid: 8,
        };
        let mask = multi.additive_mask().unwrap();
        assert!(mask[4].is_infinite()); // Query 0 cannot see the next chunk.
        assert_eq!(mask[4 * 8 + 3], 0.); // Query 4 sees its causal predecessor.
        assert_eq!(
            multi.future_mask(1).unwrap(),
            vec![1., 1., 1., 0., 1., 1., 1., 0.]
        );
        assert_eq!(
            multi.future_mask(2).unwrap(),
            vec![1., 1., 0., 0., 1., 1., 0., 0.]
        );
        assert!(
            ChunkGeometry {
                limit: super::super::stream_limit::test_limit(4, 4),
                ..multi
            }
            .additive_mask()
            .is_err()
        );
        assert!(
            ChunkGeometry {
                batch: 10_004,
                limit: super::super::stream_limit::test_limit(4, 10_004),
                valid: 10_004,
                ..multi
            }
            .additive_mask()
            .is_err()
        );
        let g = ChunkGeometry {
            position: 40,
            chunk: 4,
            batch: 4,
            limit: super::super::stream_limit::test_limit(4, 4),
            downsample: 1,
            past: 32,
            valid: 4,
        };
        let mask = g.additive_mask().unwrap();
        assert_eq!(mask[0], 0.);
        assert!(mask[36].is_infinite());
    }

    #[test]
    #[ignore = "requires official checkpoint and chunkwise attention references"]
    fn official_stream_attention_each_chunk_and_cache_matches() {
        enum Value {
            F16(Vec<u16>),
            F32(Vec<f32>),
        }
        let file =
            SafetensorsFile::open(std::env::var("GIGAAM_FRONTEND_CHECKPOINT").unwrap()).unwrap();
        let reference = std::path::PathBuf::from(
            std::env::var("GIGAAM_STREAM_ATTENTION_REFERENCE_DIR").unwrap(),
        );
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reference.join("shape.json")).unwrap()).unwrap();
        let chunk = meta["chunk"].as_u64().unwrap() as usize;
        let steps = meta["steps"].as_array().unwrap();
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut max_error = 0_f32;
        for (index, step) in steps.iter().enumerate() {
            let position = step["position"].as_u64().unwrap() as usize;
            let valid_full = step["valid"].as_u64().unwrap() as usize;
            for stack in 0..3 {
                let info = &step["stacks"][stack.to_string()];
                let past = info["past"].as_u64().unwrap() as usize;
                let frames = info["current"].as_u64().unwrap() as usize;
                let history = info["history"].as_u64().unwrap() as usize;
                let channels = info["channels"].as_u64().unwrap() as usize;
                let ds = if stack == 1 { 2 } else { 1 };
                let valid = valid_full.div_ceil(ds);
                let label = format!("{index:04}-stack-{stack}");
                let q = read(&reference.join(format!("{label}-q.f32")));
                let v = read(&reference.join(format!("{label}-v.f32")));
                let mask_ref = read(&reference.join(format!("{label}-mask.f32")));
                assert_eq!(q.len(), history * channels);
                assert_eq!(v.len(), q.len());
                let geometry = ChunkGeometry {
                    position,
                    chunk,
                    batch: chunk,
                    limit: super::super::stream_limit::test_limit(chunk, chunk),
                    downsample: ds,
                    past,
                    valid,
                };
                let mask = geometry.additive_mask().unwrap();
                assert_eq!(mask, mask_ref, "mask {label}");
                let mut graph = runner.start_graph();
                let mut uploads = Vec::new();
                let mut input = |data: Vec<f32>| {
                    let tensor = graph.new_tensor_1d_f32(data.len(), "input").unwrap();
                    graph.set_input(tensor).unwrap();
                    uploads.push((tensor, Value::F32(data)));
                    tensor
                };
                let xq = input(q[past * channels..].to_vec());
                let xv = input(v[past * channels..].to_vec());
                let cache = if past > 0 {
                    Some(AttentionCache {
                        query: input(q[..past * channels].to_vec()),
                        value: input(v[..past * channels].to_vec()),
                    })
                } else {
                    None
                };
                let mask = input(mask);
                let mut table = |name: &str| {
                    let name =
                        format!("model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.{name}");
                    let t = file.tensor(&name).unwrap();
                    let values = decode_safetensors_payload_as_f32(
                        &name,
                        &t.dtype,
                        file.tensor_data(t).unwrap(),
                    )
                    .unwrap();
                    input(values[..history * 16].to_vec())
                };
                let cos = table("cos");
                let sin = table("sin");
                let prefix = format!("model.encoder.encoder.encoders.{stack}.layers.0.self_attn.");
                let heads = channels / 64;
                let qwidth = heads * 32;
                let mut t = |name: &str, shape: &[u64], matrix: bool| {
                    let name = format!("{prefix}{name}");
                    let entry = file.tensor(&name).unwrap();
                    assert_eq!(entry.shape, shape);
                    assert_eq!(entry.dtype, "F16");
                    let bytes = file.tensor_data(entry).unwrap();
                    let (tensor, value) = if matrix {
                        (
                            graph
                                .new_tensor_2d_f16(shape[1] as usize, shape[0] as usize, "weight")
                                .unwrap(),
                            Value::F16(
                                decode_safetensors_payload_as_f16_bits(&name, &entry.dtype, bytes)
                                    .unwrap(),
                            ),
                        )
                    } else {
                        (
                            graph.new_tensor_1d_f32(shape[0] as usize, "bias").unwrap(),
                            Value::F32(
                                decode_safetensors_payload_as_f32(&name, &entry.dtype, bytes)
                                    .unwrap(),
                            ),
                        )
                    };
                    graph.set_input(tensor).unwrap();
                    uploads.push((tensor, value));
                    tensor
                };
                let w = AttentionWeights {
                    norm: t("in_norm.weight", &[channels as u64], false),
                    qk_weight: t(
                        "qk_in_proj.weight",
                        &[(2 * qwidth) as u64, channels as u64],
                        true,
                    ),
                    qk_bias: t("qk_in_proj.bias", &[(2 * qwidth) as u64], false),
                    vg_weight: t(
                        "vg_in_proj.weight",
                        &[(3 * qwidth) as u64, channels as u64],
                        true,
                    ),
                    vg_bias: t("vg_in_proj.bias", &[(3 * qwidth) as u64], false),
                    out_weight: t("out_proj.weight", &[channels as u64, qwidth as u64], true),
                    out_bias: t("out_proj.bias", &[channels as u64], false),
                    cos,
                    sin,
                };
                let shape = AttentionShape {
                    channels,
                    frames,
                    valid_frames: valid,
                    heads,
                    query_dim: 32,
                    value_dim: 32,
                };
                let result =
                    streaming_attention(&graph, xq, xv, cache, w, shape, geometry, mask).unwrap();
                let outputs = [result.output, result.next.query, result.next.value];
                for t in outputs {
                    graph.set_output(t).unwrap();
                }
                for (t, value) in uploads {
                    match value {
                        Value::F16(v) => graph.set_f16_bits_slice(t, &v, "weight").unwrap(),
                        Value::F32(v) => graph.set_f32_slice(t, &v, "input").unwrap(),
                    }
                }
                let actual = graph
                    .compute_outputs_f32(&[
                        (outputs[0], frames * channels),
                        (outputs[1], result.cache_frames * channels),
                        (outputs[2], result.cache_frames * channels),
                    ])
                    .unwrap();
                let expected = read(&reference.join(format!("{label}-output.f32")));
                assert_eq!(actual[0].len(), expected.len());
                assert!(
                    actual[0].iter().all(|v| v.is_finite())
                        && expected.iter().all(|v| v.is_finite())
                );
                let error = actual[0]
                    .iter()
                    .zip(expected)
                    .map(|(&a, b)| (a - b).abs())
                    .fold(0_f32, f32::max);
                max_error = max_error.max(error);
                assert!(error < 0.000_5, "{label} error {error}");
                let skip = (history - result.cache_frames) * channels;
                assert_eq!(&actual[1], &q[skip..]);
                assert_eq!(&actual[2], &v[skip..]);
            }
        }
        eprintln!(
            "stream attention chunk={chunk} steps={} stack_inputs=3 max_abs={max_error}",
            steps.len()
        );
    }
}
