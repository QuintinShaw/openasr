//! Cached causal frontend for one padded log-mel batch. No streaming runtime is wired yet.

use super::frontend_graph::{FrontendWeights, conv, mask_time};
use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuTensor as Tensor,
};

/// Cached inputs to conv1, conv2, conv3 and ConvNeXt depthwise convolution.
/// Layout is [frequency, time, channels, 1], with time widths 2, 1, 1, 2.
#[derive(Clone, Copy)]
pub(crate) struct FrontendCache<'a> {
    pub conv1: Tensor<'a>,
    pub conv2: Tensor<'a>,
    pub conv3: Tensor<'a>,
    pub convnext: Tensor<'a>,
}

pub(crate) struct FrontendChunk<'a> {
    pub embeddings: Tensor<'a>,
    #[cfg(test)]
    pub frames: usize,
    pub valid_frames: usize,
    pub next: FrontendCache<'a>,
}

fn product(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::UnsupportedInputs {
        reason: "gigaam streaming frontend shape overflow",
    })
}

fn joined_and_tail<'a>(
    graph: &Graph<'a>,
    previous: Tensor<'a>,
    current: Tensor<'a>,
    freq: usize,
    channels: usize,
    frames: usize,
    valid: usize,
    context: usize,
) -> Result<(Tensor<'a>, Tensor<'a>), Error> {
    let previous = graph.reshape_4d(previous, freq, context, channels, 1)?;
    let current = graph.reshape_4d(current, freq, frames, channels, 1)?;
    let joined = graph.concat(previous, current, 1)?;
    let width = frames
        .checked_add(context)
        .ok_or(Error::UnsupportedInputs {
            reason: "gigaam frontend cache length overflow",
        })?;
    let nb1 = product(freq, 4)?;
    let nb2 = product(nb1, width)?;
    let nb3 = product(nb2, channels)?;
    // Upstream _tail starts at the valid input length in [old cache | input].
    let tail = graph.view_4d(
        joined,
        freq,
        context,
        channels,
        1,
        nb1,
        nb2,
        nb3,
        product(valid, nb1)?,
    )?;
    Ok((joined, graph.cont(tail)?))
}

/// Graph for the frontend's cached causal path. `frames` is a multiple of 4;
/// `valid_frames` excludes final padding. The caller initializes all four
/// caches to zero, retains only the returned tails and owns commit/rollback.
pub(super) fn streaming_frontend<'a>(
    graph: &Graph<'a>,
    features: Tensor<'a>,
    weights: FrontendWeights<'a>,
    cache: FrontendCache<'a>,
    frames: usize,
    valid_frames: usize,
) -> Result<FrontendChunk<'a>, Error> {
    if frames == 0 || !frames.is_multiple_of(4) || valid_frames == 0 || valid_frames > frames {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming frontend requires positive 4-aligned frames and a nonempty valid prefix",
        });
    }
    let _ = frames
        .checked_add(2)
        .and_then(|v| v.checked_mul(64))
        .and_then(|v| v.checked_mul(64))
        .ok_or(Error::UnsupportedInputs {
            reason: "gigaam streaming frontend size overflow",
        })?;
    let x = graph.reshape_4d(features, 64, frames, 1, 1)?;
    let x = mask_time(graph, x, 64, frames, valid_frames, 1)?;
    let (joined, next1) = joined_and_tail(graph, cache.conv1, x, 64, 1, frames, valid_frames, 2)?;
    let x = conv(
        graph,
        joined,
        weights.conv1,
        64,
        frames + 2,
        1,
        16,
        3,
        1,
        1,
        0,
        false,
    )?;
    let x = graph.reshape_4d(x, 64, frames, 16, 1)?;
    let x = mask_time(graph, graph.silu(x)?, 64, frames, valid_frames, 16)?;
    let (joined, next2) = joined_and_tail(graph, cache.conv2, x, 64, 16, frames, valid_frames, 1)?;
    let frames2 = frames / 2;
    let valid2 = valid_frames.div_ceil(2);
    let x = conv(
        graph,
        joined,
        weights.conv2,
        64,
        frames + 1,
        16,
        32,
        3,
        2,
        0,
        0,
        false,
    )?;
    let x = graph.reshape_4d(x, 31, frames2, 32, 1)?;
    let x = mask_time(graph, graph.silu(x)?, 31, frames2, valid2, 32)?;
    let (joined, next3) = joined_and_tail(graph, cache.conv3, x, 31, 32, frames2, valid2, 1)?;
    let frames3 = frames2 / 2;
    let valid3 = valid2.div_ceil(2);
    let x = conv(
        graph,
        joined,
        weights.conv3,
        31,
        frames2 + 1,
        32,
        64,
        3,
        2,
        0,
        0,
        false,
    )?;
    let x = graph.reshape_4d(x, 15, frames3, 64, 1)?;
    let x = mask_time(graph, graph.silu(x)?, 15, frames3, valid3, 64)?;
    let (joined, next4) = joined_and_tail(graph, cache.convnext, x, 15, 64, frames3, valid3, 2)?;
    let y = conv(
        graph,
        joined,
        weights.depthwise,
        15,
        frames3 + 2,
        64,
        64,
        3,
        1,
        1,
        0,
        true,
    )?;
    let y = conv(
        graph,
        y,
        weights.pointwise1,
        15,
        frames3,
        64,
        192,
        1,
        1,
        0,
        0,
        false,
    )?;
    let y = graph.silu(y)?;
    let y = conv(
        graph,
        y,
        weights.pointwise2,
        15,
        frames3,
        192,
        64,
        1,
        1,
        0,
        0,
        false,
    )?;
    let x = graph.add(x, y)?;
    let x = graph.cont(graph.permute(x, 0, 2, 1, 3)?)?;
    let x = graph.reshape_2d(x, 960, frames3)?;
    let x = super::frontend_graph::output_projection(graph, weights.out_weight, x)?;
    let x = graph.reshape_2d(x, 768, frames3)?;
    let x = graph.add(x, graph.reshape_1d(weights.out_bias, 768)?)?;
    let x = graph.reshape_4d(x, 768, frames3, 1, 1)?;
    let embeddings =
        graph.reshape_2d(mask_time(graph, x, 768, frames3, valid3, 1)?, 768, frames3)?;
    Ok(FrontendChunk {
        embeddings,
        #[cfg(test)]
        frames: frames3,
        valid_frames: valid3,
        next: FrontendCache {
            conv1: next1,
            conv2: next2,
            conv3: next3,
            convnext: next4,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::super::frontend_graph::Conv2d;
    use super::*;
    use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
    use crate::models::local_source_import::{
        SafetensorsFile, decode_safetensors_payload_as_f16_bits, decode_safetensors_payload_as_f32,
    };

    fn read_f32(path: &std::path::Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }

    #[test]
    #[ignore = "requires official checkpoint and cached real-audio frontend references"]
    fn official_stream_frontend_each_chunk_and_cache_matches() {
        enum Value {
            F16(Vec<u16>),
            F32(Vec<f32>),
        }
        let file =
            SafetensorsFile::open(std::env::var("GIGAAM_FRONTEND_CHECKPOINT").unwrap()).unwrap();
        let reference = std::path::PathBuf::from(
            std::env::var("GIGAAM_STREAM_FRONTEND_REFERENCE_DIR").unwrap(),
        );
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reference.join("shape.json")).unwrap()).unwrap();
        let frames = meta["frames"].as_u64().unwrap() as usize;
        let size = meta["chunk"].as_u64().unwrap() as usize;
        let steps = meta["steps"].as_array().unwrap();
        let features = read_f32(&reference.join("logmel.f32"));
        assert_eq!(features.len(), frames * 64);
        let mut caches = vec![
            vec![0.; 128],
            vec![0.; 64 * 16],
            vec![0.; 31 * 32],
            vec![0.; 2 * 15 * 64],
        ];
        let mut largest = [0_f32; 5];
        let backend = match std::env::var("GIGAAM_FRONTEND_TEST_BACKEND").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("cpu") => {
                crate::ggml_runtime::GgmlCpuGraphBackend::Cpu
            }
            Ok("metal") => crate::ggml_runtime::GgmlCpuGraphBackend::Metal,
            _ => panic!("unsupported frontend backend"),
        };
        let mut config = GgmlCpuGraphConfig::conservative_default();
        config.backend = backend;
        config.use_scheduler = false;
        let mut runner = GgmlCpuGraphRunner::new(config).unwrap();
        assert_eq!(runner.backend_kind(), backend);
        eprintln!(
            "stream frontend requested={backend:?} actual={:?} device={} scheduler=false",
            runner.backend_kind(),
            runner.backend_label()
        );
        for (index, step) in steps.iter().enumerate() {
            let valid = step["valid"].as_u64().unwrap() as usize;
            let out_valid = step["out_valid"].as_u64().unwrap() as usize;
            let mut graph = runner.start_graph();
            let mut uploads = Vec::new();
            let start = index * size;
            let mut packet = vec![0.; size * 64];
            packet[..valid * 64].copy_from_slice(&features[start * 64..(start + valid) * 64]);
            let x = graph.new_tensor_2d_f32(64, size, "features").unwrap();
            graph.set_input(x).unwrap();
            uploads.push((x, Value::F32(packet)));
            let mut cache_t = Vec::new();
            for data in &caches {
                let t = graph.new_tensor_1d_f32(data.len(), "cache").unwrap();
                graph.set_input(t).unwrap();
                uploads.push((t, Value::F32(data.clone())));
                cache_t.push(t);
            }
            let cache = FrontendCache {
                conv1: cache_t[0],
                conv2: cache_t[1],
                conv3: cache_t[2],
                convnext: cache_t[3],
            };
            let mut t = |name: &str, shape: &[u64], matrix: bool| {
                let name = format!("model.encoder.encoder_embed.{name}");
                let entry = file.tensor(&name).unwrap();
                assert_eq!(entry.shape, shape);
                assert_eq!(entry.dtype, "F16");
                let bytes = file.tensor_data(entry).unwrap();
                let (tensor, value) = if matrix {
                    (
                        graph
                            .new_tensor_2d_f16(shape[1] as usize, shape[0] as usize, "matrix")
                            .unwrap(),
                        Value::F16(
                            decode_safetensors_payload_as_f16_bits(&name, &entry.dtype, bytes)
                                .unwrap(),
                        ),
                    )
                } else {
                    (
                        graph
                            .new_tensor_1d_f32(shape.iter().product::<u64>() as usize, "weight")
                            .unwrap(),
                        Value::F32(
                            decode_safetensors_payload_as_f32(&name, &entry.dtype, bytes).unwrap(),
                        ),
                    )
                };
                graph.set_input(tensor).unwrap();
                uploads.push((tensor, value));
                tensor
            };
            let conv1 = Conv2d {
                weight: t("conv1.weight", &[16, 1, 3, 3], false),
                bias: t("conv1.bias", &[16], false),
            };
            let conv2 = Conv2d {
                weight: t("conv2.weight", &[32, 16, 3, 3], false),
                bias: t("conv2.bias", &[32], false),
            };
            let conv3 = Conv2d {
                weight: t("conv3.weight", &[64, 32, 3, 3], false),
                bias: t("conv3.bias", &[64], false),
            };
            let depthwise = Conv2d {
                weight: t("convnext.depthwise_conv.weight", &[64, 1, 3, 3], false),
                bias: t("convnext.depthwise_conv.bias", &[64], false),
            };
            let pointwise1 = Conv2d {
                weight: t("convnext.pointwise_conv1.weight", &[192, 64, 1, 1], false),
                bias: t("convnext.pointwise_conv1.bias", &[192], false),
            };
            let pointwise2 = Conv2d {
                weight: t("convnext.pointwise_conv2.weight", &[64, 192, 1, 1], false),
                bias: t("convnext.pointwise_conv2.bias", &[64], false),
            };
            let weights = FrontendWeights {
                conv1,
                conv2,
                conv3,
                depthwise,
                pointwise1,
                pointwise2,
                out_weight: t("out.weight", &[768, 960], true),
                out_bias: t("out.bias", &[768], false),
            };
            let result = streaming_frontend(&graph, x, weights, cache, size, valid).unwrap();
            assert_eq!(result.frames, size / 4);
            assert_eq!(result.valid_frames, out_valid);
            let out = [
                result.embeddings,
                result.next.conv1,
                result.next.conv2,
                result.next.conv3,
                result.next.convnext,
            ];
            for tensor in out {
                graph.set_output(tensor).unwrap();
            }
            for (tensor, value) in uploads {
                match value {
                    Value::F16(v) => graph.set_f16_bits_slice(tensor, &v, "weight").unwrap(),
                    Value::F32(v) => graph.set_f32_slice(tensor, &v, "value").unwrap(),
                }
            }
            let lengths = [size / 4 * 768, 128, 64 * 16, 31 * 32, 2 * 15 * 64];
            let actual = graph
                .compute_outputs_f32(&out.into_iter().zip(lengths).collect::<Vec<_>>())
                .unwrap();
            for (j, values) in actual.iter().enumerate() {
                let suffix = if j == 0 {
                    "embeddings".to_string()
                } else {
                    format!("cache-{}", j - 1)
                };
                let expected = read_f32(&reference.join(format!("{index:04}-{suffix}.f32")));
                assert_eq!(values.len(), expected.len());
                assert!(
                    values.iter().all(|v| v.is_finite()) && expected.iter().all(|v| v.is_finite())
                );
                let max = values
                    .iter()
                    .zip(expected)
                    .map(|(&a, b)| (a - b).abs())
                    .fold(0_f32, f32::max);
                largest[j] = largest[j].max(max);
                assert!(max < 0.000_2, "step {index} {suffix} max error {max}");
            }
            caches = actual.into_iter().skip(1).collect();
        }
        eprintln!(
            "stream frontend frames={frames} chunk={size} steps={} max_abs={largest:?}",
            steps.len()
        );
    }
}
