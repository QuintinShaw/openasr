//! Bounded-cache ready-batch mean and depthwise convolution graph.
use super::attention_stream::ChunkGeometry;
use super::stack::ConvolutionWeights;
use super::zapformer_graph::encoder_matmul;
use super::zapformer_graph::{Activation, activate, attention_gate};
use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuTensor as Tensor,
};

#[derive(Clone, Copy)]
pub(crate) struct ConvolutionCache<'a> {
    pub mean: Option<Tensor<'a>>,
    pub convolution: Tensor<'a>,
}
pub(crate) struct ConvolutionChunk<'a> {
    pub output: Tensor<'a>,
    pub next: ConvolutionCache<'a>,
    #[cfg(test)]
    pub cache_frames: usize,
}
fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::UnsupportedInputs {
        reason: "gigaam streaming convolution dimension overflow",
    })
}

/// The caller supplies a zero-initialized two-frame convolution cache and the
/// `geometry.binary_context()` tensor. A partially valid batch is terminal.
pub(super) fn streaming_convolution<'a>(
    graph: &Graph<'a>,
    input: Tensor<'a>,
    one: Tensor<'a>,
    weights: ConvolutionWeights<'a>,
    channels: usize,
    geometry: ChunkGeometry,
    cache: ConvolutionCache<'a>,
    context: Tensor<'a>,
    future_masks: [Tensor<'a>; 2],
    activation: Activation,
) -> Result<ConvolutionChunk<'a>, Error> {
    let (frames, history) = geometry.dimensions()?;
    if channels == 0 || cache.mean.is_some() != (geometry.past > 0) {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam streaming convolution invalid cache geometry",
        });
    }
    let width = mul(channels, 2)?;
    let stride = mul(width, 4)?;
    let x = graph.reshape_2d(input, channels, frames)?;
    let projected = encoder_matmul(graph, weights.in_weight, x)?;
    let projected = graph.reshape_2d(projected, width, frames)?;
    let projected = graph.add(projected, graph.reshape_1d(weights.in_bias, width)?)?;
    let valid = graph.cont(graph.view_2d(projected, channels, geometry.valid, stride, 0)?)?;
    let gate =
        graph.cont(graph.view_2d(projected, channels, frames, stride, mul(channels, 4)?)?)?;
    let valid_time = graph.cont(graph.transpose(valid)?)?;
    let input_time = if geometry.valid < frames {
        graph.pad_first_axis_f32(
            valid_time,
            i32::try_from(frames - geometry.valid).map_err(|_| Error::UnsupportedInputs {
                reason: "gigaam streaming convolution padding overflow",
            })?,
        )?
    } else {
        valid_time
    };
    let current = graph.cont(graph.transpose(input_time)?)?;
    let history_values = if let Some(mean) = cache.mean {
        graph.concat(graph.reshape_2d(mean, channels, geometry.past)?, current, 1)?
    } else {
        current
    };
    let keep = history.min(32 / geometry.downsample);
    let offset = mul(history - keep, mul(channels, 4)?)?;
    let next_mean =
        graph.cont(graph.view_2d(history_values, channels, keep, mul(channels, 4)?, offset)?)?;
    let time = graph.cont(graph.transpose(history_values)?)?;
    let context = graph.reshape_2d(context, history, frames)?;
    let mean = encoder_matmul(graph, time, context)?;
    let count = graph.sum_rows(context)?;
    let mean = graph.div(mean, count)?;
    let mean = graph.mul(mean, graph.reshape_1d(weights.mean_weight, channels)?)?;
    let conv_past = graph.reshape_2d(cache.convolution, channels, 2)?;
    let joined = graph.concat(conv_past, current, 1)?;
    let next_conv = graph.cont(graph.view_2d(
        joined,
        channels,
        2,
        mul(channels, 4)?,
        mul(frames, mul(channels, 4)?)?,
    )?)?;
    let joined = graph.cont(graph.transpose(joined)?)?;
    let joined = graph.reshape_4d(
        joined,
        frames.checked_add(2).ok_or(Error::UnsupportedInputs {
            reason: "gigaam convolution history overflow",
        })?,
        1,
        channels,
        1,
    )?;
    let kernel = graph.reshape_2d(weights.depthwise_weight, 5, channels)?;
    let causal_kernel = graph.cont(graph.view_2d(kernel, 3, channels, 5 * 4, 0)?)?;
    let causal_kernel = graph.reshape_4d(causal_kernel, 3, 1, 1, channels)?;
    let output = graph.depthwise_conv_2d(causal_kernel, joined, 1, 1, 0, 0, 1, 1)?;
    let bias = graph.reshape_4d(weights.depthwise_bias, 1, 1, channels, 1)?;
    let output = graph.add(output, bias)?;
    let output = graph.reshape_2d(output, frames, channels)?;
    let mut output = graph.cont(graph.transpose(output)?)?;
    // Each right-hand tap is masked at its own chunk boundary, including
    // when one upstream call processes several ready chunks at once.
    for tap in 1..=2 {
        if tap >= frames {
            continue;
        }
        let future = graph.cont(graph.view_2d(
            current,
            channels,
            frames - tap,
            mul(channels, 4)?,
            mul(tap, mul(channels, 4)?)?,
        )?)?;
        let future = graph.cont(graph.transpose(future)?)?;
        let future = graph.pad_first_axis_f32(future, tap as i32)?;
        let future = graph.cont(graph.transpose(future)?)?;
        let weight = graph.cont(graph.view_2d(kernel, 1, channels, 5 * 4, (2 + tap) * 4)?)?;
        let weight = graph.reshape_1d(weight, channels)?;
        let visibility = graph.reshape_2d(future_masks[tap - 1], 1, frames)?;
        output = graph.add(output, graph.mul(graph.mul(future, weight)?, visibility)?)?;
    }
    let output = graph.add(output, mean)?;
    let output = attention_gate(graph, output, gate, channels, frames)?;
    let output = activate(graph, output, one, activation)?;
    let output = encoder_matmul(graph, weights.out_weight, output)?;
    let output = graph.reshape_2d(output, channels, frames)?;
    let output = graph.add(output, graph.reshape_1d(weights.out_bias, channels)?)?;
    Ok(ConvolutionChunk {
        output,
        next: ConvolutionCache {
            mean: Some(next_mean),
            convolution: next_conv,
        },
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
    #[ignore = "requires official checkpoint and chunkwise convolution references"]
    fn official_stream_convolution_each_chunk_and_cache_matches() {
        enum Value {
            F16(Vec<u16>),
            F32(Vec<f32>),
        }
        let file =
            SafetensorsFile::open(std::env::var("GIGAAM_FRONTEND_CHECKPOINT").unwrap()).unwrap();
        let reference =
            std::path::PathBuf::from(std::env::var("GIGAAM_STREAM_CONV_REFERENCE_DIR").unwrap());
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reference.join("shape.json")).unwrap()).unwrap();
        let chunk = meta["chunk"].as_u64().unwrap() as usize;
        let steps = meta["steps"].as_array().unwrap();
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut past_means: [Option<Vec<f32>>; 2] = [None, None];
        let mut past_conv = [vec![0.; 768 * 2], vec![0.; 768 * 2]];
        let mut largest = [0_f32; 3];
        for (index, step) in steps.iter().enumerate() {
            let position = step["position"].as_u64().unwrap() as usize;
            for (slot, stack) in [0, 2].into_iter().enumerate() {
                let info = &step["stacks"][stack.to_string()];
                let past = info["past"].as_u64().unwrap() as usize;
                let frames = info["current"].as_u64().unwrap() as usize;
                let history = info["history"].as_u64().unwrap() as usize;
                let channels = info["channels"].as_u64().unwrap() as usize;
                let valid = info["valid"].as_u64().unwrap() as usize;
                let label = format!("{index:04}-stack-{stack}");
                let input_data = read(&reference.join(format!("{label}-input.f32")));
                assert_eq!(input_data.len(), frames * channels);
                let geometry = ChunkGeometry {
                    position,
                    chunk,
                    batch: chunk,
                    limit: super::super::stream_limit::test_limit(chunk, chunk),
                    downsample: 1,
                    past,
                    valid,
                };
                let context = geometry.binary_context().unwrap();
                assert_eq!(
                    context,
                    read(&reference.join(format!("{label}-context.f32")))
                );
                assert_eq!(context.len(), frames * history);
                let mut graph = runner.start_graph();
                let mut uploads = Vec::new();
                let mut inp = |data: Vec<f32>| {
                    let t = graph.new_tensor_1d_f32(data.len(), "input").unwrap();
                    graph.set_input(t).unwrap();
                    uploads.push((t, Value::F32(data)));
                    t
                };
                let input = inp(input_data);
                let one = inp(vec![1.]);
                let context = inp(context);
                let future_masks = [
                    inp(geometry.future_mask(1).unwrap()),
                    inp(geometry.future_mask(2).unwrap()),
                ];
                let conv = inp(past_conv[slot].clone());
                let mean = past_means[slot].as_ref().map(|v| inp(v.clone()));
                let prefix =
                    format!("model.encoder.encoder.encoders.{stack}.layers.0.conv_module.");
                let mut t = |name: &str, shape: &[u64], matrix: bool| {
                    let name = format!("{prefix}{name}");
                    let entry = file.tensor(&name).unwrap();
                    assert_eq!(entry.shape, shape);
                    assert_eq!(entry.dtype, "F16");
                    let bytes = file.tensor_data(entry).unwrap();
                    let (t, value) = if matrix {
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
                            graph
                                .new_tensor_1d_f32(shape.iter().product::<u64>() as usize, "weight")
                                .unwrap(),
                            Value::F32(
                                decode_safetensors_payload_as_f32(&name, &entry.dtype, bytes)
                                    .unwrap(),
                            ),
                        )
                    };
                    graph.set_input(t).unwrap();
                    uploads.push((t, value));
                    t
                };
                let weights = ConvolutionWeights {
                    in_weight: t(
                        "in_proj.weight",
                        &[(2 * channels) as u64, channels as u64],
                        true,
                    ),
                    in_bias: t("in_proj.bias", &[(2 * channels) as u64], false),
                    depthwise_weight: t("depthwise_conv.weight", &[channels as u64, 1, 5], false),
                    depthwise_bias: t("depthwise_conv.bias", &[channels as u64], false),
                    mean_weight: t("weighted_mean.weights", &[channels as u64], false),
                    out_weight: t("out_proj.weight", &[channels as u64, channels as u64], true),
                    out_bias: t("out_proj.bias", &[channels as u64], false),
                };
                let result = streaming_convolution(
                    &graph,
                    input,
                    one,
                    weights,
                    channels,
                    geometry,
                    ConvolutionCache {
                        mean,
                        convolution: conv,
                    },
                    context,
                    future_masks,
                    Activation::Silu,
                )
                .unwrap();
                let tensors = [
                    result.output,
                    result.next.mean.unwrap(),
                    result.next.convolution,
                ];
                for t in tensors {
                    graph.set_output(t).unwrap();
                }
                for (t, v) in uploads {
                    match v {
                        Value::F16(v) => graph.set_f16_bits_slice(t, &v, "weight").unwrap(),
                        Value::F32(v) => graph.set_f32_slice(t, &v, "input").unwrap(),
                    }
                }
                let actual = graph
                    .compute_outputs_f32(&[
                        (tensors[0], frames * channels),
                        (tensors[1], result.cache_frames * channels),
                        (tensors[2], 2 * channels),
                    ])
                    .unwrap();
                for (j, suffix) in ["output", "next-mean", "next-conv"].into_iter().enumerate() {
                    let expected = read(&reference.join(format!("{label}-{suffix}.f32")));
                    assert_eq!(actual[j].len(), expected.len());
                    assert!(
                        actual[j].iter().all(|v| v.is_finite())
                            && expected.iter().all(|v| v.is_finite())
                    );
                    let max = actual[j]
                        .iter()
                        .zip(expected)
                        .map(|(&a, b)| (a - b).abs())
                        .fold(0_f32, f32::max);
                    largest[j] = largest[j].max(max);
                    assert!(max < 0.000_5, "{label} {suffix} error {max}");
                }
                past_means[slot] = Some(actual[1].clone());
                past_conv[slot] = actual[2].clone();
            }
        }
        eprintln!(
            "stream convolution chunk={chunk} steps={} stack_inputs=2 max_abs={largest:?}",
            steps.len()
        );
    }
}
