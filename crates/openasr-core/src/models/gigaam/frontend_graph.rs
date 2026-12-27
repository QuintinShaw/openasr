//! Causal, single-sequence GigaAM-v4 Conv2D/ConvNeXt embedding graph.

use super::stack::{EncoderStack, offline_encoder_from_embeddings};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error,
    GgmlCpuTensor as Tensor,
};

#[derive(Clone, Copy)]
pub(crate) struct Conv2d<'a> {
    pub weight: Tensor<'a>,
    pub bias: Tensor<'a>,
}
#[derive(Clone, Copy)]
pub(crate) struct FrontendWeights<'a> {
    pub conv1: Conv2d<'a>,
    pub conv2: Conv2d<'a>,
    pub conv3: Conv2d<'a>,
    pub depthwise: Conv2d<'a>,
    pub pointwise1: Conv2d<'a>,
    pub pointwise2: Conv2d<'a>,
    pub out_weight: Tensor<'a>,
    pub out_bias: Tensor<'a>,
}

#[derive(Clone, Copy)]
pub(crate) struct FrontendOutput<'a> {
    #[cfg(test)]
    pub conv1: Tensor<'a>,
    #[cfg(test)]
    pub conv2: Tensor<'a>,
    #[cfg(test)]
    pub conv3: Tensor<'a>,
    #[cfg(test)]
    pub convnext: Tensor<'a>,
    pub embeddings: Tensor<'a>,
    pub frames: usize,
    pub valid_frames: usize,
}
fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::UnsupportedInputs {
        reason: "gigaam frontend dimension overflow",
    })
}

/// `x` has [frequency, time, channels, 1] layout. Construct leading zeros
/// from ggml's zero-pad op rather than multiplying possibly non-finite input.
fn pad_time<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    freq: usize,
    frames: usize,
    channels: usize,
    extra: usize,
    left: bool,
) -> Result<Tensor<'a>, Error> {
    if extra == 0 {
        return Ok(x);
    }
    let time = graph.cont(graph.permute(x, 1, 0, 2, 3)?)?;
    let amount = i32::try_from(extra).map_err(|_| Error::UnsupportedInputs {
        reason: "gigaam frontend padding exceeds ggml limit",
    })?;
    let padded = graph.pad_first_axis_f32(time, amount)?;
    let time = if left {
        let total = frames.checked_add(extra).ok_or(Error::UnsupportedInputs {
            reason: "gigaam frontend padded length overflow",
        })?;
        let nb1 = mul(total, 4)?;
        let nb2 = mul(nb1, freq)?;
        let nb3 = mul(nb2, channels)?;
        let zeros = graph.view_4d(
            padded,
            extra,
            freq,
            channels,
            1,
            nb1,
            nb2,
            nb3,
            mul(frames, 4)?,
        )?;
        graph.concat(graph.cont(zeros)?, time, 0)?
    } else {
        padded
    };
    graph.cont(graph.permute(time, 1, 0, 2, 3)?)
}

pub(super) fn mask_time<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    freq: usize,
    frames: usize,
    valid: usize,
    channels: usize,
) -> Result<Tensor<'a>, Error> {
    if valid == frames {
        return Ok(x);
    }
    let nb1 = mul(freq, 4)?;
    let nb2 = mul(nb1, frames)?;
    let nb3 = mul(nb2, channels)?;
    let valid_x = graph.cont(graph.view_4d(x, freq, valid, channels, 1, nb1, nb2, nb3, 0)?)?;
    pad_time(graph, valid_x, freq, valid, channels, frames - valid, false)
}

// Direct Metal convolution's simdgroup path narrows F32 activations to F16.
// Use F32 patches and request F32 matmul source precision for this frontend.
fn metal_f32_conv<'a>(
    g: &Graph<'a>,
    x: Tensor<'a>,
    w: Conv2d<'a>,
    freq: usize,
    frames: usize,
    ic: usize,
    oc: usize,
    k: usize,
    stride: usize,
    pf: usize,
    pt: usize,
) -> Result<Tensor<'a>, Error> {
    let axis = |n: usize, p: usize| -> Result<usize, Error> {
        n.checked_add(mul(p, 2)?)
            .and_then(|v| v.checked_sub(k))
            .and_then(|v| v.checked_div(stride))
            .and_then(|v| v.checked_add(1))
            .ok_or(Error::UnsupportedInputs {
                reason: "gigaam convolution shape overflow",
            })
    };
    let out_f = axis(freq, pf)?;
    let out_t = axis(frames, pt)?;
    let kernel = g.reshape_4d(w.weight, k, k, ic, oc)?;
    let patches = g.im2col_2d_f32(kernel, x, [stride, stride], [pf, pt], [1, 1])?;
    let width = mul(mul(k, k)?, ic)?;
    let patches = g.reshape_2d(patches, width, mul(out_f, out_t)?)?;
    let weights = g.reshape_2d(kernel, width, oc)?;
    let result = g.mul_mat_with_f32_rhs(patches, weights)?;
    let result = g.reshape_4d(result, out_f, out_t, 1, oc)?;
    let result = g.cont(g.permute(result, 0, 1, 3, 2)?)?;
    g.add(result, g.reshape_4d(w.bias, 1, 1, oc, 1)?)
}

/// Preserve F32 frontend inputs on Metal without unpacking native weight matrices.
pub(super) fn output_projection<'a>(
    g: &Graph<'a>,
    weight: Tensor<'a>,
    x: Tensor<'a>,
) -> Result<Tensor<'a>, Error> {
    if g.backend_kind() == GgmlCpuGraphBackend::Metal {
        g.mul_mat_with_f32_rhs(weight, x)
    } else {
        g.mul_mat(weight, x)
    }
}

pub(super) fn conv<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    w: Conv2d<'a>,
    freq: usize,
    frames: usize,
    input_channels: usize,
    output_channels: usize,
    kernel: usize,
    stride: usize,
    pad_freq: usize,
    pad_time: usize,
    depthwise: bool,
) -> Result<Tensor<'a>, Error> {
    if graph.backend_kind() == GgmlCpuGraphBackend::Metal && !depthwise {
        return metal_f32_conv(
            graph,
            x,
            w,
            freq,
            frames,
            input_channels,
            output_channels,
            kernel,
            stride,
            pad_freq,
            pad_time,
        );
    }
    let input_per_group = if depthwise { 1 } else { input_channels };
    let weight = graph.reshape_4d(w.weight, kernel, kernel, input_per_group, output_channels)?;
    let y = if depthwise {
        graph.depthwise_conv_2d(weight, x, stride, stride, pad_freq, pad_time, 1, 1)?
    } else {
        graph.conv_2d_direct(weight, x, stride, stride, pad_freq, pad_time, 1, 1)?
    };
    let bias = graph.reshape_4d(w.bias, 1, 1, output_channels, 1)?;
    graph.add(y, bias)
}

/// Input is frame-major F32 log-mel `[64, frames]`. Only the checkpoint's
/// SiLU causal frontend is represented; the checkpoint's quantized out matrix
/// remains a native `mul_mat` operand.
pub(crate) fn causal_frontend<'a>(
    graph: &Graph<'a>,
    features: Tensor<'a>,
    w: FrontendWeights<'a>,
    frames: usize,
    valid_frames: usize,
) -> Result<FrontendOutput<'a>, Error> {
    if frames == 0 || valid_frames == 0 || valid_frames > frames {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam frontend requires nonempty valid frame prefix",
        });
    }
    // Check arithmetic before issuing native convolution operations.
    let _ = frames
        .checked_add(2)
        .and_then(|n| n.checked_mul(64))
        .and_then(|n| n.checked_mul(64))
        .ok_or(Error::UnsupportedInputs {
            reason: "gigaam frontend shape overflow",
        })?;
    let x = graph.reshape_4d(features, 64, frames, 1, 1)?;
    let x = mask_time(graph, x, 64, frames, valid_frames, 1)?;
    let x = pad_time(graph, x, 64, frames, 1, 2, true)?;
    let x = conv(graph, x, w.conv1, 64, frames + 2, 1, 16, 3, 1, 1, 0, false)?;
    let x = graph.reshape_4d(x, 64, frames, 16, 1)?;
    let x = mask_time(graph, graph.silu(x)?, 64, frames, valid_frames, 16)?;
    #[cfg(test)]
    let conv1 = x;
    let frames2 = frames.div_ceil(2);
    let valid2 = valid_frames.div_ceil(2);
    let x = conv(graph, x, w.conv2, 64, frames, 16, 32, 3, 2, 0, 1, false)?;
    let x = graph.reshape_4d(x, 31, frames2, 32, 1)?;
    let x = mask_time(graph, graph.silu(x)?, 31, frames2, valid2, 32)?;
    #[cfg(test)]
    let conv2 = x;
    let frames3 = frames2.div_ceil(2);
    let valid3 = valid2.div_ceil(2);
    let x = conv(graph, x, w.conv3, 31, frames2, 32, 64, 3, 2, 0, 1, false)?;
    let x = graph.reshape_4d(x, 15, frames3, 64, 1)?;
    let x = mask_time(graph, graph.silu(x)?, 15, frames3, valid3, 64)?;
    #[cfg(test)]
    let conv3 = x;
    let y = pad_time(graph, x, 15, frames3, 64, 2, true)?;
    let y = conv(
        graph,
        y,
        w.depthwise,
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
        w.pointwise1,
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
        w.pointwise2,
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
    #[cfg(test)]
    let convnext = x;
    let x = graph.cont(graph.permute(x, 0, 2, 1, 3)?)?;
    let x = graph.reshape_2d(x, 960, frames3)?;
    let x = output_projection(graph, w.out_weight, x)?;
    let x = graph.reshape_2d(x, 768, frames3)?;
    let x = graph.add(x, graph.reshape_1d(w.out_bias, 768)?)?;
    let x = graph.reshape_4d(x, 768, frames3, 1, 1)?;
    let embeddings =
        graph.reshape_2d(mask_time(graph, x, 768, frames3, valid3, 1)?, 768, frames3)?;
    Ok(FrontendOutput {
        #[cfg(test)]
        conv1,
        #[cfg(test)]
        conv2,
        #[cfg(test)]
        conv3,
        #[cfg(test)]
        convnext,
        embeddings,
        frames: frames3,
        valid_frames: valid3,
    })
}

pub(crate) fn offline_logmel_encoder<'a>(
    graph: &Graph<'a>,
    features: Tensor<'a>,
    one: Tensor<'a>,
    frontend: FrontendWeights<'a>,
    frames: usize,
    valid_frames: usize,
    stacks: [&EncoderStack<'a>; 3],
    output_scale: f32,
    output_eps: f32,
) -> Result<Tensor<'a>, Error> {
    let embed = causal_frontend(graph, features, frontend, frames, valid_frames)?;
    offline_encoder_from_embeddings(
        graph,
        embed.embeddings,
        one,
        768,
        embed.frames,
        embed.valid_frames,
        stacks,
        output_scale,
        output_eps,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
    use crate::models::local_source_import::{
        SafetensorsFile, decode_safetensors_payload_as_f16_bits, decode_safetensors_payload_as_f32,
    };

    #[test]
    fn time_padding_and_valid_prefix_are_channel_and_frequency_safe() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let x = graph.new_tensor_4d_f32(2, 3, 2, 1, "x").unwrap();
        graph.set_input(x).unwrap();
        let left = pad_time(&graph, x, 2, 3, 2, 2, true).unwrap();
        let masked = mask_time(&graph, x, 2, 3, 2, 2).unwrap();
        graph.set_output(left).unwrap();
        graph.set_output(masked).unwrap();
        graph
            .set_f32_slice(x, &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.], "x")
            .unwrap();
        let results = graph
            .compute_outputs_f32(&[(left, 20), (masked, 12)])
            .unwrap();
        assert_eq!(
            results[0],
            vec![
                0., 0., 0., 0., 1., 2., 3., 4., 5., 6., 0., 0., 0., 0., 7., 8., 9., 10., 11., 12.
            ]
        );
        assert_eq!(
            results[1],
            vec![1., 2., 3., 4., 0., 0., 7., 8., 9., 10., 0., 0.]
        );
    }

    #[test]
    fn frontend_rejects_invalid_lengths_before_building_graph() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let graph = runner.start_graph();
        let x = graph.new_tensor_1d_f32(1, "x").unwrap();
        let conv = Conv2d { weight: x, bias: x };
        let weights = FrontendWeights {
            conv1: conv,
            conv2: conv,
            conv3: conv,
            depthwise: conv,
            pointwise1: conv,
            pointwise2: conv,
            out_weight: x,
            out_bias: x,
        };
        for (frames, valid) in [(0, 0), (2, 0), (2, 3), (usize::MAX, 1)] {
            assert!(causal_frontend(&graph, x, weights, frames, valid).is_err());
        }
    }

    #[test]
    #[ignore = "requires official checkpoint and real-audio log-mel reference"]
    fn official_audio_frontend_stages_match_pytorch() {
        enum Values {
            F16(Vec<u16>),
            F32(Vec<f32>),
        }
        let path = std::env::var("GIGAAM_FRONTEND_CHECKPOINT").unwrap();
        let reference =
            std::path::PathBuf::from(std::env::var("GIGAAM_AUDIO_REFERENCE_DIR").unwrap());
        let file = SafetensorsFile::open(path).unwrap();
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reference.join("shape.json")).unwrap()).unwrap();
        let frames = metadata["frames"].as_u64().unwrap() as usize;
        let valid_frames = metadata["valid_frames"].as_u64().unwrap_or(frames as u64) as usize;
        let out_valid = metadata["encoder_frames"].as_u64().unwrap() as usize;
        let out_frames = frames.div_ceil(4);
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
            "frontend graph requested={backend:?} actual={:?} device={} scheduler=false",
            runner.backend_kind(),
            runner.backend_label()
        );
        let mut graph = runner.start_graph();
        let mut uploads = Vec::new();
        let bytes = std::fs::read(reference.join("logmel.f32")).unwrap();
        assert_eq!(bytes.len(), frames * 64 * 4);
        let data: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let x = graph.new_tensor_2d_f32(64, frames, "logmel").unwrap();
        graph.set_input(x).unwrap();
        uploads.push((x, Values::F32(data)));
        let mut load = |name: &str, shape: &[u64], matrix: bool| {
            let name = format!("model.encoder.encoder_embed.{name}");
            let t = file.tensor(&name).unwrap();
            assert_eq!(t.shape, shape);
            assert_eq!(t.dtype, "F16");
            let bytes = file.tensor_data(t).unwrap();
            let (tensor, values) = if matrix {
                (
                    graph
                        .new_tensor_2d_f16(shape[1] as usize, shape[0] as usize, "matrix")
                        .unwrap(),
                    Values::F16(
                        decode_safetensors_payload_as_f16_bits(&name, &t.dtype, bytes).unwrap(),
                    ),
                )
            } else {
                let n = shape.iter().product::<u64>() as usize;
                (
                    graph.new_tensor_1d_f32(n, "vector").unwrap(),
                    Values::F32(decode_safetensors_payload_as_f32(&name, &t.dtype, bytes).unwrap()),
                )
            };
            graph.set_input(tensor).unwrap();
            uploads.push((tensor, values));
            tensor
        };
        let conv1 = Conv2d {
            weight: load("conv1.weight", &[16, 1, 3, 3], false),
            bias: load("conv1.bias", &[16], false),
        };
        let conv2 = Conv2d {
            weight: load("conv2.weight", &[32, 16, 3, 3], false),
            bias: load("conv2.bias", &[32], false),
        };
        let conv3 = Conv2d {
            weight: load("conv3.weight", &[64, 32, 3, 3], false),
            bias: load("conv3.bias", &[64], false),
        };
        let depthwise = Conv2d {
            weight: load("convnext.depthwise_conv.weight", &[64, 1, 3, 3], false),
            bias: load("convnext.depthwise_conv.bias", &[64], false),
        };
        let pointwise1 = Conv2d {
            weight: load("convnext.pointwise_conv1.weight", &[192, 64, 1, 1], false),
            bias: load("convnext.pointwise_conv1.bias", &[192], false),
        };
        let pointwise2 = Conv2d {
            weight: load("convnext.pointwise_conv2.weight", &[64, 192, 1, 1], false),
            bias: load("convnext.pointwise_conv2.bias", &[64], false),
        };
        let out_weight = load("out.weight", &[768, 960], true);
        let out_bias = load("out.bias", &[768], false);
        let weights = FrontendWeights {
            conv1,
            conv2,
            conv3,
            depthwise,
            pointwise1,
            pointwise2,
            out_weight,
            out_bias,
        };
        let out = causal_frontend(&graph, x, weights, frames, valid_frames).unwrap();
        assert_eq!(out.frames, out_frames);
        assert_eq!(out.valid_frames, out_valid);
        let names = [
            (out.conv1, "conv1", 64 * frames * 16),
            (out.conv2, "conv2", 31 * frames.div_ceil(2) * 32),
            (out.conv3, "conv3", 15 * out_frames * 64),
            (out.convnext, "convnext", 15 * out_frames * 64),
            (out.embeddings, "embeddings", out_frames * 768),
        ];
        let final_only = match std::env::var("GIGAAM_FRONTEND_FINAL_ONLY").as_deref() {
            Err(std::env::VarError::NotPresent) => false,
            Ok("1") => true,
            _ => panic!("unsupported frontend diagnostic mode"),
        };
        let selected: Vec<_> = names
            .into_iter()
            .filter(|(_, name, _)| !final_only || *name == "embeddings")
            .collect();
        for (tensor, _, _) in &selected {
            graph.set_output(*tensor).unwrap();
        }
        for (tensor, v) in uploads {
            match v {
                Values::F16(v) => graph.set_f16_bits_slice(tensor, &v, "weight").unwrap(),
                Values::F32(v) => graph.set_f32_slice(tensor, &v, "value").unwrap(),
            }
        }
        let specs: Vec<_> = selected.iter().map(|(t, _, n)| (*t, *n)).collect();
        let actual = graph.compute_outputs_f32(&specs).unwrap();
        let mut failed = Vec::new();
        for (values, (_, name, _)) in actual.iter().zip(selected) {
            if let Ok(dir) = std::env::var("GIGAAM_FRONTEND_DIAG_DIR") {
                let raw: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(format!("{name}.f32")), raw)
                    .unwrap();
            }
            let bytes = std::fs::read(reference.join(format!("{name}.f32"))).unwrap();
            assert_eq!(bytes.len(), values.len() * 4);
            let expected: Vec<_> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert!(values.iter().all(|v| v.is_finite()) && expected.iter().all(|v| v.is_finite()));
            let max = values
                .iter()
                .zip(expected)
                .map(|(&a, b)| (a - b).abs())
                .fold(0_f32, f32::max);
            eprintln!("official audio frontend {name} max_abs_error={max}");
            if max >= 0.000_1 {
                failed.push((name, max));
            }
        }
        assert!(
            failed.is_empty(),
            "frontend stages exceeded existing tolerance: {failed:?}"
        );
    }
}
