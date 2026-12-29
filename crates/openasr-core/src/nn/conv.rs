use crate::ggml_runtime::{GgmlCpuGraphBuilder, GgmlCpuGraphError, GgmlCpuTensor};

/// Shared conv activation vocabulary for `nn::conv`. The full set is the
/// reusable `nn/` building-block surface; not every variant is exercised by a
/// current model, but each is a supported option for new architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum ConvActivation {
    Gelu,
    GeluErf,
    Relu,
    Silu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Conv1dParams {
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Conv2dParams {
    pub stride_x: usize,
    pub stride_y: usize,
    pub padding_x: usize,
    pub padding_y: usize,
    pub dilation_x: usize,
    pub dilation_y: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConvBlockSteps {
    pub conv: &'static str,
    pub bias: &'static str,
    pub activation: &'static str,
}

/// Channel GLU on `[2 * channels, frames]`. Both halves have contiguous rows;
/// the row stride skips the other half without materializing either view.
pub(crate) fn channel_glu<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    channels: usize,
    frames: usize,
) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
    let stride =
        channels
            .checked_mul(2 * size_of::<f32>())
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "GLU row stride overflow",
            })?;
    let value = graph.view_2d(input, channels, frames, stride, 0)?;
    let gate = graph.view_2d(input, channels, frames, stride, stride / 2)?;
    graph.mul(value, graph.sigmoid(gate)?)
}

/// Same-length temporal depthwise convolution on `[channels, frames]`.
/// The packed kernel stores each channel's taps consecutively.
pub(crate) fn temporal_depthwise<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    weight: GgmlCpuTensor<'a>,
    channels: usize,
    frames: usize,
    taps: usize,
) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
    if taps.is_multiple_of(2) {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "temporal convolution requires an odd kernel",
        });
    }
    if graph.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Cpu
        && channels > 2
        && frames > 1
    {
        // The CPU channels-contiguous kernel vectorizes over channels and
        // distributes height rows, so map time to height, not width. Its
        // layout check requires nb[channel] < nb[width] < nb[height]. Width
        // is a singleton: its stride is never used to address a sample.
        let element = size_of::<f32>();
        let row = channels
            .checked_mul(element)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "depthwise row stride overflow",
            })?;
        let input = graph.view_4d(input, 1, 1, channels, frames, 2 * element, element, row, 0)?;
        let input = graph.permute(input, 3, 0, 2, 1)?;
        // Only transpose the small kernel. Its channels must be packed in
        // memory in the same order as the activation, with F32 taps for SIMD.
        let weight = graph.reshape_2d(weight, taps, channels)?;
        let weight = graph.cast(graph.transpose(weight)?, crate::ggml_runtime::GGML_TYPE_F32)?;
        let weight = graph.reshape_4d(weight, 1, channels, 1, taps)?;
        let weight = graph.permute(weight, 2, 3, 0, 1)?;
        let output = graph.depthwise_conv_2d(weight, input, 1, 1, 0, taps / 2, 1, 1)?;
        return graph.reshape_2d(graph.permute(output, 2, 1, 0, 3)?, channels, frames);
    }
    let weight = graph.reshape_4d(weight, taps, 1, 1, channels)?;
    let input = graph.cont(graph.transpose(input)?)?;
    let input = graph.reshape_4d(input, frames, 1, channels, 1)?;
    let output = graph.depthwise_conv_2d(weight, input, 1, 1, taps / 2, 0, 1, 1)?;
    let output = graph.cont(graph.permute(output, 1, 2, 0, 3)?)?;
    graph.reshape_2d(output, channels, frames)
}

pub(crate) fn reshape_bias_4d<'a, E, F>(
    graph: &GgmlCpuGraphBuilder<'a>,
    bias: GgmlCpuTensor<'a>,
    out_channels: usize,
    step: &'static str,
    map_err: F,
) -> Result<GgmlCpuTensor<'a>, E>
where
    F: Fn(&'static str, GgmlCpuGraphError) -> E + Copy,
{
    graph
        .reshape_4d(bias, 1, 1, out_channels, 1)
        .map_err(|source| map_err(step, source))
}

pub(crate) fn apply_conv_1d_bias_activation<'a, E, F>(
    graph: &GgmlCpuGraphBuilder<'a>,
    weight: GgmlCpuTensor<'a>,
    input: GgmlCpuTensor<'a>,
    bias: GgmlCpuTensor<'a>,
    params: Conv1dParams,
    activation: ConvActivation,
    steps: ConvBlockSteps,
    map_err: F,
) -> Result<GgmlCpuTensor<'a>, E>
where
    F: Fn(&'static str, GgmlCpuGraphError) -> E + Copy,
{
    let conv = graph
        .conv_1d(
            weight,
            input,
            params.stride,
            params.padding,
            params.dilation,
        )
        .map_err(|source| map_err(steps.conv, source))?;
    let conv = graph
        .add(conv, bias)
        .map_err(|source| map_err(steps.bias, source))?;
    apply_activation(graph, conv, activation, steps.activation, map_err)
}

pub(crate) fn apply_conv_2d_bias_activation<'a, E, F>(
    graph: &GgmlCpuGraphBuilder<'a>,
    weight: GgmlCpuTensor<'a>,
    input: GgmlCpuTensor<'a>,
    bias: GgmlCpuTensor<'a>,
    params: Conv2dParams,
    activation: ConvActivation,
    steps: ConvBlockSteps,
    map_err: F,
) -> Result<GgmlCpuTensor<'a>, E>
where
    F: Fn(&'static str, GgmlCpuGraphError) -> E + Copy,
{
    let conv = graph
        .conv_2d(
            weight,
            input,
            params.stride_x,
            params.stride_y,
            params.padding_x,
            params.padding_y,
            params.dilation_x,
            params.dilation_y,
        )
        .map_err(|source| map_err(steps.conv, source))?;
    let conv = graph
        .add(conv, bias)
        .map_err(|source| map_err(steps.bias, source))?;
    apply_activation(graph, conv, activation, steps.activation, map_err)
}

pub(crate) fn apply_conv_2d_depthwise_bias_activation<'a, E, F>(
    graph: &GgmlCpuGraphBuilder<'a>,
    weight: GgmlCpuTensor<'a>,
    input: GgmlCpuTensor<'a>,
    bias: GgmlCpuTensor<'a>,
    params: Conv2dParams,
    activation: Option<ConvActivation>,
    steps: ConvBlockSteps,
    map_err: F,
) -> Result<GgmlCpuTensor<'a>, E>
where
    F: Fn(&'static str, GgmlCpuGraphError) -> E + Copy,
{
    // The spatial CPU kernel otherwise converts the same half-precision
    // tap for every output pixel. Widen only the small depthwise filter.
    let weight = if graph.backend_kind() == crate::ggml_runtime::GgmlCpuGraphBackend::Cpu {
        graph
            .cast(weight, crate::ggml_runtime::GGML_TYPE_F32)
            .map_err(|source| map_err(steps.conv, source))?
    } else {
        weight
    };
    let conv = graph
        .depthwise_conv_2d(
            weight,
            input,
            params.stride_x,
            params.stride_y,
            params.padding_x,
            params.padding_y,
            params.dilation_x,
            params.dilation_y,
        )
        .map_err(|source| map_err(steps.conv, source))?;
    let conv = graph
        .add(conv, bias)
        .map_err(|source| map_err(steps.bias, source))?;
    if let Some(activation) = activation {
        apply_activation(graph, conv, activation, steps.activation, map_err)
    } else {
        Ok(conv)
    }
}

fn apply_activation<'a, E, F>(
    graph: &GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    activation: ConvActivation,
    step: &'static str,
    map_err: F,
) -> Result<GgmlCpuTensor<'a>, E>
where
    F: Fn(&'static str, GgmlCpuGraphError) -> E + Copy,
{
    match activation {
        ConvActivation::Gelu => graph.gelu(input),
        ConvActivation::GeluErf => graph.gelu_erf(input),
        ConvActivation::Relu => graph.relu(input),
        ConvActivation::Silu => graph.silu(input),
    }
    .map_err(|source| map_err(step, source))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphRunner};

    #[test]
    fn channel_glu_and_depthwise_keep_frame_and_channel_order() {
        for (channels, frames, taps) in [(1, 6, 5), (3, 1, 3), (17, 5, 5)] {
            let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Cpu,
                ..GgmlCpuGraphConfig::conservative_default()
            })
            .unwrap();
            let mut graph = runner.start_graph();
            let x = graph.new_tensor_2d_f32(2 * channels, frames, "x").unwrap();
            let w = graph.new_tensor_2d_f32(taps, channels, "w").unwrap();
            graph.set_input(x).unwrap();
            graph.set_input(w).unwrap();
            let glu = channel_glu(&graph, x, channels, frames).unwrap();
            let kernel = graph.cast_to_f16(w).unwrap();
            let out = temporal_depthwise(&graph, glu, kernel, channels, frames, taps).unwrap();
            graph.set_output(out).unwrap();
            let samples: Vec<_> = (0..2 * channels * frames)
                .map(|i| (i % 11) as f32 - 5.)
                .collect();
            let weights: Vec<_> = (0..taps * channels).map(|i| (i % 7) as f32 - 3.).collect();
            graph.set_f32_slice(x, &samples, "x").unwrap();
            graph.set_f32_slice(w, &weights, "w").unwrap();
            let values = graph.compute_output_f32(out, frames * channels).unwrap();
            for (index, actual) in values.iter().enumerate() {
                let channel = index % channels;
                let mut expected = 0.;
                for tap in 0..taps {
                    let t = index / channels + tap;
                    if (taps / 2..frames + taps / 2).contains(&t) {
                        let i = (t - taps / 2) * 2 * channels + channel;
                        let value = samples[i] / (1. + (-samples[i + channels]).exp());
                        expected += value * weights[taps * channel + tap];
                    }
                }
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "{index}: {actual} vs {expected}"
                );
            }
        }
    }
}
