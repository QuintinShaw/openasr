//! Test-only scalar oracles for Zipformer2 graph parity.

use super::encoder_ops::{apply_swoosh_l, apply_swoosh_r};
use super::encoder_weights::{
    XasrConv1dWeights, XasrConv2dWeights, XasrConvolutionModuleWeights, XasrLinearPairWeights,
    XasrLinearWithBias, XasrSelfAttentionWeightsWeights,
};

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct XasrConvolutionReferenceOutput {
    /// Frame-major `[frames, dim]`, matching ONNX conv module output.
    pub rows: Vec<f32>,
    /// Channel-major `[dim, frames]`, matching the depthwise conv module's NCT
    /// output before transpose and out projection.
    pub depthwise_rows: Vec<f32>,
    /// Channel-major `[dim, kernel / 2]` updated streaming cache.
    pub new_cache: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct XasrAttentionWeightsReferenceOutput {
    /// `[num_heads, frames, left_context + frames]`, matching ONNX Softmax
    /// without the batch axis.
    pub weights: Vec<f32>,
    /// Frame-major `[left_context, num_heads * query_head_dim]`.
    pub new_cached_key: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
struct Tensor4 {
    data: Vec<f32>,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
}

pub(crate) fn feed_forward_reference(
    weights: &XasrLinearPairWeights,
    rows: &[f32],
    frames: usize,
    dim: usize,
) -> Result<Vec<f32>, String> {
    validate_frame_rows(rows, frames, dim, "feed-forward input")?;
    let mut output = Vec::with_capacity(rows.len());
    for frame in rows.chunks_exact(dim) {
        let mut hidden = weights
            .in_proj
            .weight
            .apply(frame, Some(&weights.in_proj.bias))?;
        apply_swoosh_l(&mut hidden);
        let projected = weights
            .out_proj
            .weight
            .apply(&hidden, Some(&weights.out_proj.bias))?;
        output.extend_from_slice(&projected);
    }
    Ok(output)
}

pub(crate) fn bypass_reference(
    original_rows: &[f32],
    current_rows: &[f32],
    scale: &[f32],
    frames: usize,
    dim: usize,
) -> Result<Vec<f32>, String> {
    validate_frame_rows(original_rows, frames, dim, "bypass original input")?;
    validate_frame_rows(current_rows, frames, dim, "bypass current input")?;
    if scale.len() != dim {
        return Err(format!(
            "xasr bypass scale has {} values, expected {dim}",
            scale.len()
        ));
    }
    let mut output = vec![0.0_f32; original_rows.len()];
    for frame in 0..frames {
        for (c, &scale) in scale.iter().enumerate().take(dim) {
            let idx = frame * dim + c;
            output[idx] = original_rows[idx] + (current_rows[idx] - original_rows[idx]) * scale;
        }
    }
    Ok(output)
}

pub(crate) fn self_attention_weights_streaming_reference(
    weights: &XasrSelfAttentionWeightsWeights,
    rows: &[f32],
    frames: usize,
    dim: usize,
    num_heads: usize,
    query_head_dim: usize,
    left_context_len: usize,
    cached_key: Option<&[f32]>,
    key_padding_mask: Option<&[bool]>,
) -> Result<XasrAttentionWeightsReferenceOutput, String> {
    validate_frame_rows(rows, frames, dim, "attention weights input")?;
    let query_dim = num_heads
        .checked_mul(query_head_dim)
        .ok_or("xasr attention query dim overflow")?;
    let pos_output_dim = weights.linear_pos.output_dim;
    if pos_output_dim == 0 {
        return Err("xasr attention linear_pos output dim must be > 0".to_string());
    }
    if !pos_output_dim.is_multiple_of(num_heads) {
        return Err(format!(
            "xasr attention pos output dim {pos_output_dim} not divisible by heads {num_heads}"
        ));
    }
    let pos_head_dim = pos_output_dim / num_heads;
    let expected_in_proj_output = 2 * query_dim + pos_output_dim;
    if weights.in_proj.weight.output_dim != expected_in_proj_output {
        return Err(format!(
            "xasr attention in_proj output dim {}, expected {expected_in_proj_output}",
            weights.in_proj.weight.output_dim
        ));
    }

    let k_len = left_context_len + frames;
    if let Some(mask) = key_padding_mask
        && mask.len() != k_len
    {
        return Err(format!(
            "xasr attention key padding mask has {} entries, expected {k_len}",
            mask.len()
        ));
    }

    let mut q = vec![0.0_f32; frames * query_dim];
    let mut current_k = vec![0.0_f32; frames * query_dim];
    let mut p = vec![0.0_f32; frames * pos_output_dim];
    for (t, frame) in rows.chunks_exact(dim).enumerate() {
        let projected = weights
            .in_proj
            .weight
            .apply(frame, Some(&weights.in_proj.bias))?;
        q[t * query_dim..(t + 1) * query_dim].copy_from_slice(&projected[..query_dim]);
        current_k[t * query_dim..(t + 1) * query_dim]
            .copy_from_slice(&projected[query_dim..2 * query_dim]);
        p[t * pos_output_dim..(t + 1) * pos_output_dim]
            .copy_from_slice(&projected[2 * query_dim..]);
    }

    let cached_key = match cached_key {
        Some(cache) => {
            if cache.len() != left_context_len * query_dim {
                return Err(format!(
                    "xasr attention cached_key has {} values, expected {}",
                    cache.len(),
                    left_context_len * query_dim
                ));
            }
            cache.to_vec()
        }
        None => vec![0.0; left_context_len * query_dim],
    };
    let mut all_keys = vec![0.0_f32; k_len * query_dim];
    all_keys[..cached_key.len()].copy_from_slice(&cached_key);
    all_keys[cached_key.len()..].copy_from_slice(&current_k);
    let new_cached_key =
        all_keys[frames * query_dim..(frames + left_context_len) * query_dim].to_vec();

    let pos_dim = weights.linear_pos.input_dim;
    let pos_head_dim_from_weight = weights.linear_pos.output_dim / num_heads;
    if pos_head_dim_from_weight != pos_head_dim {
        return Err(format!(
            "xasr attention linear_pos output/head dim {pos_head_dim_from_weight}, expected {pos_head_dim}"
        ));
    }
    let pos_embedding = compact_relative_positional_encoding(frames, left_context_len, pos_dim);
    let mut projected_pos =
        Vec::with_capacity((left_context_len + 2 * frames - 1) * pos_output_dim);
    for row in pos_embedding.chunks_exact(pos_dim) {
        let projected = weights.linear_pos.apply(row, None)?;
        projected_pos.extend_from_slice(&projected);
    }

    let mut attn = vec![0.0_f32; num_heads * frames * k_len];
    for head in 0..num_heads {
        for target in 0..frames {
            for source in 0..k_len {
                let mut score = 0.0_f32;
                for i in 0..query_head_dim {
                    let q_idx = target * query_dim + head * query_head_dim + i;
                    let k_idx = source * query_dim + head * query_head_dim + i;
                    score += q[q_idx] * all_keys[k_idx];
                }
                let relative = frames - 1 - target + source;
                for i in 0..pos_head_dim {
                    let p_idx = target * pos_output_dim + head * pos_head_dim + i;
                    let pos_idx = relative * pos_output_dim + head * pos_head_dim + i;
                    score += p[p_idx] * projected_pos[pos_idx];
                }
                if key_padding_mask.is_some_and(|mask| mask[source]) {
                    score = -1000.0;
                }
                attn[(head * frames + target) * k_len + source] = score;
            }
        }
    }
    softmax_last_dim(&mut attn, k_len)?;
    Ok(XasrAttentionWeightsReferenceOutput {
        weights: attn,
        new_cached_key,
    })
}

pub(crate) fn convolution_module_streaming_reference(
    weights: &XasrConvolutionModuleWeights,
    rows: &[f32],
    frames: usize,
    dim: usize,
    cache: Option<&[f32]>,
    padding_mask: Option<&[bool]>,
) -> Result<XasrConvolutionReferenceOutput, String> {
    validate_frame_rows(rows, frames, dim, "convolution module input")?;
    if let Some(mask) = padding_mask
        && mask.len() != frames
    {
        return Err(format!(
            "xasr convolution padding mask has {} entries, expected {frames}",
            mask.len()
        ));
    }

    let mut gated = vec![0.0_f32; frames * dim];
    for (t, frame) in rows.chunks_exact(dim).enumerate() {
        let projected = weights
            .in_proj
            .weight
            .apply(frame, Some(&weights.in_proj.bias))?;
        if projected.len() != 2 * dim {
            return Err(format!(
                "xasr convolution in_proj produced {}, expected {}",
                projected.len(),
                2 * dim
            ));
        }
        for c in 0..dim {
            gated[t * dim + c] = projected[c] * sigmoid(projected[dim + c]);
        }
    }

    let mut channel_major = vec![0.0_f32; dim * frames];
    for t in 0..frames {
        let masked = padding_mask.is_some_and(|mask| mask[t]);
        for c in 0..dim {
            channel_major[c * frames + t] = if masked { 0.0 } else { gated[t * dim + c] };
        }
    }

    let kernel = weights.depthwise_chunkwise_conv.weight.dims[0];
    let left_pad = kernel / 2;
    let expected_cache_len = dim * left_pad;
    let cache = match cache {
        Some(cache) => {
            if cache.len() != expected_cache_len {
                return Err(format!(
                    "xasr convolution cache has {} values, expected {expected_cache_len}",
                    cache.len()
                ));
            }
            cache.to_vec()
        }
        None => vec![0.0; expected_cache_len],
    };

    let mut cached_input = vec![0.0_f32; dim * (left_pad + frames)];
    for c in 0..dim {
        let dst = c * (left_pad + frames);
        let cache_src = c * left_pad;
        cached_input[dst..dst + left_pad].copy_from_slice(&cache[cache_src..cache_src + left_pad]);
        let frame_dst = dst + left_pad;
        let frame_src = c * frames;
        cached_input[frame_dst..frame_dst + frames]
            .copy_from_slice(&channel_major[frame_src..frame_src + frames]);
    }
    let mut new_cache = vec![0.0_f32; expected_cache_len];
    for c in 0..dim {
        let src = c * (left_pad + frames) + frames;
        let dst = c * left_pad;
        new_cache[dst..dst + left_pad].copy_from_slice(&cached_input[src..src + left_pad]);
    }

    let causal = depthwise_conv1d_valid_channel_major(
        &cached_input,
        dim,
        left_pad + frames,
        &weights.depthwise_causal_conv,
    )?;
    let chunk = depthwise_conv1d_same_channel_major(
        &channel_major,
        dim,
        frames,
        &weights.depthwise_chunkwise_conv,
    )?;
    let mut depthwise_rows = vec![0.0_f32; dim * frames];
    for c in 0..dim {
        for t in 0..frames {
            let idx = c * frames + t;
            depthwise_rows[idx] =
                causal[idx] + chunk[idx] * chunkwise_conv_scale(weights, c, t, frames)?;
        }
    }

    let mut transposed = vec![0.0_f32; frames * dim];
    for t in 0..frames {
        for c in 0..dim {
            transposed[t * dim + c] = depthwise_rows[c * frames + t];
        }
    }
    apply_swoosh_r(&mut transposed);
    let rows = apply_linear_to_rows(&weights.out_proj, &transposed, frames, dim)?;
    Ok(XasrConvolutionReferenceOutput {
        rows,
        depthwise_rows,
        new_cache,
    })
}

fn apply_linear_to_rows(
    weights: &XasrLinearWithBias,
    rows: &[f32],
    frames: usize,
    input_dim: usize,
) -> Result<Vec<f32>, String> {
    validate_frame_rows(rows, frames, input_dim, "linear rows")?;
    let mut output = Vec::with_capacity(frames * weights.weight.output_dim);
    for frame in rows.chunks_exact(input_dim) {
        let projected = weights.weight.apply(frame, Some(&weights.bias))?;
        output.extend_from_slice(&projected);
    }
    Ok(output)
}

fn depthwise_conv1d_valid_channel_major(
    input: &[f32],
    channels: usize,
    input_len: usize,
    weights: &XasrConv1dWeights,
) -> Result<Vec<f32>, String> {
    let kernel = conv1d_kernel(weights, channels)?;
    if input.len() != channels * input_len {
        return Err(format!(
            "xasr conv1d valid input has {} values, expected {}",
            input.len(),
            channels * input_len
        ));
    }
    if input_len < kernel {
        return Err(format!(
            "xasr conv1d valid kernel {kernel} exceeds input len {input_len}"
        ));
    }
    let output_len = input_len - kernel + 1;
    let mut output = vec![0.0_f32; channels * output_len];
    for c in 0..channels {
        for t in 0..output_len {
            let mut sum = weights.bias[c];
            for k in 0..kernel {
                sum += input[c * input_len + t + k] * weights.weight.values[c * kernel + k];
            }
            output[c * output_len + t] = sum;
        }
    }
    Ok(output)
}

fn depthwise_conv1d_same_channel_major(
    input: &[f32],
    channels: usize,
    input_len: usize,
    weights: &XasrConv1dWeights,
) -> Result<Vec<f32>, String> {
    let kernel = conv1d_kernel(weights, channels)?;
    if input.len() != channels * input_len {
        return Err(format!(
            "xasr conv1d same input has {} values, expected {}",
            input.len(),
            channels * input_len
        ));
    }
    let pad = kernel / 2;
    let mut output = vec![0.0_f32; channels * input_len];
    for c in 0..channels {
        for t in 0..input_len {
            let mut sum = weights.bias[c];
            for k in 0..kernel {
                let Some(input_t) = (t + k).checked_sub(pad) else {
                    continue;
                };
                if input_t >= input_len {
                    continue;
                }
                sum += input[c * input_len + input_t] * weights.weight.values[c * kernel + k];
            }
            output[c * input_len + t] = sum;
        }
    }
    Ok(output)
}

fn conv1d_kernel(weights: &XasrConv1dWeights, channels: usize) -> Result<usize, String> {
    let [kernel, in_per_group, out_channels]: [usize; 3] =
        weights.weight.dims.as_slice().try_into().map_err(|_| {
            format!(
                "xasr conv1d '{}' expected rank 3, got {:?}",
                weights.weight.name, weights.weight.dims
            )
        })?;
    if in_per_group != 1 || out_channels != channels || weights.bias.len() != channels {
        return Err(format!(
            "xasr conv1d '{}' expected depthwise dims [{kernel},1,{channels}], got {:?} with bias {}",
            weights.weight.name,
            weights.weight.dims,
            weights.bias.len()
        ));
    }
    if weights.weight.values.len() != channels * kernel {
        return Err(format!(
            "xasr conv1d '{}' has {} weight values, expected {}",
            weights.weight.name,
            weights.weight.values.len(),
            channels * kernel
        ));
    }
    Ok(kernel)
}

fn chunkwise_conv_scale(
    weights: &XasrConvolutionModuleWeights,
    channel: usize,
    frame: usize,
    chunk_size: usize,
) -> Result<f32, String> {
    let dims = &weights.chunkwise_conv_scale.dims;
    if dims
        != &[
            2,
            weights.depthwise_chunkwise_conv.weight.dims[2],
            weights.depthwise_chunkwise_conv.weight.dims[0],
        ]
    {
        return Err(format!(
            "xasr chunkwise_conv_scale has dims {:?}, expected [2, {}, {}]",
            dims,
            weights.depthwise_chunkwise_conv.weight.dims[2],
            weights.depthwise_chunkwise_conv.weight.dims[0]
        ));
    }
    let channels = dims[1];
    let kernel = dims[2];
    let values = &weights.chunkwise_conv_scale.values;
    let left = if frame < kernel {
        values[channel * kernel + frame]
    } else {
        0.0
    };
    let right_base = channels * kernel;
    let right = if chunk_size < kernel {
        values[right_base + channel * kernel + kernel - chunk_size + frame]
    } else {
        let pad = chunk_size - kernel;
        if frame >= pad {
            values[right_base + channel * kernel + frame - pad]
        } else {
            0.0
        }
    };
    Ok(1.0 + left + right)
}

fn validate_frame_rows(rows: &[f32], frames: usize, dim: usize, name: &str) -> Result<(), String> {
    if rows.len() != frames * dim {
        return Err(format!(
            "xasr {name} has {} values, expected {}",
            rows.len(),
            frames * dim
        ));
    }
    Ok(())
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn softmax_last_dim(values: &mut [f32], width: usize) -> Result<(), String> {
    if width == 0 {
        return Err("xasr softmax width must be > 0".to_string());
    }
    if !values.len().is_multiple_of(width) {
        return Err(format!(
            "xasr softmax input has {} values, not divisible by width {width}",
            values.len()
        ));
    }
    for row in values.chunks_exact_mut(width) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        for value in row.iter_mut() {
            *value = (*value - max).exp();
            sum += *value;
        }
        if sum == 0.0 || !sum.is_finite() {
            return Err("xasr softmax produced non-finite normalization".to_string());
        }
        for value in row.iter_mut() {
            *value /= sum;
        }
    }
    Ok(())
}

fn compact_relative_positional_encoding(
    frames: usize,
    left_context_len: usize,
    embed_dim: usize,
) -> Vec<f32> {
    debug_assert!(embed_dim.is_multiple_of(2));
    let total_context = frames + left_context_len;
    let seq_len = left_context_len + 2 * frames - 1;
    let compression_length = (embed_dim as f32).sqrt();
    let length_scale = embed_dim as f32 / (2.0 * std::f32::consts::PI);
    let mut output = vec![0.0_f32; seq_len * embed_dim];
    for row in 0..seq_len {
        let offset = row as isize - (total_context as isize - 1);
        let sign = (offset as f32).signum();
        let abs = (offset as f32).abs();
        let compressed =
            compression_length * sign * ((abs + compression_length).ln() - compression_length.ln());
        let atan = (compressed / length_scale).atan();
        for i in 0..embed_dim / 2 {
            let value = atan * (i + 1) as f32;
            output[row * embed_dim + 2 * i] = value.cos();
            output[row * embed_dim + 2 * i + 1] = value.sin();
        }
        output[row * embed_dim + embed_dim - 1] = 1.0;
    }
    output
}

fn conv2d_nchw(
    input: &Tensor4,
    weights: &XasrConv2dWeights,
    stride_h: usize,
    stride_w: usize,
    pads: (usize, usize, usize, usize),
    groups: usize,
) -> Result<Tensor4, String> {
    let [kernel_w, kernel_h, in_per_group, out_channels]: [usize; 4] =
        weights.weight.dims.as_slice().try_into().map_err(|_| {
            format!(
                "xasr conv2d '{}' expected rank 4, got {:?}",
                weights.weight.name, weights.weight.dims
            )
        })?;
    if groups == 0 || !input.c.is_multiple_of(groups) || !out_channels.is_multiple_of(groups) {
        return Err(format!(
            "xasr conv2d '{}' invalid groups {groups} for input {} output {out_channels}",
            weights.weight.name, input.c
        ));
    }
    if input.c / groups != in_per_group {
        return Err(format!(
            "xasr conv2d '{}' has in_per_group {in_per_group}, expected {}",
            weights.weight.name,
            input.c / groups
        ));
    }
    let (pad_top, pad_left, pad_bottom, pad_right) = pads;
    let padded_h = input.h + pad_top + pad_bottom;
    let padded_w = input.w + pad_left + pad_right;
    if padded_h < kernel_h || padded_w < kernel_w {
        return Err(format!(
            "xasr conv2d '{}' kernel [{kernel_h},{kernel_w}] exceeds padded input [{padded_h},{padded_w}]",
            weights.weight.name
        ));
    }
    let out_h = (padded_h - kernel_h) / stride_h + 1;
    let out_w = (padded_w - kernel_w) / stride_w + 1;
    let mut out = Tensor4 {
        data: vec![0.0; input.n * out_channels * out_h * out_w],
        n: input.n,
        c: out_channels,
        h: out_h,
        w: out_w,
    };
    let out_per_group = out_channels / groups;
    for n in 0..input.n {
        for oc in 0..out_channels {
            let group = oc / out_per_group;
            let input_base = group * in_per_group;
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut sum = weights.bias[oc];
                    for icg in 0..in_per_group {
                        let ic = input_base + icg;
                        for kh in 0..kernel_h {
                            let ih_padded = oh * stride_h + kh;
                            if ih_padded < pad_top {
                                continue;
                            }
                            let ih = ih_padded - pad_top;
                            if ih >= input.h {
                                continue;
                            }
                            for kw in 0..kernel_w {
                                let iw_padded = ow * stride_w + kw;
                                if iw_padded < pad_left {
                                    continue;
                                }
                                let iw = iw_padded - pad_left;
                                if iw >= input.w {
                                    continue;
                                }
                                let weight = weights.weight.values
                                    [(((oc * in_per_group + icg) * kernel_h + kh) * kernel_w) + kw];
                                sum += input.get(n, ic, ih, iw) * weight;
                            }
                        }
                    }
                    out.set(n, oc, oh, ow, sum);
                }
            }
        }
    }
    Ok(out)
}

impl Tensor4 {
    fn validate_len(&self, name: &str) -> Result<(), String> {
        let expected = self.n * self.c * self.h * self.w;
        if self.data.len() == expected {
            return Ok(());
        }
        Err(format!(
            "xasr tensor '{name}' has {} values, expected {expected}",
            self.data.len()
        ))
    }

    fn get(&self, n: usize, c: usize, h: usize, w: usize) -> f32 {
        self.data[((n * self.c + c) * self.h + h) * self.w + w]
    }

    fn set(&mut self, n: usize, c: usize, h: usize, w: usize, value: f32) {
        self.data[((n * self.c + c) * self.h + h) * self.w + w] = value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv2d_groups_match_manual_depthwise_reference() {
        let input = Tensor4 {
            data: vec![
                1.0, 2.0, 3.0, //
                4.0, 5.0, 6.0, //
                10.0, 20.0, 30.0, //
                40.0, 50.0, 60.0,
            ],
            n: 1,
            c: 2,
            h: 2,
            w: 3,
        };
        let weights = XasrConv2dWeights {
            weight: crate::models::xasr_zipformer::weights::NamedTensor {
                name: "dw".to_string(),
                dims: vec![2, 1, 1, 2],
                values: vec![1.0, 2.0, 10.0, 20.0],
            },
            bias: vec![0.5, 1.0],
        };
        let out = conv2d_nchw(&input, &weights, 1, 1, (0, 0, 0, 0), 2).unwrap();
        assert_eq!(
            out.data,
            vec![5.5, 8.5, 14.5, 17.5, 501.0, 801.0, 1401.0, 1701.0]
        );
        assert_eq!((out.n, out.c, out.h, out.w), (1, 2, 2, 2));
    }

    #[test]
    fn conv1d_depthwise_valid_and_same_match_manual_reference() {
        let weights = XasrConv1dWeights {
            weight: crate::models::xasr_zipformer::weights::NamedTensor {
                name: "dw1d".to_string(),
                dims: vec![3, 1, 2],
                values: vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            },
            bias: vec![0.5, 1.0],
        };
        let input = vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];

        let valid = depthwise_conv1d_valid_channel_major(&input, 2, 4, &weights).unwrap();
        assert_eq!(valid, vec![14.5, 20.5, 1401.0, 2001.0]);

        let same = depthwise_conv1d_same_channel_major(&input, 2, 4, &weights).unwrap();
        assert_eq!(
            same,
            vec![8.5, 14.5, 20.5, 11.5, 801.0, 1401.0, 2001.0, 1101.0]
        );
    }

    #[test]
    fn compact_relative_positional_encoding_keeps_bias_channel() {
        let encoding = compact_relative_positional_encoding(3, 2, 4);
        assert_eq!(encoding.len(), (2 + 2 * 3 - 1) * 4);
        for row in encoding.chunks_exact(4) {
            assert_eq!(row[3], 1.0);
        }
    }
}
