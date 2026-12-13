//! FireRed source naming and tensor layout shared by the AED and LLM importers.
//! The encoder keys match across both checkpoints. Weights, decoder names,
//! skip rules and quantization policies belong to the individual importers.

use super::local_source_import::{LocalSourceImportError, validate_error};

/// Storage class for one mapped tensor, deciding dtype + dim handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TensorClass {
    /// 1-D norms/biases: f32, dims unchanged.
    F32Vector,
    /// Rel-pos bias `[heads, head_dim]`: flattened to 1-D `[d_model]` f32
    /// (the graph reshapes it, matching the cohere conformer convention).
    PosBiasFlatten,
    /// 2-D `mul_mat` projection: reversed dims, quantizable.
    Linear,
    /// Pointwise conv `[out, in, 1]`: trailing kernel-1 squeezed, then treated
    /// as a Linear (`[in, out]` reversed, quantizable).
    PointwiseConvSqueeze,
    /// Conv kernels (subsampling Conv2d, depthwise Conv1d): reversed dims, f16
    /// (ggml im2col/conv_2d_dw take f16 kernels), never quantized.
    ConvKernel,
    /// Position tables / token embedding: reversed dims, f16, never quantized.
    F16Table,
}

pub(super) fn map_firered_encoder_tensor_name(source_name: &str) -> Option<(String, TensorClass)> {
    use TensorClass::*;
    match source_name {
        "encoder.input_preprocessor.conv.0.weight" => {
            return Some(("enc.subsample.conv1.weight".into(), ConvKernel));
        }
        "encoder.input_preprocessor.conv.0.bias" => {
            return Some(("enc.subsample.conv1.bias".into(), F32Vector));
        }
        "encoder.input_preprocessor.conv.2.weight" => {
            return Some(("enc.subsample.conv2.weight".into(), ConvKernel));
        }
        "encoder.input_preprocessor.conv.2.bias" => {
            return Some(("enc.subsample.conv2.bias".into(), F32Vector));
        }
        "encoder.input_preprocessor.out.weight" => {
            return Some(("enc.subsample.out.weight".into(), Linear));
        }
        "encoder.input_preprocessor.out.bias" => {
            return Some(("enc.subsample.out.bias".into(), F32Vector));
        }
        "encoder.positional_encoding.pe" => return Some(("enc.pos_enc.pe".into(), F16Table)),
        _ => {}
    }
    let rest = source_name.strip_prefix("encoder.layer_stack.")?;
    let (layer, tail) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let (suffix, class) = match tail {
        "ffn1.net.0.weight" => ("ffn1.norm.weight", F32Vector),
        "ffn1.net.0.bias" => ("ffn1.norm.bias", F32Vector),
        "ffn1.net.1.weight" => ("ffn1.up.weight", Linear),
        "ffn1.net.1.bias" => ("ffn1.up.bias", F32Vector),
        "ffn1.net.4.weight" => ("ffn1.down.weight", Linear),
        "ffn1.net.4.bias" => ("ffn1.down.bias", F32Vector),
        "ffn2.net.0.weight" => ("ffn2.norm.weight", F32Vector),
        "ffn2.net.0.bias" => ("ffn2.norm.bias", F32Vector),
        "ffn2.net.1.weight" => ("ffn2.up.weight", Linear),
        "ffn2.net.1.bias" => ("ffn2.up.bias", F32Vector),
        "ffn2.net.4.weight" => ("ffn2.down.weight", Linear),
        "ffn2.net.4.bias" => ("ffn2.down.bias", F32Vector),
        "mhsa.layer_norm_q.weight" => ("attn.norm_q.weight", F32Vector),
        "mhsa.layer_norm_q.bias" => ("attn.norm_q.bias", F32Vector),
        "mhsa.layer_norm_k.weight" => ("attn.norm_k.weight", F32Vector),
        "mhsa.layer_norm_k.bias" => ("attn.norm_k.bias", F32Vector),
        "mhsa.layer_norm_v.weight" => ("attn.norm_v.weight", F32Vector),
        "mhsa.layer_norm_v.bias" => ("attn.norm_v.bias", F32Vector),
        "mhsa.w_qs.weight" => ("attn.q.weight", Linear),
        "mhsa.w_ks.weight" => ("attn.k.weight", Linear),
        "mhsa.w_vs.weight" => ("attn.v.weight", Linear),
        "mhsa.fc.weight" => ("attn.out.weight", Linear),
        "mhsa.linear_pos.weight" => ("attn.pos.weight", Linear),
        "mhsa.pos_bias_u" => ("attn.pos_bias_u", PosBiasFlatten),
        "mhsa.pos_bias_v" => ("attn.pos_bias_v", PosBiasFlatten),
        "conv.pre_layer_norm.weight" => ("conv.norm.weight", F32Vector),
        "conv.pre_layer_norm.bias" => ("conv.norm.bias", F32Vector),
        "conv.pointwise_conv1.weight" => ("conv.pw1.weight", PointwiseConvSqueeze),
        "conv.depthwise_conv.weight" => ("conv.dw.weight", ConvKernel),
        // The checkpoint names a LayerNorm over 2*d_model channels batch_norm.
        "conv.batch_norm.weight" => ("conv.ln.weight", F32Vector),
        "conv.batch_norm.bias" => ("conv.ln.bias", F32Vector),
        "conv.pointwise_conv2.weight" => ("conv.pw2.weight", PointwiseConvSqueeze),
        "layer_norm.weight" => ("out_norm.weight", F32Vector),
        "layer_norm.bias" => ("out_norm.bias", F32Vector),
        _ => return None,
    };
    Some((format!("enc.blk.{layer}.{suffix}"), class))
}

pub(super) fn target_dims(
    family: &str,
    source_shape: &[u64],
    class: TensorClass,
) -> Result<Vec<u64>, LocalSourceImportError> {
    match class {
        TensorClass::F32Vector => {
            if source_shape.len() != 1 {
                return Err(validate_error(format!(
                    "{family} f32-vector tensor must be rank 1, got {source_shape:?}"
                )));
            }
            Ok(source_shape.to_vec())
        }
        TensorClass::PosBiasFlatten => {
            if source_shape.len() != 2 {
                return Err(validate_error(format!(
                    "{family} rel-pos bias must be rank 2, got {source_shape:?}"
                )));
            }
            Ok(vec![source_shape[0] * source_shape[1]])
        }
        TensorClass::Linear => {
            if source_shape.len() != 2 {
                return Err(validate_error(format!(
                    "{family} linear weight must be rank 2, got {source_shape:?}"
                )));
            }
            Ok(vec![source_shape[1], source_shape[0]])
        }
        TensorClass::PointwiseConvSqueeze => match source_shape {
            [out, input, 1] => Ok(vec![*input, *out]),
            _ => Err(validate_error(format!(
                "{family} pointwise conv must be [out, in, 1], got {source_shape:?}"
            ))),
        },
        TensorClass::ConvKernel | TensorClass::F16Table => {
            if source_shape.len() < 2 {
                return Err(validate_error(format!(
                    "{family} conv/table tensor must be rank >= 2, got {source_shape:?}"
                )));
            }
            let mut dims = source_shape.to_vec();
            dims.reverse();
            Ok(dims)
        }
    }
}
