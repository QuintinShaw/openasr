//! Parakeet source-to-pack mapping. Keep decoder names in the family importers.
use super::parakeet::Parakeet;
use crate::ggml_runtime::{GgufWriteTensor, GgufWriteTensorType};
use crate::models::local_source_import::{
    LocalSourceImportError, SafetensorsFile, encode_mapped_tensor, validate_error,
};
use crate::models::pack_quant::{PackQuant, TensorQuantizationContract};
use std::collections::BTreeSet;

/// `enc.blk.{i}.{suffix}` — the conformer encoder-layer convention shared with
/// parakeet-ctc/cohere (consumed by `nn::encoder::conformer_block`).
pub(crate) fn enc_blk(layer: usize, suffix: &str) -> String {
    format!("enc.blk.{layer}.{suffix}")
}

/// Storage class for a mapped tensor when it is not quantized: `F32` for
/// norms/biases/conv/BN/subsampling (numerically sensitive or ggml-required
/// f32), `F16Quantizable` for the encoder 2-D linears (quantized when a quant
/// mode is selected), `F16` for the predictor/joint weights. CPU dequantizes
/// those small recurrent tensors once for the scalar oracle; accelerated
/// routes bind the same f16 tensors directly into their persistent graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorStorage {
    F32,
    F16,
    F16Quantizable,
}

pub(crate) struct MappedTensor {
    pub target_name: String,
    pub storage: TensorStorage,
}

pub(crate) fn mapped(target_name: String, storage: TensorStorage) -> Option<MappedTensor> {
    Some(MappedTensor {
        target_name,
        storage,
    })
}

pub(crate) fn map_encoder(source_name: &str, variant: Parakeet) -> Option<MappedTensor> {
    if let Some(rest) = source_name.strip_prefix("encoder.subsampling.") {
        return mapped(format!("enc.sub.{rest}"), TensorStorage::F32);
    }
    let rest = source_name.strip_prefix("encoder.layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    use TensorStorage::{F16Quantizable, F32};
    let (suffix, storage) = match (variant, tail) {
        (_, "norm_feed_forward1.weight") => ("ff1.norm.weight", F32),
        (_, "norm_feed_forward1.bias") => ("ff1.norm.bias", F32),
        (_, "feed_forward1.linear1.weight") => ("ff1.up.weight", F16Quantizable),
        (_, "feed_forward1.linear2.weight") => ("ff1.down.weight", F16Quantizable),
        (_, "norm_self_att.weight") => ("attn.norm.weight", F32),
        (_, "norm_self_att.bias") => ("attn.norm.bias", F32),
        (_, "self_attn.q_proj.weight") => ("attn.q.weight", F16Quantizable),
        (_, "self_attn.k_proj.weight") => ("attn.k.weight", F16Quantizable),
        (_, "self_attn.v_proj.weight") => ("attn.v.weight", F16Quantizable),
        (_, "self_attn.o_proj.weight") => ("attn.out.weight", F16Quantizable),
        (_, "self_attn.relative_k_proj.weight") => ("attn.pos.weight", F16Quantizable),
        // CTC uses the normal writer policy for relative biases; TDT forces f32.
        (Parakeet::Ctc, "self_attn.bias_u") => ("attn.pos_bias_u", F16Quantizable),
        (Parakeet::Ctc, "self_attn.bias_v") => ("attn.pos_bias_v", F16Quantizable),
        (_, "self_attn.bias_u") => ("attn.pos_bias_u", F32),
        (_, "self_attn.bias_v") => ("attn.pos_bias_v", F32),
        (_, "norm_conv.weight") => ("conv.norm.weight", F32),
        (_, "norm_conv.bias") => ("conv.norm.bias", F32),
        (_, "conv.pointwise_conv1.weight") => ("conv.pw1.weight", F32),
        (_, "conv.depthwise_conv.weight") => ("conv.dw.weight", F32),
        (_, "conv.norm.weight") => ("conv.bn.weight", F32),
        (_, "conv.norm.bias") => ("conv.bn.bias", F32),
        (_, "conv.norm.running_mean") => ("conv.bn.mean", F32),
        (_, "conv.norm.running_var") => ("conv.bn.var", F32),
        (_, "conv.pointwise_conv2.weight") => ("conv.pw2.weight", F32),
        (_, "norm_feed_forward2.weight") => ("ff2.norm.weight", F32),
        (_, "norm_feed_forward2.bias") => ("ff2.norm.bias", F32),
        (_, "feed_forward2.linear1.weight") => ("ff2.up.weight", F16Quantizable),
        (_, "feed_forward2.linear2.weight") => ("ff2.down.weight", F16Quantizable),
        (_, "norm_out.weight") => ("out.norm.weight", F32),
        (_, "norm_out.bias") => ("out.norm.bias", F32),
        (Parakeet::Ctc, "feed_forward1.linear1.bias") => ("ff1.up.bias", F32),
        (Parakeet::Ctc, "feed_forward1.linear2.bias") => ("ff1.down.bias", F32),
        (Parakeet::Ctc, "self_attn.q_proj.bias") => ("attn.q.bias", F32),
        (Parakeet::Ctc, "self_attn.k_proj.bias") => ("attn.k.bias", F32),
        (Parakeet::Ctc, "self_attn.v_proj.bias") => ("attn.v.bias", F32),
        (Parakeet::Ctc, "self_attn.o_proj.bias") => ("attn.out.bias", F32),
        (Parakeet::Ctc, "conv.pointwise_conv1.bias") => ("conv.pw1.bias", F32),
        (Parakeet::Ctc, "conv.depthwise_conv.bias") => ("conv.dw.bias", F32),
        (Parakeet::Ctc, "conv.pointwise_conv2.bias") => ("conv.pw2.bias", F32),
        (Parakeet::Ctc, "feed_forward2.linear1.bias") => ("ff2.up.bias", F32),
        (Parakeet::Ctc, "feed_forward2.linear2.bias") => ("ff2.down.bias", F32),
        _ => return None,
    };
    mapped(enc_blk(layer, suffix), storage)
}

/// Reverse matrix and convolution weights and relative position biases.
/// TDT also stores the recurrent matrices in reversed dimension order.
pub(crate) fn normalize_weight_dims(
    variant: Parakeet,
    target_name: &str,
    source_shape: &[u64],
) -> Vec<u64> {
    let reverse = target_name.ends_with(".weight")
        || target_name.contains("pos_bias")
        || (matches!(variant, Parakeet::Tdt)
            && (target_name.contains("w_ih") || target_name.contains("w_hh")));
    if reverse && source_shape.len() >= 2 {
        let mut dims = source_shape.to_vec();
        dims.reverse();
        dims
    } else {
        source_shape.to_vec()
    }
}

pub(crate) fn quantized_tensor_type_for_tensor(
    contract: TensorQuantizationContract,
    name: &str,
    dims: &[u64],
    storage: TensorStorage,
    quantization: PackQuant,
) -> Option<GgufWriteTensorType> {
    if storage != TensorStorage::F16Quantizable {
        return None;
    }
    contract.target_write_type(name, dims, quantization)
}

pub(crate) fn build_runtime_tensors(
    variant: Parakeet,
    contract: TensorQuantizationContract,
    remap: fn(&str) -> Option<MappedTensor>,
    safetensors: &SafetensorsFile,
    quantization: PackQuant,
) -> Result<Vec<GgufWriteTensor>, LocalSourceImportError> {
    let family = variant.name();
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for tensor in &safetensors.header().tensors {
        let Some(mapped) = remap(tensor.name.as_str()) else {
            continue;
        };
        if !seen.insert(mapped.target_name.clone()) {
            return Err(validate_error(format!(
                "{family} import mapped duplicate destination tensor '{}'",
                mapped.target_name
            )));
        }
        let target_dims =
            normalize_weight_dims(variant, &mapped.target_name, tensor.shape.as_slice());
        let data = safetensors.tensor_data(tensor)?;
        let tensor_type = quantized_tensor_type_for_tensor(
            contract,
            &mapped.target_name,
            &target_dims,
            mapped.storage,
            quantization,
        );
        out.push(encode_mapped_tensor(
            family,
            tensor,
            data,
            mapped.target_name,
            target_dims,
            tensor_type,
            mapped.storage == TensorStorage::F32,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_bias_presence_and_relative_bias_storage_are_checkpoint_specific() {
        let bias = "encoder.layers.3.self_attn.q_proj.bias";
        let mapped = map_encoder(bias, Parakeet::Ctc).unwrap();
        assert_eq!(mapped.target_name, "enc.blk.3.attn.q.bias");
        assert_eq!(mapped.storage, TensorStorage::F32);
        assert!(map_encoder(bias, Parakeet::Tdt).is_none());

        for suffix in ["bias_u", "bias_v"] {
            let name = format!("encoder.layers.3.self_attn.{suffix}");
            let ctc = map_encoder(&name, Parakeet::Ctc).unwrap();
            let tdt = map_encoder(&name, Parakeet::Tdt).unwrap();
            assert_eq!(ctc.target_name, tdt.target_name);
            assert_eq!(ctc.storage, TensorStorage::F16Quantizable);
            assert_eq!(tdt.storage, TensorStorage::F32);
        }
    }
}
