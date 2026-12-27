//! The compact pack names and GGML (input-first) dimensions are shared by
//! the importer, preflight and the descriptor's quantization audit.
use super::tensor_names::expand_name;
use crate::ggml_runtime::GgufWriteTensorType;
use crate::models::pack_quant::{PackQuant, QuantizedAxis, TensorQuantizationContract, TensorRole};

pub(crate) const TENSOR_QUANTIZATION_CONTRACT: TensorQuantizationContract =
    TensorQuantizationContract::SemanticRolesV1 {
        model_architecture: crate::arch::GIGAAM_GGML_ARCHITECTURE_ID,
        classify: tensor_role,
        quantized_axis: QuantizedAxis::First,
    };

fn tensor_role(compact: &str) -> TensorRole {
    let Ok(name) = expand_name(compact) else {
        return TensorRole::NonQuantizable;
    };
    if name == "model.encoder.encoder_embed.out.weight" {
        return TensorRole::AcousticEncoderMatrix;
    }
    // The three stack projections are tied in both orientations. Only
    // single-orientation layer operands can use native block storage.
    if !name.starts_with("model.encoder.encoder.encoders.") || !name.contains(".layers.") {
        return TensorRole::NonQuantizable;
    }
    if [
        ".feed_forward1.in_proj.weight",
        ".feed_forward1.out_proj.weight",
        ".feed_forward2.in_proj.weight",
        ".feed_forward2.out_proj.weight",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix))
    {
        TensorRole::RequestQuantizableAcousticMatrix
    } else if [
        ".self_attn.qk_in_proj.weight",
        ".self_attn.vg_in_proj.weight",
        ".self_attn.out_proj.weight",
        ".conv_module.in_proj.weight",
        ".conv_module.out_proj.weight",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix))
    {
        TensorRole::AcousticEncoderMatrix
    } else {
        TensorRole::NonQuantizable
    }
}

pub(super) fn storage(tier: PackQuant) -> Result<&'static str, &'static str> {
    match tier {
        PackQuant::Fp16 | PackQuant::Q8_0 | PackQuant::Q4_K => Ok(tier.label()),
        PackQuant::Q3_K => Err("unsupported GigaAM storage"),
    }
}

pub(super) fn write_type(
    name: &str,
    dims: &[u64],
    tier: PackQuant,
    native: GgufWriteTensorType,
) -> Result<GgufWriteTensorType, &'static str> {
    storage(tier)?;
    let role = tensor_role(name);
    if role == TensorRole::NonQuantizable || tier == PackQuant::Fp16 {
        return Ok(native);
    }
    let target = TENSOR_QUANTIZATION_CONTRACT
        .target_write_type(name, dims, tier)
        .ok_or("invalid GigaAM matrix layout")?;
    if native != GgufWriteTensorType::F16
        || dims.contains(&0)
        || (tier == PackQuant::Q4_K
            && role == TensorRole::RequestQuantizableAcousticMatrix
            && target != GgufWriteTensorType::Q4_K)
    {
        return Err("invalid GigaAM matrix storage");
    }
    Ok(target)
}

/// Inspect the little-endian native payload without expanding quantized rows.
/// Q8_0 starts with d, Q4_K with d and dmin; the rest is integer data.
pub(super) fn finite_payload(ggml_type: i32, bytes: &[u8]) -> bool {
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0};
    if bytes.is_empty() {
        return false;
    }
    let finite_half = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00;
    match ggml_type {
        GGML_TYPE_F16 => bytes.len().is_multiple_of(2) && bytes.chunks_exact(2).all(finite_half),
        GGML_TYPE_F32 => {
            bytes.len().is_multiple_of(4)
                && bytes
                    .chunks_exact(4)
                    .all(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite())
        }
        GGML_TYPE_Q8_0 => bytes.len().is_multiple_of(34) && bytes.chunks_exact(34).all(finite_half),
        GGML_TYPE_Q4_K => {
            bytes.len().is_multiple_of(144)
                && bytes
                    .chunks_exact(144)
                    .all(|b| finite_half(b) && finite_half(&b[2..]))
        }
        _ => false,
    }
}
