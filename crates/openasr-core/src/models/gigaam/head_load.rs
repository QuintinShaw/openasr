//! Bind the native head subset from the exact preflight held by a verified pack.
//! This is not a pack validator or a complete model runtime.
use super::head_weights::{HeadWeightBuilder, HeadWeights, MatrixType};
#[cfg(test)]
use super::tensor_names::compact_name;
use super::tensor_names::{TensorName, compact_stack_name};
use crate::ggml_runtime::{
    GGML_TYPE_F16, GGML_TYPE_F32, GgmlCpuGraphRunner, GgufRuntimeSourcePreflight,
    GgufTensorDataReader, build_runtime_tensor_reader_from_preflight,
};
use crate::models::pack_verifier::VerifiedPack;
use std::cell::RefCell;

#[derive(Clone, Copy)]
pub(super) enum HeadVariant {
    Ctc,
    Rnnt,
}

#[derive(Clone, Copy)]
pub(super) struct Dimensions {
    pub(super) encoder: usize,
    pub(super) hidden: usize,
    pub(super) joint: usize,
    pub(super) raw_classes: usize,
    pub(super) e2e_classes: usize,
}
impl HeadVariant {
    pub(super) fn dimensions(self) -> Dimensions {
        match self {
            Self::Ctc => Dimensions {
                encoder: 768,
                hidden: 0,
                joint: 0,
                raw_classes: 61,
                e2e_classes: 146,
            },
            Self::Rnnt => Dimensions {
                encoder: 768,
                hidden: 320,
                joint: 320,
                raw_classes: 1025,
                e2e_classes: 1025,
            },
        }
    }
}

/// The proof, not a filesystem path or standalone preflight, is the production
/// capability. GigaAM pack admission remains closed until its full contract is
/// implemented; this helper does not assert otherwise.
pub(super) fn load_verified_heads(
    pack: &VerifiedPack,
    variant: HeadVariant,
    runner: &RefCell<GgmlCpuGraphRunner>,
) -> Result<HeadWeights, String> {
    if !pack.proves_asr_family("gigaam", "gigaam") {
        return Err("verified pack is not GigaAM".into());
    }
    load_preflight_heads(pack.preflight(), variant, variant.dimensions(), runner)
}

fn load_preflight_heads(
    preflight: &GgufRuntimeSourcePreflight,
    variant: HeadVariant,
    dims: Dimensions,
    runner: &RefCell<GgmlCpuGraphRunner>,
) -> Result<HeadWeights, String> {
    let reader =
        build_runtime_tensor_reader_from_preflight(preflight).map_err(|e| e.to_string())?;
    let mut builder = HeadWeightBuilder::new(runner)?;
    for (head, classes) in [("raw", dims.raw_classes), ("e2e", dims.e2e_classes)] {
        load_head(&reader, &mut builder, variant, head, classes, dims)?;
    }
    builder.finish_from_source(|name, arena, tensor| {
        let source = TensorName::new(format_args!("model.heads.{name}"))?;
        let compact = compact_stack_name(source.as_str()?)
            .map_err(|e| format!("invalid head name: {e:?}"))?;
        let payload = reader
            .weight_tensor_view_by_name(compact.as_str()?)
            .map_err(|e| e.to_string())?;
        super::encoder_weights::validate_finite_payload(payload.bytes, payload.metadata.ggml_type)?;
        arena
            .set_bytes_slice(tensor, payload.bytes, "GigaAM head weight")
            .map_err(|e| e.to_string())
    })
}

fn load_head(
    reader: &GgufTensorDataReader,
    builder: &mut HeadWeightBuilder,
    variant: HeadVariant,
    head: &str,
    classes: usize,
    d: Dimensions,
) -> Result<(), String> {
    if d.encoder == 0 || classes < 2 {
        return Err("invalid head dimensions".into());
    }
    let source = |suffix: &str| TensorName::new(format_args!("model.heads.{head}.{suffix}"));
    let key = |suffix: &str| TensorName::new(format_args!("{head}.{suffix}"));
    let mut mat = |suffix: &str,
                   width: usize,
                   rows: usize,
                   shape: &[usize]|
     -> Result<(), String> {
        let source = source(suffix)?;
        let name = compact_stack_name(source.as_str()?)
            .map_err(|e| format!("invalid head name: {e:?}"))?;
        let name = name.as_str()?;
        let payload = reader
            .weight_tensor_view_by_name(name)
            .map_err(|e| e.to_string())?;
        let rank = shape.iter().rposition(|&dim| dim != 1).map_or(1, |i| i + 1);
        if payload.dims() != &shape[..rank] {
            return Err(format!("invalid GigaAM head tensor shape: {name}"));
        }
        super::encoder_weights::validate_finite_payload(payload.bytes, payload.metadata.ggml_type)?;
        let dtype = match payload.metadata.ggml_type {
            GGML_TYPE_F32 => MatrixType::F32,
            GGML_TYPE_F16 => MatrixType::F16,
            _ => return Err(format!("unsupported GigaAM head matrix type: {name}")),
        };
        builder.matrix_descriptor(key(suffix)?.as_str()?, width, rows, dtype)
    };
    match variant {
        HeadVariant::Ctc => mat(
            "decoder_layers.0.weight",
            d.encoder,
            classes,
            &[1, d.encoder, classes],
        )?,
        HeadVariant::Rnnt => {
            if d.hidden == 0 || d.joint == 0 {
                return Err("invalid predictor dimensions".into());
            }
            let gates = d
                .hidden
                .checked_mul(4)
                .ok_or("predictor dimension overflow")?;
            mat(
                "decoder.embed.weight",
                d.hidden,
                classes,
                &[d.hidden, classes],
            )?;
            mat(
                "decoder.lstm.weight_ih_l0",
                d.hidden,
                gates,
                &[d.hidden, gates],
            )?;
            mat(
                "decoder.lstm.weight_hh_l0",
                d.hidden,
                gates,
                &[d.hidden, gates],
            )?;
            mat(
                "joint.enc.weight",
                d.encoder,
                d.joint,
                &[d.encoder, d.joint],
            )?;
            mat("joint.pred.weight", d.hidden, d.joint, &[d.hidden, d.joint])?;
            mat(
                "joint.joint_net.1.weight",
                d.joint,
                classes,
                &[d.joint, classes],
            )?;
        }
    }
    let vectors: [Option<(&str, usize)>; 5] = match variant {
        HeadVariant::Ctc => [
            Some(("decoder_layers.0.bias", classes)),
            None,
            None,
            None,
            None,
        ],
        HeadVariant::Rnnt => {
            let gates = d
                .hidden
                .checked_mul(4)
                .ok_or("predictor dimension overflow")?;
            [
                Some(("decoder.lstm.bias_ih_l0", gates)),
                Some(("decoder.lstm.bias_hh_l0", gates)),
                Some(("joint.enc.bias", d.joint)),
                Some(("joint.pred.bias", d.joint)),
                Some(("joint.joint_net.1.bias", classes)),
            ]
        }
    };
    for (suffix, width) in vectors.into_iter().flatten() {
        let source = source(suffix)?;
        let name = compact_stack_name(source.as_str()?)
            .map_err(|e| format!("invalid head name: {e:?}"))?;
        let name = name.as_str()?;
        let payload = reader
            .weight_tensor_view_by_name(name)
            .map_err(|e| e.to_string())?;
        if payload.dims() != [width] || payload.metadata.ggml_type != GGML_TYPE_F32 {
            return Err(format!("invalid GigaAM head bias shape/type: {name}"));
        }
        super::encoder_weights::validate_finite_payload(payload.bytes, payload.metadata.ggml_type)?;
        builder.vector_descriptor(key(suffix)?.as_str()?, width)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "head_load_test.rs"]
mod tests;
