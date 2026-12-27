//! Bind native encoder storage from the verified, pinned generation.

#[cfg(test)]
use super::package_import::source_specs;
use super::package_import::{SourceVariant, source_specs_text};
use super::tensor_names::{TensorGroup, TensorName, classify_source_name, expand_name};
use crate::ggml_runtime::{
    GgufWeightTensorView, GgufWriteTensorType, build_runtime_tensor_reader_from_preflight,
};
use crate::models::pack_quant::PackQuant;
use crate::models::pack_verifier::VerifiedPack;

/// Visit each encoder tensor from the verified generation, without copying or
/// dequantizing it. The consumer must discard all partially constructed state
/// on failure. The shared reader checks byte lengths, including block rows.
pub(super) fn visit_verified_encoder_weights(
    pack: &VerifiedPack,
    variant: SourceVariant,
    mut bind: impl FnMut(&'static str, &GgufWeightTensorView<'_>) -> Result<(), String>,
) -> Result<(), String> {
    if !pack.proves_asr_family("gigaam", "gigaam") {
        return Err("verified pack is not GigaAM".into());
    }
    let tier = super::runtime_contract::candidate_quantization(pack.preflight().metadata())?;
    let reader =
        build_runtime_tensor_reader_from_preflight(pack.preflight()).map_err(|e| e.to_string())?;
    visit_encoder_specs(variant, |name, source, shape, native| {
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM encoder load canceled".into());
        }
        let payload = reader
            .weight_tensor_view_by_name(name)
            .map_err(|e| e.to_string())?;
        validate_encoder_shape(shape, payload.dims())?;
        validate_storage(
            name,
            &payload.metadata.dims,
            tier,
            native,
            payload.metadata.ggml_type,
        )?;
        bind(source, &payload)
    })
}

/// Iterate the compiled source contract without allocating a BTreeMap or a
/// per-tensor shape Vec during owner construction. The fixed bitmap also makes
/// duplicate or out-of-range fixture ids fail closed.
fn visit_encoder_specs(
    variant: SourceVariant,
    mut visit: impl FnMut(&str, &'static str, &[u64], GgufWriteTensorType) -> Result<(), String>,
) -> Result<(), String> {
    // A valid line index is always less than the fixture's byte length.
    let mut seen = [false; include_str!("tensor_names_v4.txt").len()];
    for line in source_specs_text(variant).lines() {
        let mut fields = line.split_whitespace();
        let id_text = fields.next().ok_or("invalid GigaAM tensor specification")?;
        let dtype = fields.next().ok_or("invalid GigaAM tensor specification")?;
        let shape = fields.next().ok_or("invalid GigaAM tensor specification")?;
        let native = match dtype {
            "F16" => GgufWriteTensorType::F16,
            "F32" => GgufWriteTensorType::F32,
            _ => return Err("invalid GigaAM tensor dtype".into()),
        };
        if fields.next().is_some() {
            return Err("invalid GigaAM tensor specification".into());
        }
        let id: usize = id_text.parse().map_err(|_| "invalid GigaAM tensor id")?;
        if id >= seen.len()
            || seen[id]
            || !id_text.bytes().all(|b| b.is_ascii_digit())
            || (id_text.len() > 1 && id_text.starts_with('0'))
        {
            return Err("duplicate or invalid GigaAM tensor id".into());
        }
        seen[id] = true;
        let compact = TensorName::new(format_args!("g4.{id}"))?;
        let compact = compact.as_str()?;
        let source = expand_name(compact).map_err(|e| format!("invalid tensor name: {e:?}"))?;
        let mut dims = [0_u64; 4];
        let mut rank = 0;
        if shape != "-" {
            for dim in shape.split(',') {
                if rank == dims.len() {
                    return Err("GigaAM tensor rank exceeds four".into());
                }
                dims[rank] = dim
                    .parse::<u64>()
                    .map_err(|_| "invalid GigaAM tensor dimension")?;
                if dims[rank] == 0 {
                    return Err("zero GigaAM tensor dimension".into());
                }
                rank += 1;
            }
        }
        let group = classify_source_name(source)
            .map_err(|e| format!("invalid GigaAM source tensor: {e:?}"))?;
        if group == TensorGroup::Encoder {
            visit(compact, source, &dims[..rank], native)?;
        }
    }
    Ok(())
}

fn validate_storage(
    name: &str,
    dims: &[u64],
    tier: PackQuant,
    native: GgufWriteTensorType,
    actual: i32,
) -> Result<(), String> {
    let expected = super::quantization::write_type(name, dims, tier, native)?;
    if actual != expected.ggml_type() {
        return Err(format!("invalid native GigaAM encoder type: {name}"));
    }
    Ok(())
}

fn validate_encoder_shape(source_shape: &[u64], dims: &[usize]) -> Result<(), String> {
    if source_shape.is_empty() {
        return if dims == [1] {
            Ok(())
        } else {
            Err("invalid GigaAM encoder tensor shape".into())
        };
    }
    if source_shape
        .iter()
        .any(|&dim| dim == 0 || usize::try_from(dim).is_err())
    {
        return Err("invalid GigaAM encoder shape".into());
    }
    // GGUF readers canonicalize trailing singleton dimensions.
    let rank = source_shape
        .iter()
        .position(|&dim| dim != 1)
        .map_or(1, |first| source_shape.len() - first);
    if dims.len() != rank
        || !source_shape
            .iter()
            .rev()
            .take(rank)
            .zip(dims)
            .all(|(&source, &actual)| usize::try_from(source) == Ok(actual))
    {
        return Err("invalid GigaAM encoder tensor shape".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encoder_shape_checks_gguf_orientation() {
        assert!(validate_encoder_shape(&[768, 1, 5], &[5, 1, 768]).is_ok());
        assert!(validate_encoder_shape(&[1, 768], &[768]).is_ok());
        assert!(validate_encoder_shape(&[], &[1]).is_ok());
        assert!(validate_encoder_shape(&[768, 1, 5], &[768, 1, 5]).is_err());
        assert!(validate_encoder_shape(&[0], &[0]).is_err());
    }

    #[test]
    fn native_storage_enforces_tier_floor_and_tied_projection() {
        use GgufWriteTensorType::{F16, F32, Q4_K, Q8_0};
        for (tier, acoustic, ff) in [
            (PackQuant::Fp16, F16, F16),
            (PackQuant::Q8_0, Q8_0, Q8_0),
            (PackQuant::Q4_K, Q8_0, Q4_K),
        ] {
            for (name, rows, expected) in [
                ("g4.4", 1536, acoustic),
                ("g4.9", 3072, ff),
                ("g4.93", 768, F16),
            ] {
                for actual in [F16, F32, Q8_0, Q4_K] {
                    assert_eq!(
                        validate_storage(name, &[768, rows], tier, F16, actual.ggml_type()).is_ok(),
                        actual == expected,
                        "{tier:?} {name} {actual:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn both_variants_have_the_same_encoder_contract() {
        let encoder = |variant| {
            source_specs(variant)
                .unwrap()
                .into_iter()
                .filter_map(|(name, spec)| {
                    let source = expand_name(&name).unwrap();
                    (classify_source_name(source) == Ok(TensorGroup::Encoder))
                        .then_some((name, (spec.dtype, spec.shape)))
                })
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let ctc = encoder(SourceVariant::Ctc);
        assert!(!ctc.is_empty());
        assert_eq!(ctc, encoder(SourceVariant::Rnnt));
        for variant in [SourceVariant::Ctc, SourceVariant::Rnnt] {
            let mut streamed = std::collections::BTreeMap::new();
            visit_encoder_specs(variant, |name, _, dims, _| {
                streamed.insert(name.to_owned(), dims.to_vec());
                Ok(())
            })
            .unwrap();
            let expected = encoder(variant)
                .into_iter()
                .map(|(name, (_, dims))| (name, dims))
                .collect();
            assert_eq!(streamed, expected);
        }
    }
}
