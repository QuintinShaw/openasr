//! Content-pinned Sortformer v3 auxiliary pack ingress.

use crate::ggml_runtime::{GgufRuntimeSourcePreflight, GgufTensorIndex};
use crate::models::{
    aux_pack_registry::AuxPackKind,
    pack_verifier::{PackCandidate, PackRoute, PackVerifier},
};
use std::path::{Path, PathBuf};

pub(crate) const ARCH: &str = "nemotron-3-diarization";
pub(crate) const FAMILY: &str = "nemotron-diarization";
pub(crate) const NEMOTRON_PACK_PREFERENCE: crate::capability_pack::CapabilityPackPreference =
    crate::capability_pack::CapabilityPackPreference::new(ARCH, ARCH, "fp16");

pub(crate) fn nemotron_pack_path() -> Option<PathBuf> {
    crate::diarize::pack::resolve_pack("OPENASR_NEMOTRON_PACK", NEMOTRON_PACK_PREFERENCE)
}

pub fn nemotron_pack_installed() -> bool {
    nemotron_pack_path().is_some()
}

pub(crate) fn prepare() -> Result<(GgufRuntimeSourcePreflight, String), String> {
    let path = nemotron_pack_path().ok_or_else(|| format!("{ARCH} pack not installed"))?;
    let verified = PackVerifier
        .verify_candidate(PackCandidate::new(&path))
        .map_err(|err| err.to_string())?;
    let preflight = checked_diarizer(verified)?;
    let id = preflight
        .runtime_source
        .content_id_for_snapshot()
        .map_err(|e| e.to_string())?;
    Ok((preflight, id))
}

/// Bind the tensor index to the exact immutable bytes. A same-length rewrite
/// with restored timestamps must never pair a stale offset table with new data.
pub(super) fn snapshot(
    preflight: &GgufRuntimeSourcePreflight,
    id: &str,
) -> Result<GgufRuntimeSourcePreflight, String> {
    let source = preflight
        .runtime_source
        .immutable_snapshot_matching_content_id(id)
        .map_err(|e| e.to_string())?;
    checked_diarizer(
        PackVerifier
            .verify_runtime_source(source)
            .map_err(|e| e.to_string())?,
    )
}

fn checked_diarizer(
    verified: crate::models::pack_verifier::VerifiedPack,
) -> Result<GgufRuntimeSourcePreflight, String> {
    if !matches!(verified.route(), PackRoute::Aux {
        kind: AuxPackKind::Diarization, model_architecture
    } if model_architecture == ARCH)
    {
        return Err(format!("expected {ARCH} diarization pack"));
    }
    Ok(verified.preflight().clone())
}

pub(crate) fn validate_pack(
    _path: &Path,
    metadata: &crate::GgufMetadata,
    index: &GgufTensorIndex,
) -> Result<(), String> {
    for (key, expected) in [
        ("openasr.package.version", "1"),
        ("openasr.model.architecture", ARCH),
        ("openasr.model.family", FAMILY),
        ("openasr.model.id", ARCH),
        ("nemotron.tensor_schema", "sortformer-v3"),
    ] {
        if metadata.get_string(key) != Some(expected) {
            return Err(format!("invalid {ARCH} {key}, expected {expected}"));
        }
    }
    if metadata.get_u32("nemotron.sample_rate") != Some(16_000)
        || metadata.get_u32("nemotron.speakers") != Some(8)
    {
        return Err(format!("expected {ARCH} 16 kHz, eight speakers"));
    }
    validate_tensors(
        index,
        metadata
            .get_string("openasr.quantization")
            .unwrap_or_default(),
    )
}

// Only the input projection, the four matrices per transformer block and
// encoder_proj vary in precision. GGML dimensions are fastest axis first.
fn schema(
    quant: &str,
    mut check: impl FnMut(&str, &[u64], i32) -> Result<(), String>,
) -> Result<(), String> {
    const F32: i32 = 0;
    const F16: i32 = 1;
    let matrix = match quant {
        "fp16" => F16,
        "q8_0" => 8,
        "bf16" => return Err(
            "BF16 matrix inputs are unsupported here. Convert the original BF16 source to FP16."
                .to_string(),
        ),
        _ => return Err(format!("unsupported {ARCH} quantization {quant}")),
    };
    check("preprocessor.fb", &[257, 128], F32)?;
    check("encoder.pre_encode.proj.weight", &[1024, 512], matrix)?;
    for name in ["encoder.embed_norm", "encoder.final_norm"] {
        for suffix in ["weight", "bias"] {
            check(&format!("{name}.{suffix}"), &[512], F32)?;
        }
    }
    for i in 0..31 {
        for (name, dims, ty) in [
            ("norm1.weight", &[512][..], F32),
            ("norm1.bias", &[512], F32),
            ("attn.w_qkv.weight", &[512, 1536], matrix),
            ("attn.out_proj.weight", &[512, 512], matrix),
            ("attn.out_proj.bias", &[512], F32),
            ("norm2.weight", &[512], F32),
            ("norm2.bias", &[512], F32),
            ("ffn.net.0.weight", &[512, 2048], matrix),
            ("ffn.net.0.bias", &[2048], F32),
            ("ffn.net.3.weight", &[2048, 512], matrix),
            ("ffn.net.3.bias", &[512], F32),
        ] {
            check(&format!("encoder.layers.{i}.{name}"), dims, ty)?;
        }
    }
    check("learnable_sil_emb", &[512], F32)?;
    check("encoder_proj.weight", &[512, 192], matrix)?;
    check("encoder_proj.bias", &[192], F32)?;
    check("subpixel_upsample.weight", &[3, 192, 1536], F16)?;
    check("subpixel_upsample.bias", &[1536], F32)?;
    for (name, dims, n) in [
        ("first_hidden_to_hidden", &[192, 192][..], 192),
        ("single_hidden_to_spks", &[192, 8], 8),
        ("activity_head.0", &[192], 192),
        ("activity_head.1", &[192, 3], 3),
    ] {
        check(&format!("head.{name}.weight"), dims, F32)?;
        check(&format!("head.{name}.bias"), &[n], F32)?;
    }
    Ok(())
}

pub(crate) fn validate_tensors(index: &GgufTensorIndex, quant: &str) -> Result<(), String> {
    if index.tensors().len() != 360 {
        return Err(format!(
            "expected 360 {ARCH} tensors, got {}",
            index.tensors().len()
        ));
    }
    schema(quant, |name, dims, ty| {
        let t = index
            .get(name)
            .ok_or_else(|| format!("missing {ARCH} tensor {name}"))?;
        if !t.has_shape(dims) || t.ggml_type != ty {
            return Err(format!(
                "invalid {ARCH} tensor {name}, expected {dims:?} type {ty}, got {:?} type {}",
                t.dims, t.ggml_type
            ));
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sortformer_schema_is_exact_and_quantization_is_explicit() {
        for (q, expected) in [("fp16", 1), ("q8_0", 8)] {
            let mut names = std::collections::BTreeSet::new();
            let mut matrices = 0;
            schema(q, |name, dims, ty| {
                assert!(names.insert(name.to_owned()));
                assert!(name.len() <= 63);
                if dims.len() == 2 && ty == expected {
                    matrices += 1;
                    assert_eq!(dims[0] % 32, 0);
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(names.len(), 360);
            assert_eq!(matrices, 126);
        }
        assert!(schema("bf16", |_, _, _| Ok(())).is_err());
        assert!(schema("q4_k", |_, _, _| Ok(())).is_err());
    }

    #[test]
    fn tensor_validator_checks_shapes_names_and_storage() {
        use crate::ggml_runtime::{GgufTensorIndexSnapshot, GgufTensorMetadata};
        let mut tensors = Vec::new();
        schema("q8_0", |name, dims, ggml_type| {
            tensors.push(GgufTensorMetadata {
                name: name.to_owned(),
                dims: dims.to_vec(),
                ggml_type,
                type_name: "synthetic".to_owned(),
                size_bytes: 0,
                offset_bytes: 0,
            });
            Ok(())
        })
        .unwrap();
        let index = |tensors| {
            GgufTensorIndex::from_snapshot(GgufTensorIndexSnapshot {
                path: PathBuf::from("/nonexistent/nemotron.oasr"),
                data_section_offset_bytes: 0,
                tensors,
            })
            .unwrap()
        };
        let valid = index(tensors.clone());
        validate_tensors(&valid, "q8_0").unwrap();
        assert!(validate_tensors(&valid, "fp16").is_err());
        let mut altered = tensors.clone();
        altered[1].ggml_type = 1;
        assert!(validate_tensors(&index(altered), "q8_0").is_err());
        let mut altered = tensors.clone();
        altered[0].dims.reverse();
        assert!(validate_tensors(&index(altered), "q8_0").is_err());
        let mut altered = tensors.clone();
        altered[0].name = "other".into();
        assert!(validate_tensors(&index(altered), "q8_0").is_err());
        tensors.pop();
        assert!(validate_tensors(&index(tensors), "q8_0").is_err());
    }

    #[test]
    #[ignore = "requires OPENASR_NEMOTRON_PACK pointing to a real converted model"]
    fn real_pack_passes_auxiliary_preflight() {
        let (preflight, id) = prepare().expect("validated local Sortformer pack");
        assert_eq!(preflight.runtime_source.content_id(), id);
    }
}
