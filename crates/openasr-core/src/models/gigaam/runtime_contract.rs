//! Family checks over the shared pinned preflight. Only PackVerifier can
//! admit a pack; this validator does not create a verification capability.
use super::quantization;
use crate::ggml_runtime::{
    GgufMetadata, GgufWriteTensorType, build_runtime_tensor_reader_from_preflight,
    ggml_row_size_bytes,
};
use crate::models::pack_quant::PackQuant;
use std::collections::BTreeSet;

use super::package_import::{
    CANDIDATE_METADATA_KEYS, META_E2E_BLANK, META_E2E_CLASSES, META_E2E_TOKENS, META_MODEL_ID,
    META_RAW_BLANK, META_RAW_CLASSES, META_RAW_TOKENS, META_STORAGE, META_VARIANT,
    SourceHeadAssets, SourceTextAssets, SourceVariant, SourceVocabulary, source_specs,
    validate_model_id,
};
use super::tokenizer::{CtcTokenizer, GigaamHead, RnntTokenizer};

use crate::{GgufRuntimeSourcePreflight, GgufTensorMetadata};

pub(crate) fn candidate_quantization(metadata: &GgufMetadata) -> Result<PackQuant, String> {
    let tag = metadata
        .get_string(META_STORAGE)
        .ok_or("missing GigaAM storage")?;
    [PackQuant::Fp16, PackQuant::Q8_0, PackQuant::Q4_K]
        .into_iter()
        .find(|&tier| quantization::storage(tier) == Ok(tag))
        .ok_or_else(|| "unsupported GigaAM storage".into())
}

// The shared GGUF index canonicalizes trailing singleton dimensions because
// gguf_get_tensor_ne pads to four axes. Stored rank cannot be reconstructed
// from this projection; full admission must account for that limitation.
fn preflight_dims(source_shape: &[u64]) -> Vec<u64> {
    let mut dims: Vec<u64> = source_shape.iter().rev().copied().collect();
    while dims.len() > 1 && dims.last() == Some(&1) {
        dims.pop();
    }
    if dims.is_empty() {
        dims.push(1);
    }
    dims
}

fn validate_tensor_headers(
    tier: PackQuant,
    tensors: &[GgufTensorMetadata],
    variant: SourceVariant,
) -> Result<(), String> {
    let specs = source_specs(variant).map_err(|_| "invalid GigaAM source contract")?;
    let mut seen = BTreeSet::new();
    for tensor in tensors {
        // Do not allocate from attacker-controlled tensor names.
        if tensor.name.len() > 63 || !seen.insert(tensor.name.as_str()) {
            return Err("invalid or duplicate GigaAM tensor name".into());
        }
        let spec = specs.get(&tensor.name).ok_or("unexpected GigaAM tensor")?;
        let dims = preflight_dims(&spec.shape);
        if tensor.dims != dims {
            return Err(format!("invalid GigaAM tensor shape: {}", tensor.name));
        }
        let native = match spec.dtype {
            "F16" => GgufWriteTensorType::F16,
            "F32" => GgufWriteTensorType::F32,
            _ => return Err("invalid GigaAM source dtype contract".into()),
        };
        let expected = quantization::write_type(&tensor.name, &dims, tier, native)?;
        if tensor.ggml_type != expected.ggml_type() {
            return Err(format!(
                "invalid native GigaAM tensor type: {}",
                tensor.name
            ));
        }
        let width = usize::try_from(dims[0]).map_err(|_| "invalid GigaAM input width")?;
        let row =
            ggml_row_size_bytes(tensor.ggml_type, width).ok_or("invalid GigaAM row layout")?;
        let bytes = dims[1..]
            .iter()
            .try_fold(row as u64, |n, &dim| n.checked_mul(dim))
            .ok_or("GigaAM tensor size overflow")?;
        if tensor.size_bytes != bytes {
            return Err(format!("invalid GigaAM tensor byte size: {}", tensor.name));
        }
    }
    if seen.len() != specs.len() {
        return Err("missing GigaAM tensor".into());
    }
    Ok(())
}

/// Parse and validate the candidate's two head assets from the already-pinned
/// GGUF metadata. This is not itself a verification or admission capability.
pub(crate) fn validate_candidate_text_metadata(
    metadata: &GgufMetadata,
) -> Result<(SourceVariant, SourceTextAssets), String> {
    if metadata
        .unprojected_types()
        .keys()
        .any(|key| key.starts_with("gigaam.") || key == META_MODEL_ID || key == META_STORAGE)
    {
        return Err("unsupported GigaAM metadata type".into());
    }
    if metadata
        .values()
        .keys()
        .any(|key| key.starts_with("gigaam.") && !CANDIDATE_METADATA_KEYS.contains(&key.as_str()))
    {
        return Err("unexpected GigaAM metadata".into());
    }
    let tier = candidate_quantization(metadata)?;
    let variant = match metadata.get_string(META_VARIANT) {
        Some("ctc") => SourceVariant::Ctc,
        Some("rnnt") => SourceVariant::Rnnt,
        _ => return Err("invalid GigaAM variant".into()),
    };
    if metadata.values().contains_key(META_MODEL_ID) {
        validate_model_id(
            metadata
                .get_string(META_MODEL_ID)
                .ok_or("invalid GigaAM model ID")?,
            variant,
            tier,
        )?;
    }
    let read_head =
        |head, classes_key, blank_key, tokens_key| -> Result<SourceHeadAssets, String> {
            let (classes, blank) = match (variant, head) {
                (SourceVariant::Ctc, GigaamHead::Raw) => (61, 60),
                (SourceVariant::Ctc, GigaamHead::E2e) => (146, 145),
                (SourceVariant::Rnnt, _) => (1025, 1024),
            };
            if metadata.get_u32(classes_key) != Some(classes)
                || metadata.get_u32(blank_key) != Some(blank)
            {
                return Err("invalid GigaAM head classes or blank".into());
            }
            let vocabulary = match variant {
                SourceVariant::Ctc => {
                    let words = metadata
                        .get_string_array(tokens_key)
                        .ok_or("missing CTC vocabulary")?;
                    if words.len() != blank as usize || words.iter().any(|s| s.len() > 128) {
                        return Err("invalid CTC vocabulary size".into());
                    }
                    let words = words.to_vec();
                    CtcTokenizer::new(head, words.clone()).map_err(|_| "invalid CTC vocabulary")?;
                    SourceVocabulary::Ctc(words)
                }
                SourceVariant::Rnnt => {
                    let words = metadata
                        .get_u32_array(tokens_key)
                        .ok_or("missing RNNT tokenizer")?;
                    let expected_len = match head {
                        GigaamHead::Raw => 15374,
                        GigaamHead::E2e => 14686,
                    };
                    if words.len() != expected_len {
                        return Err("invalid RNNT tokenizer size".into());
                    }
                    let bytes: Vec<u8> = words
                        .iter()
                        .map(|&v| u8::try_from(v))
                        .collect::<Result<_, _>>()
                        .map_err(|_| "invalid RNNT tokenizer byte")?;
                    RnntTokenizer::new(head, &bytes).map_err(|_| "invalid RNNT tokenizer")?;
                    SourceVocabulary::Rnnt(bytes)
                }
            };
            Ok(SourceHeadAssets {
                classes,
                blank,
                vocabulary,
            })
        };
    let raw = read_head(
        GigaamHead::Raw,
        META_RAW_CLASSES,
        META_RAW_BLANK,
        META_RAW_TOKENS,
    )?;
    let e2e = read_head(
        GigaamHead::E2e,
        META_E2E_CLASSES,
        META_E2E_BLANK,
        META_E2E_TOKENS,
    )?;
    Ok((variant, SourceTextAssets { raw, e2e }))
}

pub(crate) fn validate_runtime_pack_contract(
    preflight: &GgufRuntimeSourcePreflight,
) -> Result<(), String> {
    if preflight.metadata().get_string(META_MODEL_ID).is_none() {
        return Err("missing GigaAM model ID".into());
    }
    let (variant, _) = validate_candidate_text_metadata(preflight.metadata())?;
    validate_tensor_headers(
        candidate_quantization(preflight.metadata())?,
        preflight.tensor_index().tensors(),
        variant,
    )?;
    validate_pinned_payloads(preflight)
}

fn validate_pinned_payloads(preflight: &GgufRuntimeSourcePreflight) -> Result<(), String> {
    let reader =
        build_runtime_tensor_reader_from_preflight(preflight).map_err(|e| e.to_string())?;
    for (id, tensor) in preflight.tensor_index().tensors().iter().enumerate() {
        let payload = reader
            .host_tensor_bytes_by_id(id)
            .map_err(|e| e.to_string())?;
        if !quantization::finite_payload(tensor.ggml_type, payload.bytes) {
            return Err(format!("invalid GigaAM tensor payload: {}", tensor.name));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0};

    #[test]
    fn pinned_payloads_reject_nonfinite_values_and_both_q4_scales() {
        use crate::ggml_runtime::{
            GgufWriteTensor, load_runtime_source_metadata_and_tensor_index, write_gguf_file_v0,
        };
        use GgufWriteTensorType::{F16, F32, Q4_K, Q8_0};
        for (ty, width, block, offset) in [
            (F16, 1, 2, 0),
            (F32, 1, 4, 0),
            (Q8_0, 32, 34, 0),
            (Q4_K, 256, 144, 0),
            (Q4_K, 256, 144, 2),
        ] {
            for bits in [0u8, 0x7c, 0x7e, 0xfc] {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("weights.oasr");
                let mut data = vec![0; 2 * block];
                if ty == F32 {
                    let value = match bits {
                        0 => 0.,
                        0x7c => f32::INFINITY,
                        0x7e => f32::NAN,
                        _ => f32::NEG_INFINITY,
                    };
                    data[block..].copy_from_slice(&value.to_le_bytes());
                } else {
                    data[block + offset + 1] = bits;
                    if matches!(ty, Q8_0 | Q4_K) {
                        data[2 * block - 1] = 0xff;
                    }
                }
                let tensor = GgufWriteTensor {
                    name: "g4.9".into(),
                    dims: vec![width, 2],
                    tensor_type: ty,
                    data,
                };
                write_gguf_file_v0(&path, &Default::default(), &[tensor]).unwrap();
                let pinned = load_runtime_source_metadata_and_tensor_index(&path)
                    .unwrap()
                    .with_display_path(dir.path().join("not-reopened.oasr"));
                assert_eq!(
                    validate_pinned_payloads(&pinned).is_ok(),
                    bits == 0,
                    "{ty:?} {offset} {bits}"
                );
            }
        }
    }

    #[test]
    fn unsupported_wire_types_cannot_hide_family_keys() {
        use crate::ggml_runtime::read_gguf_metadata;
        // GGUF v3 INT32 and ARRAY<INT32> have no GgufMetadataValue projection.
        for key in [
            "gigaam.v4.extra",
            "gigaam.other",
            META_MODEL_ID,
            META_STORAGE,
            "other.extra",
        ] {
            for array in [false, true] {
                let file = tempfile::NamedTempFile::new().unwrap();
                let mut bytes = b"GGUF".to_vec();
                bytes.extend(3u32.to_le_bytes());
                bytes.extend(0u64.to_le_bytes());
                bytes.extend(1u64.to_le_bytes());
                bytes.extend((key.len() as u64).to_le_bytes());
                bytes.extend(key.as_bytes());
                if array {
                    bytes.extend(9u32.to_le_bytes());
                }
                bytes.extend(5u32.to_le_bytes());
                if array {
                    bytes.extend(1u64.to_le_bytes());
                }
                bytes.extend(42i32.to_le_bytes());
                bytes.resize(bytes.len().next_multiple_of(32), 0);
                std::fs::write(file.path(), bytes).unwrap();
                let metadata = read_gguf_metadata(file.path()).unwrap();
                // The sandbox transports the metadata projection as JSON.
                let metadata: GgufMetadata =
                    serde_json::from_slice(&serde_json::to_vec(&metadata).unwrap()).unwrap();
                assert!(metadata.get(key).is_none());
                assert_eq!(
                    metadata.unprojected_types()[key],
                    if array { (9, Some(5)) } else { (5, None) }
                );
                let err = validate_candidate_text_metadata(&metadata).err().unwrap();
                assert_eq!(
                    err,
                    if key == "other.extra" {
                        "missing GigaAM storage"
                    } else {
                        "unsupported GigaAM metadata type"
                    }
                );
            }
        }
    }

    fn validate_native_tensor_headers(
        tensors: &[GgufTensorMetadata],
        variant: SourceVariant,
    ) -> Result<(), String> {
        validate_tensor_headers(PackQuant::Fp16, tensors, variant)
    }

    #[test]
    fn exact_block_types_and_sizes_for_both_variants() {
        for variant in [SourceVariant::Ctc, SourceVariant::Rnnt] {
            for tier in [PackQuant::Q8_0, PackQuant::Q4_K] {
                let mut tensors = fixture(variant);
                let mut counts = [0, 0];
                for tensor in &mut tensors {
                    let name = super::super::tensor_names::expand_name(&tensor.name).unwrap();
                    if !name.starts_with("model.encoder.")
                        || !name.ends_with(".weight")
                        || tensor.dims.len() != 2
                        || name.ends_with(".proj.weight")
                    {
                        continue;
                    }
                    let q4 = tier == PackQuant::Q4_K && name.contains(".feed_forward");
                    let (ty, block, bytes) = if q4 {
                        (GGML_TYPE_Q4_K, 256, 144)
                    } else {
                        (GGML_TYPE_Q8_0, 32, 34)
                    };
                    assert_eq!(tensor.dims[0] % block, 0, "{name}");
                    counts[usize::from(q4)] += 1;
                    tensor.ggml_type = ty;
                    tensor.size_bytes = tensor.dims[0] / block * bytes * tensor.dims[1];
                }
                assert_eq!(
                    counts,
                    if tier == PackQuant::Q4_K {
                        [74, 54]
                    } else {
                        [128, 0]
                    }
                );
                validate_tensor_headers(tier, &tensors, variant).unwrap();
                for other in [
                    PackQuant::Fp16,
                    PackQuant::Q8_0,
                    PackQuant::Q4_K,
                    PackQuant::Q3_K,
                ] {
                    if tier != other {
                        assert!(validate_tensor_headers(other, &tensors, variant).is_err());
                    }
                }
                for id in ["g4.9", "g4.4", "g4.93", "g4.230", "g4.327"] {
                    let mut bad = tensors.clone();
                    let t = bad.iter_mut().find(|t| t.name == id).unwrap();
                    t.ggml_type = if t.ggml_type == GGML_TYPE_Q8_0 {
                        GGML_TYPE_Q4_K
                    } else {
                        GGML_TYPE_Q8_0
                    };
                    assert!(validate_tensor_headers(tier, &bad, variant).is_err());
                }
                let matrix = tensors.iter_mut().find(|t| t.name == "g4.9").unwrap();
                matrix.size_bytes -= 1;
                assert!(validate_tensor_headers(tier, &tensors, variant).is_err());
            }
        }
    }

    fn fixture(variant: SourceVariant) -> Vec<GgufTensorMetadata> {
        source_specs(variant)
            .unwrap()
            .into_iter()
            .map(|(name, spec)| {
                let dims = preflight_dims(&spec.shape);
                let (ggml_type, width, type_name) = match spec.dtype {
                    "F16" => (GGML_TYPE_F16, 2, "f16"),
                    "F32" => (GGML_TYPE_F32, 4, "f32"),
                    _ => panic!("unsupported fixture dtype"),
                };
                let size_bytes = dims
                    .iter()
                    .try_fold(width, |n: u64, &d| n.checked_mul(d))
                    .unwrap();
                GgufTensorMetadata {
                    name,
                    dims,
                    ggml_type,
                    type_name: type_name.into(),
                    size_bytes,
                    offset_bytes: 0,
                }
            })
            .collect()
    }

    #[test]
    #[ignore = "requires GIGAAM_CTC and GIGAAM_RNNT official safetensors paths"]
    fn real_source_headers_project_to_native_index() {
        use super::super::tensor_names::compact_name;
        use crate::models::local_source_import::SafetensorsFile;
        for (key, variant) in [
            ("GIGAAM_CTC", SourceVariant::Ctc),
            ("GIGAAM_RNNT", SourceVariant::Rnnt),
        ] {
            let source = SafetensorsFile::open(std::env::var_os(key).unwrap()).unwrap();
            let tensors: Vec<_> = source
                .header()
                .tensors
                .iter()
                .map(|t| {
                    let (ggml_type, type_name) = match t.dtype.as_str() {
                        "F16" => (GGML_TYPE_F16, "f16"),
                        "F32" => (GGML_TYPE_F32, "f32"),
                        _ => panic!("unexpected source type"),
                    };
                    GgufTensorMetadata {
                        name: compact_name(&t.name).unwrap(),
                        dims: preflight_dims(&t.shape),
                        ggml_type,
                        type_name: type_name.into(),
                        size_bytes: t.data_offsets[1] - t.data_offsets[0],
                        offset_bytes: 0,
                    }
                })
                .collect();
            assert!(validate_native_tensor_headers(&tensors, variant).is_ok());
        }
    }

    #[test]
    fn native_headers_enforce_exact_variant_and_storage() {
        for variant in [SourceVariant::Ctc, SourceVariant::Rnnt] {
            let tensors = fixture(variant);
            assert_eq!(preflight_dims(&[1, 1, 10000, 16]), [16, 10000]);
            assert_eq!(preflight_dims(&[]), [1]);
            assert!(validate_native_tensor_headers(&tensors, variant).is_ok());
            let other = if variant == SourceVariant::Ctc {
                SourceVariant::Rnnt
            } else {
                SourceVariant::Ctc
            };
            assert!(validate_native_tensor_headers(&tensors, other).is_err());
            for name in ["g4.93", "g4.230", "g4.327"] {
                let projection = tensors.iter().find(|t| t.name == name).unwrap();
                assert_eq!(projection.ggml_type, GGML_TYPE_F16);
                let mut wrong = tensors.clone();
                wrong.iter_mut().find(|t| t.name == name).unwrap().ggml_type = GGML_TYPE_F32;
                assert!(validate_native_tensor_headers(&wrong, variant).is_err());
            }
            let mut bad = tensors.clone();
            bad.pop();
            assert!(validate_native_tensor_headers(&bad, variant).is_err());
            let mut bad = tensors.clone();
            bad.push(bad[0].clone());
            assert!(validate_native_tensor_headers(&bad, variant).is_err());
            let mut bad = tensors.clone();
            let extra = fixture(other)
                .into_iter()
                .find(|candidate| !tensors.iter().any(|tensor| tensor.name == candidate.name))
                .unwrap();
            bad.push(extra);
            assert!(validate_native_tensor_headers(&bad, variant).is_err());
            let mut bad = tensors.clone();
            bad[0].name = "g4.000".into();
            assert!(validate_native_tensor_headers(&bad, variant).is_err());
            let mut bad = tensors.clone();
            bad[0].dims.push(u64::MAX);
            assert!(validate_native_tensor_headers(&bad, variant).is_err());
            let mut bad = tensors.clone();
            let matrix = bad
                .iter_mut()
                .find(|t| t.dims.len() == 2 && t.dims[0] != t.dims[1])
                .unwrap();
            matrix.dims.swap(0, 1);
            assert!(validate_native_tensor_headers(&bad, variant).is_err());
            let mut bad = tensors.clone();
            bad[0].size_bytes = u64::MAX;
            assert!(validate_native_tensor_headers(&bad, variant).is_err());
            let mut bad = tensors.clone();
            bad[0].ggml_type = i32::MAX;
            assert!(validate_native_tensor_headers(&bad, variant).is_err());
        }
    }
}
