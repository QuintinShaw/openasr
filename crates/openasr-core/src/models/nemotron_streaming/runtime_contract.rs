//! Fixed geometry and tensor recipes for the multilingual 0.6B RNNT.
use super::package_import::TENSOR_QUANTIZATION_CONTRACT;
use super::tensors::{SourceTensor, StorageRole, inventory};
use crate::ggml_runtime::{GgufMetadata, GgufWriteTensorType};
use crate::models::pack_quant::PackQuant;
use crate::models::runtime_contract::required_u64_scalar;
use crate::models::runtime_pack_contract::{metadata_validation_error, tensor_validation_error};

pub(crate) const HPARAMS: &[(&str, u32)] = &[
    ("nemotron-streaming.n_layers", 24),
    ("nemotron-streaming.hidden_size", 1024),
    ("nemotron-streaming.n_heads", 8),
    ("nemotron-streaming.ffn_dim", 4096),
    ("nemotron-streaming.conv_kernel", 9),
    ("nemotron-streaming.n_mels", 128),
    ("nemotron-streaming.subsampling_factor", 8),
    ("nemotron-streaming.subsampling_channels", 256),
    ("nemotron-streaming.vocab_size", 13088),
    ("nemotron-streaming.blank_token_id", 13087),
    ("nemotron-streaming.pred_hidden", 640),
    ("nemotron-streaming.pred_layers", 2),
    ("nemotron-streaming.max_symbols_per_step", 10),
    ("nemotron-streaming.num_prompts", 128),
    ("nemotron-streaming.default_prompt_id", 101),
    ("nemotron-streaming.sliding_window", 57),
    ("nemotron-streaming.lookahead", 3),
    ("nemotron-streaming.prompt_intermediate_size", 2048),
];

fn validate_geometry(metadata: &GgufMetadata) -> Result<(), String> {
    for &(key, value) in HPARAMS {
        let actual = required_u64_scalar(metadata, key).map_err(|e| e.to_string())?;
        if actual != u64::from(value) {
            return Err(format!("{key} must be {value}, got {actual}"));
        }
    }
    Ok(())
}

fn expected_type(
    name: &str,
    spec: &SourceTensor,
    dims: &[u64],
    quant: PackQuant,
) -> GgufWriteTensorType {
    if matches!(spec.role, StorageRole::Vector | StorageRole::Frontend) {
        return GgufWriteTensorType::F32;
    }
    TENSOR_QUANTIZATION_CONTRACT
        .import_write_type(name, dims, false, quant)
        .unwrap_or(GgufWriteTensorType::F16)
}

fn validate_tensors<'a>(
    tensors: impl IntoIterator<Item = (&'a str, &'a [u64], i32)>,
) -> Result<(), String> {
    let mut remaining = inventory();
    // A pack must agree with a single recipe across every layer, including Q4_K's Q8 exceptions.
    let mut recipes = vec![PackQuant::Fp16, PackQuant::Q8_0, PackQuant::Q4_K];
    for (name, dims, kind) in tensors {
        let spec = remaining
            .remove(name)
            .ok_or_else(|| format!("unknown or duplicate tensor {name}"))?;
        if dims != spec.runtime_dims() {
            return Err(format!("invalid shape for {name}: {dims:?}"));
        }
        recipes.retain(|&q| expected_type(name, &spec, dims, q).ggml_type() == kind);
        if recipes.is_empty() {
            return Err(format!("incompatible tensor storage for {name}"));
        }
    }
    if let Some((name, _)) = remaining.first_key_value() {
        return Err(format!("missing tensor {name}"));
    }
    Ok(())
}

pub(crate) fn validate_runtime_pack_contract(
    preflight: &crate::GgufRuntimeSourcePreflight,
) -> Result<(), String> {
    validated_vocabulary(preflight).map(|_| ())
}

pub(super) fn validated_vocabulary(
    preflight: &crate::GgufRuntimeSourcePreflight,
) -> Result<&[String], String> {
    let meta = preflight.metadata();
    let tokens = validate_geometry(meta)
        .and_then(|()| super::tokenizer::validate_metadata(meta))
        .map_err(|e| metadata_validation_error("nemotron-streaming", e))?;
    validate_tensors(
        preflight
            .tensor_index()
            .tensors()
            .iter()
            .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ggml_type)),
    )
    .map_err(tensor_validation_error)?;
    Ok(tokens)
}

#[cfg(test)]
pub(crate) fn nemotron_streaming_runtime_tensors() -> Vec<(String, Vec<u64>, GgufWriteTensorType)> {
    inventory()
        .into_iter()
        .map(|(name, spec)| {
            let dims = spec.runtime_dims();
            let kind = expected_type(&name, &spec, &dims, PackQuant::Fp16);
            (name, dims, kind)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::GgufMetadataValue;
    #[test]
    fn geometry_is_pinned() {
        let mut values = HPARAMS
            .iter()
            .map(|&(k, v)| (k.to_owned(), GgufMetadataValue::U32(v)))
            .collect::<std::collections::BTreeMap<_, _>>();
        validate_geometry(&GgufMetadata::from_values_for_test(values.clone())).unwrap();
        values.insert(
            "nemotron-streaming.lookahead".into(),
            GgufMetadataValue::U32(13),
        );
        assert!(validate_geometry(&GgufMetadata::from_values_for_test(values)).is_err());
    }

    #[test]
    fn recipes_are_complete_and_cannot_be_mixed() {
        use GgufWriteTensorType::*;
        let mut all = nemotron_streaming_runtime_tensors();
        let check = |ts: &[(String, Vec<u64>, GgufWriteTensorType)]| {
            validate_tensors(
                ts.iter()
                    .map(|(n, d, t)| (n.as_str(), d.as_slice(), t.ggml_type())),
            )
        };
        check(&all).unwrap();
        assert!(check(&all[1..]).is_err());
        let schema = inventory();
        for (q, counts) in [
            (PackQuant::Fp16, [381, 274, 0, 0]),
            (PackQuant::Q8_0, [381, 0, 274, 0]),
            (PackQuant::Q4_K, [381, 0, 10, 264]),
        ] {
            for (name, dims, kind) in &mut all {
                *kind = expected_type(name, &schema[name.as_str()], dims, q);
            }
            check(&all).unwrap();
            assert_eq!(
                [F32, F16, Q8_0, Q4_K].map(|kind| all.iter().filter(|t| t.2 == kind).count()),
                counts
            );
        }
        all.iter_mut().find(|t| t.2 == Q4_K).unwrap().2 = Q8_0;
        assert!(check(&all).is_err());
    }
}
