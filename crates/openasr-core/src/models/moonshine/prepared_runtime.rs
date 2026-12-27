use thiserror::Error;

use super::runtime_contract::{
    MoonshineExecutionMetadata, parse_moonshine_execution_metadata,
    validate_moonshine_runtime_tensors_with_index,
};
use super::tokenizer::MoonshineTokenizer;
use super::weights::{
    MoonshineDecoderWeights, MoonshineEncoderWeights, load_moonshine_decoder_weights,
    load_moonshine_encoder_weights,
};
use crate::ggml_runtime::GgufRuntimeSourcePreflight;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;

#[derive(Debug, Clone)]
pub(crate) struct MoonshinePreparedRuntime {
    // Keep the verified generation, not a graph or backend. A canceled shared
    // owner must discard both stages, but the next owner can bind the same
    // read-only weights without unmapping and faulting in the entire pack.
    pub(super) cpu_source: Option<GgufRuntimeSourcePreflight>,
    pub metadata: MoonshineExecutionMetadata,
    pub tokenizer: MoonshineTokenizer,
    pub encoder_weights: MoonshineEncoderWeights,
    pub decoder_weights: MoonshineDecoderWeights,
}

// The header Arcs can outlive the request that parsed them. Account for
// their backing allocations in the prepared owner, not just the Arc handles.
// The pack bytes themselves remain covered by shared mapping residency.
fn retained_header_bytes(
    metadata: &crate::GgufMetadata,
    index: &crate::GgufTensorIndex,
) -> Result<u64, String> {
    use crate::ggml_runtime::GgufMetadataValue;
    let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
    bytes.add(index.retained_index_bytes()?, "GGUF index")?;
    bytes.add_usize(size_of::<crate::GgufMetadata>(), "GGUF metadata")?;
    for (key, value) in metadata.values() {
        bytes.add_usize(
            size_of::<(String, GgufMetadataValue)>(),
            "GGUF metadata entry",
        )?;
        bytes.add_string(key, "GGUF metadata key")?;
        match value {
            GgufMetadataValue::String(s) => bytes.add_string(s, "GGUF string")?,
            GgufMetadataValue::StringArray(strings) => {
                bytes.add_vec(strings, "GGUF strings")?;
                for s in strings {
                    bytes.add_string(s, "GGUF string item")?;
                }
            }
            GgufMetadataValue::U32Array(values) => bytes.add_vec(values, "GGUF integers")?,
            GgufMetadataValue::U32(_)
            | GgufMetadataValue::U64(_)
            | GgufMetadataValue::Bool(_)
            | GgufMetadataValue::F32(_) => {}
        }
    }
    Ok(bytes.finish())
}

#[cfg(test)]
#[test]
fn prepared_header_counts_nested_token_capacity() {
    use crate::ggml_runtime::GgufMetadataValue;
    let index = crate::GgufTensorIndex::empty_for_test("test.oasr".into());
    let baseline = retained_header_bytes(&crate::GgufMetadata::default(), &index).unwrap();
    let mut tokens = Vec::with_capacity(4);
    tokens.push(String::with_capacity(128));
    let key = String::from("tokens");
    let extra = size_of::<(String, GgufMetadataValue)>()
        + key.capacity()
        + tokens.capacity() * size_of::<String>()
        + tokens[0].capacity();
    let metadata = crate::GgufMetadata::from_values_for_test(
        [(key, GgufMetadataValue::StringArray(tokens))].into(),
    );
    assert_eq!(
        retained_header_bytes(&metadata, &index).unwrap(),
        baseline + extra as u64
    );
}

impl MoonshinePreparedRuntime {
    pub(crate) fn system_memory_quote(
        metadata: &crate::GgufMetadata,
        tensor_index: &crate::GgufTensorIndex,
        pack_content_id: &str,
    ) -> Result<
        crate::models::system_memory_owner::SystemMemoryAllocationQuote,
        crate::models::system_memory_owner::SystemMemoryOwnerError,
    > {
        use crate::models::prepared_runtime_cache::PreparedRuntimeQuoteBuilder;

        let execution = parse_moonshine_execution_metadata(metadata).map_err(|error| {
            crate::models::system_memory_owner::SystemMemoryOwnerError::capacity_failure(
                "prepared_runtime_quote",
                error.to_string(),
            )
        })?;
        let mut quote = PreparedRuntimeQuoteBuilder::new::<Self>(pack_content_id);
        if crate::models::graph_runtime_config::linux_x86_openmp() {
            let header = retained_header_bytes(metadata, tensor_index).map_err(|reason| {
                crate::models::system_memory_owner::SystemMemoryOwnerError::capacity_failure(
                    "prepared_runtime_quote",
                    reason,
                )
            })?;
            quote.add_stable_owned_bytes(header, "moonshine source header")?;
            quote.add_owned_bytes(tensor_index.path().as_os_str().len() as u64, "source path")?;
            quote.add_owned_bytes(pack_content_id.len() as u64, "source digest")?;
        }
        quote.add_tokenizer_metadata(metadata, false)?;
        for name in [
            "enc.conv1.weight",
            "enc.conv2.weight",
            "enc.conv2.bias",
            "enc.conv3.weight",
            "enc.conv3.bias",
            "enc.groupnorm.weight",
            "enc.groupnorm.bias",
            "enc.out_norm.weight",
            "dec.out_norm.weight",
        ] {
            quote.add_tensor_f32(tensor_index, name)?;
        }
        if super::weights::pack_f32_embedding(tensor_index) {
            quote.add_tensor_metadata(tensor_index, "dec.emb.weight")?;
        } else {
            quote.add_tensor_f32(tensor_index, "dec.emb.weight")?;
        }
        quote.add_structural_bytes(
            checked_layer_descriptor_bytes::<super::weights::MoonshineEncoderLayerWeights>(
                execution.encoder_layers,
                "moonshine encoder layer descriptors",
            )?,
            "moonshine encoder layer descriptors",
        )?;
        quote.add_structural_bytes(
            checked_layer_descriptor_bytes::<super::weights::MoonshineDecoderLayerWeights>(
                execution.decoder_layers,
                "moonshine decoder layer descriptors",
            )?,
            "moonshine decoder layer descriptors",
        )?;
        for layer_idx in 0..execution.encoder_layers {
            let prefix = format!("enc.blk.{layer_idx}.");
            for suffix in [
                "attn_norm.weight",
                "ffn_norm.weight",
                "ffn_up.bias",
                "ffn_down.bias",
            ] {
                quote.add_tensor_f32(tensor_index, &format!("{prefix}{suffix}"))?;
            }
            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_o.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                quote.add_tensor_metadata(tensor_index, &format!("{prefix}{suffix}"))?;
            }
        }
        for layer_idx in 0..execution.decoder_layers {
            let prefix = format!("dec.blk.{layer_idx}.");
            for suffix in [
                "attn_norm.weight",
                "cross_norm.weight",
                "ffn_norm.weight",
                "ffn_up.bias",
                "ffn_down.bias",
            ] {
                quote.add_tensor_f32(tensor_index, &format!("{prefix}{suffix}"))?;
            }
            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_o.weight",
                "cross_q.weight",
                "cross_k.weight",
                "cross_v.weight",
                "cross_o.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                quote.add_tensor_metadata(tensor_index, &format!("{prefix}{suffix}"))?;
            }
        }
        quote.finish()
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        if let Some(source) = &self.cpu_source {
            bytes.add(
                retained_header_bytes(source.metadata(), source.tensor_index())?,
                "moonshine source header",
            )?;
            let source = source.runtime_source();
            bytes.add_usize(source.path().as_os_str().len(), "source path")?;
            bytes.add_usize(source.content_id().len(), "source digest")?;
        }
        bytes.add(
            self.tokenizer.retained_system_memory_bytes()?,
            "moonshine prepared tokenizer",
        )?;
        bytes.add(
            self.encoder_weights.retained_system_memory_bytes()?,
            "moonshine prepared encoder weights",
        )?;
        bytes.add(
            self.decoder_weights.retained_system_memory_bytes()?,
            "moonshine prepared decoder weights",
        )?;
        Ok(bytes.finish())
    }
}

fn checked_layer_descriptor_bytes<T>(
    count: usize,
    label: &str,
) -> Result<u64, crate::models::system_memory_owner::SystemMemoryOwnerError> {
    let bytes = count.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
        crate::models::system_memory_owner::SystemMemoryOwnerError::capacity_failure(
            "prepared_runtime_quote",
            format!("{label} byte count overflowed"),
        )
    })?;
    u64::try_from(bytes).map_err(|_| {
        crate::models::system_memory_owner::SystemMemoryOwnerError::capacity_failure(
            "prepared_runtime_quote",
            format!("{label} byte count does not fit u64"),
        )
    })
}

#[derive(Debug, Error)]
pub(crate) enum MoonshinePreparedRuntimeError {
    #[error("moonshine runtime contract check failed: {reason}")]
    RuntimeContractViolation { reason: String },
    #[error("moonshine runtime tensor reader build failed: {reason}")]
    TensorReaderBuildFailed { reason: String },
    #[error("moonshine tokenizer materialization failed: {reason}")]
    TokenizerBuildFailed { reason: String },
    #[error("moonshine encoder weight build failed: {reason}")]
    EncoderWeightsBuildFailed { reason: String },
    #[error("moonshine decoder weight build failed: {reason}")]
    DecoderWeightsBuildFailed { reason: String },
}

pub(crate) fn build_moonshine_prepared_runtime(
    preflight: &GgufRuntimeSourcePreflight,
) -> Result<MoonshinePreparedRuntime, MoonshinePreparedRuntimeError> {
    let metadata = parse_moonshine_execution_metadata(&preflight.metadata).map_err(|error| {
        MoonshinePreparedRuntimeError::RuntimeContractViolation {
            reason: error.to_string(),
        }
    })?;
    validate_moonshine_runtime_tensors_with_index(&preflight.tensor_index, metadata).map_err(
        |error| MoonshinePreparedRuntimeError::RuntimeContractViolation {
            reason: error.to_string(),
        },
    )?;
    let tensor_reader = build_runtime_tensor_reader_from_preflight(preflight).map_err(|error| {
        MoonshinePreparedRuntimeError::TensorReaderBuildFailed {
            reason: error.to_string(),
        }
    })?;
    let tokenizer =
        MoonshineTokenizer::from_gguf_metadata(&preflight.metadata).map_err(|error| {
            MoonshinePreparedRuntimeError::TokenizerBuildFailed {
                reason: error.to_string(),
            }
        })?;
    let encoder_weights =
        load_moonshine_encoder_weights(&tensor_reader, metadata).map_err(|error| {
            MoonshinePreparedRuntimeError::EncoderWeightsBuildFailed {
                reason: error.to_string(),
            }
        })?;
    let decoder_weights =
        load_moonshine_decoder_weights(&tensor_reader, metadata).map_err(|error| {
            MoonshinePreparedRuntimeError::DecoderWeightsBuildFailed {
                reason: error.to_string(),
            }
        })?;
    Ok(MoonshinePreparedRuntime {
        cpu_source: crate::models::graph_runtime_config::linux_x86_openmp()
            .then(|| preflight.clone()),
        metadata,
        tokenizer,
        encoder_weights,
        decoder_weights,
    })
}
