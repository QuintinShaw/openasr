//! Admission contract for the local Canary FastConformer + Transformer pack.

use std::collections::BTreeMap;

use thiserror::Error;

use crate::GgufRuntimeSourcePreflight;
use crate::arch::CANARY_GGML_ARCHITECTURE_ID;
use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GgufWriteValue};
use crate::models::fastconformer::{
    FastConformerContractGeometry, fastconformer_encoder_tensor_descriptors,
};
use crate::models::oasr_metadata::{TOKENIZER_GGML_MODEL_KEY, TOKENIZER_GGML_TOKENS_KEY};
use crate::models::runtime_contract::{
    ScalarMetadataView, required_string_scalar, required_u64_scalar,
};
use crate::models::tensor_binding::TensorBindingDescriptorRequirement::{ExactDims, VectorLen};

pub(crate) const TOKENIZER_GGML_MODEL_VALUE_UNIGRAM: &str = "unigram";
pub(crate) const CANARY_N_MELS: usize = 128;
pub(crate) const CANARY_FFT_SIZE: usize = 512;
pub(crate) const CANARY_WINDOW_LENGTH: usize = 400;
pub(crate) const CANARY_PROMPT_LENGTH: usize = 9;

#[derive(Debug, Error)]
#[error("canary metadata contract failed: {0}")]
pub(crate) struct CanaryRuntimeContractError(String);

// Keep the metadata's field names, read-side conversion and writer in lockstep.
macro_rules! execution_metadata {
    ($($field:ident: $ty:ty => $key:literal),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) struct CanaryExecutionMetadata {
            $(pub $field: $ty,)+
            pub n_mels: usize,
        }

        impl CanaryExecutionMetadata {
            pub(crate) fn gguf_fields(&self) -> impl Iterator<Item = (&'static str, u64)> {
                [$(($key, self.$field as u64)),+].into_iter()
            }

            pub(crate) fn write_gguf_fields(&self, values: &mut BTreeMap<String, GgufWriteValue>) {
                values.extend(self.gguf_fields().map(|(key, value)| (key.to_string(), GgufWriteValue::U64(value))));
            }
        }

        pub(crate) fn parse_canary_execution_metadata<M: ScalarMetadataView>(
            source: &M,
        ) -> Result<CanaryExecutionMetadata, CanaryRuntimeContractError> {
            let architecture = required_string_scalar(source, "general.architecture")
                .map_err(|error| CanaryRuntimeContractError(error.to_string()))?;
            if architecture != CANARY_GGML_ARCHITECTURE_ID {
                return Err(CanaryRuntimeContractError(format!(
                    "unexpected general.architecture '{architecture}', expected '{CANARY_GGML_ARCHITECTURE_ID}'"
                )));
            }
            let metadata = CanaryExecutionMetadata {
                $($field: <$ty>::try_from(required_u64_scalar(source, $key)
                    .map_err(|error| CanaryRuntimeContractError(error.to_string()))?)
                    .map_err(|_| CanaryRuntimeContractError(format!("{} exceeds its integer range", $key)))?,)+
                n_mels: CANARY_N_MELS,
            };
            metadata.validate()?;
            Ok(metadata)
        }
    };
}

execution_metadata! {
    encoder_n_layers: usize => "canary.encoder.n_layers",
    encoder_d_model: usize => "canary.encoder.d_model",
    encoder_n_heads: usize => "canary.encoder.n_heads",
    encoder_ffn_dim: usize => "canary.encoder.ffn_dim",
    conv_channels: usize => "canary.encoder.conv_channels",
    conv_kernel_size: usize => "canary.encoder.conv_kernel_size",
    decoder_n_layers: usize => "canary.decoder.n_layers",
    d_model: usize => "canary.decoder.d_model",
    decoder_n_heads: usize => "canary.decoder.n_heads",
    decoder_ffn_dim: usize => "canary.decoder.ffn_dim",
    vocab_size: usize => "canary.vocab_size",
    bos_token_id: u32 => "canary.bos_token_id",
    pad_token_id: u32 => "canary.pad_token_id",
    eos_token_id: u32 => "canary.eos_token_id",
    unk_token_id: u32 => "canary.unk_token_id",
    max_source_positions: usize => "canary.max_source_positions",
    max_target_positions: usize => "canary.max_target_positions",
    max_generated_tokens: usize => "canary.max_generated_tokens",
}

impl CanaryExecutionMetadata {
    pub(crate) fn validate(&self) -> Result<(), CanaryRuntimeContractError> {
        // Bound untrusted geometry before it can drive tensor enumeration or
        // graph sizing. Smaller shapes are used by the weight-free fixtures.
        for (label, value, limit) in [
            ("encoder layer count", self.encoder_n_layers, 32),
            ("decoder layer count", self.decoder_n_layers, 16),
            ("encoder width", self.encoder_d_model, 2048),
            ("decoder width", self.d_model, 2048),
            ("encoder head count", self.encoder_n_heads, 32),
            ("decoder head count", self.decoder_n_heads, 32),
            ("encoder FFN width", self.encoder_ffn_dim, 8192),
            ("decoder FFN width", self.decoder_ffn_dim, 8192),
            ("subsampling channels", self.conv_channels, 512),
            ("vocabulary size", self.vocab_size, 16384),
            ("maximum source positions", self.max_source_positions, 500),
            ("maximum target positions", self.max_target_positions, 1024),
            ("maximum generated tokens", self.max_generated_tokens, 512),
        ] {
            if value == 0 || value > limit {
                return Err(CanaryRuntimeContractError(format!(
                    "{label} {value} is outside 1..={limit}"
                )));
            }
        }
        // One second of minimum padding produces 100 mel frames, then 8x
        // subsampling. A smaller cross-KV table cannot serve any request.
        if self.max_source_positions < 100_usize.div_ceil(8) {
            return Err(CanaryRuntimeContractError(
                "source capacity cannot hold the minimum padded clip".to_string(),
            ));
        }
        // Match the checkpoint's 1024 / 8 head width. Both decoder attention
        // paths require a supported fused attention width on every backend.
        if self.d_model != 128 * self.decoder_n_heads {
            return Err(CanaryRuntimeContractError(
                "Canary decoder head width must be 128".to_string(),
            ));
        }
        if self.n_mels != CANARY_N_MELS
            || self.conv_kernel_size != 9
            || !self.encoder_d_model.is_multiple_of(2)
            || !self.encoder_d_model.is_multiple_of(self.encoder_n_heads)
        {
            return Err(CanaryRuntimeContractError(
                "invalid FastConformer or Transformer geometry".to_string(),
            ));
        }
        crate::capacity::topology::causal_prefix_positions_with_context_cap(
            "canary.decoder.self_kv",
            CANARY_PROMPT_LENGTH,
            self.max_generated_tokens,
            self.max_target_positions,
        )
        .map_err(|error| CanaryRuntimeContractError(error.to_string()))?;
        let special_ids = [
            self.unk_token_id,
            self.pad_token_id,
            self.eos_token_id,
            self.bos_token_id,
        ];
        for (index, &id) in special_ids.iter().enumerate() {
            if id as usize >= self.vocab_size || special_ids[..index].contains(&id) {
                return Err(CanaryRuntimeContractError(format!(
                    "special ids must be distinct and within the vocabulary: {special_ids:?}"
                )));
            }
        }
        Ok(())
    }
}

pub(super) fn canary_encoder_geometry(
    metadata: &CanaryExecutionMetadata,
) -> FastConformerContractGeometry {
    FastConformerContractGeometry {
        n_layers: metadata.encoder_n_layers,
        hidden_size: metadata.encoder_d_model,
        ffn_dim: metadata.encoder_ffn_dim,
        conv_kernel: metadata.conv_kernel_size,
        n_heads: metadata.encoder_n_heads,
        head_dim: metadata.encoder_d_model / metadata.encoder_n_heads,
        n_mels: metadata.n_mels,
        subsampling_channels: metadata.conv_channels,
        bias_present: true,
    }
}

pub(crate) fn canary_runtime_tensors(
    metadata: &CanaryExecutionMetadata,
) -> Vec<(String, Vec<u64>)> {
    let mut tensors: Vec<_> =
        fastconformer_encoder_tensor_descriptors(&canary_encoder_geometry(metadata))
            .into_iter()
            .map(|binding| {
                let dims = match binding.requirement {
                    ExactDims(dims) => dims.into_iter().map(|dim| dim as u64).collect(),
                    VectorLen(len) => vec![len as u64],
                    _ => unreachable!("FastConformer encoder declares exact tensor extents"),
                };
                (binding.tensor_name, dims)
            })
            .collect();
    let d = metadata.d_model as u64;
    let ffn = metadata.decoder_ffn_dim as u64;
    let vocab = metadata.vocab_size as u64;
    let mut add = |name: &str, dims: &[u64]| tensors.push((name.to_string(), dims.to_vec()));
    add(
        "fe.mel_fb",
        &[(CANARY_FFT_SIZE / 2 + 1) as u64, metadata.n_mels as u64],
    );
    add("fe.window", &[CANARY_WINDOW_LENGTH as u64]);
    add("enc.proj.weight", &[metadata.encoder_d_model as u64, d]);
    add("enc.proj.bias", &[d]);
    add("dec.tok_emb.weight", &[d, vocab]);
    add("dec.pos.weight", &[d, metadata.max_target_positions as u64]);
    add("dec.emb_ln.weight", &[d]);
    add("dec.emb_ln.bias", &[d]);
    add("dec.out_norm.weight", &[d]);
    add("dec.out_norm.bias", &[d]);
    add("dec.head.weight", &[d, vocab]);
    add("dec.head.bias", &[vocab]);
    for layer in 0..metadata.decoder_n_layers {
        let prefix = format!("dec.blk.{layer}");
        for sublayer in ["self_attn", "cross_attn", "ffn"] {
            add(&format!("{prefix}.{sublayer}.norm.weight"), &[d]);
            add(&format!("{prefix}.{sublayer}.norm.bias"), &[d]);
        }
        for attention in ["self_attn", "cross_attn"] {
            for projection in ["q", "k", "v", "out"] {
                add(
                    &format!("{prefix}.{attention}.{projection}.weight"),
                    &[d, d],
                );
                add(&format!("{prefix}.{attention}.{projection}.bias"), &[d]);
            }
        }
        add(&format!("{prefix}.ffn.up.weight"), &[d, ffn]);
        add(&format!("{prefix}.ffn.up.bias"), &[ffn]);
        add(&format!("{prefix}.ffn.down.weight"), &[ffn, d]);
        add(&format!("{prefix}.ffn.down.bias"), &[d]);
    }
    tensors
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CanaryTensorStorage {
    F32,
    F16,
    Quantizable,
}

/// Storage policy for contract-listed tensors, shared by import and admission.
pub(super) fn canary_tensor_storage(name: &str, dims: &[u64]) -> CanaryTensorStorage {
    if dims.len() == 2 {
        canary_matrix_storage(name)
    } else {
        CanaryTensorStorage::F32
    }
}

pub(super) fn canary_matrix_storage(name: &str) -> CanaryTensorStorage {
    use CanaryTensorStorage::{F16, F32, Quantizable};
    if !name.ends_with(".weight") || name == "dec.pos.weight" {
        F32
    } else if name == "dec.tok_emb.weight"
        || name.ends_with(".conv.pw1.weight")
        || name.ends_with(".conv.pw2.weight")
    {
        F16
    } else {
        Quantizable
    }
}

pub(crate) fn canary_tensor_type_allowed(name: &str, dims: &[u64], ggml_type: i32) -> bool {
    match canary_tensor_storage(name, dims) {
        CanaryTensorStorage::F32 => ggml_type == GGML_TYPE_F32,
        CanaryTensorStorage::F16 => ggml_type == GGML_TYPE_F16,
        CanaryTensorStorage::Quantizable => matches!(ggml_type, GGML_TYPE_F16 | GGML_TYPE_Q8_0),
    }
}

pub(super) fn validate_canary_tokens(
    tokens: &[String],
    metadata: &CanaryExecutionMetadata,
) -> Result<(), String> {
    if tokens.len() != metadata.vocab_size || tokens.iter().any(String::is_empty) {
        return Err(format!(
            "expected {} nonempty Canary tokenizer pieces, found {} entries",
            metadata.vocab_size,
            tokens.len()
        ));
    }
    for (id, piece) in [
        (metadata.bos_token_id, "<|startoftranscript|>"),
        (metadata.eos_token_id, "<|endoftext|>"),
    ] {
        if tokens[id as usize] != piece {
            return Err(format!("Canary tokenizer id {id} must be '{piece}'"));
        }
    }
    for piece in [
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|emo:undefined|>",
        "<|en|>",
        "<|de|>",
        "<|es|>",
        "<|fr|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|noitn|>",
        "<|notimestamp|>",
        "<|nodiarize|>",
    ] {
        if tokens
            .iter()
            .filter(|token| token.as_str() == piece)
            .count()
            != 1
        {
            return Err(format!(
                "Canary tokenizer must contain exactly one '{piece}'"
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_runtime_pack_contract(
    preflight: &GgufRuntimeSourcePreflight,
) -> Result<(), String> {
    let metadata =
        parse_canary_execution_metadata(preflight.metadata()).map_err(|error| error.to_string())?;
    if preflight.metadata().get_string(TOKENIZER_GGML_MODEL_KEY)
        != Some(TOKENIZER_GGML_MODEL_VALUE_UNIGRAM)
    {
        return Err("Canary tokenizer.ggml.model must be 'unigram'".to_string());
    }
    let tokens = preflight
        .metadata()
        .get_string_array(TOKENIZER_GGML_TOKENS_KEY)
        .ok_or_else(|| "Canary pack is missing tokenizer.ggml.tokens".to_string())?;
    validate_canary_tokens(tokens, &metadata)?;
    let index = preflight.tensor_index();
    for (name, dims) in canary_runtime_tensors(&metadata) {
        let tensor = index
            .get(&name)
            .ok_or_else(|| format!("Canary pack missing required tensor '{name}'"))?;
        if tensor.dims != dims || !canary_tensor_type_allowed(&name, &dims, tensor.ggml_type) {
            return Err(format!(
                "Canary tensor '{name}' has shape {:?} and type {}, expected shape {dims:?} and storage {:?}",
                tensor.dims,
                tensor.ggml_type,
                canary_tensor_storage(&name, &dims),
            ));
        }
    }
    Ok(())
}
