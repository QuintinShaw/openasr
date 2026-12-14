//! Admission contract for Cohere Transcribe v2 packs.
//!
//! It is deliberately independent of the v1 Cohere contract: v2 has RMSNorm,
//! SwiGLU, RoPE, GQA, and tied input/output embeddings, rather than v1's
//! LayerNorm, absolute positions, and independent output head.

use crate::models::tensor_binding::render_shape;
use std::collections::BTreeSet;

use thiserror::Error;

use super::package_import::TENSOR_QUANTIZATION_CONTRACT;
use crate::arch::GENERAL_ARCHITECTURE_KEY;
use crate::ggml_runtime::GgufWriteTensorType;
use crate::models::oasr_metadata::{TOKENIZER_GGML_TOKENS_KEY, required_metadata_string_array};
use crate::models::pack_quant::PackQuant;
use crate::models::runtime_contract::{
    MetadataContractError, ScalarMetadataView, optional_u64_scalar, required_string_scalar,
    required_u64_scalar, u64_to_u32, u64_to_usize, validate_bounded_usize, validate_positive_usize,
};
use crate::{GgufTensorIndex, GgufTensorMetadata};

pub(crate) const COHERE_V2_ARCHITECTURE_VALUE: &str = "cohere_asr_v2";
pub(crate) const COHERE_V2_VOCAB_SIZE_KEY: &str = "cohere_v2.vocab_size";
pub(crate) const COHERE_V2_ENCODER_LAYERS_KEY: &str = "cohere_v2.encoder.n_layers";
pub(crate) const COHERE_V2_ENCODER_D_MODEL_KEY: &str = "cohere_v2.encoder.d_model";
pub(crate) const COHERE_V2_ENCODER_HEADS_KEY: &str = "cohere_v2.encoder.n_heads";
pub(crate) const COHERE_V2_ENCODER_HEAD_DIM_KEY: &str = "cohere_v2.encoder.head_dim";
pub(crate) const COHERE_V2_ENCODER_FFN_DIM_KEY: &str = "cohere_v2.encoder.ffn_dim";
pub(crate) const COHERE_V2_ENCODER_CONV_KERNEL_KEY: &str = "cohere_v2.encoder.conv_kernel";
pub(crate) const COHERE_V2_ENCODER_SUBSAMPLING_CHANNELS_KEY: &str =
    "cohere_v2.encoder.subsampling_channels";
pub(crate) const COHERE_V2_ENCODER_SUBSAMPLING_FACTOR_KEY: &str =
    "cohere_v2.encoder.subsampling_factor";
/// Optional layout marker emitted by the current importer. Its absence selects
/// the legacy projection layout so already-installed packs remain loadable.
pub(crate) const COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY: &str =
    "cohere_v2.fused_projections_layout_version";
/// Opt-in compact layout for Q4 packs. Its absence retains the legacy 3-D
/// fp16 pointwise tensors, so existing packs remain loadable.
pub(crate) const COHERE_V2_COMPACT_CONFORMER_POINTWISE_LAYOUT_VERSION_KEY: &str =
    "cohere_v2.compact_conformer_pointwise_layout_version";
pub(crate) const COHERE_V2_DECODER_LAYERS_KEY: &str = "cohere_v2.decoder.n_layers";
pub(crate) const COHERE_V2_DECODER_D_MODEL_KEY: &str = "cohere_v2.decoder.d_model";
pub(crate) const COHERE_V2_DECODER_HEADS_KEY: &str = "cohere_v2.decoder.n_heads";
pub(crate) const COHERE_V2_DECODER_KV_HEADS_KEY: &str = "cohere_v2.decoder.n_kv_heads";
pub(crate) const COHERE_V2_DECODER_HEAD_DIM_KEY: &str = "cohere_v2.decoder.head_dim";
pub(crate) const COHERE_V2_DECODER_FFN_DIM_KEY: &str = "cohere_v2.decoder.ffn_dim";
pub(crate) const COHERE_V2_DECODER_MAX_CONTEXT_KEY: &str = "cohere_v2.decoder.max_ctx";
pub(crate) const COHERE_V2_DECODER_START_TOKEN_ID_KEY: &str = "cohere_v2.decoder.start_token_id";
pub(crate) const COHERE_V2_DECODER_BOS_TOKEN_ID_KEY: &str = "cohere_v2.decoder.bos_token_id";
pub(crate) const COHERE_V2_DECODER_EOS_TOKEN_ID_KEY: &str = "cohere_v2.decoder.eos_token_id";
pub(crate) const COHERE_V2_DECODER_PAD_TOKEN_ID_KEY: &str = "cohere_v2.decoder.pad_token_id";
pub(crate) const COHERE_V2_AUDIO_SAMPLE_RATE_KEY: &str = "cohere_v2.audio.sample_rate";
pub(crate) const COHERE_V2_AUDIO_MELS_COUNT_KEY: &str = "cohere_v2.audio.n_mels";
pub(crate) const COHERE_V2_AUDIO_N_FFT_KEY: &str = "cohere_v2.audio.n_fft";
pub(crate) const COHERE_V2_AUDIO_HOP_LENGTH_KEY: &str = "cohere_v2.audio.hop_length";
pub(crate) const COHERE_V2_AUDIO_WIN_LENGTH_KEY: &str = "cohere_v2.audio.win_length";

const MAX_LAYERS: usize = 512;
const MAX_D_MODEL: usize = 65_536;
const MAX_HEADS: usize = 1_024;
const MAX_FFN_DIM: usize = 262_144;
const MAX_MELS: usize = 4_096;
const MAX_CONTEXT: usize = 1_048_576;
pub(super) const VOCAB_SIZE: usize = 16_384;
const MAX_SUBSAMPLING_CHANNELS: usize = 16_384;

// Verified against both official checkpoint tokenizers:
// CohereLabs/cohere-transcribe-2.0@48365bd792a8542f8a833ee468c261106a9dc80d
// and CohereLabs/cohere-transcribe-2.0-nano@5c711e69110b7a9759876fe2e1ad4d831ab7bdc8.
// These pieces form every automatic and explicitly-selected prompt the
// executor constructs. Admission must prove their exact ids rather than leave
// a malformed local pack to fail only after audio preparation begins.
const OFFICIAL_TOKENIZER_ENTRIES: &[(usize, &str)] = &[
    (2, "<pad>"),
    (3, "<|endoftext|>"),
    (4, "<|startoftranscript|>"),
    (5, "<|pnc|>"),
    (7, "<|startofcontext|>"),
    (21, "<|unklang|>"),
    (28, "<|ar|>"),
    (50, "<|zh|>"),
    (60, "<|nl|>"),
    (62, "<|en|>"),
    (69, "<|fr|>"),
    (76, "<|de|>"),
    (77, "<|el|>"),
    (97, "<|it|>"),
    (98, "<|ja|>"),
    (110, "<|ko|>"),
    (148, "<|pl|>"),
    (149, "<|pt|>"),
    (169, "<|es|>"),
    (194, "<|vi|>"),
    (221, "<|verbatim|>"),
    (13_764, "▁"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CohereV2ExecutionMetadata {
    /// `false` is the pre-fusion layout for already-published local packs.
    /// Layout versions 1 and 2 fuse encoder/FFN projections and fold batch norm.
    pub fused_projections: bool,
    /// Layout version 2 additionally fuses decoder self QKV and cross KV.
    pub fused_decoder_attention: bool,
    pub compact_conformer_pointwise: bool,
    pub vocab_size: usize,
    pub encoder_layers: usize,
    pub encoder_d_model: usize,
    pub encoder_heads: usize,
    pub encoder_head_dim: usize,
    pub encoder_ffn_dim: usize,
    pub encoder_conv_kernel: usize,
    pub encoder_subsampling_channels: usize,
    pub encoder_subsampling_factor: usize,
    pub decoder_layers: usize,
    pub decoder_d_model: usize,
    pub decoder_heads: usize,
    pub decoder_kv_heads: usize,
    pub decoder_head_dim: usize,
    pub decoder_ffn_dim: usize,
    pub decoder_max_context: usize,
    pub decoder_start_token_id: u32,
    pub decoder_bos_token_id: u32,
    pub decoder_eos_token_id: u32,
    pub decoder_pad_token_id: u32,
    pub sample_rate_hz: u32,
    pub n_mels: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub(crate) enum CohereV2RuntimeContractError {
    #[error("cohere-transcribe-v2 missing required GGUF metadata key '{key}'")]
    MissingRequiredMetadata { key: &'static str },
    #[error("cohere-transcribe-v2 GGUF metadata '{key}' is invalid: {reason}")]
    InvalidMetadataValue { key: &'static str, reason: String },
    #[error("cohere-transcribe-v2 expected general.architecture='{expected}', got '{found}'")]
    UnexpectedArchitecture {
        expected: &'static str,
        found: String,
    },
    #[error("cohere-transcribe-v2 missing required GGUF tensor '{name}'")]
    MissingRequiredTensor { name: String },
    #[error("cohere-transcribe-v2 GGUF tensor '{name}' has invalid shape {shape}: {reason}")]
    InvalidTensorShape {
        name: String,
        shape: String,
        reason: String,
    },
    #[error("cohere-transcribe-v2 GGUF tensor '{name}' has unsupported type '{found}': {reason}")]
    InvalidTensorType {
        name: String,
        found: String,
        reason: String,
    },
    #[error(
        "cohere-transcribe-v2 GGUF tensor '{name}' is redundant in the fused projection layout"
    )]
    RedundantTensor { name: String },
}

pub(crate) fn parse_cohere_v2_execution_metadata<M: ScalarMetadataView>(
    metadata: &M,
) -> Result<CohereV2ExecutionMetadata, CohereV2RuntimeContractError> {
    let architecture = required_string_scalar(metadata, GENERAL_ARCHITECTURE_KEY)
        .map_err(map_metadata_contract_error)?;
    if architecture != COHERE_V2_ARCHITECTURE_VALUE {
        return Err(CohereV2RuntimeContractError::UnexpectedArchitecture {
            expected: COHERE_V2_ARCHITECTURE_VALUE,
            found: architecture.to_owned(),
        });
    }
    let (fused_projections, fused_decoder_attention) =
        match optional_u64_scalar(metadata, COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY)
            .map_err(map_metadata_contract_error)?
        {
            None | Some(0) => (false, false),
            Some(1) => (true, false),
            Some(2) => (true, true),
            Some(version) => {
                return invalid(
                    COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY,
                    &format!("unsupported fused projection layout version {version}"),
                );
            }
        };
    let compact_conformer_pointwise = match optional_u64_scalar(
        metadata,
        COHERE_V2_COMPACT_CONFORMER_POINTWISE_LAYOUT_VERSION_KEY,
    )
    .map_err(map_metadata_contract_error)?
    {
        None | Some(0) => false,
        Some(1) => true,
        Some(version) => {
            return invalid(
                COHERE_V2_COMPACT_CONFORMER_POINTWISE_LAYOUT_VERSION_KEY,
                &format!("unsupported compact conformer pointwise layout version {version}"),
            );
        }
    };
    let vocab_size = required_usize(metadata, COHERE_V2_VOCAB_SIZE_KEY, usize::MAX)?;
    let encoder_layers = required_usize(metadata, COHERE_V2_ENCODER_LAYERS_KEY, MAX_LAYERS)?;
    let encoder_d_model = required_usize(metadata, COHERE_V2_ENCODER_D_MODEL_KEY, MAX_D_MODEL)?;
    let encoder_heads = required_usize(metadata, COHERE_V2_ENCODER_HEADS_KEY, MAX_HEADS)?;
    let encoder_head_dim = required_usize(metadata, COHERE_V2_ENCODER_HEAD_DIM_KEY, MAX_D_MODEL)?;
    let encoder_ffn_dim = required_usize(metadata, COHERE_V2_ENCODER_FFN_DIM_KEY, MAX_FFN_DIM)?;
    let encoder_conv_kernel =
        required_usize(metadata, COHERE_V2_ENCODER_CONV_KERNEL_KEY, MAX_D_MODEL)?;
    let encoder_subsampling_channels = required_usize(
        metadata,
        COHERE_V2_ENCODER_SUBSAMPLING_CHANNELS_KEY,
        MAX_SUBSAMPLING_CHANNELS,
    )?;
    let encoder_subsampling_factor = required_usize(
        metadata,
        COHERE_V2_ENCODER_SUBSAMPLING_FACTOR_KEY,
        MAX_D_MODEL,
    )?;
    let decoder_layers = required_usize(metadata, COHERE_V2_DECODER_LAYERS_KEY, MAX_LAYERS)?;
    let decoder_d_model = required_usize(metadata, COHERE_V2_DECODER_D_MODEL_KEY, MAX_D_MODEL)?;
    let decoder_heads = required_usize(metadata, COHERE_V2_DECODER_HEADS_KEY, MAX_HEADS)?;
    let decoder_kv_heads = required_usize(metadata, COHERE_V2_DECODER_KV_HEADS_KEY, MAX_HEADS)?;
    let decoder_head_dim = required_usize(metadata, COHERE_V2_DECODER_HEAD_DIM_KEY, MAX_D_MODEL)?;
    let decoder_ffn_dim = required_usize(metadata, COHERE_V2_DECODER_FFN_DIM_KEY, MAX_FFN_DIM)?;
    let decoder_max_context =
        required_usize(metadata, COHERE_V2_DECODER_MAX_CONTEXT_KEY, MAX_CONTEXT)?;
    let decoder_start_token_id = required_u32(metadata, COHERE_V2_DECODER_START_TOKEN_ID_KEY)?;
    let decoder_bos_token_id = required_u32(metadata, COHERE_V2_DECODER_BOS_TOKEN_ID_KEY)?;
    let decoder_eos_token_id = required_u32(metadata, COHERE_V2_DECODER_EOS_TOKEN_ID_KEY)?;
    let decoder_pad_token_id = required_u32(metadata, COHERE_V2_DECODER_PAD_TOKEN_ID_KEY)?;
    let sample_rate_hz = required_u32(metadata, COHERE_V2_AUDIO_SAMPLE_RATE_KEY)?;
    let n_mels = required_usize(metadata, COHERE_V2_AUDIO_MELS_COUNT_KEY, MAX_MELS)?;
    let n_fft = required_usize(metadata, COHERE_V2_AUDIO_N_FFT_KEY, MAX_D_MODEL)?;
    let hop_length = required_usize(metadata, COHERE_V2_AUDIO_HOP_LENGTH_KEY, MAX_D_MODEL)?;
    let win_length = required_usize(metadata, COHERE_V2_AUDIO_WIN_LENGTH_KEY, MAX_D_MODEL)?;
    if encoder_heads.checked_mul(encoder_head_dim) != Some(encoder_d_model) {
        return invalid(
            COHERE_V2_ENCODER_D_MODEL_KEY,
            "encoder d_model must equal n_heads * head_dim",
        );
    }
    if decoder_heads.checked_mul(decoder_head_dim) != Some(decoder_d_model) {
        return invalid(
            COHERE_V2_DECODER_D_MODEL_KEY,
            "decoder d_model must equal n_heads * head_dim",
        );
    }
    if !decoder_heads.is_multiple_of(decoder_kv_heads) {
        return invalid(
            COHERE_V2_DECODER_KV_HEADS_KEY,
            "n_kv_heads must divide n_heads",
        );
    }
    if n_mels % encoder_subsampling_factor != 0 {
        return invalid(
            COHERE_V2_AUDIO_MELS_COUNT_KEY,
            "n_mels must be divisible by encoder subsampling_factor",
        );
    }
    if hop_length > win_length || win_length > n_fft {
        return invalid(
            COHERE_V2_AUDIO_WIN_LENGTH_KEY,
            "must satisfy hop_length <= win_length <= n_fft",
        );
    }
    for (key, id) in [
        (COHERE_V2_DECODER_START_TOKEN_ID_KEY, decoder_start_token_id),
        (COHERE_V2_DECODER_BOS_TOKEN_ID_KEY, decoder_bos_token_id),
        (COHERE_V2_DECODER_EOS_TOKEN_ID_KEY, decoder_eos_token_id),
        (COHERE_V2_DECODER_PAD_TOKEN_ID_KEY, decoder_pad_token_id),
    ] {
        if (id as usize) >= vocab_size {
            return invalid(key, "token id must be smaller than vocab_size");
        }
    }
    let full = encoder_layers == 48
        && encoder_d_model == 1280
        && encoder_heads == 8
        && encoder_head_dim == 160
        && encoder_ffn_dim == 3840
        && decoder_layers == 8;
    let nano = encoder_layers == 24
        && encoder_d_model == 768
        && encoder_heads == 8
        && encoder_head_dim == 96
        && encoder_ffn_dim == 2304
        && decoder_layers == 4;
    if !(full || nano)
        || vocab_size != VOCAB_SIZE
        || encoder_conv_kernel != 9
        || encoder_subsampling_channels != 256
        || encoder_subsampling_factor != 8
        || decoder_d_model != 1024
        || decoder_heads != 8
        || decoder_kv_heads != 4
        || decoder_head_dim != 128
        || decoder_ffn_dim != 3072
        || decoder_max_context != 4096
        || decoder_start_token_id != 13_764
        || decoder_bos_token_id != 4
        || decoder_eos_token_id != 3
        || decoder_pad_token_id != 2
        || sample_rate_hz != 16_000
        || n_mels != 128
        || n_fft != 512
        || hop_length != 160
        || win_length != 400
    {
        return invalid(
            COHERE_V2_ARCHITECTURE_VALUE,
            "must match the published cohere-transcribe-2.0 or cohere-transcribe-2.0-nano geometry and control-token contract",
        );
    }
    Ok(CohereV2ExecutionMetadata {
        fused_projections,
        fused_decoder_attention,
        compact_conformer_pointwise,
        vocab_size,
        encoder_layers,
        encoder_d_model,
        encoder_heads,
        encoder_head_dim,
        encoder_ffn_dim,
        encoder_conv_kernel,
        encoder_subsampling_channels,
        encoder_subsampling_factor,
        decoder_layers,
        decoder_d_model,
        decoder_heads,
        decoder_kv_heads,
        decoder_head_dim,
        decoder_ffn_dim,
        decoder_max_context,
        decoder_start_token_id,
        decoder_bos_token_id,
        decoder_eos_token_id,
        decoder_pad_token_id,
        sample_rate_hz,
        n_mels,
        n_fft,
        hop_length,
        win_length,
    })
}

#[derive(Clone, Copy)]
enum TensorTypeRule {
    F32,
    F16,
    Matrix,
}
struct RequiredTensor {
    name: String,
    dims: Vec<u64>,
    ty: TensorTypeRule,
}
fn tensor(name: impl Into<String>, dims: Vec<u64>, ty: TensorTypeRule) -> RequiredTensor {
    RequiredTensor {
        name: name.into(),
        dims,
        ty,
    }
}

pub(crate) fn validate_cohere_v2_runtime_tensors_with_index(
    index: &GgufTensorIndex,
    metadata: CohereV2ExecutionMetadata,
) -> Result<(), CohereV2RuntimeContractError> {
    for expected in required_tensors(metadata, pre_out_width(metadata)?) {
        let tensor = index.get(&expected.name).ok_or_else(|| {
            CohereV2RuntimeContractError::MissingRequiredTensor {
                name: expected.name.clone(),
            }
        })?;
        if tensor.dims != expected.dims {
            return Err(CohereV2RuntimeContractError::InvalidTensorShape {
                name: expected.name,
                shape: render_shape(&tensor.dims),
                reason: format!("expected {}", render_shape(&expected.dims)),
            });
        }
        validate_type(tensor, expected.ty)?;
    }
    if metadata.fused_projections {
        for name in redundant_legacy_tensors(metadata) {
            if index.get(&name).is_some() {
                return Err(CohereV2RuntimeContractError::RedundantTensor { name });
            }
        }
    }
    Ok(())
}

fn pre_out_width(
    metadata: CohereV2ExecutionMetadata,
) -> Result<usize, CohereV2RuntimeContractError> {
    metadata
        .encoder_subsampling_channels
        .checked_mul(metadata.n_mels / metadata.encoder_subsampling_factor)
        .ok_or(CohereV2RuntimeContractError::InvalidMetadataValue {
            key: COHERE_V2_ENCODER_SUBSAMPLING_CHANNELS_KEY,
            reason: "subsampling output width overflows usize".to_string(),
        })
}

fn required_tensors(m: CohereV2ExecutionMetadata, pre: usize) -> Vec<RequiredTensor> {
    let (d, dd, f, df, h, dh, c, k) = (
        m.encoder_d_model as u64,
        m.decoder_d_model as u64,
        m.encoder_ffn_dim as u64,
        m.decoder_ffn_dim as u64,
        m.encoder_head_dim as u64,
        m.decoder_head_dim as u64,
        m.encoder_subsampling_channels as u64,
        m.encoder_conv_kernel as u64,
    );
    let kv = (m.decoder_kv_heads * m.decoder_head_dim) as u64;
    let mut out = vec![
        tensor("fe.window", vec![m.win_length as u64], TensorTypeRule::F32),
        tensor(
            "fe.mel_fb",
            vec![(m.n_fft / 2 + 1) as u64, m.n_mels as u64],
            TensorTypeRule::F32,
        ),
        tensor(
            "enc.pre.conv.0.weight",
            vec![3, 3, 1, c],
            TensorTypeRule::F16,
        ),
        tensor("enc.pre.conv.0.bias", vec![c], TensorTypeRule::F32),
        tensor(
            "enc.pre.conv.2.weight",
            vec![3, 3, 1, c],
            TensorTypeRule::F16,
        ),
        tensor("enc.pre.conv.2.bias", vec![c], TensorTypeRule::F32),
        tensor(
            "enc.pre.conv.3.weight",
            vec![1, 1, c, c],
            TensorTypeRule::F16,
        ),
        tensor("enc.pre.conv.3.bias", vec![c], TensorTypeRule::F32),
        tensor(
            "enc.pre.conv.5.weight",
            vec![3, 3, 1, c],
            TensorTypeRule::F16,
        ),
        tensor("enc.pre.conv.5.bias", vec![c], TensorTypeRule::F32),
        tensor(
            "enc.pre.conv.6.weight",
            vec![1, 1, c, c],
            TensorTypeRule::F16,
        ),
        tensor("enc.pre.conv.6.bias", vec![c], TensorTypeRule::F32),
        tensor(
            "enc.pre.out.weight",
            vec![pre as u64, d],
            TensorTypeRule::Matrix,
        ),
        tensor("enc.pre.out.bias", vec![d], TensorTypeRule::F32),
        tensor("enc.final_norm.weight", vec![d], TensorTypeRule::F32),
        // config.json declares tie_word_embeddings=true; safetensors contains no lm_head.
        tensor(
            "dec.emb.weight",
            vec![dd, m.vocab_size as u64],
            TensorTypeRule::Matrix,
        ),
        tensor("dec.bridge.weight", vec![d, dd], TensorTypeRule::Matrix),
        tensor("dec.final_norm.weight", vec![dd], TensorTypeRule::F32),
    ];
    for layer in 0..m.encoder_layers {
        let p = format!("enc.blk.{layer}");
        for name in [
            "ff1.norm.weight",
            "attn.norm.weight",
            "conv.norm.weight",
            "ff2.norm.weight",
        ] {
            out.push(tensor(format!("{p}.{name}"), vec![d], TensorTypeRule::F32));
        }
        for block in ["ff1", "ff2"] {
            if m.fused_projections {
                out.push(tensor(
                    format!("{p}.{block}.gate_up.weight"),
                    vec![d, 2 * f],
                    TensorTypeRule::Matrix,
                ));
                out.push(tensor(
                    format!("{p}.{block}.gate_up.bias"),
                    vec![2 * f],
                    TensorTypeRule::F32,
                ));
            } else {
                for part in ["gate", "up"] {
                    out.push(tensor(
                        format!("{p}.{block}.{part}.weight"),
                        vec![d, f],
                        TensorTypeRule::Matrix,
                    ));
                    out.push(tensor(
                        format!("{p}.{block}.{part}.bias"),
                        vec![f],
                        TensorTypeRule::F32,
                    ));
                }
            }
            out.push(tensor(
                format!("{p}.{block}.down.weight"),
                vec![f, d],
                TensorTypeRule::Matrix,
            ));
            out.push(tensor(
                format!("{p}.{block}.down.bias"),
                vec![d],
                TensorTypeRule::F32,
            ));
        }
        for part in ["q_norm", "k_norm"] {
            out.push(tensor(
                format!("{p}.attn.{part}.weight"),
                vec![h],
                TensorTypeRule::F32,
            ));
        }
        if m.fused_projections {
            out.push(tensor(
                format!("{p}.attn.qkv.weight"),
                vec![d, 3 * d],
                TensorTypeRule::Matrix,
            ));
        } else {
            for part in ["q", "k", "v"] {
                out.push(tensor(
                    format!("{p}.attn.{part}.weight"),
                    vec![d, d],
                    TensorTypeRule::Matrix,
                ));
            }
        }
        out.extend([
            tensor(
                format!("{p}.attn.out.weight"),
                vec![d, d],
                TensorTypeRule::Matrix,
            ),
            tensor(format!("{p}.attn.out.bias"), vec![d], TensorTypeRule::F32),
            tensor(
                format!("{p}.conv.pw1.weight"),
                if m.compact_conformer_pointwise {
                    vec![d, 2 * d]
                } else {
                    vec![1, d, 2 * d]
                },
                if m.compact_conformer_pointwise {
                    TensorTypeRule::Matrix
                } else {
                    TensorTypeRule::F16
                },
            ),
            tensor(
                format!("{p}.conv.pw1.bias"),
                vec![2 * d],
                TensorTypeRule::F32,
            ),
            tensor(
                format!("{p}.conv.dw.weight"),
                vec![k, 1, d],
                TensorTypeRule::F16,
            ),
            tensor(
                format!("{p}.conv.pw2.weight"),
                if m.compact_conformer_pointwise {
                    vec![d, d]
                } else {
                    vec![1, d, d]
                },
                if m.compact_conformer_pointwise {
                    TensorTypeRule::Matrix
                } else {
                    TensorTypeRule::F16
                },
            ),
            tensor(format!("{p}.conv.pw2.bias"), vec![d], TensorTypeRule::F32),
        ]);
        if m.fused_projections {
            out.extend([
                tensor(format!("{p}.conv.bn.scale"), vec![d], TensorTypeRule::F32),
                tensor(format!("{p}.conv.bn.offset"), vec![d], TensorTypeRule::F32),
            ]);
        } else {
            out.extend([
                tensor(format!("{p}.conv.dw.bias"), vec![d], TensorTypeRule::F32),
                tensor(format!("{p}.conv.bn.weight"), vec![d], TensorTypeRule::F32),
                tensor(format!("{p}.conv.bn.bias"), vec![d], TensorTypeRule::F32),
                tensor(format!("{p}.conv.bn.mean"), vec![d], TensorTypeRule::F32),
                tensor(format!("{p}.conv.bn.var"), vec![d], TensorTypeRule::F32),
            ]);
        }
    }
    for layer in 0..m.decoder_layers {
        let p = format!("dec.blk.{layer}");
        for name in ["self.norm.weight", "cross.norm.weight", "ffn.norm.weight"] {
            out.push(tensor(format!("{p}.{name}"), vec![dd], TensorTypeRule::F32));
        }
        for attention in ["self", "cross"] {
            for part in ["q_norm", "k_norm"] {
                out.push(tensor(
                    format!("{p}.{attention}.{part}.weight"),
                    vec![dh],
                    TensorTypeRule::F32,
                ));
            }
        }
        if m.fused_decoder_attention {
            out.push(tensor(
                format!("{p}.self.qkv.weight"),
                vec![dd, dd + 2 * kv],
                TensorTypeRule::Matrix,
            ));
            out.push(tensor(
                format!("{p}.self.o.weight"),
                vec![dd, dd],
                TensorTypeRule::Matrix,
            ));
            out.push(tensor(
                format!("{p}.cross.q.weight"),
                vec![dd, dd],
                TensorTypeRule::Matrix,
            ));
            out.push(tensor(
                format!("{p}.cross.kv.weight"),
                vec![dd, 2 * dd],
                TensorTypeRule::Matrix,
            ));
            out.push(tensor(
                format!("{p}.cross.o.weight"),
                vec![dd, dd],
                TensorTypeRule::Matrix,
            ));
        } else {
            for attention in ["self", "cross"] {
                out.push(tensor(
                    format!("{p}.{attention}.q.weight"),
                    vec![dd, dd],
                    TensorTypeRule::Matrix,
                ));
                let width = if attention == "self" { kv } else { dd };
                for part in ["k", "v"] {
                    out.push(tensor(
                        format!("{p}.{attention}.{part}.weight"),
                        vec![dd, width],
                        TensorTypeRule::Matrix,
                    ));
                }
                out.push(tensor(
                    format!("{p}.{attention}.o.weight"),
                    vec![dd, dd],
                    TensorTypeRule::Matrix,
                ));
            }
        }
        if m.fused_projections {
            out.push(tensor(
                format!("{p}.ffn.gate_up.weight"),
                vec![dd, 2 * df],
                TensorTypeRule::Matrix,
            ));
        } else {
            for part in ["gate", "up"] {
                out.push(tensor(
                    format!("{p}.ffn.{part}.weight"),
                    vec![dd, df],
                    TensorTypeRule::Matrix,
                ));
            }
        }
        out.push(tensor(
            format!("{p}.ffn.down.weight"),
            vec![df, dd],
            TensorTypeRule::Matrix,
        ));
    }
    out
}

fn redundant_legacy_tensors(m: CohereV2ExecutionMetadata) -> Vec<String> {
    let mut names = Vec::new();
    for layer in 0..m.encoder_layers {
        let prefix = format!("enc.blk.{layer}");
        for block in ["ff1", "ff2"] {
            for part in ["gate", "up"] {
                names.push(format!("{prefix}.{block}.{part}.weight"));
                names.push(format!("{prefix}.{block}.{part}.bias"));
            }
        }
        for part in ["q", "k", "v"] {
            names.push(format!("{prefix}.attn.{part}.weight"));
        }
        names.push(format!("{prefix}.conv.dw.bias"));
        for part in ["weight", "bias", "mean", "var"] {
            names.push(format!("{prefix}.conv.bn.{part}"));
        }
    }
    for layer in 0..m.decoder_layers {
        let prefix = format!("dec.blk.{layer}.ffn");
        for part in ["gate", "up"] {
            names.push(format!("{prefix}.{part}.weight"));
        }
    }
    if m.fused_decoder_attention {
        for layer in 0..m.decoder_layers {
            let prefix = format!("dec.blk.{layer}");
            for part in ["q", "k", "v"] {
                names.push(format!("{prefix}.self.{part}.weight"));
            }
            for part in ["k", "v"] {
                names.push(format!("{prefix}.cross.{part}.weight"));
            }
        }
    }
    names
}

fn validate_type(
    t: &GgufTensorMetadata,
    rule: TensorTypeRule,
) -> Result<(), CohereV2RuntimeContractError> {
    let (valid, expected) = match rule {
        TensorTypeRule::F32 => (t.type_name == "f32", "f32"),
        TensorTypeRule::F16 => (t.type_name == "f16", "f16"),
        TensorTypeRule::Matrix if t.type_name.eq_ignore_ascii_case("q4_k") => (
            TENSOR_QUANTIZATION_CONTRACT.target_write_type(&t.name, &t.dims, PackQuant::Q4_K)
                == Some(GgufWriteTensorType::Q4_K),
            "q4_k on an eligible block-aligned matrix",
        ),
        TensorTypeRule::Matrix => (
            matches!(t.type_name.as_str(), "f16" | "q8_0"),
            "f16, q8_0, or q4_k on an eligible block-aligned matrix",
        ),
    };
    if valid {
        Ok(())
    } else {
        Err(CohereV2RuntimeContractError::InvalidTensorType {
            name: t.name.clone(),
            found: t.type_name.clone(),
            reason: format!("expected {expected}"),
        })
    }
}
fn required_usize<M: ScalarMetadataView>(
    m: &M,
    key: &'static str,
    max: usize,
) -> Result<usize, CohereV2RuntimeContractError> {
    let value = u64_to_usize(
        required_u64_scalar(m, key).map_err(map_metadata_contract_error)?,
        key,
    )
    .map_err(map_metadata_contract_error)?;
    validate_positive_usize(value, key).map_err(map_metadata_contract_error)?;
    validate_bounded_usize(value, key, max).map_err(map_metadata_contract_error)?;
    Ok(value)
}
fn required_u32<M: ScalarMetadataView>(
    m: &M,
    key: &'static str,
) -> Result<u32, CohereV2RuntimeContractError> {
    u64_to_u32(
        required_u64_scalar(m, key).map_err(map_metadata_contract_error)?,
        key,
    )
    .map_err(map_metadata_contract_error)
}
fn invalid<T>(key: &'static str, reason: &str) -> Result<T, CohereV2RuntimeContractError> {
    Err(CohereV2RuntimeContractError::InvalidMetadataValue {
        key,
        reason: reason.to_string(),
    })
}

fn map_metadata_contract_error(e: MetadataContractError) -> CohereV2RuntimeContractError {
    match e {
        MetadataContractError::MissingRequiredKey { key } => {
            CohereV2RuntimeContractError::MissingRequiredMetadata { key }
        }
        MetadataContractError::InvalidValue { key, reason } => {
            CohereV2RuntimeContractError::InvalidMetadataValue { key, reason }
        }
    }
}

pub(crate) fn validate_runtime_pack_contract(
    preflight: &crate::GgufRuntimeSourcePreflight,
) -> Result<(), String> {
    let m = parse_cohere_v2_execution_metadata(preflight.metadata()).map_err(|e| {
        crate::models::runtime_pack_contract::metadata_validation_error("cohere-transcribe-v2", e)
    })?;
    let tokens = required_metadata_string_array(
        preflight.metadata(),
        TOKENIZER_GGML_TOKENS_KEY,
        "cohere-transcribe-v2",
    )
    .map_err(|e| {
        crate::models::runtime_pack_contract::metadata_validation_error("cohere-transcribe-v2", e)
    })?;
    validate_official_tokenizer_entries(tokens, m).map_err(|e| {
        crate::models::runtime_pack_contract::metadata_validation_error("cohere-transcribe-v2", e)
    })?;
    validate_cohere_v2_runtime_tensors_with_index(preflight.tensor_index(), m)
        .map_err(crate::models::runtime_pack_contract::tensor_validation_error)
}

fn validate_official_tokenizer_entries(
    tokens: &[String],
    metadata: CohereV2ExecutionMetadata,
) -> Result<(), CohereV2RuntimeContractError> {
    if tokens.len() != metadata.vocab_size {
        return invalid(
            TOKENIZER_GGML_TOKENS_KEY,
            &format!(
                "token count {} must equal vocab_size {}",
                tokens.len(),
                metadata.vocab_size
            ),
        );
    }
    if tokens.iter().collect::<BTreeSet<_>>().len() != tokens.len() {
        return invalid(TOKENIZER_GGML_TOKENS_KEY, "token contents must be unique");
    }
    for &(id, expected) in OFFICIAL_TOKENIZER_ENTRIES {
        if tokens[id] != expected {
            return invalid(
                TOKENIZER_GGML_TOKENS_KEY,
                &format!(
                    "token id {id} must contain {expected:?}, got {:?}",
                    tokens[id]
                ),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::GgufTensorIndexSnapshot;
    use crate::{GgufMetadata, GgufMetadataValue, GgufTensorIndex, GgufTensorMetadata};
    use std::{collections::BTreeMap, path::PathBuf};
    fn metadata() -> BTreeMap<String, String> {
        [
            (GENERAL_ARCHITECTURE_KEY, COHERE_V2_ARCHITECTURE_VALUE),
            (COHERE_V2_VOCAB_SIZE_KEY, "16384"),
            (COHERE_V2_ENCODER_LAYERS_KEY, "48"),
            (COHERE_V2_ENCODER_D_MODEL_KEY, "1280"),
            (COHERE_V2_ENCODER_HEADS_KEY, "8"),
            (COHERE_V2_ENCODER_HEAD_DIM_KEY, "160"),
            (COHERE_V2_ENCODER_FFN_DIM_KEY, "3840"),
            (COHERE_V2_ENCODER_CONV_KERNEL_KEY, "9"),
            (COHERE_V2_ENCODER_SUBSAMPLING_CHANNELS_KEY, "256"),
            (COHERE_V2_ENCODER_SUBSAMPLING_FACTOR_KEY, "8"),
            (COHERE_V2_DECODER_LAYERS_KEY, "8"),
            (COHERE_V2_DECODER_D_MODEL_KEY, "1024"),
            (COHERE_V2_DECODER_HEADS_KEY, "8"),
            (COHERE_V2_DECODER_KV_HEADS_KEY, "4"),
            (COHERE_V2_DECODER_HEAD_DIM_KEY, "128"),
            (COHERE_V2_DECODER_FFN_DIM_KEY, "3072"),
            (COHERE_V2_DECODER_MAX_CONTEXT_KEY, "4096"),
            (COHERE_V2_DECODER_START_TOKEN_ID_KEY, "13764"),
            (COHERE_V2_DECODER_BOS_TOKEN_ID_KEY, "4"),
            (COHERE_V2_DECODER_EOS_TOKEN_ID_KEY, "3"),
            (COHERE_V2_DECODER_PAD_TOKEN_ID_KEY, "2"),
            (COHERE_V2_AUDIO_SAMPLE_RATE_KEY, "16000"),
            (COHERE_V2_AUDIO_MELS_COUNT_KEY, "128"),
            (COHERE_V2_AUDIO_N_FFT_KEY, "512"),
            (COHERE_V2_AUDIO_HOP_LENGTH_KEY, "160"),
            (COHERE_V2_AUDIO_WIN_LENGTH_KEY, "400"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
    }
    fn index(m: CohereV2ExecutionMetadata) -> GgufTensorIndex {
        let tensors = required_tensors(m, pre_out_width(m).unwrap())
            .into_iter()
            .enumerate()
            .map(|(i, t)| GgufTensorMetadata {
                name: t.name,
                dims: t.dims,
                ggml_type: 0,
                type_name: match t.ty {
                    TensorTypeRule::F32 => "f32",
                    TensorTypeRule::F16 | TensorTypeRule::Matrix => "f16",
                }
                .to_string(),
                size_bytes: 0,
                offset_bytes: i as u64,
            })
            .collect();
        GgufTensorIndex::from_snapshot(GgufTensorIndexSnapshot {
            path: PathBuf::from("/tmp/cohere-v2-contract.oasr"),
            data_section_offset_bytes: 0,
            tensors,
        })
        .unwrap()
    }

    fn official_tokens() -> Vec<String> {
        let mut tokens = (0..16_384)
            .map(|id| format!("<fixture-token-{id}>"))
            .collect::<Vec<_>>();
        for &(id, token) in OFFICIAL_TOKENIZER_ENTRIES {
            tokens[id] = token.to_owned();
        }
        tokens
    }

    #[test]
    fn parses_official_full_and_nano_geometry_and_tokenizer() {
        for (el, ed, ef, dl) in [("48", "1280", "3840", "8"), ("24", "768", "2304", "4")] {
            let mut values = metadata();
            let encoder_head_dim = (ed.parse::<usize>().unwrap() / 8).to_string();
            for (k, v) in [
                (COHERE_V2_ENCODER_LAYERS_KEY, el),
                (COHERE_V2_ENCODER_D_MODEL_KEY, ed),
                (COHERE_V2_ENCODER_HEAD_DIM_KEY, encoder_head_dim.as_str()),
                (COHERE_V2_ENCODER_FFN_DIM_KEY, ef),
                (COHERE_V2_DECODER_LAYERS_KEY, dl),
                (COHERE_V2_VOCAB_SIZE_KEY, "16384"),
                (COHERE_V2_DECODER_START_TOKEN_ID_KEY, "13764"),
                (COHERE_V2_DECODER_D_MODEL_KEY, "1024"),
                (COHERE_V2_DECODER_HEADS_KEY, "8"),
                (COHERE_V2_DECODER_KV_HEADS_KEY, "4"),
                (COHERE_V2_DECODER_HEAD_DIM_KEY, "128"),
                (COHERE_V2_DECODER_FFN_DIM_KEY, "3072"),
                (COHERE_V2_DECODER_MAX_CONTEXT_KEY, "4096"),
                (COHERE_V2_DECODER_BOS_TOKEN_ID_KEY, "4"),
                (COHERE_V2_DECODER_PAD_TOKEN_ID_KEY, "2"),
            ] {
                values.insert(k.to_string(), v.to_string());
            }
            let got = parse_cohere_v2_execution_metadata(&values).unwrap();
            assert_eq!(
                (got.encoder_d_model, got.encoder_layers, got.decoder_layers),
                (
                    ed.parse().unwrap(),
                    el.parse().unwrap(),
                    dl.parse().unwrap()
                )
            );
            validate_official_tokenizer_entries(&official_tokens(), got).unwrap();
        }
    }

    #[test]
    fn cache_layout_tracks_the_admitted_pool_even_for_a_single_remaining_slice() {
        use crate::ggml_runtime::GgmlCpuGraphBackend::{Cpu, Gpu, Metal};
        use crate::models::cohere_v2::capacity::CacheShape;
        use crate::models::ggml_asr_executor::GgmlAsrExecutionOptions;

        let model = parse_cohere_v2_execution_metadata(&metadata()).unwrap();
        for backend in [Cpu, Gpu, Metal] {
            for width in [0, 1, 2, 8] {
                let options = GgmlAsrExecutionOptions {
                    concurrent_slice_width: width,
                    ..Default::default()
                };
                let layout = CacheShape::new(model, 257, backend, &options);
                assert_eq!(layout.max_frames, 257);
                let expected = match (backend, width) {
                    (Cpu | Gpu, 0 | 1) => 4,
                    _ => 2,
                };
                assert_eq!(layout.element_bytes, expected);
            }
        }
    }

    #[test]
    fn fused_projection_marker_selects_supported_layout_versions() {
        let legacy = parse_cohere_v2_execution_metadata(&metadata()).unwrap();
        assert_eq!(
            (legacy.fused_projections, legacy.fused_decoder_attention),
            (false, false)
        );

        let mut values = metadata();
        values.insert(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY.to_string(),
            "0".to_string(),
        );
        let explicit_legacy = parse_cohere_v2_execution_metadata(&values).unwrap();
        assert_eq!(
            (
                explicit_legacy.fused_projections,
                explicit_legacy.fused_decoder_attention
            ),
            (false, false)
        );

        let mut values = metadata();
        values.insert(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY.to_string(),
            "1".to_string(),
        );
        let fused_v1 = parse_cohere_v2_execution_metadata(&values).unwrap();
        assert_eq!(
            (fused_v1.fused_projections, fused_v1.fused_decoder_attention),
            (true, false)
        );

        values.insert(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY.to_string(),
            "2".to_string(),
        );
        let fused_v2 = parse_cohere_v2_execution_metadata(&values).unwrap();
        assert_eq!(
            (fused_v2.fused_projections, fused_v2.fused_decoder_attention),
            (true, true)
        );
        validate_cohere_v2_runtime_tensors_with_index(&index(legacy), legacy).unwrap();
        validate_cohere_v2_runtime_tensors_with_index(&index(fused_v1), fused_v1).unwrap();
        validate_cohere_v2_runtime_tensors_with_index(&index(fused_v2), fused_v2).unwrap();
    }

    #[test]
    fn fused_projection_marker_roundtrips_from_native_gguf_and_legacy_omission_stays_legacy() {
        let mut values = metadata()
            .into_iter()
            .map(|(key, value)| {
                let value = if key == GENERAL_ARCHITECTURE_KEY {
                    GgufMetadataValue::String(value)
                } else {
                    GgufMetadataValue::U32(value.parse().expect("fixture scalar is u32"))
                };
                (key, value)
            })
            .collect::<BTreeMap<_, _>>();

        let legacy = GgufMetadata::from_values_for_test(values.clone());
        assert!(
            !parse_cohere_v2_execution_metadata(&legacy)
                .expect("legacy native GGUF scalar metadata must parse")
                .fused_projections
        );
        values.insert(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY.to_string(),
            GgufMetadataValue::U32(2),
        );

        let metadata = GgufMetadata::from_values_for_test(values);
        let parsed = parse_cohere_v2_execution_metadata(&metadata)
            .expect("native GGUF scalar metadata must parse");
        assert_eq!(
            (parsed.fused_projections, parsed.fused_decoder_attention),
            (true, true)
        );
    }

    #[test]
    fn fused_projection_marker_rejects_unknown_versions() {
        let mut values = metadata();
        values.insert(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY.to_string(),
            "3".to_string(),
        );
        assert!(matches!(
            parse_cohere_v2_execution_metadata(&values),
            Err(CohereV2RuntimeContractError::InvalidMetadataValue {
                key: COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY,
                ..
            })
        ));
    }

    #[test]
    fn rejects_swapped_required_prompt_tokens_at_admission() {
        let metadata = parse_cohere_v2_execution_metadata(&metadata()).unwrap();
        let mut tokens = official_tokens();
        tokens.swap(5, 221);
        let error = validate_official_tokenizer_entries(&tokens, metadata).unwrap_err();
        assert!(error.to_string().contains("token id 5"));
    }

    #[test]
    fn rejects_duplicate_token_contents_at_admission() {
        let metadata = parse_cohere_v2_execution_metadata(&metadata()).unwrap();
        let mut tokens = official_tokens();
        tokens[5] = tokens[221].clone();
        let error = validate_official_tokenizer_entries(&tokens, metadata).unwrap_err();
        assert!(error.to_string().contains("must be unique"));
    }
    #[test]
    fn admits_q4_only_on_eligible_matrices() {
        let metadata = parse_cohere_v2_execution_metadata(&metadata()).unwrap();
        let index = index(metadata);
        for (name, eligible) in [
            ("dec.blk.0.ffn.down.weight", true),
            ("enc.blk.0.ff1.down.weight", true),
            ("enc.blk.0.conv.dw.weight", false),
        ] {
            let mut snapshot = index.to_snapshot();
            let tensor = snapshot
                .tensors
                .iter_mut()
                .find(|t| t.name == name)
                .unwrap();
            tensor.type_name = "q4_K".to_owned();
            tensor.ggml_type = GgufWriteTensorType::Q4_K.ggml_type();
            let changed = GgufTensorIndex::from_snapshot(snapshot).unwrap();
            assert_eq!(
                validate_cohere_v2_runtime_tensors_with_index(&changed, metadata).is_ok(),
                eligible,
                "{name}"
            );
        }
    }

    #[test]
    fn compact_pointwise_marker_selects_q4_matrix_layout_only_when_present() {
        let mut values = metadata();
        values.insert(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY.to_string(),
            "2".to_string(),
        );
        let legacy = parse_cohere_v2_execution_metadata(&values).unwrap();
        values.insert(
            COHERE_V2_COMPACT_CONFORMER_POINTWISE_LAYOUT_VERSION_KEY.to_string(),
            "1".to_string(),
        );
        let compact = parse_cohere_v2_execution_metadata(&values).unwrap();
        assert!(!legacy.compact_conformer_pointwise);
        assert!(compact.compact_conformer_pointwise);

        let mut snapshot = index(compact).to_snapshot();
        for name in ["enc.blk.0.conv.pw1.weight", "enc.blk.0.conv.pw2.weight"] {
            let tensor = snapshot
                .tensors
                .iter_mut()
                .find(|tensor| tensor.name == name)
                .unwrap();
            tensor.type_name = "q4_k".to_string();
            tensor.ggml_type = GgufWriteTensorType::Q4_K.ggml_type();
        }
        let compact_index = GgufTensorIndex::from_snapshot(snapshot).unwrap();
        validate_cohere_v2_runtime_tensors_with_index(&compact_index, compact).unwrap();
        assert!(validate_cohere_v2_runtime_tensors_with_index(&compact_index, legacy).is_err());
        assert!(validate_cohere_v2_runtime_tensors_with_index(&index(legacy), compact).is_err());

        let mut legacy_snapshot = index(legacy).to_snapshot();
        let tensor = legacy_snapshot
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == "enc.blk.0.conv.pw1.weight")
            .unwrap();
        tensor.type_name = "q4_k".to_string();
        tensor.ggml_type = GgufWriteTensorType::Q4_K.ggml_type();
        let legacy_index = GgufTensorIndex::from_snapshot(legacy_snapshot).unwrap();
        assert!(validate_cohere_v2_runtime_tensors_with_index(&legacy_index, legacy).is_err());
    }

    #[test]
    fn validates_reference_set_and_rejects_conv_quantization() {
        let m = parse_cohere_v2_execution_metadata(&metadata()).unwrap();
        let mut i = index(m);
        validate_cohere_v2_runtime_tensors_with_index(&i, m).unwrap();
        let mut snapshot = i.to_snapshot();
        snapshot
            .tensors
            .iter_mut()
            .find(|t| t.name == "enc.blk.0.conv.dw.weight")
            .unwrap()
            .type_name = "q8_0".to_string();
        i = GgufTensorIndex::from_snapshot(snapshot).unwrap();
        assert!(matches!(
            validate_cohere_v2_runtime_tensors_with_index(&i, m),
            Err(CohereV2RuntimeContractError::InvalidTensorType { .. })
        ));
    }

    #[test]
    fn fused_layout_rejects_missing_misshaped_and_redundant_legacy_tensors() {
        let mut values = metadata();
        values.insert(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY.to_string(),
            "1".to_string(),
        );
        let m = parse_cohere_v2_execution_metadata(&values).unwrap();

        let mut snapshot = index(m).to_snapshot();
        snapshot
            .tensors
            .retain(|tensor| tensor.name != "enc.blk.0.attn.qkv.weight");
        let missing = GgufTensorIndex::from_snapshot(snapshot).unwrap();
        assert!(matches!(
            validate_cohere_v2_runtime_tensors_with_index(&missing, m),
            Err(CohereV2RuntimeContractError::MissingRequiredTensor { ref name })
                if name == "enc.blk.0.attn.qkv.weight"
        ));

        let mut snapshot = index(m).to_snapshot();
        snapshot
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == "enc.blk.0.attn.qkv.weight")
            .unwrap()
            .dims = vec![1280, 3839];
        let misshaped = GgufTensorIndex::from_snapshot(snapshot).unwrap();
        assert!(matches!(
            validate_cohere_v2_runtime_tensors_with_index(&misshaped, m),
            Err(CohereV2RuntimeContractError::InvalidTensorShape { ref name, .. })
                if name == "enc.blk.0.attn.qkv.weight"
        ));

        let mut snapshot = index(m).to_snapshot();
        snapshot.tensors.push(GgufTensorMetadata {
            name: "enc.blk.0.ff1.gate.weight".to_string(),
            dims: vec![1280, 3840],
            ggml_type: 1,
            type_name: "f16".to_string(),
            size_bytes: 0,
            offset_bytes: u64::MAX,
        });
        let redundant = GgufTensorIndex::from_snapshot(snapshot).unwrap();
        assert!(matches!(
            validate_cohere_v2_runtime_tensors_with_index(&redundant, m),
            Err(CohereV2RuntimeContractError::RedundantTensor { ref name })
                if name == "enc.blk.0.ff1.gate.weight"
        ));
    }

    #[test]
    fn fused_layout_keeps_decoder_attention_unfused() {
        let mut values = metadata();
        values.insert(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY.to_string(),
            "1".to_string(),
        );
        let m = parse_cohere_v2_execution_metadata(&values).unwrap();
        let names = required_tensors(m, pre_out_width(m).unwrap())
            .into_iter()
            .map(|tensor| tensor.name)
            .collect::<std::collections::BTreeSet<_>>();
        assert!(names.contains("dec.blk.0.ffn.gate_up.weight"));
        for attention in ["self", "cross"] {
            for part in ["q", "k", "v"] {
                assert!(names.contains(&format!("dec.blk.0.{attention}.{part}.weight")));
            }
            assert!(!names.contains(&format!("dec.blk.0.{attention}.qkv.weight")));
        }
    }

    #[test]
    fn layout_two_requires_fused_decoder_attention_without_component_copies() {
        let mut values = metadata();
        values.insert(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY.to_string(),
            "2".to_string(),
        );
        let m = parse_cohere_v2_execution_metadata(&values).unwrap();
        assert!(m.fused_decoder_attention);

        let required = required_tensors(m, pre_out_width(m).unwrap());
        let shapes = required
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor.dims.as_slice()))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(shapes["dec.blk.0.self.qkv.weight"], [1024, 2048].as_slice());
        assert_eq!(shapes["dec.blk.0.cross.kv.weight"], [1024, 2048].as_slice());
        for name in [
            "dec.blk.0.self.q.weight",
            "dec.blk.0.self.k.weight",
            "dec.blk.0.self.v.weight",
            "dec.blk.0.cross.k.weight",
            "dec.blk.0.cross.v.weight",
        ] {
            assert!(!shapes.contains_key(name));
        }

        let mut snapshot = index(m).to_snapshot();
        snapshot
            .tensors
            .retain(|tensor| tensor.name != "dec.blk.0.self.qkv.weight");
        let missing = GgufTensorIndex::from_snapshot(snapshot).unwrap();
        assert!(matches!(
            validate_cohere_v2_runtime_tensors_with_index(&missing, m),
            Err(CohereV2RuntimeContractError::MissingRequiredTensor { ref name })
                if name == "dec.blk.0.self.qkv.weight"
        ));

        let mut snapshot = index(m).to_snapshot();
        snapshot
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == "dec.blk.0.cross.kv.weight")
            .unwrap()
            .dims = vec![1024, 2047];
        let misshaped = GgufTensorIndex::from_snapshot(snapshot).unwrap();
        assert!(matches!(
            validate_cohere_v2_runtime_tensors_with_index(&misshaped, m),
            Err(CohereV2RuntimeContractError::InvalidTensorShape { ref name, .. })
                if name == "dec.blk.0.cross.kv.weight"
        ));

        let mut snapshot = index(m).to_snapshot();
        snapshot.tensors.push(GgufTensorMetadata {
            name: "dec.blk.0.self.q.weight".to_string(),
            dims: vec![1024, 1024],
            ggml_type: 1,
            type_name: "f16".to_string(),
            size_bytes: 0,
            offset_bytes: u64::MAX,
        });
        let redundant = GgufTensorIndex::from_snapshot(snapshot).unwrap();
        assert!(matches!(
            validate_cohere_v2_runtime_tensors_with_index(&redundant, m),
            Err(CohereV2RuntimeContractError::RedundantTensor { ref name })
                if name == "dec.blk.0.self.q.weight"
        ));
    }

    #[test]
    fn rejects_invalid_gqa_and_token_id() {
        let mut values = metadata();
        values.insert(COHERE_V2_DECODER_KV_HEADS_KEY.to_string(), "3".to_string());
        assert!(parse_cohere_v2_execution_metadata(&values).is_err());
        let mut values = metadata();
        values.insert(
            COHERE_V2_DECODER_START_TOKEN_ID_KEY.to_string(),
            "16384".to_string(),
        );
        assert!(parse_cohere_v2_execution_metadata(&values).is_err());
    }
}
