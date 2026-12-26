//! S2T runtime metadata + tensor contract (interface skeleton; worker P owns).
//!
//! The exact metadata keys, struct fields and runtime tensor enumeration are
//! fixed here so the pack/frontend/encoder owner and the decoder/executor owner
//! integrate without touching shared files.

#![allow(dead_code)]

use thiserror::Error;

use crate::GgufTensorIndex;
use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0};
use crate::models::oasr_metadata::{TOKENIZER_GGML_MODEL_KEY, TOKENIZER_GGML_TOKENS_KEY};
use crate::models::runtime_contract::{
    MetadataContractError, ScalarMetadataView, required_string_scalar, required_u64_scalar,
    u64_to_u32, u64_to_usize, validate_positive_usize,
};
use crate::models::tensor_binding::render_shape;

pub(crate) const GENERAL_ARCHITECTURE_KEY: &str = "general.architecture";
pub(crate) const S2T_ENCODER_N_LAYERS_KEY: &str = "s2t.encoder.n_layers";
pub(crate) const S2T_DECODER_N_LAYERS_KEY: &str = "s2t.decoder.n_layers";
pub(crate) const S2T_D_MODEL_KEY: &str = "s2t.d_model";
pub(crate) const S2T_ENCODER_N_HEADS_KEY: &str = "s2t.encoder.n_heads";
pub(crate) const S2T_DECODER_N_HEADS_KEY: &str = "s2t.decoder.n_heads";
pub(crate) const S2T_HEAD_DIM_KEY: &str = "s2t.head_dim";
pub(crate) const S2T_ENCODER_FFN_DIM_KEY: &str = "s2t.encoder.ffn_dim";
pub(crate) const S2T_DECODER_FFN_DIM_KEY: &str = "s2t.decoder.ffn_dim";
pub(crate) const S2T_FEATURE_DIM_KEY: &str = "s2t.feature_dim";
pub(crate) const S2T_CONV_CHANNELS_KEY: &str = "s2t.conv_channels";
pub(crate) const S2T_CONV_KERNEL_SIZE_KEY: &str = "s2t.conv_kernel_size";
pub(crate) const S2T_VOCAB_SIZE_KEY: &str = "s2t.vocab_size";
pub(crate) const S2T_BOS_TOKEN_ID_KEY: &str = "s2t.bos_token_id";
pub(crate) const S2T_PAD_TOKEN_ID_KEY: &str = "s2t.pad_token_id";
pub(crate) const S2T_DECODER_START_TOKEN_ID_KEY: &str = "s2t.decoder_start_token_id";
pub(crate) const S2T_EOS_TOKEN_ID_KEY: &str = "s2t.eos_token_id";
pub(crate) const S2T_UNK_TOKEN_ID_KEY: &str = "s2t.unk_token_id";
pub(crate) const S2T_MAX_SOURCE_POSITIONS_KEY: &str = "s2t.max_source_positions";
pub(crate) const S2T_MAX_TARGET_POSITIONS_KEY: &str = "s2t.max_target_positions";
pub(crate) const S2T_MAX_GENERATED_TOKENS_KEY: &str = "s2t.max_generated_tokens";
pub(crate) const S2T_ENCODER_PE_ROWS_KEY: &str = "s2t.encoder_pe_rows";
pub(crate) const S2T_DECODER_PE_ROWS_KEY: &str = "s2t.decoder_pe_rows";
pub(crate) const S2T_SAMPLE_RATE_KEY: &str = "s2t.audio.sample_rate";
pub(crate) const S2T_N_MELS_KEY: &str = "s2t.audio.n_mels";
pub(crate) const S2T_FRAME_LENGTH_MS_KEY: &str = "s2t.audio.frame_length_ms";
pub(crate) const S2T_FRAME_SHIFT_MS_KEY: &str = "s2t.audio.frame_shift_ms";
pub(crate) const S2T_FFT_SIZE_KEY: &str = "s2t.audio.fft_size";
pub(crate) const TOKENIZER_GGML_MODEL_VALUE_LLAMA: &str = "llama";

pub(crate) const S2T_SAMPLE_RATE_HZ: u32 = 16_000;
pub(crate) const S2T_N_MELS: usize = 80;
pub(crate) const S2T_FRAME_LENGTH_MS: u32 = 25;
pub(crate) const S2T_FRAME_SHIFT_MS: u32 = 10;
pub(crate) const S2T_FFT_SIZE: usize = 512;

// Safe structural bounds for untrusted metadata. Official s2t-small uses
// 12/6 layers, d_model 256, vocab 10000, and 6002/1026 position rows; tiny
// test fixtures are smaller. These caps keep a hostile metadata map from
// forcing unbounded tensor enumeration or position-table allocation while
// leaving ample headroom for real checkpoints.
const S2T_MAX_LAYERS: usize = 512;
const S2T_MAX_POSITIONS: usize = 262_144;
const S2T_MAX_DIMENSION: usize = 65_536;
const S2T_MAX_VOCAB_SIZE: usize = 1_000_000;
const S2T_MAX_POSITION_TABLE_ELEMENTS: usize = 16_777_216;
const S2T_FIXED_RUNTIME_TENSORS: usize = 11;
const S2T_ENCODER_TENSORS_PER_LAYER: usize = 16;
const S2T_DECODER_TENSORS_PER_LAYER: usize = 26;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct S2tExecutionMetadata {
    pub encoder_n_layers: usize,
    pub decoder_n_layers: usize,
    pub d_model: usize,
    pub encoder_n_heads: usize,
    pub decoder_n_heads: usize,
    pub head_dim: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_ffn_dim: usize,
    pub feature_dim: usize,
    pub conv_channels: usize,
    pub conv_kernel_size: usize,
    pub vocab_size: usize,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub unk_token_id: u32,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub max_generated_tokens: usize,
    pub encoder_pe_rows: usize,
    pub decoder_pe_rows: usize,
    pub sample_rate_hz: u32,
    pub n_mels: usize,
    pub frame_length_ms: u32,
    pub frame_shift_ms: u32,
    pub fft_size: usize,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub(crate) enum S2tRuntimeContractError {
    #[error("s2t metadata contract failed: {0}")]
    Metadata(String),
    #[error("s2t runtime tensor contract failed: {0}")]
    Tensors(String),
    #[error("s2t pack is missing required tensor '{name}'")]
    MissingRequiredTensor { name: String },
    #[error("s2t tensor '{name}' has shape {shape}: {reason}")]
    InvalidTensorShape {
        name: String,
        shape: String,
        reason: String,
    },
    #[error("s2t tensor '{name}' has unsupported ggml type {ggml_type}: {reason}")]
    InvalidTensorType {
        name: String,
        ggml_type: i32,
        reason: String,
    },
    #[error("s2t tokenizer contract failed: {reason}")]
    Tokenizer { reason: String },
}

fn s2t_structural_bound_violation(metadata: &S2tExecutionMetadata) -> Option<String> {
    let check = |key: &str, value: usize, max: usize| -> Option<String> {
        if value == 0 || value > max {
            Some(format!(
                "{key}={value} is outside the safe structural bound 1..={max}"
            ))
        } else {
            None
        }
    };
    for (key, value, max) in [
        (
            S2T_ENCODER_N_LAYERS_KEY,
            metadata.encoder_n_layers,
            S2T_MAX_LAYERS,
        ),
        (
            S2T_DECODER_N_LAYERS_KEY,
            metadata.decoder_n_layers,
            S2T_MAX_LAYERS,
        ),
        (S2T_D_MODEL_KEY, metadata.d_model, S2T_MAX_DIMENSION),
        (
            S2T_ENCODER_N_HEADS_KEY,
            metadata.encoder_n_heads,
            S2T_MAX_DIMENSION,
        ),
        (
            S2T_DECODER_N_HEADS_KEY,
            metadata.decoder_n_heads,
            S2T_MAX_DIMENSION,
        ),
        (S2T_HEAD_DIM_KEY, metadata.head_dim, S2T_MAX_DIMENSION),
        (
            S2T_ENCODER_FFN_DIM_KEY,
            metadata.encoder_ffn_dim,
            S2T_MAX_DIMENSION,
        ),
        (
            S2T_DECODER_FFN_DIM_KEY,
            metadata.decoder_ffn_dim,
            S2T_MAX_DIMENSION,
        ),
        (S2T_FEATURE_DIM_KEY, metadata.feature_dim, S2T_MAX_DIMENSION),
        (
            S2T_CONV_CHANNELS_KEY,
            metadata.conv_channels,
            S2T_MAX_DIMENSION,
        ),
        (
            S2T_CONV_KERNEL_SIZE_KEY,
            metadata.conv_kernel_size,
            S2T_MAX_DIMENSION,
        ),
        (S2T_VOCAB_SIZE_KEY, metadata.vocab_size, S2T_MAX_VOCAB_SIZE),
        (
            S2T_MAX_SOURCE_POSITIONS_KEY,
            metadata.max_source_positions,
            S2T_MAX_POSITIONS,
        ),
        (
            S2T_MAX_TARGET_POSITIONS_KEY,
            metadata.max_target_positions,
            S2T_MAX_POSITIONS,
        ),
        (
            S2T_MAX_GENERATED_TOKENS_KEY,
            metadata.max_generated_tokens,
            S2T_MAX_POSITIONS,
        ),
        (
            S2T_ENCODER_PE_ROWS_KEY,
            metadata.encoder_pe_rows,
            S2T_MAX_POSITIONS.saturating_add(2),
        ),
        (
            S2T_DECODER_PE_ROWS_KEY,
            metadata.decoder_pe_rows,
            S2T_MAX_POSITIONS.saturating_add(2),
        ),
        (S2T_N_MELS_KEY, metadata.n_mels, S2T_MAX_DIMENSION),
        (S2T_FFT_SIZE_KEY, metadata.fft_size, S2T_MAX_DIMENSION),
    ] {
        if let Some(reason) = check(key, value, max) {
            return Some(reason);
        }
    }
    for (label, rows) in [
        ("encoder", metadata.encoder_pe_rows),
        ("decoder", metadata.decoder_pe_rows),
    ] {
        let Some(elements) = metadata.d_model.checked_mul(rows) else {
            return Some(format!(
                "{label} position table element count overflows usize"
            ));
        };
        if elements > S2T_MAX_POSITION_TABLE_ELEMENTS {
            return Some(format!(
                "{label} position table elements={elements} exceeds safe bound {S2T_MAX_POSITION_TABLE_ELEMENTS}"
            ));
        }
    }
    None
}

fn s2t_required_runtime_tensor_count(
    metadata: &S2tExecutionMetadata,
) -> Result<usize, S2tRuntimeContractError> {
    let encoder = metadata
        .encoder_n_layers
        .checked_mul(S2T_ENCODER_TENSORS_PER_LAYER)
        .ok_or_else(|| {
            S2tRuntimeContractError::Tensors("s2t encoder tensor count overflow".to_string())
        })?;
    let decoder = metadata
        .decoder_n_layers
        .checked_mul(S2T_DECODER_TENSORS_PER_LAYER)
        .ok_or_else(|| {
            S2tRuntimeContractError::Tensors("s2t decoder tensor count overflow".to_string())
        })?;
    encoder
        .checked_add(decoder)
        .and_then(|count| count.checked_add(S2T_FIXED_RUNTIME_TENSORS))
        .ok_or_else(|| {
            S2tRuntimeContractError::Tensors("s2t total tensor count overflow".to_string())
        })
}

pub(crate) fn parse_s2t_execution_metadata<M: ScalarMetadataView>(
    metadata: &M,
) -> Result<S2tExecutionMetadata, S2tRuntimeContractError> {
    let map_meta =
        |error: MetadataContractError| S2tRuntimeContractError::Metadata(error.to_string());
    let usize_key = |key: &'static str| -> Result<usize, S2tRuntimeContractError> {
        u64_to_usize(required_u64_scalar(metadata, key).map_err(map_meta)?, key).map_err(map_meta)
    };
    let u32_key = |key: &'static str| -> Result<u32, S2tRuntimeContractError> {
        u64_to_u32(required_u64_scalar(metadata, key).map_err(map_meta)?, key).map_err(map_meta)
    };

    let architecture =
        required_string_scalar(metadata, GENERAL_ARCHITECTURE_KEY).map_err(map_meta)?;
    let descriptor = crate::arch::OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(crate::arch::S2T_GGML_ARCHITECTURE_ID)
        .expect("s2t architecture must be registered");
    if !descriptor
        .identity
        .runtime_architecture_aliases
        .contains(&architecture)
    {
        return Err(S2tRuntimeContractError::Metadata(format!(
            "unexpected general.architecture '{architecture}', expected one of {:?}",
            descriptor.identity.runtime_architecture_aliases
        )));
    }

    let metadata = S2tExecutionMetadata {
        encoder_n_layers: usize_key(S2T_ENCODER_N_LAYERS_KEY)?,
        decoder_n_layers: usize_key(S2T_DECODER_N_LAYERS_KEY)?,
        d_model: usize_key(S2T_D_MODEL_KEY)?,
        encoder_n_heads: usize_key(S2T_ENCODER_N_HEADS_KEY)?,
        decoder_n_heads: usize_key(S2T_DECODER_N_HEADS_KEY)?,
        head_dim: usize_key(S2T_HEAD_DIM_KEY)?,
        encoder_ffn_dim: usize_key(S2T_ENCODER_FFN_DIM_KEY)?,
        decoder_ffn_dim: usize_key(S2T_DECODER_FFN_DIM_KEY)?,
        feature_dim: usize_key(S2T_FEATURE_DIM_KEY)?,
        conv_channels: usize_key(S2T_CONV_CHANNELS_KEY)?,
        conv_kernel_size: usize_key(S2T_CONV_KERNEL_SIZE_KEY)?,
        vocab_size: usize_key(S2T_VOCAB_SIZE_KEY)?,
        bos_token_id: u32_key(S2T_BOS_TOKEN_ID_KEY)?,
        pad_token_id: u32_key(S2T_PAD_TOKEN_ID_KEY)?,
        decoder_start_token_id: u32_key(S2T_DECODER_START_TOKEN_ID_KEY)?,
        eos_token_id: u32_key(S2T_EOS_TOKEN_ID_KEY)?,
        unk_token_id: u32_key(S2T_UNK_TOKEN_ID_KEY)?,
        max_source_positions: usize_key(S2T_MAX_SOURCE_POSITIONS_KEY)?,
        max_target_positions: usize_key(S2T_MAX_TARGET_POSITIONS_KEY)?,
        max_generated_tokens: usize_key(S2T_MAX_GENERATED_TOKENS_KEY)?,
        encoder_pe_rows: usize_key(S2T_ENCODER_PE_ROWS_KEY)?,
        decoder_pe_rows: usize_key(S2T_DECODER_PE_ROWS_KEY)?,
        sample_rate_hz: u32_key(S2T_SAMPLE_RATE_KEY)?,
        n_mels: usize_key(S2T_N_MELS_KEY)?,
        frame_length_ms: u32_key(S2T_FRAME_LENGTH_MS_KEY)?,
        frame_shift_ms: u32_key(S2T_FRAME_SHIFT_MS_KEY)?,
        fft_size: usize_key(S2T_FFT_SIZE_KEY)?,
    };

    for (key, value) in [
        (S2T_ENCODER_N_LAYERS_KEY, metadata.encoder_n_layers),
        (S2T_DECODER_N_LAYERS_KEY, metadata.decoder_n_layers),
        (S2T_D_MODEL_KEY, metadata.d_model),
        (S2T_ENCODER_N_HEADS_KEY, metadata.encoder_n_heads),
        (S2T_DECODER_N_HEADS_KEY, metadata.decoder_n_heads),
        (S2T_HEAD_DIM_KEY, metadata.head_dim),
        (S2T_ENCODER_FFN_DIM_KEY, metadata.encoder_ffn_dim),
        (S2T_DECODER_FFN_DIM_KEY, metadata.decoder_ffn_dim),
        (S2T_FEATURE_DIM_KEY, metadata.feature_dim),
        (S2T_CONV_CHANNELS_KEY, metadata.conv_channels),
        (S2T_CONV_KERNEL_SIZE_KEY, metadata.conv_kernel_size),
        (S2T_VOCAB_SIZE_KEY, metadata.vocab_size),
        (S2T_MAX_SOURCE_POSITIONS_KEY, metadata.max_source_positions),
        (S2T_MAX_TARGET_POSITIONS_KEY, metadata.max_target_positions),
        (S2T_MAX_GENERATED_TOKENS_KEY, metadata.max_generated_tokens),
        (S2T_ENCODER_PE_ROWS_KEY, metadata.encoder_pe_rows),
        (S2T_DECODER_PE_ROWS_KEY, metadata.decoder_pe_rows),
        (S2T_N_MELS_KEY, metadata.n_mels),
        (S2T_FFT_SIZE_KEY, metadata.fft_size),
    ] {
        validate_positive_usize(value, key).map_err(map_meta)?;
    }

    let invalid = |reason: String| S2tRuntimeContractError::Metadata(reason);
    if let Some(reason) = s2t_structural_bound_violation(&metadata) {
        return Err(invalid(reason));
    }
    let encoder_head_elements = metadata
        .encoder_n_heads
        .checked_mul(metadata.head_dim)
        .ok_or_else(|| invalid("encoder head geometry multiplication overflow".to_string()))?;
    let decoder_head_elements = metadata
        .decoder_n_heads
        .checked_mul(metadata.head_dim)
        .ok_or_else(|| invalid("decoder head geometry multiplication overflow".to_string()))?;
    if encoder_head_elements != metadata.d_model || decoder_head_elements != metadata.d_model {
        return Err(invalid(format!(
            "head geometry mismatch: enc_heads={} dec_heads={} head_dim={} d_model={}",
            metadata.encoder_n_heads, metadata.decoder_n_heads, metadata.head_dim, metadata.d_model
        )));
    }
    if metadata.feature_dim != S2T_N_MELS
        || metadata.n_mels != S2T_N_MELS
        || metadata.sample_rate_hz != S2T_SAMPLE_RATE_HZ
        || metadata.frame_length_ms != S2T_FRAME_LENGTH_MS
        || metadata.frame_shift_ms != S2T_FRAME_SHIFT_MS
        || metadata.fft_size != S2T_FFT_SIZE
    {
        return Err(invalid(format!(
            "audio frontend contract mismatch: feature_dim={} n_mels={} sample_rate={} frame_length_ms={} frame_shift_ms={} fft_size={}",
            metadata.feature_dim,
            metadata.n_mels,
            metadata.sample_rate_hz,
            metadata.frame_length_ms,
            metadata.frame_shift_ms,
            metadata.fft_size
        )));
    }
    if metadata.conv_kernel_size != 5
        || metadata.conv_channels < 2
        || !metadata.conv_channels.is_multiple_of(2)
    {
        return Err(invalid(format!(
            "conv geometry invalid: kernel={} channels={}",
            metadata.conv_kernel_size, metadata.conv_channels
        )));
    }
    let expected_encoder_pe_rows =
        metadata
            .max_source_positions
            .checked_add(2)
            .ok_or_else(|| {
                invalid(format!(
                    "max_source_positions {} + 2 overflows usize",
                    metadata.max_source_positions
                ))
            })?;
    let expected_decoder_pe_rows =
        metadata
            .max_target_positions
            .checked_add(2)
            .ok_or_else(|| {
                invalid(format!(
                    "max_target_positions {} + 2 overflows usize",
                    metadata.max_target_positions
                ))
            })?;
    if metadata.encoder_pe_rows != expected_encoder_pe_rows
        || metadata.decoder_pe_rows != expected_decoder_pe_rows
    {
        return Err(invalid(format!(
            "sinusoidal table row mismatch: enc {} vs {} + 2; dec {} vs {} + 2",
            metadata.encoder_pe_rows,
            metadata.max_source_positions,
            metadata.decoder_pe_rows,
            metadata.max_target_positions
        )));
    }
    if metadata.max_generated_tokens >= metadata.max_target_positions {
        return Err(invalid(format!(
            "max_generated_tokens {} must stay below max_target_positions {}",
            metadata.max_generated_tokens, metadata.max_target_positions
        )));
    }
    for (name, id) in [
        ("bos", metadata.bos_token_id),
        ("pad", metadata.pad_token_id),
        ("decoder_start", metadata.decoder_start_token_id),
        ("eos", metadata.eos_token_id),
        ("unk", metadata.unk_token_id),
    ] {
        if usize::try_from(id).map_or(true, |id| id >= metadata.vocab_size) {
            return Err(invalid(format!(
                "{name} token id {id} is outside vocab_size {}",
                metadata.vocab_size
            )));
        }
    }
    let pad_token_id = usize::try_from(metadata.pad_token_id).map_err(|_| {
        invalid(format!(
            "decoder position capacity invalid: pad_token_id {} does not fit usize",
            metadata.pad_token_id
        ))
    })?;
    let position_start = pad_token_id.checked_add(1).ok_or_else(|| {
        invalid(format!(
            "decoder position capacity invalid: pad_token_id {pad_token_id} + 1 overflows usize"
        ))
    })?;
    if position_start >= metadata.decoder_pe_rows {
        return Err(invalid(format!(
            "decoder position capacity invalid: pad_token_id {pad_token_id} gives position_start {position_start} >= decoder_pe_rows {}",
            metadata.decoder_pe_rows
        )));
    }
    let available_self_positions = metadata
        .decoder_pe_rows
        .checked_sub(position_start)
        .ok_or_else(|| {
            invalid(format!(
                "decoder position capacity invalid: decoder_pe_rows {} minus position_start {position_start} underflows",
                metadata.decoder_pe_rows
            ))
        })?;
    let context_position_cap = available_self_positions.min(metadata.max_target_positions);
    const PROMPT_POSITIONS: usize = 1;
    crate::capacity::topology::causal_prefix_positions_with_context_cap(
        "s2t.decoder.self_kv",
        PROMPT_POSITIONS,
        metadata.max_generated_tokens,
        context_position_cap,
    )
    .map_err(|error| {
        invalid(format!(
            "decoder position capacity invalid: pad_token_id {pad_token_id} position_start={position_start} decoder_pe_rows={} available_self_positions={available_self_positions} context_position_cap={context_position_cap} max_generated_tokens={}: {error}",
            metadata.decoder_pe_rows, metadata.max_generated_tokens
        ))
    })?;
    Ok(metadata)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum S2tTensorDtypeRule {
    ConvKernelF16,
    LinearF16OrQ8,
    PositionTableF32,
    VectorF32,
}

fn s2t_layer_dtype_rule(prefix: &str, tail: &str) -> Option<S2tTensorDtypeRule> {
    match (prefix, tail) {
        (
            "enc",
            "self_attn.norm.weight"
            | "self_attn.norm.bias"
            | "self_attn.q.bias"
            | "self_attn.k.bias"
            | "self_attn.v.bias"
            | "self_attn.out.bias"
            | "ffn.norm.weight"
            | "ffn.norm.bias"
            | "ffn.up.bias"
            | "ffn.down.bias",
        ) => Some(S2tTensorDtypeRule::VectorF32),
        (
            "enc",
            "self_attn.q.weight"
            | "self_attn.k.weight"
            | "self_attn.v.weight"
            | "self_attn.out.weight"
            | "ffn.up.weight"
            | "ffn.down.weight",
        ) => Some(S2tTensorDtypeRule::LinearF16OrQ8),
        (
            "dec",
            "self_attn.norm.weight"
            | "self_attn.norm.bias"
            | "self_attn.q.bias"
            | "self_attn.k.bias"
            | "self_attn.v.bias"
            | "self_attn.out.bias"
            | "cross_attn.norm.weight"
            | "cross_attn.norm.bias"
            | "cross_attn.q.bias"
            | "cross_attn.k.bias"
            | "cross_attn.v.bias"
            | "cross_attn.out.bias"
            | "ffn.norm.weight"
            | "ffn.norm.bias"
            | "ffn.up.bias"
            | "ffn.down.bias",
        ) => Some(S2tTensorDtypeRule::VectorF32),
        (
            "dec",
            "self_attn.q.weight"
            | "self_attn.k.weight"
            | "self_attn.v.weight"
            | "self_attn.out.weight"
            | "cross_attn.q.weight"
            | "cross_attn.k.weight"
            | "cross_attn.v.weight"
            | "cross_attn.out.weight"
            | "ffn.up.weight"
            | "ffn.down.weight",
        ) => Some(S2tTensorDtypeRule::LinearF16OrQ8),
        _ => None,
    }
}

fn s2t_tensor_dtype_rule(name: &str) -> Option<S2tTensorDtypeRule> {
    match name {
        "enc.subsample.conv.0.weight" | "enc.subsample.conv.1.weight" => {
            Some(S2tTensorDtypeRule::ConvKernelF16)
        }
        "enc.subsample.conv.0.bias"
        | "enc.subsample.conv.1.bias"
        | "enc.out_norm.weight"
        | "enc.out_norm.bias"
        | "dec.out_norm.weight"
        | "dec.out_norm.bias" => Some(S2tTensorDtypeRule::VectorF32),
        "enc.pos_enc.pe" | "dec.pos_enc.pe" => Some(S2tTensorDtypeRule::PositionTableF32),
        "dec.tok_emb.weight" => Some(S2tTensorDtypeRule::LinearF16OrQ8),
        _ => {
            let (prefix, layer_tail) = name
                .strip_prefix("enc.blk.")
                .map(|tail| ("enc", tail))
                .or_else(|| name.strip_prefix("dec.blk.").map(|tail| ("dec", tail)))?;
            let (index, tail) = layer_tail.split_once('.')?;
            if index.is_empty() || !index.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            // Reject non-canonical leading-zero layer indices.
            if index.len() > 1 && index.starts_with('0') {
                return None;
            }
            s2t_layer_dtype_rule(prefix, tail)
        }
    }
}

/// Shared per-tensor storage-type rule for the S2T runtime contract. Every
/// tensor emitted by [`s2t_runtime_tensors`] must have an explicit rule; any
/// unknown name/shape/type pair fails closed.
pub(crate) fn s2t_tensor_type_allowed(name: &str, dims: &[u64], ggml_type: i32) -> bool {
    match s2t_tensor_dtype_rule(name) {
        Some(S2tTensorDtypeRule::ConvKernelF16) => dims.len() >= 3 && ggml_type == GGML_TYPE_F16,
        Some(S2tTensorDtypeRule::LinearF16OrQ8) => {
            dims.len() == 2 && (ggml_type == GGML_TYPE_F16 || ggml_type == GGML_TYPE_Q8_0)
        }
        Some(S2tTensorDtypeRule::PositionTableF32) => dims.len() == 2 && ggml_type == GGML_TYPE_F32,
        Some(S2tTensorDtypeRule::VectorF32) => dims.len() == 1 && ggml_type == GGML_TYPE_F32,
        None => false,
    }
}

fn try_s2t_runtime_tensors(
    metadata: &S2tExecutionMetadata,
) -> Result<Vec<(String, Vec<u64>)>, S2tRuntimeContractError> {
    if let Some(reason) = s2t_structural_bound_violation(metadata) {
        return Err(S2tRuntimeContractError::Tensors(reason));
    }
    let to_u64 = |value: usize, label: &str| -> Result<u64, S2tRuntimeContractError> {
        u64::try_from(value)
            .map_err(|_| S2tRuntimeContractError::Tensors(format!("{label} does not fit u64")))
    };
    let d = to_u64(metadata.d_model, "d_model")?;
    let enc_ffn = to_u64(metadata.encoder_ffn_dim, "encoder_ffn_dim")?;
    let dec_ffn = to_u64(metadata.decoder_ffn_dim, "decoder_ffn_dim")?;
    let vocab = to_u64(metadata.vocab_size, "vocab_size")?;
    let conv = to_u64(metadata.conv_channels, "conv_channels")?;
    let k = to_u64(metadata.conv_kernel_size, "conv_kernel_size")?;
    let feat = to_u64(metadata.feature_dim, "feature_dim")?;
    let two_d = d
        .checked_mul(2)
        .ok_or_else(|| S2tRuntimeContractError::Tensors("d_model * 2 overflow".to_string()))?;
    let conv_half = conv / 2;
    let enc_rows = to_u64(metadata.encoder_pe_rows, "encoder_pe_rows")?;
    let dec_rows = to_u64(metadata.decoder_pe_rows, "decoder_pe_rows")?;
    let expected_count = s2t_required_runtime_tensor_count(metadata)?;
    let mut out = Vec::with_capacity(expected_count);

    out.push((
        "enc.subsample.conv.0.weight".to_string(),
        vec![k, feat, conv],
    ));
    out.push(("enc.subsample.conv.0.bias".to_string(), vec![conv]));
    out.push((
        "enc.subsample.conv.1.weight".to_string(),
        vec![k, conv_half, two_d],
    ));
    out.push(("enc.subsample.conv.1.bias".to_string(), vec![two_d]));
    out.push(("enc.pos_enc.pe".to_string(), vec![d, enc_rows]));

    for layer in 0..metadata.encoder_n_layers {
        let p = format!("enc.blk.{layer}");
        out.push((format!("{p}.self_attn.norm.weight"), vec![d]));
        out.push((format!("{p}.self_attn.norm.bias"), vec![d]));
        for proj in ["q", "k", "v", "out"] {
            out.push((format!("{p}.self_attn.{proj}.weight"), vec![d, d]));
            out.push((format!("{p}.self_attn.{proj}.bias"), vec![d]));
        }
        out.push((format!("{p}.ffn.norm.weight"), vec![d]));
        out.push((format!("{p}.ffn.norm.bias"), vec![d]));
        out.push((format!("{p}.ffn.up.weight"), vec![d, enc_ffn]));
        out.push((format!("{p}.ffn.up.bias"), vec![enc_ffn]));
        out.push((format!("{p}.ffn.down.weight"), vec![enc_ffn, d]));
        out.push((format!("{p}.ffn.down.bias"), vec![d]));
    }
    out.push(("enc.out_norm.weight".to_string(), vec![d]));
    out.push(("enc.out_norm.bias".to_string(), vec![d]));

    out.push(("dec.tok_emb.weight".to_string(), vec![d, vocab]));
    out.push(("dec.pos_enc.pe".to_string(), vec![d, dec_rows]));
    for layer in 0..metadata.decoder_n_layers {
        let p = format!("dec.blk.{layer}");
        out.push((format!("{p}.self_attn.norm.weight"), vec![d]));
        out.push((format!("{p}.self_attn.norm.bias"), vec![d]));
        for proj in ["q", "k", "v", "out"] {
            out.push((format!("{p}.self_attn.{proj}.weight"), vec![d, d]));
            out.push((format!("{p}.self_attn.{proj}.bias"), vec![d]));
        }
        out.push((format!("{p}.cross_attn.norm.weight"), vec![d]));
        out.push((format!("{p}.cross_attn.norm.bias"), vec![d]));
        for proj in ["q", "k", "v", "out"] {
            out.push((format!("{p}.cross_attn.{proj}.weight"), vec![d, d]));
            out.push((format!("{p}.cross_attn.{proj}.bias"), vec![d]));
        }
        out.push((format!("{p}.ffn.norm.weight"), vec![d]));
        out.push((format!("{p}.ffn.norm.bias"), vec![d]));
        out.push((format!("{p}.ffn.up.weight"), vec![d, dec_ffn]));
        out.push((format!("{p}.ffn.up.bias"), vec![dec_ffn]));
        out.push((format!("{p}.ffn.down.weight"), vec![dec_ffn, d]));
        out.push((format!("{p}.ffn.down.bias"), vec![d]));
    }
    out.push(("dec.out_norm.weight".to_string(), vec![d]));
    out.push(("dec.out_norm.bias".to_string(), vec![d]));
    debug_assert_eq!(out.len(), expected_count);
    Ok(out)
}

/// The single required-tensor enumeration for S2T. Every tensor the runtime
/// loads is present with a shape derived from metadata; weights are stored in
/// ggml `mul_mat` orientation (`[in, out]` for 2-D linears, `[d_model, rows]`
/// for embedding/get_rows tables, `[K, in, out]` for conv kernels). Invalid
/// metadata returns an empty list; admission validates metadata and bounds
/// before calling [`try_s2t_runtime_tensors`] directly.
pub(crate) fn s2t_runtime_tensors(metadata: &S2tExecutionMetadata) -> Vec<(String, Vec<u64>)> {
    try_s2t_runtime_tensors(metadata).unwrap_or_default()
}

pub(crate) fn validate_s2t_runtime_tensors_with_index(
    index: &GgufTensorIndex,
    metadata: &S2tExecutionMetadata,
) -> Result<(), S2tRuntimeContractError> {
    if let Some(reason) = s2t_structural_bound_violation(metadata) {
        return Err(S2tRuntimeContractError::Tensors(reason));
    }
    let required = s2t_required_runtime_tensor_count(metadata)?;
    let actual = index.tensors().len();
    if actual < required {
        return Err(S2tRuntimeContractError::Tensors(format!(
            "declared s2t geometry requires at least {required} tensors but pack index contains only {actual}"
        )));
    }
    for (name, expected_dims) in try_s2t_runtime_tensors(metadata)? {
        let Some(tensor) = index.get(&name) else {
            return Err(S2tRuntimeContractError::MissingRequiredTensor { name });
        };
        if tensor.dims != expected_dims {
            return Err(S2tRuntimeContractError::InvalidTensorShape {
                name,
                shape: render_shape(&tensor.dims),
                reason: format!("expected shape {:?}", expected_dims),
            });
        }
        if !s2t_tensor_type_allowed(&name, &expected_dims, tensor.ggml_type) {
            return Err(S2tRuntimeContractError::InvalidTensorType {
                name,
                ggml_type: tensor.ggml_type,
                reason: format!(
                    "dtype is not allowed for expected shape {:?}",
                    expected_dims
                ),
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_runtime_pack_contract(
    preflight: &crate::GgufRuntimeSourcePreflight,
) -> Result<(), String> {
    let metadata = parse_s2t_execution_metadata(&preflight.metadata)
        .map_err(|error| format!("s2t runtime pack metadata invalid: {error}"))?;
    validate_s2t_runtime_tensors_with_index(preflight.tensor_index(), &metadata)
        .map_err(|error| format!("s2t runtime pack tensor contract invalid: {error}"))?;
    let model = preflight
        .metadata()
        .get_string(TOKENIZER_GGML_MODEL_KEY)
        .ok_or_else(|| "s2t pack missing tokenizer.ggml.model".to_string())?;
    if model != TOKENIZER_GGML_MODEL_VALUE_LLAMA {
        return Err(format!(
            "s2t tokenizer.ggml.model must be '{TOKENIZER_GGML_MODEL_VALUE_LLAMA}', got '{model}'"
        ));
    }
    let tokens = preflight
        .metadata()
        .get_string_array(TOKENIZER_GGML_TOKENS_KEY)
        .ok_or_else(|| "s2t pack missing tokenizer.ggml.tokens".to_string())?;
    if tokens.len() != metadata.vocab_size {
        return Err(format!(
            "s2t tokenizer vocab length {} != vocab_size {}",
            tokens.len(),
            metadata.vocab_size
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::GgufRuntimeSourcePreflight;
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0};
    use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

    fn metadata_map() -> BTreeMap<String, String> {
        [
            (GENERAL_ARCHITECTURE_KEY, S2T_ARCHITECTURE_FOR_TESTS),
            (S2T_ENCODER_N_LAYERS_KEY, "12"),
            (S2T_DECODER_N_LAYERS_KEY, "6"),
            (S2T_D_MODEL_KEY, "256"),
            (S2T_ENCODER_N_HEADS_KEY, "4"),
            (S2T_DECODER_N_HEADS_KEY, "4"),
            (S2T_HEAD_DIM_KEY, "64"),
            (S2T_ENCODER_FFN_DIM_KEY, "2048"),
            (S2T_DECODER_FFN_DIM_KEY, "2048"),
            (S2T_FEATURE_DIM_KEY, "80"),
            (S2T_CONV_CHANNELS_KEY, "1024"),
            (S2T_CONV_KERNEL_SIZE_KEY, "5"),
            (S2T_VOCAB_SIZE_KEY, "10000"),
            (S2T_BOS_TOKEN_ID_KEY, "0"),
            (S2T_PAD_TOKEN_ID_KEY, "1"),
            (S2T_DECODER_START_TOKEN_ID_KEY, "2"),
            (S2T_EOS_TOKEN_ID_KEY, "2"),
            (S2T_UNK_TOKEN_ID_KEY, "3"),
            (S2T_MAX_SOURCE_POSITIONS_KEY, "6000"),
            (S2T_MAX_TARGET_POSITIONS_KEY, "1024"),
            (S2T_MAX_GENERATED_TOKENS_KEY, "200"),
            (S2T_ENCODER_PE_ROWS_KEY, "6002"),
            (S2T_DECODER_PE_ROWS_KEY, "1026"),
            (S2T_SAMPLE_RATE_KEY, "16000"),
            (S2T_N_MELS_KEY, "80"),
            (S2T_FRAME_LENGTH_MS_KEY, "25"),
            (S2T_FRAME_SHIFT_MS_KEY, "10"),
            (S2T_FFT_SIZE_KEY, "512"),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
    }

    const S2T_ARCHITECTURE_FOR_TESTS: &str = crate::arch::S2T_GGML_ARCHITECTURE_ID;

    fn preflight_from_spec(
        spec: &TinyGgufFixtureSpec,
    ) -> (tempfile::TempPath, GgufRuntimeSourcePreflight) {
        let file = tempfile::NamedTempFile::new().expect("temp file");
        let persisted = file.into_temp_path();
        write_tiny_gguf_runtime_source(&persisted, spec).expect("write fixture");
        let runtime_source = crate::validate_ggml_runtime_source_path(&persisted)
            .expect("valid runtime source path");
        let preflight = GgufRuntimeSourcePreflight::from_runtime_source(&runtime_source)
            .expect("preflight fixture");
        (persisted, preflight)
    }

    fn q8_fixture_preflight() -> (tempfile::TempDir, GgufRuntimeSourcePreflight) {
        use crate::ggml_runtime::{
            GgufWriteTensor, GgufWriteTensorType, GgufWriteValue, quantize_f32_to_ggml_tensor_data,
            write_gguf_file_v0,
        };

        let scalar_map: BTreeMap<String, String> = [
            (GENERAL_ARCHITECTURE_KEY, S2T_ARCHITECTURE_FOR_TESTS),
            (S2T_ENCODER_N_LAYERS_KEY, "1"),
            (S2T_DECODER_N_LAYERS_KEY, "1"),
            (S2T_D_MODEL_KEY, "32"),
            (S2T_ENCODER_N_HEADS_KEY, "4"),
            (S2T_DECODER_N_HEADS_KEY, "4"),
            (S2T_HEAD_DIM_KEY, "8"),
            (S2T_ENCODER_FFN_DIM_KEY, "64"),
            (S2T_DECODER_FFN_DIM_KEY, "64"),
            (S2T_FEATURE_DIM_KEY, "80"),
            (S2T_CONV_CHANNELS_KEY, "16"),
            (S2T_CONV_KERNEL_SIZE_KEY, "5"),
            (S2T_VOCAB_SIZE_KEY, "32"),
            (S2T_BOS_TOKEN_ID_KEY, "0"),
            (S2T_PAD_TOKEN_ID_KEY, "1"),
            (S2T_DECODER_START_TOKEN_ID_KEY, "2"),
            (S2T_EOS_TOKEN_ID_KEY, "2"),
            (S2T_UNK_TOKEN_ID_KEY, "3"),
            (S2T_MAX_SOURCE_POSITIONS_KEY, "8"),
            (S2T_MAX_TARGET_POSITIONS_KEY, "16"),
            (S2T_MAX_GENERATED_TOKENS_KEY, "4"),
            (S2T_ENCODER_PE_ROWS_KEY, "10"),
            (S2T_DECODER_PE_ROWS_KEY, "18"),
            (S2T_SAMPLE_RATE_KEY, "16000"),
            (S2T_N_MELS_KEY, "80"),
            (S2T_FRAME_LENGTH_MS_KEY, "25"),
            (S2T_FRAME_SHIFT_MS_KEY, "10"),
            (S2T_FFT_SIZE_KEY, "512"),
            (TOKENIZER_GGML_MODEL_KEY, TOKENIZER_GGML_MODEL_VALUE_LLAMA),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
        let parsed = parse_s2t_execution_metadata(&scalar_map).expect("q8 fixture metadata");
        let mut metadata: BTreeMap<String, GgufWriteValue> = scalar_map
            .into_iter()
            .map(|(key, value)| (key, GgufWriteValue::String(value)))
            .collect();
        metadata.insert(
            TOKENIZER_GGML_TOKENS_KEY.to_string(),
            GgufWriteValue::StringArray((0..32).map(|index| format!("tok{index}")).collect()),
        );
        let mut tensors = Vec::new();
        for (name, dims) in s2t_runtime_tensors(&parsed) {
            let elements = dims
                .iter()
                .try_fold(1usize, |acc, dim| acc.checked_mul(*dim as usize))
                .expect("tiny tensor size");
            let rule = s2t_tensor_dtype_rule(&name).expect("explicit dtype rule");
            let is_q8 = name == "enc.blk.0.self_attn.q.weight" || name == "dec.tok_emb.weight";
            let (tensor_type, data) = match rule {
                S2tTensorDtypeRule::ConvKernelF16 => {
                    (GgufWriteTensorType::F16, vec![0u8; elements * 2])
                }
                S2tTensorDtypeRule::LinearF16OrQ8 if is_q8 => {
                    let values = vec![0.0_f32; elements];
                    let quantized =
                        quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q8_0, &dims, &values)
                            .expect("q8 fixture quantization");
                    (GgufWriteTensorType::Q8_0, quantized)
                }
                S2tTensorDtypeRule::LinearF16OrQ8 => {
                    (GgufWriteTensorType::F16, vec![0u8; elements * 2])
                }
                S2tTensorDtypeRule::PositionTableF32 | S2tTensorDtypeRule::VectorF32 => {
                    (GgufWriteTensorType::F32, vec![0u8; elements * 4])
                }
            };
            tensors.push(GgufWriteTensor {
                name,
                dims,
                tensor_type,
                data,
            });
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("s2t-q8-fixture.oasr");
        write_gguf_file_v0(&path, &metadata, &tensors).expect("write q8 fixture");
        let runtime_source =
            crate::validate_ggml_runtime_source_path(&path).expect("valid q8 runtime source path");
        let preflight =
            GgufRuntimeSourcePreflight::from_runtime_source(&runtime_source).expect("q8 preflight");
        (dir, preflight)
    }

    #[test]
    fn parses_valid_execution_metadata() {
        let metadata = parse_s2t_execution_metadata(&metadata_map()).expect("metadata");
        assert_eq!(metadata.encoder_n_layers, 12);
        assert_eq!(metadata.decoder_n_layers, 6);
        assert_eq!(metadata.d_model, 256);
        assert_eq!(metadata.head_dim, 64);
        assert_eq!(metadata.vocab_size, 10_000);
        assert_eq!(metadata.encoder_pe_rows, 6002);
        assert_eq!(metadata.decoder_pe_rows, 1026);
    }

    #[test]
    fn rejects_metadata_inconsistencies() {
        let cases: [(&str, &str, &str); 6] = [
            (S2T_HEAD_DIM_KEY, "32", "head geometry"),
            (S2T_D_MODEL_KEY, "0", "greater than 0"),
            (S2T_FEATURE_DIM_KEY, "40", "audio frontend"),
            (S2T_ENCODER_PE_ROWS_KEY, "6001", "sinusoidal"),
            (S2T_MAX_GENERATED_TOKENS_KEY, "1024", "max_generated"),
            (S2T_BOS_TOKEN_ID_KEY, "10000", "outside vocab"),
        ];
        for (key, value, expected_fragment) in cases {
            let mut metadata = metadata_map();
            metadata.insert(key.to_string(), value.to_string());
            let error = parse_s2t_execution_metadata(&metadata)
                .expect_err("inconsistent metadata must fail closed");
            assert!(
                error.to_string().contains(expected_fragment),
                "{key}={value}: expected '{expected_fragment}' in '{error}'"
            );
        }
    }

    #[test]
    fn accepts_runtime_ready_fixture_and_rejects_tensor_failures() {
        let spec = TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-fixture");
        let (_path, preflight) = preflight_from_spec(&spec);
        validate_runtime_pack_contract(&preflight).expect("runtime-ready fixture must validate");

        let missing = spec.clone().without_tensor("enc.blk.0.self_attn.q.weight");
        let (_path, preflight) = preflight_from_spec(&missing);
        let error = validate_runtime_pack_contract(&preflight).expect_err("missing tensor");
        assert!(error.contains("enc.blk.0.self_attn.q.weight"), "{error}");

        let bad_shape = spec
            .clone()
            .with_tensor_shape("enc.blk.0.self_attn.q.weight", [8_u64, 4_u64]);
        let (_path, preflight) = preflight_from_spec(&bad_shape);
        let error = validate_runtime_pack_contract(&preflight).expect_err("shape mismatch");
        assert!(error.contains("enc.blk.0.self_attn.q.weight"), "{error}");
    }

    #[test]
    fn dtype_contract_accepts_f16_and_q8_weights_and_rejects_wrong_types() {
        let base = TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-dtype-fixture");
        let metadata = parse_s2t_execution_metadata(&base.metadata).expect("metadata");

        // Positive: production fixture is F16 weights / F32 norms, biases, tables.
        let (_path, preflight) = preflight_from_spec(&base);
        validate_runtime_pack_contract(&preflight).expect("F16 fixture accepted");

        // Positive: Q8_0 is allowed for 2-D linear and token-embedding weights
        // when their ne0 is block-aligned (fixture here uses d_model=32).
        let (_q8_dir, preflight) = q8_fixture_preflight();
        validate_runtime_pack_contract(&preflight).expect("Q8_0 fixture accepted");
        let q8_metadata = parse_s2t_execution_metadata(preflight.metadata()).expect("q8 metadata");
        let q8_index = preflight.tensor_index();
        assert_eq!(
            q8_index
                .get("enc.blk.0.self_attn.q.weight")
                .map(|tensor| tensor.ggml_type),
            Some(GGML_TYPE_Q8_0)
        );
        assert_eq!(
            q8_index
                .get("dec.tok_emb.weight")
                .map(|tensor| tensor.ggml_type),
            Some(GGML_TYPE_Q8_0)
        );
        assert!(validate_s2t_runtime_tensors_with_index(q8_index, &q8_metadata).is_ok());

        for (name, wrong_type) in [
            ("enc.subsample.conv.0.weight", GGML_TYPE_F32),
            ("enc.blk.0.self_attn.q.weight", GGML_TYPE_F32),
            ("dec.tok_emb.weight", GGML_TYPE_F32),
            ("enc.pos_enc.pe", GGML_TYPE_F16),
            ("dec.pos_enc.pe", GGML_TYPE_F16),
            ("enc.blk.0.self_attn.norm.weight", GGML_TYPE_F16),
            ("enc.out_norm.bias", GGML_TYPE_F16),
        ] {
            let spec = base.clone().with_tensor_type(name, wrong_type);
            let (_path, preflight) = preflight_from_spec(&spec);
            let error =
                validate_s2t_runtime_tensors_with_index(preflight.tensor_index(), &metadata)
                    .expect_err("wrong dtype must fail closed");
            let matched = match &error {
                S2tRuntimeContractError::InvalidTensorType {
                    name: error_name,
                    ggml_type,
                    ..
                } => error_name == name && *ggml_type == wrong_type,
                _ => false,
            };
            assert!(matched, "unexpected error for {name}: {error}");
            let error = validate_runtime_pack_contract(&preflight).expect_err("pack reject");
            assert!(error.contains(name), "{error}");
        }

        // Every emitted runtime tensor must have an explicit dtype rule, and
        // unknown names fail closed.
        for (name, dims) in s2t_runtime_tensors(&metadata) {
            let rule = s2t_tensor_dtype_rule(&name)
                .unwrap_or_else(|| panic!("runtime tensor '{name}' lacks a dtype rule"));
            let allowed = match rule {
                S2tTensorDtypeRule::ConvKernelF16 => {
                    s2t_tensor_type_allowed(&name, &dims, GGML_TYPE_F16)
                        && !s2t_tensor_type_allowed(&name, &dims, GGML_TYPE_F32)
                        && !s2t_tensor_type_allowed(&name, &dims, GGML_TYPE_Q8_0)
                }
                S2tTensorDtypeRule::LinearF16OrQ8 => {
                    s2t_tensor_type_allowed(&name, &dims, GGML_TYPE_F16)
                        && s2t_tensor_type_allowed(&name, &dims, GGML_TYPE_Q8_0)
                        && !s2t_tensor_type_allowed(&name, &dims, GGML_TYPE_F32)
                }
                S2tTensorDtypeRule::PositionTableF32 | S2tTensorDtypeRule::VectorF32 => {
                    s2t_tensor_type_allowed(&name, &dims, GGML_TYPE_F32)
                        && !s2t_tensor_type_allowed(&name, &dims, GGML_TYPE_F16)
                        && !s2t_tensor_type_allowed(&name, &dims, GGML_TYPE_Q8_0)
                }
            };
            assert!(allowed, "dtype rule mismatch for {name} {dims:?}");
        }
        assert!(!s2t_tensor_type_allowed(
            "dec.out_proj.weight",
            &[8, 8],
            GGML_TYPE_F16
        ));
        assert!(!s2t_tensor_type_allowed(
            "enc.blk.00.self_attn.q.weight",
            &[8, 8],
            GGML_TYPE_F16
        ));
    }

    #[test]
    fn rejects_malicious_metadata_and_declared_tensor_count_without_panic() {
        // Huge declared layer count: must fail cheaply before enumerating.
        let huge_layers = TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-malicious-layers")
            .with_metadata(S2T_ENCODER_N_LAYERS_KEY, "1000000000");
        let (huge_path, preflight) = preflight_from_spec(&huge_layers);
        let typed = parse_s2t_execution_metadata(preflight.metadata())
            .expect_err("huge layer count must fail metadata contract");
        assert!(matches!(typed, S2tRuntimeContractError::Metadata(_)));
        let error = validate_runtime_pack_contract(&preflight).expect_err("huge layers");
        assert!(error.contains("safe structural bound"), "{error}");
        let verified = crate::models::pack_verifier::PackVerifier
            .verify_candidate(crate::models::pack_verifier::PackCandidate::new(&huge_path));
        assert!(matches!(
            verified,
            Err(crate::models::pack_verifier::PackVerificationError::RuntimeContract { .. })
        ));

        // Huge positions that would overflow `+ 2`: rejected without panic.
        let overflow_positions =
            TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-malicious-positions")
                .with_metadata(S2T_MAX_SOURCE_POSITIONS_KEY, usize::MAX.to_string());
        let (_overflow_path, preflight) = preflight_from_spec(&overflow_positions);
        let error = parse_s2t_execution_metadata(preflight.metadata())
            .expect_err("overflowing positions must fail closed");
        assert!(matches!(error, S2tRuntimeContractError::Metadata(_)));
        let error = validate_runtime_pack_contract(&preflight).expect_err("overflow positions");
        assert!(error.contains("safe structural bound"), "{error}");

        // Metadata is internally valid but declares 2 encoder layers while the
        // actual index only contains 1-layer tensors: cheap count check fires
        // before enumerating names.
        let too_many_layers =
            TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-declared-layer-mismatch")
                .with_metadata(S2T_ENCODER_N_LAYERS_KEY, "2");
        let (_count_path, preflight) = preflight_from_spec(&too_many_layers);
        let metadata = parse_s2t_execution_metadata(preflight.metadata())
            .expect("2 layers is structurally valid");
        let error = validate_s2t_runtime_tensors_with_index(preflight.tensor_index(), &metadata)
            .expect_err("declared tensor count must fail cheaply");
        assert!(
            matches!(error, S2tRuntimeContractError::Tensors(ref reason) if reason.contains("requires at least 69 tensors")),
            "unexpected error: {error}"
        );
        let error = validate_runtime_pack_contract(&preflight).expect_err("declared layer count");
        assert!(error.contains("requires at least 69 tensors"), "{error}");
    }

    #[test]
    fn rejects_pad_token_id_exhausting_decoder_position_capacity() {
        let base = TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-pad-fixture");
        let (_baseline_path, baseline_preflight) = preflight_from_spec(&base);
        validate_runtime_pack_contract(&baseline_preflight)
            .expect("baseline tiny fixture pad=1/rows=18/max_generated=4 must pass");

        // Tiny fixture: vocab=32, decoder_pe_rows=18, max_generated_tokens=4.
        // pad=16 is in-vocab but gives position_start=17, leaving only 1
        // available position for prompt+generation (needs 1+4=5).
        let insufficient_positions = base.clone().with_metadata(S2T_PAD_TOKEN_ID_KEY, "16");
        let (bad_path, preflight) = preflight_from_spec(&insufficient_positions);
        let typed = parse_s2t_execution_metadata(preflight.metadata())
            .expect_err("pad near decoder_pe_rows must fail metadata contract");
        assert!(matches!(typed, S2tRuntimeContractError::Metadata(_)));
        assert!(
            typed
                .to_string()
                .contains("decoder position capacity invalid"),
            "{typed}"
        );
        let error = validate_runtime_pack_contract(&preflight).expect_err("insufficient positions");
        assert!(
            error.contains("decoder position capacity invalid"),
            "{error}"
        );
        let verified = crate::models::pack_verifier::PackVerifier
            .verify_candidate(crate::models::pack_verifier::PackCandidate::new(&bad_path));
        assert!(matches!(
            verified,
            Err(crate::models::pack_verifier::PackVerificationError::RuntimeContract { .. })
        ));

        // pad=17 gives position_start=18 >= decoder_pe_rows=18 and must reject.
        let start_at_table_end = base.with_metadata(S2T_PAD_TOKEN_ID_KEY, "17");
        let (_path, preflight) = preflight_from_spec(&start_at_table_end);
        let typed = parse_s2t_execution_metadata(preflight.metadata())
            .expect_err("position_start >= decoder_pe_rows must fail metadata contract");
        assert!(matches!(typed, S2tRuntimeContractError::Metadata(_)));
        assert!(
            typed
                .to_string()
                .contains("position_start 18 >= decoder_pe_rows 18"),
            "{typed}"
        );
        let error = validate_runtime_pack_contract(&preflight).expect_err("start at table end");
        assert!(
            error.contains("decoder position capacity invalid"),
            "{error}"
        );
    }

    #[test]
    fn rejects_wrong_tokenizer_model_and_truncated_tokens() {
        let spec = TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-fixture");
        let bad_model = spec.clone().with_metadata(TOKENIZER_GGML_MODEL_KEY, "gpt2");
        let (_path, preflight) = preflight_from_spec(&bad_model);
        let error = validate_runtime_pack_contract(&preflight).expect_err("wrong tokenizer model");
        assert!(error.contains("tokenizer.ggml.model"), "{error}");

        let short_tokens = spec.with_string_array_metadata(
            TOKENIZER_GGML_TOKENS_KEY,
            vec!["<s>".to_string(), "<pad>".to_string()],
        );
        let (_path, preflight) = preflight_from_spec(&short_tokens);
        let error = validate_runtime_pack_contract(&preflight).expect_err("short tokenizer vocab");
        assert!(error.contains("tokenizer vocab length"), "{error}");
    }
}
