//! S2T local-source -> `.oasr` pack importer.
//!
//! Source layout: HF `facebook/s2t-small-librispeech-asr` snapshot containing
//! `config.json`, `preprocessor_config.json`, optional `generation_config.json`,
//! `vocab.json`, `sentencepiece.bpe.model`, and `model.safetensors`. The
//! importer derives every runtime dimension from the source, maps all 357
//! official safetensors tensors to the runtime enumeration, synthesizes the two
//! sinusoidal position tables in exact HF layout, and writes a verified pack
//! through the production writer/verifier.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::Deserialize;

use crate::VerifiedPack;
use crate::arch::S2T_GGML_ARCHITECTURE_ID;
use crate::ggml_runtime::{GgufWriteTensor, GgufWriteTensorType, GgufWriteValue};
use crate::models::local_source_import::{
    LocalSourceImportError, SafetensorsFile, encode_mapped_tensor, f32_tensor,
    read_source_file_bytes, read_source_json_file, split_layer_index, validate_error,
    validate_output_pack_extension,
};
use crate::models::oasr_metadata::{
    OasrPackWriter, PackEnvelope, TOKENIZER_GGML_MODEL_KEY, TOKENIZER_GGML_TOKENS_KEY,
    insert_metadata, insert_metadata_string_array, insert_metadata_u32,
};
use crate::models::pack_quant::{PackQuant, QuantizedAxis, TensorQuantizationContract, TensorRole};

use super::runtime_contract::{
    GENERAL_ARCHITECTURE_KEY, S2T_BOS_TOKEN_ID_KEY, S2T_CONV_CHANNELS_KEY,
    S2T_CONV_KERNEL_SIZE_KEY, S2T_D_MODEL_KEY, S2T_DECODER_FFN_DIM_KEY, S2T_DECODER_N_HEADS_KEY,
    S2T_DECODER_N_LAYERS_KEY, S2T_DECODER_PE_ROWS_KEY, S2T_DECODER_START_TOKEN_ID_KEY,
    S2T_ENCODER_FFN_DIM_KEY, S2T_ENCODER_N_HEADS_KEY, S2T_ENCODER_N_LAYERS_KEY,
    S2T_ENCODER_PE_ROWS_KEY, S2T_EOS_TOKEN_ID_KEY, S2T_FEATURE_DIM_KEY, S2T_FFT_SIZE,
    S2T_FFT_SIZE_KEY, S2T_FRAME_LENGTH_MS, S2T_FRAME_LENGTH_MS_KEY, S2T_FRAME_SHIFT_MS,
    S2T_FRAME_SHIFT_MS_KEY, S2T_HEAD_DIM_KEY, S2T_MAX_GENERATED_TOKENS_KEY,
    S2T_MAX_SOURCE_POSITIONS_KEY, S2T_MAX_TARGET_POSITIONS_KEY, S2T_N_MELS, S2T_N_MELS_KEY,
    S2T_PAD_TOKEN_ID_KEY, S2T_SAMPLE_RATE_HZ, S2T_SAMPLE_RATE_KEY, S2T_UNK_TOKEN_ID_KEY,
    S2T_VOCAB_SIZE_KEY, S2tExecutionMetadata, TOKENIZER_GGML_MODEL_VALUE_LLAMA,
    parse_s2t_execution_metadata, s2t_runtime_tensors,
};

const SOURCE_CONFIG_JSON: &str = "config.json";
const SOURCE_PREPROCESSOR_CONFIG_JSON: &str = "preprocessor_config.json";
const SOURCE_GENERATION_CONFIG_JSON: &str = "generation_config.json";
const SOURCE_VOCAB_JSON: &str = "vocab.json";
const SOURCE_SENTENCEPIECE_MODEL: &str = "sentencepiece.bpe.model";
const SOURCE_MODEL_SAFETENSORS: &str = "model.safetensors";
const OPENASR_MODEL_ID_KEY: &str = "openasr.model.id";

const S2T_DEFAULT_MAX_GENERATED_TOKENS: usize = 200;

pub(crate) const AUDIO_ENCODER_TENSOR_NAME_PREFIXES: &[&str] = &["enc."];

pub(crate) const TENSOR_QUANTIZATION_CONTRACT: TensorQuantizationContract =
    TensorQuantizationContract::SemanticRolesV1 {
        model_architecture: S2T_GGML_ARCHITECTURE_ID,
        classify: |name| {
            TensorRole::weight_by_encoder_prefix(name, AUDIO_ENCODER_TENSOR_NAME_PREFIXES)
        },
        quantized_axis: QuantizedAxis::First,
    };

pub type S2tQuantizationMode = PackQuant;

#[derive(Debug, Clone)]
pub struct S2tImportRequest {
    pub source_root: PathBuf,
    pub output_root: PathBuf,
    pub model_id: String,
    pub quantization: S2tQuantizationMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct S2tImportResult {
    pub output_path: PathBuf,
    pub verified_pack: VerifiedPack,
    pub tensor_count: usize,
    pub vocab_size: usize,
}

#[derive(Debug, Deserialize)]
struct S2tConfigJson {
    model_type: String,
    scale_embedding: bool,
    activation_function: String,
    d_model: usize,
    encoder_layers: usize,
    decoder_layers: usize,
    encoder_attention_heads: usize,
    decoder_attention_heads: usize,
    encoder_ffn_dim: usize,
    decoder_ffn_dim: usize,
    input_feat_per_channel: usize,
    input_channels: usize,
    num_conv_layers: usize,
    conv_channels: usize,
    conv_kernel_sizes: Vec<usize>,
    vocab_size: usize,
    bos_token_id: usize,
    pad_token_id: usize,
    decoder_start_token_id: usize,
    eos_token_id: usize,
    max_source_positions: usize,
    max_target_positions: usize,
    #[serde(default)]
    max_length: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct S2tPreprocessorConfigJson {
    sampling_rate: usize,
    feature_size: usize,
    num_mel_bins: usize,
    do_ceptral_normalize: bool,
    normalize_means: bool,
    normalize_vars: bool,
    #[serde(default)]
    dither: f64,
}

#[derive(Debug, Default, Deserialize)]
struct S2tGenerationConfigJson {
    #[serde(default)]
    max_length: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct S2tSourceTensorMapping {
    target_name: String,
    target_dims: Vec<u64>,
    force_f32: bool,
}

pub fn convert_local_s2t_source_to_runtime_pack(
    request: &S2tImportRequest,
) -> Result<S2tImportResult, LocalSourceImportError> {
    validate_request(request)?;

    let config: S2tConfigJson = read_source_json_file(&request.source_root, SOURCE_CONFIG_JSON)?;
    let preprocessor: S2tPreprocessorConfigJson =
        read_source_json_file(&request.source_root, SOURCE_PREPROCESSOR_CONFIG_JSON)?;
    validate_preprocessor_config(&preprocessor)?;

    let generation_path = request.source_root.join(SOURCE_GENERATION_CONFIG_JSON);
    let generation_config: S2tGenerationConfigJson = if generation_path.exists() {
        read_source_json_file(&request.source_root, SOURCE_GENERATION_CONFIG_JSON)?
    } else {
        S2tGenerationConfigJson::default()
    };
    let max_generated_tokens = generation_config
        .max_length
        .unwrap_or(S2T_DEFAULT_MAX_GENERATED_TOKENS);
    if max_generated_tokens == 0 {
        return Err(validate_error("s2t max_generated_tokens must be positive"));
    }

    let vocab: BTreeMap<String, usize> =
        read_source_json_file(&request.source_root, SOURCE_VOCAB_JSON)?;
    let vocab_tokens = build_vocab_tokens(&vocab, config.vocab_size)?;
    validate_special_tokens(&config, &vocab, &vocab_tokens)?;

    let spm_bytes = read_source_file_bytes(&request.source_root, SOURCE_SENTENCEPIECE_MODEL)?;
    if spm_bytes.is_empty() {
        return Err(validate_error(format!(
            "s2t source '{SOURCE_SENTENCEPIECE_MODEL}' cannot be empty"
        )));
    }

    let metadata = derive_metadata(&config, vocab_tokens.len(), max_generated_tokens)?;
    let safetensors = SafetensorsFile::open(request.source_root.join(SOURCE_MODEL_SAFETENSORS))?;
    let tensors = build_s2t_runtime_tensors(&safetensors, &metadata, request.quantization)?;
    let model_id = request.model_id.trim();
    if model_id.is_empty() {
        return Err(validate_error("s2t importer requires a non-empty model_id"));
    }
    let gguf_metadata = s2t_runtime_gguf_metadata(&metadata, request, &vocab_tokens);

    let verified = OasrPackWriter::write(
        &request.output_root,
        PackEnvelope::asr(S2T_GGML_ARCHITECTURE_ID),
        gguf_metadata,
        &tensors,
    )
    .map_err(|error| {
        validate_error(format!(
            "s2t OASR writer failed for '{}': {error}",
            request.output_root.display()
        ))
    })?;

    let tensor_count = verified.preflight().tensor_index().tensors().len();
    Ok(S2tImportResult {
        output_path: request.output_root.clone(),
        verified_pack: verified,
        tensor_count,
        vocab_size: vocab_tokens.len(),
    })
}

fn validate_request(request: &S2tImportRequest) -> Result<(), LocalSourceImportError> {
    validate_output_pack_extension(&request.output_root)?;
    if request.model_id.trim().is_empty() {
        return Err(validate_error("s2t importer requires a non-empty model_id"));
    }
    match request.quantization {
        PackQuant::Fp16 | PackQuant::Q8_0 => Ok(()),
        other => Err(validate_error(format!(
            "s2t importer supports only fp16 and q8_0 quantization, got '{}'",
            other.label()
        ))),
    }
}

fn validate_preprocessor_config(
    preprocessor: &S2tPreprocessorConfigJson,
) -> Result<(), LocalSourceImportError> {
    if preprocessor.sampling_rate != S2T_SAMPLE_RATE_HZ as usize
        || preprocessor.feature_size != S2T_N_MELS
        || preprocessor.num_mel_bins != S2T_N_MELS
        || !preprocessor.do_ceptral_normalize
        || !preprocessor.normalize_means
        || !preprocessor.normalize_vars
        || preprocessor.dither != 0.0
    {
        return Err(validate_error(format!(
            "s2t preprocessor config must be 16 kHz / {S2T_N_MELS} mel / utterance CMVN (means+vars) / dither 0; got {preprocessor:?}"
        )));
    }
    Ok(())
}

fn build_vocab_tokens(
    vocab: &BTreeMap<String, usize>,
    vocab_size: usize,
) -> Result<Vec<String>, LocalSourceImportError> {
    if vocab_size == 0 {
        return Err(validate_error("s2t vocab_size must be positive"));
    }
    if vocab.len() != vocab_size {
        return Err(validate_error(format!(
            "s2t vocab.json has {} entries but config vocab_size is {vocab_size}",
            vocab.len()
        )));
    }
    let mut tokens: Vec<Option<String>> = vec![None; vocab_size];
    for (token, &id) in vocab {
        if id >= vocab_size {
            return Err(validate_error(format!(
                "s2t vocab token '{token}' has id {id} outside vocab_size {vocab_size}"
            )));
        }
        if tokens[id].replace(token.clone()).is_some() {
            return Err(validate_error(format!(
                "s2t vocab.json has duplicate id {id}"
            )));
        }
    }
    let mut out = Vec::with_capacity(vocab_size);
    for (id, token_slot) in tokens.iter_mut().enumerate() {
        let token = token_slot.take().ok_or_else(|| {
            validate_error(format!(
                "s2t vocab.json is missing token id {id} (ids must be contiguous 0..{vocab_size})"
            ))
        })?;
        out.push(token);
    }
    Ok(out)
}

fn validate_special_tokens(
    config: &S2tConfigJson,
    vocab: &BTreeMap<String, usize>,
    tokens: &[String],
) -> Result<(), LocalSourceImportError> {
    if config.bos_token_id != 0
        || config.pad_token_id != 1
        || config.decoder_start_token_id != 2
        || config.eos_token_id != 2
    {
        return Err(validate_error(format!(
            "s2t config special ids must be bos=0 pad=1 decoder_start=2 eos=2, got bos={} pad={} decoder_start={} eos={}",
            config.bos_token_id,
            config.pad_token_id,
            config.decoder_start_token_id,
            config.eos_token_id
        )));
    }
    for (token, expected_id) in [("<s>", 0_usize), ("<pad>", 1), ("</s>", 2), ("<unk>", 3)] {
        if vocab.get(token) != Some(&expected_id)
            || tokens.get(expected_id).map(String::as_str) != Some(token)
        {
            return Err(validate_error(format!(
                "s2t vocab must map '{token}' to id {expected_id}"
            )));
        }
    }
    Ok(())
}

fn derive_metadata(
    config: &S2tConfigJson,
    vocab_size: usize,
    max_generated_tokens: usize,
) -> Result<S2tExecutionMetadata, LocalSourceImportError> {
    if config.model_type != "speech_to_text" {
        return Err(validate_error(format!(
            "s2t config model_type must be 'speech_to_text', got '{}'",
            config.model_type
        )));
    }
    if !config.scale_embedding {
        return Err(validate_error("s2t config scale_embedding must be true"));
    }
    if config.activation_function != "relu" {
        return Err(validate_error(format!(
            "s2t config activation_function must be 'relu', got '{}'",
            config.activation_function
        )));
    }
    if config.input_channels != 1 || config.input_feat_per_channel != S2T_N_MELS {
        return Err(validate_error(format!(
            "s2t config input channels/features must be 1/{S2T_N_MELS}, got {}/{}",
            config.input_channels, config.input_feat_per_channel
        )));
    }
    if config.num_conv_layers != 2 || config.conv_kernel_sizes != [5, 5] {
        return Err(validate_error(format!(
            "s2t config conv must be 2 layers with kernel sizes [5,5], got {} layers {:?}",
            config.num_conv_layers, config.conv_kernel_sizes
        )));
    }
    if config.d_model == 0
        || config.encoder_layers == 0
        || config.decoder_layers == 0
        || config.encoder_attention_heads == 0
        || config.decoder_attention_heads == 0
        || config.encoder_ffn_dim == 0
        || config.decoder_ffn_dim == 0
        || config.conv_channels == 0
        || config.max_source_positions == 0
        || config.max_target_positions == 0
    {
        return Err(validate_error(
            "s2t config dimensions/layers/heads/ffn/positions must be positive",
        ));
    }
    if config.conv_channels < 2 || !config.conv_channels.is_multiple_of(2) {
        return Err(validate_error(format!(
            "s2t config conv_channels {} must be even and >= 2",
            config.conv_channels
        )));
    }
    if [
        config.d_model,
        config.encoder_layers,
        config.decoder_layers,
        config.encoder_attention_heads,
        config.decoder_attention_heads,
        config.encoder_ffn_dim,
        config.decoder_ffn_dim,
        config.conv_channels,
        config.vocab_size,
        config.max_source_positions,
        config.max_target_positions,
        max_generated_tokens,
    ]
    .into_iter()
    .any(|value| u32::try_from(value).is_err())
    {
        return Err(validate_error(
            "s2t config dimensions must fit in GGUF u32 metadata fields",
        ));
    }
    let encoder_head_dim = config
        .d_model
        .checked_div(config.encoder_attention_heads)
        .filter(|dim| dim.saturating_mul(config.encoder_attention_heads) == config.d_model)
        .ok_or_else(|| {
            validate_error(format!(
                "s2t d_model {} is not divisible by encoder_attention_heads {}",
                config.d_model, config.encoder_attention_heads
            ))
        })?;
    let decoder_head_dim = config
        .d_model
        .checked_div(config.decoder_attention_heads)
        .filter(|dim| dim.saturating_mul(config.decoder_attention_heads) == config.d_model)
        .ok_or_else(|| {
            validate_error(format!(
                "s2t d_model {} is not divisible by decoder_attention_heads {}",
                config.d_model, config.decoder_attention_heads
            ))
        })?;
    if encoder_head_dim != decoder_head_dim {
        return Err(validate_error(format!(
            "s2t encoder/decoder head dims differ ({encoder_head_dim} vs {decoder_head_dim})"
        )));
    }
    let encoder_pe_rows = config
        .max_source_positions
        .checked_add(2)
        .ok_or_else(|| validate_error("s2t encoder_pe_rows overflowed"))?;
    let decoder_pe_rows = config
        .max_target_positions
        .checked_add(2)
        .ok_or_else(|| validate_error("s2t decoder_pe_rows overflowed"))?;

    let candidate = S2tExecutionMetadata {
        encoder_n_layers: config.encoder_layers,
        decoder_n_layers: config.decoder_layers,
        d_model: config.d_model,
        encoder_n_heads: config.encoder_attention_heads,
        decoder_n_heads: config.decoder_attention_heads,
        head_dim: encoder_head_dim,
        encoder_ffn_dim: config.encoder_ffn_dim,
        decoder_ffn_dim: config.decoder_ffn_dim,
        feature_dim: S2T_N_MELS,
        conv_channels: config.conv_channels,
        conv_kernel_size: 5,
        vocab_size,
        bos_token_id: 0,
        pad_token_id: 1,
        decoder_start_token_id: 2,
        eos_token_id: 2,
        unk_token_id: 3,
        max_source_positions: config.max_source_positions,
        max_target_positions: config.max_target_positions,
        max_generated_tokens,
        encoder_pe_rows,
        decoder_pe_rows,
        sample_rate_hz: S2T_SAMPLE_RATE_HZ,
        n_mels: S2T_N_MELS,
        frame_length_ms: S2T_FRAME_LENGTH_MS,
        frame_shift_ms: S2T_FRAME_SHIFT_MS,
        fft_size: S2T_FFT_SIZE,
    };
    // Run the exact runtime metadata parser over the derived values so the
    // importer cannot emit a pack that admission would reject.
    let scalar_metadata = BTreeMap::from([
        (
            GENERAL_ARCHITECTURE_KEY.to_string(),
            S2T_GGML_ARCHITECTURE_ID.to_string(),
        ),
        (
            S2T_ENCODER_N_LAYERS_KEY.to_string(),
            candidate.encoder_n_layers.to_string(),
        ),
        (
            S2T_DECODER_N_LAYERS_KEY.to_string(),
            candidate.decoder_n_layers.to_string(),
        ),
        (S2T_D_MODEL_KEY.to_string(), candidate.d_model.to_string()),
        (
            S2T_ENCODER_N_HEADS_KEY.to_string(),
            candidate.encoder_n_heads.to_string(),
        ),
        (
            S2T_DECODER_N_HEADS_KEY.to_string(),
            candidate.decoder_n_heads.to_string(),
        ),
        (S2T_HEAD_DIM_KEY.to_string(), candidate.head_dim.to_string()),
        (
            S2T_ENCODER_FFN_DIM_KEY.to_string(),
            candidate.encoder_ffn_dim.to_string(),
        ),
        (
            S2T_DECODER_FFN_DIM_KEY.to_string(),
            candidate.decoder_ffn_dim.to_string(),
        ),
        (
            S2T_FEATURE_DIM_KEY.to_string(),
            candidate.feature_dim.to_string(),
        ),
        (
            S2T_CONV_CHANNELS_KEY.to_string(),
            candidate.conv_channels.to_string(),
        ),
        (
            S2T_CONV_KERNEL_SIZE_KEY.to_string(),
            candidate.conv_kernel_size.to_string(),
        ),
        (
            S2T_VOCAB_SIZE_KEY.to_string(),
            candidate.vocab_size.to_string(),
        ),
        (
            S2T_BOS_TOKEN_ID_KEY.to_string(),
            candidate.bos_token_id.to_string(),
        ),
        (
            S2T_PAD_TOKEN_ID_KEY.to_string(),
            candidate.pad_token_id.to_string(),
        ),
        (
            S2T_DECODER_START_TOKEN_ID_KEY.to_string(),
            candidate.decoder_start_token_id.to_string(),
        ),
        (
            S2T_EOS_TOKEN_ID_KEY.to_string(),
            candidate.eos_token_id.to_string(),
        ),
        (
            S2T_UNK_TOKEN_ID_KEY.to_string(),
            candidate.unk_token_id.to_string(),
        ),
        (
            S2T_MAX_SOURCE_POSITIONS_KEY.to_string(),
            candidate.max_source_positions.to_string(),
        ),
        (
            S2T_MAX_TARGET_POSITIONS_KEY.to_string(),
            candidate.max_target_positions.to_string(),
        ),
        (
            S2T_MAX_GENERATED_TOKENS_KEY.to_string(),
            candidate.max_generated_tokens.to_string(),
        ),
        (
            S2T_ENCODER_PE_ROWS_KEY.to_string(),
            candidate.encoder_pe_rows.to_string(),
        ),
        (
            S2T_DECODER_PE_ROWS_KEY.to_string(),
            candidate.decoder_pe_rows.to_string(),
        ),
        (
            S2T_SAMPLE_RATE_KEY.to_string(),
            candidate.sample_rate_hz.to_string(),
        ),
        (S2T_N_MELS_KEY.to_string(), candidate.n_mels.to_string()),
        (
            S2T_FRAME_LENGTH_MS_KEY.to_string(),
            candidate.frame_length_ms.to_string(),
        ),
        (
            S2T_FRAME_SHIFT_MS_KEY.to_string(),
            candidate.frame_shift_ms.to_string(),
        ),
        (S2T_FFT_SIZE_KEY.to_string(), candidate.fft_size.to_string()),
    ]);
    parse_s2t_execution_metadata(&scalar_metadata).map_err(|error| {
        validate_error(format!(
            "s2t derived metadata violates runtime contract: {error}"
        ))
    })?;
    Ok(candidate)
}

fn build_s2t_runtime_tensors(
    safetensors: &SafetensorsFile,
    metadata: &S2tExecutionMetadata,
    quantization: S2tQuantizationMode,
) -> Result<Vec<GgufWriteTensor>, LocalSourceImportError> {
    let expected: BTreeMap<String, Vec<u64>> = s2t_runtime_tensors(metadata).into_iter().collect();
    let expected_from_source: BTreeSet<String> = expected
        .keys()
        .filter(|name| name.as_str() != "enc.pos_enc.pe" && name.as_str() != "dec.pos_enc.pe")
        .cloned()
        .collect();
    let mut seen_targets = BTreeSet::new();
    let mut out = Vec::with_capacity(expected.len());

    for tensor in &safetensors.header().tensors {
        let mapping = map_s2t_source_tensor(&tensor.name, &tensor.shape, metadata, &expected)?;
        if !seen_targets.insert(mapping.target_name.clone()) {
            return Err(validate_error(format!(
                "s2t source maps two tensors to runtime tensor '{}'",
                mapping.target_name
            )));
        }
        let data = safetensors.tensor_data(tensor)?;
        let quantized = s2t_quantized_write_type(
            &mapping.target_name,
            &mapping.target_dims,
            mapping.force_f32,
            quantization,
        )?;
        out.push(encode_mapped_tensor(
            "s2t",
            tensor,
            data,
            mapping.target_name.clone(),
            mapping.target_dims,
            quantized,
            mapping.force_f32,
        )?);
    }

    let missing: Vec<String> = expected_from_source
        .iter()
        .filter(|name| !seen_targets.contains(*name))
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(validate_error(format!(
            "s2t source is missing required tensors: {}",
            missing.join(", ")
        )));
    }

    let d_model = metadata.d_model as u64;
    let enc_pos = build_s2t_sinusoidal_position_table(metadata.d_model, metadata.encoder_pe_rows);
    out.push(f32_tensor(
        "enc.pos_enc.pe",
        vec![d_model, metadata.encoder_pe_rows as u64],
        &enc_pos,
    ));
    let dec_pos = build_s2t_sinusoidal_position_table(metadata.d_model, metadata.decoder_pe_rows);
    out.push(f32_tensor(
        "dec.pos_enc.pe",
        vec![d_model, metadata.decoder_pe_rows as u64],
        &dec_pos,
    ));

    if out.len() != expected.len() {
        return Err(validate_error(format!(
            "s2t import produced {} tensors but runtime contract requires {}",
            out.len(),
            expected.len()
        )));
    }
    let produced: BTreeSet<&str> = out.iter().map(|tensor| tensor.name.as_str()).collect();
    let required: BTreeSet<&str> = expected.keys().map(String::as_str).collect();
    if produced != required {
        return Err(validate_error(
            "s2t import tensor names do not match runtime contract",
        ));
    }
    Ok(out)
}

fn map_s2t_source_tensor(
    source_name: &str,
    source_shape: &[u64],
    metadata: &S2tExecutionMetadata,
    expected: &BTreeMap<String, Vec<u64>>,
) -> Result<S2tSourceTensorMapping, LocalSourceImportError> {
    let (target_name, reverse_dims) = s2t_target_name_for_source(source_name, metadata)?;
    let target_dims = expected.get(&target_name).cloned().ok_or_else(|| {
        validate_error(format!(
            "s2t source tensor '{source_name}' maps to '{target_name}', which is not in the runtime contract"
        ))
    })?;
    let expected_source_shape: Vec<u64> = if reverse_dims {
        target_dims.iter().rev().copied().collect()
    } else {
        target_dims.clone()
    };
    if source_shape != expected_source_shape.as_slice() {
        return Err(validate_error(format!(
            "s2t source tensor '{source_name}' shape {source_shape:?} != expected {expected_source_shape:?} for runtime tensor '{target_name}'"
        )));
    }
    let is_conv_kernel =
        target_name.starts_with("enc.subsample.conv.") && target_name.ends_with(".weight");
    let is_2d_linear =
        target_dims.len() == 2 && target_name.ends_with(".weight") && !is_conv_kernel;
    let force_f32 = !is_conv_kernel && !is_2d_linear;
    Ok(S2tSourceTensorMapping {
        target_name,
        target_dims,
        force_f32,
    })
}

fn s2t_target_name_for_source(
    source_name: &str,
    metadata: &S2tExecutionMetadata,
) -> Result<(String, bool), LocalSourceImportError> {
    let fixed = match source_name {
        "model.encoder.conv.conv_layers.0.weight" => Some(("enc.subsample.conv.0.weight", true)),
        "model.encoder.conv.conv_layers.0.bias" => Some(("enc.subsample.conv.0.bias", false)),
        "model.encoder.conv.conv_layers.1.weight" => Some(("enc.subsample.conv.1.weight", true)),
        "model.encoder.conv.conv_layers.1.bias" => Some(("enc.subsample.conv.1.bias", false)),
        "model.encoder.layer_norm.weight" => Some(("enc.out_norm.weight", false)),
        "model.encoder.layer_norm.bias" => Some(("enc.out_norm.bias", false)),
        "model.decoder.embed_tokens.weight" => Some(("dec.tok_emb.weight", true)),
        "model.decoder.layer_norm.weight" => Some(("dec.out_norm.weight", false)),
        "model.decoder.layer_norm.bias" => Some(("dec.out_norm.bias", false)),
        _ => None,
    };
    if let Some((target, reverse)) = fixed {
        return Ok((target.to_string(), reverse));
    }

    if let Some(rest) = source_name.strip_prefix("model.encoder.layers.") {
        let (layer, tail) = split_layer_index(rest)?;
        if layer >= metadata.encoder_n_layers {
            return Err(validate_error(format!(
                "s2t source tensor '{source_name}' references encoder layer {layer} outside n_layers {}",
                metadata.encoder_n_layers
            )));
        }
        let prefix = format!("enc.blk.{layer}");
        let (suffix, reverse) = match tail {
            "self_attn.q_proj.weight" => ("self_attn.q.weight", true),
            "self_attn.q_proj.bias" => ("self_attn.q.bias", false),
            "self_attn.k_proj.weight" => ("self_attn.k.weight", true),
            "self_attn.k_proj.bias" => ("self_attn.k.bias", false),
            "self_attn.v_proj.weight" => ("self_attn.v.weight", true),
            "self_attn.v_proj.bias" => ("self_attn.v.bias", false),
            "self_attn.out_proj.weight" => ("self_attn.out.weight", true),
            "self_attn.out_proj.bias" => ("self_attn.out.bias", false),
            "self_attn_layer_norm.weight" => ("self_attn.norm.weight", false),
            "self_attn_layer_norm.bias" => ("self_attn.norm.bias", false),
            "fc1.weight" => ("ffn.up.weight", true),
            "fc1.bias" => ("ffn.up.bias", false),
            "fc2.weight" => ("ffn.down.weight", true),
            "fc2.bias" => ("ffn.down.bias", false),
            "final_layer_norm.weight" => ("ffn.norm.weight", false),
            "final_layer_norm.bias" => ("ffn.norm.bias", false),
            _ => {
                return Err(validate_error(format!(
                    "s2t source has unrecognized encoder tensor '{source_name}'"
                )));
            }
        };
        return Ok((format!("{prefix}.{suffix}"), reverse));
    }

    if let Some(rest) = source_name.strip_prefix("model.decoder.layers.") {
        let (layer, tail) = split_layer_index(rest)?;
        if layer >= metadata.decoder_n_layers {
            return Err(validate_error(format!(
                "s2t source tensor '{source_name}' references decoder layer {layer} outside n_layers {}",
                metadata.decoder_n_layers
            )));
        }
        let prefix = format!("dec.blk.{layer}");
        let (suffix, reverse) = match tail {
            "self_attn.q_proj.weight" => ("self_attn.q.weight", true),
            "self_attn.q_proj.bias" => ("self_attn.q.bias", false),
            "self_attn.k_proj.weight" => ("self_attn.k.weight", true),
            "self_attn.k_proj.bias" => ("self_attn.k.bias", false),
            "self_attn.v_proj.weight" => ("self_attn.v.weight", true),
            "self_attn.v_proj.bias" => ("self_attn.v.bias", false),
            "self_attn.out_proj.weight" => ("self_attn.out.weight", true),
            "self_attn.out_proj.bias" => ("self_attn.out.bias", false),
            "self_attn_layer_norm.weight" => ("self_attn.norm.weight", false),
            "self_attn_layer_norm.bias" => ("self_attn.norm.bias", false),
            "encoder_attn.q_proj.weight" => ("cross_attn.q.weight", true),
            "encoder_attn.q_proj.bias" => ("cross_attn.q.bias", false),
            "encoder_attn.k_proj.weight" => ("cross_attn.k.weight", true),
            "encoder_attn.k_proj.bias" => ("cross_attn.k.bias", false),
            "encoder_attn.v_proj.weight" => ("cross_attn.v.weight", true),
            "encoder_attn.v_proj.bias" => ("cross_attn.v.bias", false),
            "encoder_attn.out_proj.weight" => ("cross_attn.out.weight", true),
            "encoder_attn.out_proj.bias" => ("cross_attn.out.bias", false),
            "encoder_attn_layer_norm.weight" => ("cross_attn.norm.weight", false),
            "encoder_attn_layer_norm.bias" => ("cross_attn.norm.bias", false),
            "fc1.weight" => ("ffn.up.weight", true),
            "fc1.bias" => ("ffn.up.bias", false),
            "fc2.weight" => ("ffn.down.weight", true),
            "fc2.bias" => ("ffn.down.bias", false),
            "final_layer_norm.weight" => ("ffn.norm.weight", false),
            "final_layer_norm.bias" => ("ffn.norm.bias", false),
            _ => {
                return Err(validate_error(format!(
                    "s2t source has unrecognized decoder tensor '{source_name}'"
                )));
            }
        };
        return Ok((format!("{prefix}.{suffix}"), reverse));
    }

    Err(validate_error(format!(
        "s2t source has unrecognized tensor '{source_name}'"
    )))
}

fn s2t_quantized_write_type(
    target_name: &str,
    target_dims: &[u64],
    force_f32: bool,
    quantization: S2tQuantizationMode,
) -> Result<Option<GgufWriteTensorType>, LocalSourceImportError> {
    if force_f32 || quantization == PackQuant::Fp16 {
        return Ok(None);
    }
    if quantization == PackQuant::Q8_0 {
        let is_2d_linear = target_dims.len() == 2 && target_name.ends_with(".weight");
        if !is_2d_linear {
            // Conv kernels stay F16; 1-D vectors were already forced to F32.
            return Ok(None);
        }
        let ne0 = target_dims[0];
        if !ne0.is_multiple_of(32) {
            return Err(validate_error(format!(
                "s2t q8_0 tensor '{target_name}' has ne0 {ne0}, which is not a multiple of 32"
            )));
        }
        let type_ =
            TENSOR_QUANTIZATION_CONTRACT.target_write_type(target_name, target_dims, quantization);
        return type_.map(Some).ok_or_else(|| {
            validate_error(format!(
                "s2t quantization contract did not resolve a write type for '{target_name}'"
            ))
        });
    }
    Err(validate_error(format!(
        "s2t importer supports only fp16 and q8_0 quantization, got '{}'",
        quantization.label()
    )))
}

/// Build the exact HF `Speech2TextSinusoidalPositionalEmbedding::get_embedding`
/// table in row-major `[rows][d_model]` memory order (the pack stores it with
/// dims `[d_model, rows]` over the identical flat bytes). Row 1 (padding) is
/// zeroed.
pub(crate) fn build_s2t_sinusoidal_position_table(embedding_dim: usize, rows: usize) -> Vec<f32> {
    let mut table = vec![0.0_f32; rows.saturating_mul(embedding_dim)];
    if embedding_dim == 0 || rows == 0 {
        return table;
    }
    let half = embedding_dim / 2;
    let denominator = half.saturating_sub(1).max(1) as f32;
    let log_timescale = (10_000.0_f64.ln() / f64::from(denominator)) as f32;
    let mut inverse = vec![0.0_f32; half];
    for (index, value) in inverse.iter_mut().enumerate() {
        *value = (-(index as f32) * log_timescale).exp();
    }
    for pos in 0..rows {
        if pos == 1 {
            continue;
        }
        let row = &mut table[pos * embedding_dim..(pos + 1) * embedding_dim];
        let pos_f32 = pos as f32;
        for index in 0..half {
            let phase = pos_f32 * inverse[index];
            row[index] = phase.sin();
            row[half + index] = phase.cos();
        }
        // Odd embedding dims leave the final column zero, matching HF.
    }
    table
}

fn s2t_runtime_gguf_metadata(
    metadata: &S2tExecutionMetadata,
    request: &S2tImportRequest,
    vocab_tokens: &[String],
) -> BTreeMap<String, GgufWriteValue> {
    let mut out = BTreeMap::new();
    insert_metadata(&mut out, OPENASR_MODEL_ID_KEY, request.model_id.trim());

    fn u32_value(value: usize, key: &str) -> u32 {
        u32::try_from(value)
            .unwrap_or_else(|_| panic!("s2t metadata value for {key} overflows u32"))
    }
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
        (S2T_BOS_TOKEN_ID_KEY, metadata.bos_token_id as usize),
        (S2T_PAD_TOKEN_ID_KEY, metadata.pad_token_id as usize),
        (
            S2T_DECODER_START_TOKEN_ID_KEY,
            metadata.decoder_start_token_id as usize,
        ),
        (S2T_EOS_TOKEN_ID_KEY, metadata.eos_token_id as usize),
        (S2T_UNK_TOKEN_ID_KEY, metadata.unk_token_id as usize),
        (S2T_MAX_SOURCE_POSITIONS_KEY, metadata.max_source_positions),
        (S2T_MAX_TARGET_POSITIONS_KEY, metadata.max_target_positions),
        (S2T_MAX_GENERATED_TOKENS_KEY, metadata.max_generated_tokens),
        (S2T_ENCODER_PE_ROWS_KEY, metadata.encoder_pe_rows),
        (S2T_DECODER_PE_ROWS_KEY, metadata.decoder_pe_rows),
        (S2T_SAMPLE_RATE_KEY, metadata.sample_rate_hz as usize),
        (S2T_N_MELS_KEY, metadata.n_mels),
        (S2T_FRAME_LENGTH_MS_KEY, metadata.frame_length_ms as usize),
        (S2T_FRAME_SHIFT_MS_KEY, metadata.frame_shift_ms as usize),
        (S2T_FFT_SIZE_KEY, metadata.fft_size),
    ] {
        insert_metadata_u32(&mut out, key, u32_value(value, key));
    }
    insert_metadata(
        &mut out,
        TOKENIZER_GGML_MODEL_KEY,
        TOKENIZER_GGML_MODEL_VALUE_LLAMA,
    );
    insert_metadata_string_array(&mut out, TOKENIZER_GGML_TOKENS_KEY, vocab_tokens);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GgufTensorDataReader};
    use std::fs;
    use std::path::{Path, PathBuf};

    fn tiny_metadata() -> S2tExecutionMetadata {
        S2tExecutionMetadata {
            encoder_n_layers: 1,
            decoder_n_layers: 1,
            d_model: 32,
            encoder_n_heads: 4,
            decoder_n_heads: 4,
            head_dim: 8,
            encoder_ffn_dim: 64,
            decoder_ffn_dim: 64,
            feature_dim: 80,
            conv_channels: 16,
            conv_kernel_size: 5,
            vocab_size: 32,
            bos_token_id: 0,
            pad_token_id: 1,
            decoder_start_token_id: 2,
            eos_token_id: 2,
            unk_token_id: 3,
            max_source_positions: 8,
            max_target_positions: 16,
            max_generated_tokens: 4,
            encoder_pe_rows: 10,
            decoder_pe_rows: 18,
            sample_rate_hz: 16_000,
            n_mels: 80,
            frame_length_ms: 25,
            frame_shift_ms: 10,
            fft_size: 512,
        }
    }

    fn official_metadata() -> S2tExecutionMetadata {
        S2tExecutionMetadata {
            encoder_n_layers: 12,
            decoder_n_layers: 6,
            d_model: 256,
            encoder_n_heads: 4,
            decoder_n_heads: 4,
            head_dim: 64,
            encoder_ffn_dim: 2048,
            decoder_ffn_dim: 2048,
            feature_dim: 80,
            conv_channels: 1024,
            conv_kernel_size: 5,
            vocab_size: 10_000,
            bos_token_id: 0,
            pad_token_id: 1,
            decoder_start_token_id: 2,
            eos_token_id: 2,
            unk_token_id: 3,
            max_source_positions: 6000,
            max_target_positions: 1024,
            max_generated_tokens: 200,
            encoder_pe_rows: 6002,
            decoder_pe_rows: 1026,
            sample_rate_hz: 16_000,
            n_mels: 80,
            frame_length_ms: 25,
            frame_shift_ms: 10,
            fft_size: 512,
        }
    }

    #[test]
    fn maps_official_source_tensors_to_runtime_names_and_dims() {
        let metadata = official_metadata();
        let expected: BTreeMap<String, Vec<u64>> =
            s2t_runtime_tensors(&metadata).into_iter().collect();
        let cases: [(&str, Vec<u64>, &str, Vec<u64>, bool); 8] = [
            (
                "model.encoder.conv.conv_layers.0.weight",
                vec![1024, 80, 5],
                "enc.subsample.conv.0.weight",
                vec![5, 80, 1024],
                false,
            ),
            (
                "model.encoder.conv.conv_layers.0.bias",
                vec![1024],
                "enc.subsample.conv.0.bias",
                vec![1024],
                true,
            ),
            (
                "model.encoder.layers.11.self_attn.q_proj.weight",
                vec![256, 256],
                "enc.blk.11.self_attn.q.weight",
                vec![256, 256],
                false,
            ),
            (
                "model.encoder.layers.11.fc1.weight",
                vec![2048, 256],
                "enc.blk.11.ffn.up.weight",
                vec![256, 2048],
                false,
            ),
            (
                "model.encoder.layer_norm.weight",
                vec![256],
                "enc.out_norm.weight",
                vec![256],
                true,
            ),
            (
                "model.decoder.embed_tokens.weight",
                vec![10_000, 256],
                "dec.tok_emb.weight",
                vec![256, 10_000],
                false,
            ),
            (
                "model.decoder.layers.5.encoder_attn.k_proj.weight",
                vec![256, 256],
                "dec.blk.5.cross_attn.k.weight",
                vec![256, 256],
                false,
            ),
            (
                "model.decoder.layers.5.fc2.bias",
                vec![256],
                "dec.blk.5.ffn.down.bias",
                vec![256],
                true,
            ),
        ];
        for (source, source_shape, want_name, want_dims, want_force_f32) in cases {
            let mapping =
                map_s2t_source_tensor(source, &source_shape, &metadata, &expected).expect(source);
            assert_eq!(mapping.target_name, want_name);
            assert_eq!(mapping.target_dims, want_dims);
            assert_eq!(mapping.force_f32, want_force_f32);
        }
        assert!(
            map_s2t_source_tensor("model.lm_head.weight", &[256, 10_000], &metadata, &expected)
                .is_err()
        );
        assert!(
            map_s2t_source_tensor(
                "model.encoder.layers.12.self_attn.q_proj.weight",
                &[256, 256],
                &metadata,
                &expected
            )
            .is_err()
        );
        assert!(
            map_s2t_source_tensor(
                "model.encoder.layers.0.self_attn.q_proj.weight",
                &[128, 512],
                &metadata,
                &expected
            )
            .is_err()
        );
    }

    #[test]
    fn quant_policy_follows_fp16_and_q8_contract() {
        let metadata = tiny_metadata();
        let q_dims = vec![32_u64, 32_u64];
        let conv_dims = vec![5_u64, 80, 16];
        let bias_dims = vec![32_u64];
        assert_eq!(
            s2t_quantized_write_type(
                "enc.blk.0.self_attn.q.weight",
                &q_dims,
                false,
                PackQuant::Fp16
            )
            .expect("fp16"),
            None
        );
        assert_eq!(
            s2t_quantized_write_type(
                "enc.blk.0.self_attn.q.weight",
                &q_dims,
                false,
                PackQuant::Q8_0
            )
            .expect("q8"),
            Some(GgufWriteTensorType::Q8_0)
        );
        assert_eq!(
            s2t_quantized_write_type("dec.tok_emb.weight", &q_dims, false, PackQuant::Q8_0)
                .expect("q8 tok_emb"),
            Some(GgufWriteTensorType::Q8_0)
        );
        assert_eq!(
            s2t_quantized_write_type(
                "enc.subsample.conv.0.weight",
                &conv_dims,
                false,
                PackQuant::Q8_0
            )
            .expect("conv remains f16"),
            None
        );
        assert_eq!(
            s2t_quantized_write_type("enc.out_norm.weight", &bias_dims, true, PackQuant::Q8_0)
                .expect("norm f32"),
            None
        );
        assert!(
            s2t_quantized_write_type(
                "enc.blk.0.self_attn.q.weight",
                &[8_u64, 8_u64],
                false,
                PackQuant::Q8_0
            )
            .is_err()
        );
        assert!(
            s2t_quantized_write_type(
                "enc.blk.0.self_attn.q.weight",
                &q_dims,
                false,
                PackQuant::Q4_K
            )
            .is_err()
        );
        let _ = metadata;
    }

    #[test]
    fn sinusoidal_position_table_matches_hf_formula_and_zeroes_padding_row() {
        let d_model = 32;
        let rows = 10;
        let table = build_s2t_sinusoidal_position_table(d_model, rows);
        assert_eq!(table.len(), rows * d_model);
        let half = d_model / 2;
        // Row 0: sin(0)=0, cos(0)=1.
        for index in 0..half {
            assert_eq!(table[index], 0.0);
            assert_eq!(table[half + index], 1.0);
        }
        // Row 1 (padding_idx) is zero.
        assert!(
            table[d_model..2 * d_model]
                .iter()
                .all(|value| *value == 0.0)
        );
        // Row 2 matches the formula for several indices.
        for index in [0_usize, 1, 7, half - 1] {
            let inverse = (-(index as f64) * 10_000.0_f64.ln() / (half - 1) as f64).exp();
            let phase = 2.0 * inverse;
            let expected_sin = phase.sin() as f32;
            let expected_cos = phase.cos() as f32;
            assert!((table[2 * d_model + index] - expected_sin).abs() < 1e-5);
            assert!((table[2 * d_model + half + index] - expected_cos).abs() < 1e-5);
        }
        // Odd embedding dims leave the last column zero.
        let odd = build_s2t_sinusoidal_position_table(5, 3);
        for row in 0..3 {
            assert_eq!(odd[row * 5 + 4], 0.0);
        }
    }

    fn tiny_config_json() -> String {
        serde_json::json!({
            "model_type": "speech_to_text",
            "scale_embedding": true,
            "activation_function": "relu",
            "d_model": 32,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "encoder_attention_heads": 4,
            "decoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "decoder_ffn_dim": 64,
            "input_feat_per_channel": 80,
            "input_channels": 1,
            "num_conv_layers": 2,
            "conv_channels": 16,
            "conv_kernel_sizes": [5, 5],
            "vocab_size": 32,
            "bos_token_id": 0,
            "pad_token_id": 1,
            "decoder_start_token_id": 2,
            "eos_token_id": 2,
            "max_source_positions": 8,
            "max_target_positions": 16,
            "max_length": 4
        })
        .to_string()
    }

    fn tiny_preprocessor_json() -> String {
        serde_json::json!({
            "do_ceptral_normalize": true,
            "feature_size": 80,
            "normalize_means": true,
            "normalize_vars": true,
            "num_mel_bins": 80,
            "padding_side": "right",
            "padding_value": 0.0,
            "return_attention_mask": true,
            "sampling_rate": 16000
        })
        .to_string()
    }

    fn deterministic_values(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|index| (((index * 7 + seed * 13) % 19) as f32 - 9.0) * 0.01)
            .collect()
    }

    fn tiny_source_tensors(metadata: &S2tExecutionMetadata) -> Vec<(String, Vec<u64>, Vec<f32>)> {
        let d = metadata.d_model as u64;
        let ffn = metadata.encoder_ffn_dim as u64;
        let conv = metadata.conv_channels as u64;
        let feat = metadata.feature_dim as u64;
        let k = metadata.conv_kernel_size as u64;
        let vocab = metadata.vocab_size as u64;
        let mut out: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut push = |name: String, shape: Vec<u64>| {
            let count = shape.iter().map(|v| *v as usize).product::<usize>();
            let seed = out.len();
            out.push((name, shape, deterministic_values(count, seed)));
        };
        push(
            "model.encoder.conv.conv_layers.0.weight".to_string(),
            vec![conv, feat, k],
        );
        push(
            "model.encoder.conv.conv_layers.0.bias".to_string(),
            vec![conv],
        );
        push(
            "model.encoder.conv.conv_layers.1.weight".to_string(),
            vec![d * 2, conv / 2, k],
        );
        push(
            "model.encoder.conv.conv_layers.1.bias".to_string(),
            vec![d * 2],
        );
        push("model.encoder.layer_norm.weight".to_string(), vec![d]);
        push("model.encoder.layer_norm.bias".to_string(), vec![d]);
        for layer in 0..metadata.encoder_n_layers {
            let p = format!("model.encoder.layers.{layer}");
            for proj in ["q", "k", "v", "out"] {
                push(format!("{p}.self_attn.{proj}_proj.weight"), vec![d, d]);
                push(format!("{p}.self_attn.{proj}_proj.bias"), vec![d]);
            }
            push(format!("{p}.self_attn_layer_norm.weight"), vec![d]);
            push(format!("{p}.self_attn_layer_norm.bias"), vec![d]);
            push(format!("{p}.fc1.weight"), vec![ffn, d]);
            push(format!("{p}.fc1.bias"), vec![ffn]);
            push(format!("{p}.fc2.weight"), vec![d, ffn]);
            push(format!("{p}.fc2.bias"), vec![d]);
            push(format!("{p}.final_layer_norm.weight"), vec![d]);
            push(format!("{p}.final_layer_norm.bias"), vec![d]);
        }
        push(
            "model.decoder.embed_tokens.weight".to_string(),
            vec![vocab, d],
        );
        push("model.decoder.layer_norm.weight".to_string(), vec![d]);
        push("model.decoder.layer_norm.bias".to_string(), vec![d]);
        for layer in 0..metadata.decoder_n_layers {
            let p = format!("model.decoder.layers.{layer}");
            for attn in ["self_attn", "encoder_attn"] {
                for proj in ["q", "k", "v", "out"] {
                    push(format!("{p}.{attn}.{proj}_proj.weight"), vec![d, d]);
                    push(format!("{p}.{attn}.{proj}_proj.bias"), vec![d]);
                }
            }
            push(format!("{p}.self_attn_layer_norm.weight"), vec![d]);
            push(format!("{p}.self_attn_layer_norm.bias"), vec![d]);
            push(format!("{p}.encoder_attn_layer_norm.weight"), vec![d]);
            push(format!("{p}.encoder_attn_layer_norm.bias"), vec![d]);
            push(format!("{p}.fc1.weight"), vec![ffn, d]);
            push(format!("{p}.fc1.bias"), vec![ffn]);
            push(format!("{p}.fc2.weight"), vec![d, ffn]);
            push(format!("{p}.fc2.bias"), vec![d]);
            push(format!("{p}.final_layer_norm.weight"), vec![d]);
            push(format!("{p}.final_layer_norm.bias"), vec![d]);
        }
        out
    }

    fn write_safetensors(
        path: &Path,
        tensors: &[(String, Vec<u64>, Vec<f32>)],
    ) -> std::io::Result<()> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len() as u64;
            for value in values {
                data.extend_from_slice(&value.to_le_bytes());
            }
            let end = data.len() as u64;
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
            .expect("serialize safetensors header");
        let mut bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header_bytes);
        bytes.extend_from_slice(&data);
        fs::write(path, bytes)
    }

    fn write_tiny_source(root: &Path, metadata: &S2tExecutionMetadata) {
        fs::create_dir_all(root).expect("create tiny source root");
        fs::write(root.join(SOURCE_CONFIG_JSON), tiny_config_json()).expect("config");
        fs::write(
            root.join(SOURCE_PREPROCESSOR_CONFIG_JSON),
            tiny_preprocessor_json(),
        )
        .expect("preprocessor");
        fs::write(
            root.join(SOURCE_GENERATION_CONFIG_JSON),
            "{\"max_length\":4}",
        )
        .expect("generation config");
        let mut vocab = BTreeMap::new();
        vocab.insert("<s>".to_string(), 0_usize);
        vocab.insert("<pad>".to_string(), 1);
        vocab.insert("</s>".to_string(), 2);
        vocab.insert("<unk>".to_string(), 3);
        for index in 4..metadata.vocab_size {
            vocab.insert(format!("\u{2581}w{index}"), index);
        }
        fs::write(
            root.join(SOURCE_VOCAB_JSON),
            serde_json::to_vec(&vocab).expect("vocab json"),
        )
        .expect("vocab");
        fs::write(root.join(SOURCE_SENTENCEPIECE_MODEL), b"tiny-spm-fixture")
            .expect("sentencepiece");
        let tensors = tiny_source_tensors(metadata);
        write_safetensors(&root.join(SOURCE_MODEL_SAFETENSORS), &tensors).expect("safetensors");
    }

    fn tiny_request(
        root: &Path,
        out_name: &str,
        quantization: S2tQuantizationMode,
    ) -> S2tImportRequest {
        S2tImportRequest {
            source_root: root.to_path_buf(),
            output_root: root.join(out_name),
            model_id: "s2t-tiny".to_string(),
            quantization,
        }
    }

    #[test]
    fn imports_tiny_source_fp16_and_q8_through_production_verifier() {
        for quantization in [PackQuant::Fp16, PackQuant::Q8_0] {
            let dir = tempfile::tempdir().expect("tempdir");
            let root = dir.path().to_path_buf();
            let metadata = tiny_metadata();
            write_tiny_source(&root, &metadata);
            let mut request = tiny_request(&root, "tiny.oasr", quantization);
            request.quantization = quantization;
            let result = convert_local_s2t_source_to_runtime_pack(&request).expect("import");
            assert_eq!(result.vocab_size, 32);
            // 51 source tensors + 2 synthesized position tables.
            assert_eq!(result.tensor_count, 53);
            let preflight = result.verified_pack.preflight();
            crate::models::s2t::runtime_contract::validate_runtime_pack_contract(preflight)
                .expect("production validator");

            let gguf_metadata = preflight.metadata();
            for key in [
                S2T_ENCODER_N_LAYERS_KEY,
                S2T_DECODER_N_LAYERS_KEY,
                S2T_D_MODEL_KEY,
                S2T_ENCODER_N_HEADS_KEY,
                S2T_DECODER_N_HEADS_KEY,
                S2T_HEAD_DIM_KEY,
                S2T_ENCODER_FFN_DIM_KEY,
                S2T_DECODER_FFN_DIM_KEY,
                S2T_FEATURE_DIM_KEY,
                S2T_CONV_CHANNELS_KEY,
                S2T_CONV_KERNEL_SIZE_KEY,
                S2T_VOCAB_SIZE_KEY,
                S2T_BOS_TOKEN_ID_KEY,
                S2T_PAD_TOKEN_ID_KEY,
                S2T_DECODER_START_TOKEN_ID_KEY,
                S2T_EOS_TOKEN_ID_KEY,
                S2T_UNK_TOKEN_ID_KEY,
                S2T_MAX_SOURCE_POSITIONS_KEY,
                S2T_MAX_TARGET_POSITIONS_KEY,
                S2T_MAX_GENERATED_TOKENS_KEY,
                S2T_ENCODER_PE_ROWS_KEY,
                S2T_DECODER_PE_ROWS_KEY,
                S2T_SAMPLE_RATE_KEY,
                S2T_N_MELS_KEY,
                S2T_FRAME_LENGTH_MS_KEY,
                S2T_FRAME_SHIFT_MS_KEY,
                S2T_FFT_SIZE_KEY,
            ] {
                assert!(gguf_metadata.get(key).is_some(), "missing {key}");
            }
            assert_eq!(
                gguf_metadata.get_string(GENERAL_ARCHITECTURE_KEY),
                Some(S2T_GGML_ARCHITECTURE_ID)
            );
            assert_eq!(
                gguf_metadata.get_string(TOKENIZER_GGML_MODEL_KEY),
                Some(TOKENIZER_GGML_MODEL_VALUE_LLAMA)
            );
            assert_eq!(
                gguf_metadata
                    .get_string_array(TOKENIZER_GGML_TOKENS_KEY)
                    .map(|tokens| tokens.len()),
                Some(32)
            );
            let index = preflight.tensor_index();
            let type_of = |name: &str| {
                index
                    .get(name)
                    .unwrap_or_else(|| panic!("missing runtime tensor {name}"))
                    .ggml_type
            };
            assert_eq!(type_of("enc.subsample.conv.0.weight"), GGML_TYPE_F16);
            assert_eq!(type_of("enc.subsample.conv.0.bias"), GGML_TYPE_F32);
            assert_eq!(type_of("enc.pos_enc.pe"), GGML_TYPE_F32);
            assert_eq!(type_of("dec.pos_enc.pe"), GGML_TYPE_F32);
            let linear_type = if quantization == PackQuant::Q8_0 {
                GGML_TYPE_Q8_0
            } else {
                GGML_TYPE_F16
            };
            assert_eq!(type_of("enc.blk.0.self_attn.q.weight"), linear_type);
            assert_eq!(type_of("dec.blk.0.cross_attn.k.weight"), linear_type);
            assert_eq!(type_of("dec.tok_emb.weight"), linear_type);
            assert_eq!(type_of("enc.blk.0.self_attn.q.bias"), GGML_TYPE_F32);
            assert_eq!(type_of("enc.out_norm.weight"), GGML_TYPE_F32);

            let reader = GgufTensorDataReader::from_path(&request.output_root).expect("reader");
            let enc_pos = reader
                .host_tensor_f32_copy_by_name("enc.pos_enc.pe", &[32, 10])
                .expect("enc pos f32");
            assert_eq!(enc_pos, build_s2t_sinusoidal_position_table(32, 10));
        }
    }

    #[test]
    fn rejects_unknown_and_missing_source_tensors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let metadata = tiny_metadata();
        write_tiny_source(&root, &metadata);

        // Unknown tensor: add lm_head.weight to the source file.
        let mut tensors = tiny_source_tensors(&metadata);
        tensors.push((
            "lm_head.weight".to_string(),
            vec![32, 32],
            deterministic_values(32 * 32, 99),
        ));
        write_safetensors(&root.join(SOURCE_MODEL_SAFETENSORS), &tensors).expect("write");
        let request = tiny_request(&root, "unknown.oasr", PackQuant::Fp16);
        let error = convert_local_s2t_source_to_runtime_pack(&request).expect_err("unknown tensor");
        assert!(error.to_string().contains("lm_head.weight"), "{error}");

        // Missing tensor: drop one required source tensor.
        let mut missing = tiny_source_tensors(&metadata);
        missing.retain(|(name, _, _)| name != "model.encoder.layers.0.fc1.weight");
        write_safetensors(&root.join(SOURCE_MODEL_SAFETENSORS), &missing).expect("write");
        let request = tiny_request(&root, "missing.oasr", PackQuant::Fp16);
        let error = convert_local_s2t_source_to_runtime_pack(&request).expect_err("missing tensor");
        assert!(
            error.to_string().contains("missing required tensors"),
            "{error}"
        );
    }

    #[test]
    fn rejects_inconsistent_config_and_preprocessor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let metadata = tiny_metadata();
        write_tiny_source(&root, &metadata);

        fs::write(
            root.join(SOURCE_CONFIG_JSON),
            tiny_config_json().replace("\"speech_to_text\"", "\"speech_to_text_other\""),
        )
        .expect("config");
        let request = tiny_request(&root, "bad-config.oasr", PackQuant::Fp16);
        assert!(convert_local_s2t_source_to_runtime_pack(&request).is_err());

        fs::write(root.join(SOURCE_CONFIG_JSON), tiny_config_json()).expect("config restore");
        fs::write(
            root.join(SOURCE_PREPROCESSOR_CONFIG_JSON),
            tiny_preprocessor_json().replace("\"sampling_rate\":16000", "\"sampling_rate\":8000"),
        )
        .expect("preprocessor");
        let request = tiny_request(&root, "bad-preproc.oasr", PackQuant::Fp16);
        let error =
            convert_local_s2t_source_to_runtime_pack(&request).expect_err("bad preprocessor");
        assert!(error.to_string().contains("preprocessor config"), "{error}");
    }

    #[test]
    #[ignore = "requires OPENASR_S2T_SOURCE_DIR pointing at a local HF snapshot"]
    fn real_s2t_source_imports_to_verified_pack_when_env_set() {
        let Some(source) = std::env::var_os("OPENASR_S2T_SOURCE_DIR") else {
            eprintln!("skipping: OPENASR_S2T_SOURCE_DIR is not set");
            return;
        };
        let source_root = PathBuf::from(source);
        let quantization = match std::env::var("OPENASR_S2T_REAL_QUANT")
            .unwrap_or_else(|_| "fp16".to_string())
            .as_str()
        {
            "q8_0" => PackQuant::Q8_0,
            "fp16" => PackQuant::Fp16,
            other => panic!("unsupported OPENASR_S2T_REAL_QUANT '{other}'"),
        };
        let temp_holder;
        let output_path = if let Some(path) = std::env::var_os("OPENASR_S2T_REAL_PACK_OUT") {
            PathBuf::from(path)
        } else {
            temp_holder = tempfile::tempdir().expect("tempdir");
            temp_holder.path().join("s2t-real.oasr")
        };
        let request = S2tImportRequest {
            source_root,
            output_root: output_path.clone(),
            model_id: format!(
                "facebook/s2t-small-librispeech-asr:{}",
                quantization.label()
            ),
            quantization,
        };
        let result = convert_local_s2t_source_to_runtime_pack(&request).expect("real import");
        assert_eq!(result.vocab_size, 10_000);
        assert_eq!(result.tensor_count, 359);
        let preflight = result.verified_pack.preflight();
        crate::models::s2t::runtime_contract::validate_runtime_pack_contract(preflight)
            .expect("production validator");
        let metadata = parse_s2t_execution_metadata(preflight.metadata()).expect("s2t metadata");
        assert_eq!(metadata.encoder_n_layers, 12);
        assert_eq!(metadata.decoder_n_layers, 6);
        assert_eq!(metadata.d_model, 256);
        assert_eq!(metadata.max_source_positions, 6000);
        assert_eq!(metadata.max_target_positions, 1024);
        assert_eq!(metadata.max_generated_tokens, 200);
        assert_eq!(metadata.encoder_pe_rows, 6002);
        assert_eq!(metadata.decoder_pe_rows, 1026);
        assert_eq!(
            preflight.metadata().get_string(GENERAL_ARCHITECTURE_KEY),
            Some(S2T_GGML_ARCHITECTURE_ID)
        );
        let index = preflight.tensor_index();
        assert_eq!(
            index
                .get("enc.pos_enc.pe")
                .map(|tensor| tensor.dims.clone()),
            Some(vec![256, 6002])
        );
        assert_eq!(
            index
                .get("dec.pos_enc.pe")
                .map(|tensor| tensor.dims.clone()),
            Some(vec![256, 1026])
        );
        assert_eq!(
            index
                .get("dec.tok_emb.weight")
                .map(|tensor| tensor.dims.clone()),
            Some(vec![256, 10_000])
        );
        assert_eq!(
            index
                .get("enc.subsample.conv.0.weight")
                .map(|tensor| tensor.dims.clone()),
            Some(vec![5, 80, 1024])
        );
        eprintln!(
            "real s2t pack verified at {} (output_path={})",
            preflight.runtime_source().path().display(),
            output_path.display()
        );
    }
}
