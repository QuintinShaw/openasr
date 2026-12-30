//! Convert a local `facebook/wav2vec2-*` HF source (safetensors + config.json +
//! vocab.json) into an OpenASR `.oasr` (GGUF-v0) runtime pack.
//!
//! Mirrors `parakeet_ctc::package_import` (the same safetensors→GGUF path). The
//! genuinely-new bits: (1) the positional-conv weight-norm fold at import (one
//! effective `enc.posconv.weight` from `weight_g`/`weight_v`), (2) the
//! group-vs-layer feature-extractor norm handling (base uses group-norm on
//! layer 0 only), and (3) the char-CTC vocab built from `vocab.json` with the
//! pad token as the CTC blank.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::Deserialize;

use super::runtime_contract as keys;
use crate::VerifiedPack;
use crate::ggml_runtime::{GgufWriteTensor, GgufWriteValue};
use crate::models::local_source_import::{
    LocalSourceImportError, SafetensorsFile, decode_safetensors_payload_as_f32, f32_tensor,
    read_source_json_file, validate_error, validate_output_pack_extension,
};
use crate::models::oasr_metadata::{
    OasrMetadataBuilder, OasrPackWriter, PackEnvelope, TOKENIZER_GGML_TOKENS_KEY,
    dense_vocab_tokens, encode_import_tensor, float_tensor,
};
use crate::models::pack_quant::{PackQuant, QuantizedAxis, TensorQuantizationContract, TensorRole};
use crate::nn::wav2vec2::fold_pos_conv_weight_norm;

use crate::arch::WAV2VEC2_CTC_GGML_ARCHITECTURE_ID;

const SOURCE_CONFIG_JSON: &str = "config.json";
const SOURCE_VOCAB_JSON: &str = "vocab.json";
const SOURCE_MODEL_SAFETENSORS: &str = "model.safetensors";

const POS_CONV_WEIGHT_G: &str = "wav2vec2.encoder.pos_conv_embed.conv.weight_g";
const POS_CONV_WEIGHT_V: &str = "wav2vec2.encoder.pos_conv_embed.conv.weight_v";
const POS_CONV_BIAS: &str = "wav2vec2.encoder.pos_conv_embed.conv.bias";

/// The wav2vec2-family backbones publish tensors under different top-level
/// prefixes: `wav2vec2.` (wav2vec2/lv60), `hubert.` (HuBERT), and
/// `data2vec_audio.` (data2vec). The remapper canonicalizes everything to the
/// `wav2vec2.` prefix so one match table covers all variants.
const BACKBONE_PREFIXES: [&str; 3] = ["wav2vec2.", "hubert.", "data2vec_audio."];

/// Rewrite a source tensor name to the canonical `wav2vec2.`-prefixed form
/// (leaves non-backbone names like `lm_head.*` untouched).
fn canonicalize_backbone_prefix(name: &str) -> std::borrow::Cow<'_, str> {
    for prefix in BACKBONE_PREFIXES {
        if let Some(rest) = name.strip_prefix(prefix) {
            if prefix == "wav2vec2." {
                return std::borrow::Cow::Borrowed(name);
            }
            return std::borrow::Cow::Owned(format!("wav2vec2.{rest}"));
        }
    }
    std::borrow::Cow::Borrowed(name)
}

pub type Wav2Vec2CtcQuantizationMode = PackQuant;

#[derive(Debug, Clone)]
pub struct Wav2Vec2CtcImportRequest {
    pub source_root: PathBuf,
    pub output_root: PathBuf,
    pub model_id: String,
    pub quantization: Wav2Vec2CtcQuantizationMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wav2Vec2CtcImportResult {
    pub output_path: PathBuf,
    pub verified_pack: VerifiedPack,
    pub tensor_count: usize,
    pub blank_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct Wav2Vec2ConfigJson {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    vocab_size: usize,
    pad_token_id: u32,
    num_conv_pos_embeddings: usize,
    num_conv_pos_embedding_groups: usize,
    /// `"group"` (base-960h) or `"layer"` (large variants). Defaults to "group".
    #[serde(default = "default_feat_extract_norm")]
    feat_extract_norm: String,
    /// Pre-norm stable-layer-norm encoder. Defaults to false (base-960h post-norm).
    #[serde(default)]
    do_stable_layer_norm: bool,
    /// Feature-extractor conv layers carry a bias. Defaults to false.
    #[serde(default)]
    conv_bias: bool,
    /// HF `model_type` — "wav2vec2"/"hubert" (single weight-norm pos-conv) or
    /// "data2vec-audio" (a stack of `num_conv_pos_embeddings` plain grouped convs).
    #[serde(default = "default_model_type")]
    model_type: String,
    /// data2vec pos-conv kernel size (the `num_conv_pos_embeddings` field is the
    /// LAYER COUNT for data2vec, not the kernel). Unused for wav2vec2/hubert.
    #[serde(default)]
    conv_pos_kernel_size: usize,
}

fn default_feat_extract_norm() -> String {
    "group".to_string()
}

fn default_model_type() -> String {
    "wav2vec2".to_string()
}

/// data2vec-audio stacks `num_conv_pos_embeddings` plain grouped convs as its
/// positional embedding (vs wav2vec2's single weight-norm conv).
fn config_is_data2vec(config: &Wav2Vec2ConfigJson) -> bool {
    config.model_type.contains("data2vec")
}

pub fn convert_local_wav2vec2_ctc_source_to_runtime_pack(
    request: &Wav2Vec2CtcImportRequest,
) -> Result<Wav2Vec2CtcImportResult, LocalSourceImportError> {
    validate_output_pack_extension(&request.output_root)?;
    let config: Wav2Vec2ConfigJson =
        read_source_json_file(&request.source_root, SOURCE_CONFIG_JSON)?;
    let vocab: BTreeMap<String, u32> =
        read_source_json_file(&request.source_root, SOURCE_VOCAB_JSON)?;
    let model_path = request.source_root.join(SOURCE_MODEL_SAFETENSORS);
    let safetensors = SafetensorsFile::open(&model_path)?;

    let blank_token_id = config.pad_token_id;
    let vocab_tokens = dense_vocab_tokens("wav2vec2-ctc", config.vocab_size, vocab)?;
    let tensors = build_wav2vec2_runtime_tensors(&safetensors, &config, request.quantization)?;
    let metadata = wav2vec2_runtime_gguf_metadata(&config, request, &vocab_tokens);

    let (verified_pack, tensor_count) = OasrPackWriter::write_import(
        &request.output_root,
        PackEnvelope::asr(WAV2VEC2_CTC_GGML_ARCHITECTURE_ID),
        metadata,
        &tensors,
        "wav2vec2-ctc GGUF",
    )?;
    Ok(Wav2Vec2CtcImportResult {
        output_path: request.output_root.clone(),
        verified_pack,
        tensor_count,
        blank_token_id,
    })
}

fn build_wav2vec2_runtime_tensors(
    safetensors: &SafetensorsFile,
    config: &Wav2Vec2ConfigJson,
    quantization: Wav2Vec2CtcQuantizationMode,
) -> Result<Vec<GgufWriteTensor>, LocalSourceImportError> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let is_data2vec = config_is_data2vec(config);
    for tensor in &safetensors.header().tensors {
        let canonical = canonicalize_backbone_prefix(tensor.name.as_str());
        // The positional-conv weight_g/weight_v are folded into one tensor below;
        // skip them in the per-tensor loop.
        if canonical == POS_CONV_WEIGHT_G || canonical == POS_CONV_WEIGHT_V {
            continue;
        }
        // data2vec stacks its pos-conv as `...pos_conv_embed.layers.N.conv.*`;
        // emit those (weights + biases) separately in emit_data2vec_pos_conv.
        if is_data2vec && canonical.contains("encoder.pos_conv_embed.layers.") {
            continue;
        }
        let Some(target_name) = remap_wav2vec2_tensor_name(canonical.as_ref()) else {
            continue;
        };
        if !seen.insert(target_name.clone()) {
            return Err(validate_error(format!(
                "wav2vec2-ctc import mapped duplicate destination tensor '{target_name}'"
            )));
        }
        let target_dims = normalize_wav2vec2_weight_dims(&target_name, tensor.shape.as_slice());
        let data = safetensors.tensor_data(tensor)?;
        let values = decode_safetensors_payload_as_f32(&tensor.name, &tensor.dtype, data)?;
        out.push(make_write_tensor(
            target_name,
            target_dims,
            &values,
            quantization,
        )?);
    }

    if is_data2vec {
        // data2vec: emit the stacked plain grouped convs as
        // enc.posconv.{i}.weight ([K,in/g,out] f16) + enc.posconv.{i}.bias (f32).
        for layer in emit_data2vec_pos_conv(safetensors, config)? {
            if !seen.insert(layer.name.clone()) {
                return Err(validate_error(format!(
                    "wav2vec2-ctc import produced a duplicate data2vec pos-conv tensor '{}'",
                    layer.name
                )));
            }
            out.push(layer);
        }
    } else {
        // wav2vec2/hubert: fold the positional-conv weight-norm into one effective
        // kernel and emit it in ggml `[K, in_per_group, out_channels]` layout
        // (reverse of PyTorch `[out, in_per_group, K]`), stored f16.
        let folded = fold_positional_conv(safetensors, config)?;
        if !seen.insert("enc.posconv.weight".to_string()) {
            return Err(validate_error(
                "wav2vec2-ctc import produced a duplicate enc.posconv.weight".to_string(),
            ));
        }
        out.push(folded);
    }

    Ok(out)
}

/// Emit data2vec's stacked positional-conv layers. Each
/// `data2vec_audio.encoder.pos_conv_embed.layers.{i}.conv.{weight,bias}` becomes
/// `enc.posconv.{i}.weight` (ggml `[K, in_per_group, out]` f16, the same
/// element-order-preserving dim reversal `fold_positional_conv` uses) and
/// `enc.posconv.{i}.bias` (f32). Plain conv — NO weight-norm fold.
fn emit_data2vec_pos_conv(
    safetensors: &SafetensorsFile,
    config: &Wav2Vec2ConfigJson,
) -> Result<Vec<GgufWriteTensor>, LocalSourceImportError> {
    let depth = config.num_conv_pos_embeddings;
    let find = |name: &str| {
        safetensors
            .header()
            .tensors
            .iter()
            .find(|t| canonicalize_backbone_prefix(t.name.as_str()) == name)
            .ok_or_else(|| validate_error(format!("data2vec pos-conv source missing '{name}'")))
    };
    let mut out = Vec::with_capacity(depth * 2);
    for i in 0..depth {
        let w_name = format!("wav2vec2.encoder.pos_conv_embed.layers.{i}.conv.weight");
        let b_name = format!("wav2vec2.encoder.pos_conv_embed.layers.{i}.conv.bias");
        let w_tensor = find(&w_name)?;
        if w_tensor.shape.len() != 3 {
            return Err(validate_error(format!(
                "data2vec pos-conv '{w_name}' rank {} != 3",
                w_tensor.shape.len()
            )));
        }
        // PyTorch conv weight [out, in_per_group, K]. Element order is identical
        // to ggml [K, in_per_group, out]; only the declared dims reverse.
        let out_channels = w_tensor.shape[0] as usize;
        let in_per_group = w_tensor.shape[1] as usize;
        let kernel = w_tensor.shape[2] as usize;
        let w_values = decode_safetensors_payload_as_f32(
            &w_tensor.name,
            &w_tensor.dtype,
            safetensors.tensor_data(w_tensor)?,
        )?;
        out.push(float_tensor(
            format!("enc.posconv.{i}.weight"),
            vec![kernel as u64, in_per_group as u64, out_channels as u64],
            &w_values,
            false,
        ));
        let b_tensor = find(&b_name)?;
        let b_values = decode_safetensors_payload_as_f32(
            &b_tensor.name,
            &b_tensor.dtype,
            safetensors.tensor_data(b_tensor)?,
        )?;
        out.push(f32_tensor(
            format!("enc.posconv.{i}.bias"),
            vec![out_channels as u64],
            &b_values,
        ));
    }
    Ok(out)
}

/// Compute the weight-norm-folded positional conv kernel and emit it as a single
/// f16 `enc.posconv.weight` tensor with ggml dims `[K, in_per_group, out_channels]`.
fn fold_positional_conv(
    safetensors: &SafetensorsFile,
    config: &Wav2Vec2ConfigJson,
) -> Result<GgufWriteTensor, LocalSourceImportError> {
    let find = |name: &str| {
        safetensors
            .header()
            .tensors
            .iter()
            .find(|t| canonicalize_backbone_prefix(t.name.as_str()) == name)
            .ok_or_else(|| validate_error(format!("wav2vec2-ctc source missing '{name}'")))
    };
    let g_tensor = find(POS_CONV_WEIGHT_G)?;
    let v_tensor = find(POS_CONV_WEIGHT_V)?;
    let weight_g = decode_safetensors_payload_as_f32(
        &g_tensor.name,
        &g_tensor.dtype,
        safetensors.tensor_data(g_tensor)?,
    )?;
    let weight_v = decode_safetensors_payload_as_f32(
        &v_tensor.name,
        &v_tensor.dtype,
        safetensors.tensor_data(v_tensor)?,
    )?;
    // weight_v PyTorch shape [out_channels, in_per_group, kernel].
    if v_tensor.shape.len() != 3 {
        return Err(validate_error(format!(
            "wav2vec2-ctc pos-conv weight_v rank {} != 3",
            v_tensor.shape.len()
        )));
    }
    let out_channels = v_tensor.shape[0] as usize;
    let in_per_group = v_tensor.shape[1] as usize;
    let kernel = v_tensor.shape[2] as usize;
    if out_channels != config.hidden_size {
        return Err(validate_error(format!(
            "wav2vec2-ctc pos-conv out_channels {out_channels} != hidden_size {}",
            config.hidden_size
        )));
    }
    if kernel != config.num_conv_pos_embeddings {
        return Err(validate_error(format!(
            "wav2vec2-ctc pos-conv kernel {kernel} != num_conv_pos_embeddings {}",
            config.num_conv_pos_embeddings
        )));
    }
    // weight_g is [1,1,K]; flatten to [K].
    let g_flat: Vec<f32> = weight_g;
    let folded = fold_pos_conv_weight_norm(&weight_v, &g_flat, out_channels, in_per_group, kernel)
        .map_err(validate_error)?;
    // Re-layout from PyTorch C-order [out, in_per_group, K] (out outer, K inner)
    // to ggml conv_1d kernel layout [K, in_per_group, out] (K fastest, out outer).
    // ggml flat index = out*(in_per_group*K) + in*K + k  ==  PyTorch flat index,
    // so the BUFFER ORDER IS IDENTICAL; only the declared dims reverse. Store the
    // f16 bits in the same element order with reversed dims.
    Ok(float_tensor(
        "enc.posconv.weight".into(),
        vec![kernel as u64, in_per_group as u64, out_channels as u64],
        &folded,
        false,
    ))
}

fn make_write_tensor(
    target_name: String,
    target_dims: Vec<u64>,
    values: &[f32],
    quantization: Wav2Vec2CtcQuantizationMode,
) -> Result<GgufWriteTensor, LocalSourceImportError> {
    // The CTC weight is eligible for quantization, but its bias stays F32.
    let force_f32 = target_name.ends_with(".bias")
        || target_name.contains(".norm.")
        || target_name.contains(".gn.");
    let tensor_type = TENSOR_QUANTIZATION_CONTRACT.import_write_type(
        &target_name,
        &target_dims,
        force_f32,
        quantization,
    );
    encode_import_tensor(
        "wav2vec2-ctc",
        target_name,
        target_dims,
        values,
        tensor_type,
        force_f32,
    )
}

/// `enc.blk.{i}.{suffix}` — the wav2vec2 post-norm encoder-layer convention.
fn enc_blk(layer: usize, suffix: &str) -> String {
    format!("enc.blk.{layer}.{suffix}")
}

/// Map a wav2vec2 HF tensor name to its `.oasr` name, dropping unused tensors.
fn remap_wav2vec2_tensor_name(source_name: &str) -> Option<String> {
    match source_name {
        "lm_head.weight" => return Some("ctc.head.weight".into()),
        "lm_head.bias" => return Some("ctc.head.bias".into()),
        POS_CONV_BIAS => return Some("enc.posconv.bias".into()),
        "wav2vec2.encoder.layer_norm.weight" => return Some("enc.norm.weight".into()),
        "wav2vec2.encoder.layer_norm.bias" => return Some("enc.norm.bias".into()),
        "wav2vec2.feature_projection.layer_norm.weight" => {
            return Some("enc.fp.norm.weight".into());
        }
        "wav2vec2.feature_projection.layer_norm.bias" => return Some("enc.fp.norm.bias".into()),
        "wav2vec2.feature_projection.projection.weight" => {
            return Some("enc.fp.proj.weight".into());
        }
        "wav2vec2.feature_projection.projection.bias" => return Some("enc.fp.proj.bias".into()),
        _ => {}
    }
    // feature extractor conv layers.
    if let Some(rest) = source_name.strip_prefix("wav2vec2.feature_extractor.conv_layers.") {
        let (layer, tail) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let suffix = match tail {
            "conv.weight" => "conv.weight",
            // conv bias (hubert/lv60 conv_bias=true).
            "conv.bias" => "conv.bias",
            // channel-norm gamma/beta: layer-0 group-norm (feat_extract_norm ==
            // "group") OR per-layer LayerNorm (feat_extract_norm == "layer").
            "layer_norm.weight" => "gn.weight",
            "layer_norm.bias" => "gn.bias",
            _ => return None,
        };
        return Some(format!("enc.fe.{layer}.{suffix}"));
    }
    // encoder transformer layers.
    let rest = source_name.strip_prefix("wav2vec2.encoder.layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let suffix = match tail {
        "attention.q_proj.weight" => "attn.q.weight",
        "attention.q_proj.bias" => "attn.q.bias",
        "attention.k_proj.weight" => "attn.k.weight",
        "attention.k_proj.bias" => "attn.k.bias",
        "attention.v_proj.weight" => "attn.v.weight",
        "attention.v_proj.bias" => "attn.v.bias",
        "attention.out_proj.weight" => "attn.out.weight",
        "attention.out_proj.bias" => "attn.out.bias",
        "layer_norm.weight" => "attn.norm.weight",
        "layer_norm.bias" => "attn.norm.bias",
        "feed_forward.intermediate_dense.weight" => "ffn.up.weight",
        "feed_forward.intermediate_dense.bias" => "ffn.up.bias",
        "feed_forward.output_dense.weight" => "ffn.down.weight",
        "feed_forward.output_dense.bias" => "ffn.down.bias",
        "final_layer_norm.weight" => "final.norm.weight",
        "final_layer_norm.bias" => "final.norm.bias",
        _ => return None,
    };
    Some(enc_blk(layer, suffix))
}

/// Reverse the dims of 2-D+ projection/conv weights (HF `[out, in]` → ggml
/// `[in, out]` for `mul_mat`; HF conv `[OC, IC, K]` → ggml `[K, IC, OC]`).
fn normalize_wav2vec2_weight_dims(target_name: &str, source_shape: &[u64]) -> Vec<u64> {
    let mut dims = source_shape.to_vec();
    if target_name.ends_with(".weight") {
        dims.reverse();
    }
    dims
}

/// Runtime tensor name prefix for the wav2vec2-ctc backbone (`enc.*`). Shared
/// with `models::pack_quant_audit`'s encoder-floor rule -- the single source
/// of truth for "which wav2vec2-ctc tensors are audio-encoder".
pub(crate) const AUDIO_ENCODER_TENSOR_NAME_PREFIXES: &[&str] = &["enc."];

pub(crate) const TENSOR_QUANTIZATION_CONTRACT: TensorQuantizationContract =
    TensorQuantizationContract::SemanticRolesV1 {
        model_architecture: WAV2VEC2_CTC_GGML_ARCHITECTURE_ID,
        classify: |name| {
            TensorRole::weight_by_encoder_prefix(name, AUDIO_ENCODER_TENSOR_NAME_PREFIXES)
        },
        quantized_axis: QuantizedAxis::First,
    };

fn wav2vec2_runtime_gguf_metadata(
    config: &Wav2Vec2ConfigJson,
    request: &Wav2Vec2CtcImportRequest,
    vocab_tokens: &[String],
) -> BTreeMap<String, GgufWriteValue> {
    let head_dim = config.hidden_size / config.num_attention_heads.max(1);
    // For wav2vec2/hubert, `num_conv_pos_embeddings` IS the pos-conv kernel size
    // (single conv). For data2vec it is the LAYER COUNT, and the kernel lives in
    // `conv_pos_kernel_size`. Normalize so the runtime always reads the KERNEL
    // from `wav2vec2.num_conv_pos_embeddings` and the stack DEPTH from
    // `wav2vec2.pos_conv_depth` (absent/1 => single weight-norm conv).
    let is_data2vec = config_is_data2vec(config);
    let (pos_conv_kernel, pos_conv_depth) = if is_data2vec {
        (config.conv_pos_kernel_size, config.num_conv_pos_embeddings)
    } else {
        (config.num_conv_pos_embeddings, 1)
    };
    // Resolved config flags that drive the runtime graph branches. data2vec-audio
    // ALWAYS uses a post-norm encoder (Data2VecAudioEncoderLayer norms AFTER attn/
    // FFN; the encoder applies layer_norm before the stack, no final norm) — its
    // config `do_stable_layer_norm` is an inherited field the model ignores, so
    // force post-norm here regardless of the config value.
    let do_stable_layer_norm = config.do_stable_layer_norm && !is_data2vec;
    OasrMetadataBuilder::new()
        .str("openasr.model.id", &request.model_id)
        .u32(keys::WAV2VEC2_N_LAYERS_KEY, config.num_hidden_layers as u32)
        .u32(keys::WAV2VEC2_HIDDEN_SIZE_KEY, config.hidden_size as u32)
        .u32(
            keys::WAV2VEC2_N_HEADS_KEY,
            config.num_attention_heads as u32,
        )
        .u32(keys::WAV2VEC2_HEAD_DIM_KEY, head_dim as u32)
        .u32(keys::WAV2VEC2_FFN_DIM_KEY, config.intermediate_size as u32)
        .u32(keys::WAV2VEC2_VOCAB_SIZE_KEY, config.vocab_size as u32)
        .u32(
            keys::WAV2VEC2_NUM_CONV_POS_EMBEDDINGS_KEY,
            pos_conv_kernel as u32,
        )
        .u32(keys::WAV2VEC2_POS_CONV_DEPTH_KEY, pos_conv_depth as u32)
        .u32(
            keys::WAV2VEC2_NUM_CONV_POS_EMBEDDING_GROUPS_KEY,
            config.num_conv_pos_embedding_groups as u32,
        )
        .u32(keys::WAV2VEC2_CTC_BLANK_TOKEN_ID_KEY, config.pad_token_id)
        .u32(
            keys::WAV2VEC2_DO_STABLE_LAYER_NORM_KEY,
            u32::from(do_stable_layer_norm),
        )
        .u32(keys::WAV2VEC2_CONV_BIAS_KEY, u32::from(config.conv_bias))
        .str(
            keys::WAV2VEC2_FEAT_EXTRACT_NORM_KEY,
            &config.feat_extract_norm,
        )
        .string_array(TOKENIZER_GGML_TOKENS_KEY, vocab_tokens)
        .build_family_metadata()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::read_gguf_tensor_index;
    use std::path::Path;

    fn fixture_request() -> Wav2Vec2CtcImportRequest {
        Wav2Vec2CtcImportRequest {
            source_root: PathBuf::from("/tmp/wav2vec2-src"),
            output_root: PathBuf::from("/tmp/wav2vec2-out.oasr"),
            model_id: "wav2vec2-ctc-test".to_string(),
            quantization: Wav2Vec2CtcQuantizationMode::Q8_0,
        }
    }

    fn fixture_config() -> Wav2Vec2ConfigJson {
        Wav2Vec2ConfigJson {
            hidden_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 32,
            vocab_size: 4,
            pad_token_id: 0,
            num_conv_pos_embeddings: 16,
            num_conv_pos_embedding_groups: 2,
            feat_extract_norm: "group".to_string(),
            do_stable_layer_norm: false,
            conv_bias: false,
            model_type: "wav2vec2".to_string(),
            conv_pos_kernel_size: 0,
        }
    }

    #[test]
    fn mapped_storage_preserves_norms_biases_and_encoder_floor() {
        use crate::ggml_runtime::GgufWriteTensorType::{F16, F32, Q4_K, Q8_0};
        for (source, expected) in [
            ("lm_head.weight", Q4_K),
            ("lm_head.bias", F32),
            ("wav2vec2.encoder.layer_norm.weight", F32),
            ("wav2vec2.feature_projection.layer_norm.weight", F32),
            (
                "wav2vec2.feature_extractor.conv_layers.0.layer_norm.weight",
                F32,
            ),
            ("wav2vec2.feature_projection.projection.weight", Q8_0),
        ] {
            let name = remap_wav2vec2_tensor_name(source).expect("mapped");
            let dims = if expected == F32 {
                vec![256]
            } else {
                vec![256, 1]
            };
            let tensor = make_write_tensor(name, dims, &[0.5; 256], PackQuant::Q4_K).unwrap();
            assert_eq!(tensor.tensor_type, expected, "{source}");
        }
        let conv = make_write_tensor(
            "enc.fe.0.conv.weight".into(),
            vec![2, 1, 2],
            &[1.0, -2.0, 0.0, 0.5],
            PackQuant::Q4_K,
        )
        .unwrap();
        assert_eq!(conv.tensor_type, F16);
        assert_eq!(conv.data, [0, 60, 0, 192, 0, 0, 0, 56]);
    }

    #[test]
    fn data2vec_writes_kernel_depth_and_post_norm_as_u32() {
        let config = Wav2Vec2ConfigJson {
            model_type: "data2vec-audio".into(),
            num_conv_pos_embeddings: 3,
            conv_pos_kernel_size: 19,
            do_stable_layer_norm: true,
            ..fixture_config()
        };
        let metadata = wav2vec2_runtime_gguf_metadata(&config, &fixture_request(), &[]);
        assert_eq!(metadata.len(), 15);
        for (key, value) in [
            ("wav2vec2.num_conv_pos_embeddings", 19),
            ("wav2vec2.pos_conv_depth", 3),
            ("wav2vec2.do_stable_layer_norm", 0),
        ] {
            assert_eq!(metadata[key], GgufWriteValue::U32(value));
        }
    }

    #[test]
    fn wav2vec2_runtime_metadata_declares_snapshot_streaming_feature() {
        let metadata = wav2vec2_runtime_gguf_metadata(
            &fixture_config(),
            &fixture_request(),
            &["<pad>".to_string(), "a".to_string(), "b".to_string()],
        );

        for key in [
            crate::arch::GENERAL_ARCHITECTURE_KEY,
            crate::models::oasr_metadata::OASR_METADATA_KEY_PACKAGE_VERSION,
            crate::models::oasr_metadata::OASR_METADATA_KEY_MODEL_FAMILY,
            crate::models::oasr_metadata::OASR_METADATA_KEY_MODEL_ARCHITECTURE,
            crate::models::oasr_metadata::OASR_METADATA_KEY_AUDIO_FRONTEND,
            crate::models::oasr_metadata::OASR_METADATA_KEY_DECODE_POLICY,
            crate::models::ggml_family_adapter::GGML_TOKENIZER_ID_KEY,
        ] {
            assert!(
                !metadata.contains_key(key),
                "family metadata must not own envelope key {key}"
            );
        }
    }

    fn source_root() -> Option<PathBuf> {
        [
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/models/wav2vec2-base-960h-source"),
        ]
        .into_iter()
        .find(|p| p.join("model.safetensors").exists())
    }

    /// End-to-end round-trip on the real source (skipped when absent). Gates the
    /// importer: feature-extractor convs + group-norm, feature projection, folded
    /// pos-conv, 12 post-norm layers, encoder layer_norm, CTC head — all present,
    /// projection dims reversed to ggml `[in, out]`, blank id 0.
    ///
    /// Heavy: imports + quantizes the full safetensors. Ignored by default to keep
    /// the suite fast; run via `cargo nextest run --run-ignored all`.
    #[test]
    #[ignore = "heavy: imports+quantizes a real model; run via --run-ignored"]
    fn imports_wav2vec2_base_960h_round_trip_when_source_present() {
        let Some(source) = source_root() else {
            eprintln!("skipping: wav2vec2-base-960h source not present");
            return;
        };
        let output = std::env::temp_dir().join("oasr_wav2vec2_ctc_roundtrip.oasr");
        let _ = std::fs::remove_file(&output);
        let result = convert_local_wav2vec2_ctc_source_to_runtime_pack(&Wav2Vec2CtcImportRequest {
            source_root: source,
            output_root: output.clone(),
            model_id: "wav2vec2-base-960h-test".to_string(),
            quantization: Wav2Vec2CtcQuantizationMode::Fp16,
        })
        .expect("wav2vec2 import");
        assert_eq!(result.blank_token_id, 0);

        let index = read_gguf_tensor_index(&output).expect("read back index");
        let names: BTreeSet<&str> = index.tensors().iter().map(|t| t.name.as_str()).collect();
        let dims_of = |name: &str| -> Vec<u64> {
            index
                .tensors()
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("missing tensor {name}"))
                .dims
                .clone()
        };

        // feature extractor: 7 conv layers, group-norm gamma/beta on layer 0 only.
        for layer in 0..7 {
            assert!(
                names.contains(format!("enc.fe.{layer}.conv.weight").as_str()),
                "fe {layer}"
            );
        }
        assert!(names.contains("enc.fe.0.gn.weight"));
        assert!(names.contains("enc.fe.0.gn.bias"));
        assert!(!names.contains("enc.fe.1.gn.weight"));
        // feature projection + folded pos-conv + encoder layer_norm.
        assert!(names.contains("enc.fp.norm.weight"));
        assert!(names.contains("enc.fp.proj.weight"));
        assert!(names.contains("enc.posconv.weight"));
        assert!(names.contains("enc.posconv.bias"));
        assert!(names.contains("enc.norm.weight"));
        // 12 post-norm transformer layers.
        for layer in 0..12 {
            for suffix in [
                "attn.q.weight",
                "attn.k.weight",
                "attn.v.weight",
                "attn.out.weight",
                "attn.norm.weight",
                "ffn.up.weight",
                "ffn.down.weight",
                "final.norm.weight",
            ] {
                assert!(
                    names.contains(enc_blk(layer, suffix).as_str()),
                    "missing {layer}.{suffix}"
                );
            }
        }
        // ctc head present + correctly sized (reversed [in,out] = [768,32]).
        assert_eq!(dims_of("ctc.head.weight"), vec![768, 32]);
        assert_eq!(dims_of("ctc.head.bias"), vec![32]);
        // feature-extractor conv0 reversed [OC,IC,K]=[512,1,10] -> [10,1,512].
        assert_eq!(dims_of("enc.fe.0.conv.weight"), vec![10, 1, 512]);
        // folded pos-conv: ggml [K, in/g, out] = [128, 48, 768].
        assert_eq!(dims_of("enc.posconv.weight"), vec![128, 48, 768]);
        // ffn.up reversed [3072,768] -> [768,3072]; attn.q reversed [768,768].
        assert_eq!(dims_of(&enc_blk(0, "ffn.up.weight")), vec![768, 3072]);
        assert_eq!(dims_of(&enc_blk(0, "attn.q.weight")), vec![768, 768]);

        let _ = std::fs::remove_file(&output);
    }

    /// Producer (`--ignored`) for the canonical q4_k `.oasr` used by the WER gate.
    #[test]
    #[ignore = "produces the host-local wav2vec2-base-960h .oasr pack"]
    fn produce_wav2vec2_base_960h_q4k_pack() {
        let source = source_root().expect("wav2vec2-base-960h source");
        let output = source.join("openasr/wav2vec2-base-960h-q4k.oasr");
        std::fs::create_dir_all(output.parent().unwrap()).unwrap();
        let result = convert_local_wav2vec2_ctc_source_to_runtime_pack(&Wav2Vec2CtcImportRequest {
            source_root: source,
            output_root: output.clone(),
            model_id: "wav2vec2-base-960h".to_string(),
            quantization: Wav2Vec2CtcQuantizationMode::Q4_K,
        })
        .expect("wav2vec2 q4k pack");
        eprintln!(
            "wrote {} ({} tensors, blank {})",
            output.display(),
            result.tensor_count,
            result.blank_token_id
        );
    }

    /// The backbone-prefix canonicalizer maps `hubert.`/`data2vec_audio.` to the
    /// `wav2vec2.` prefix so one remap table covers every sibling; non-backbone
    /// names (`lm_head.*`) pass through unchanged.
    #[test]
    fn canonicalizes_sibling_backbone_prefixes() {
        assert_eq!(
            canonicalize_backbone_prefix("hubert.encoder.layers.3.attention.q_proj.weight"),
            "wav2vec2.encoder.layers.3.attention.q_proj.weight"
        );
        assert_eq!(
            canonicalize_backbone_prefix(
                "data2vec_audio.feature_extractor.conv_layers.0.conv.weight"
            ),
            "wav2vec2.feature_extractor.conv_layers.0.conv.weight"
        );
        assert_eq!(
            canonicalize_backbone_prefix("wav2vec2.encoder.pos_conv_embed.conv.weight_g"),
            "wav2vec2.encoder.pos_conv_embed.conv.weight_g"
        );
        assert_eq!(
            canonicalize_backbone_prefix("lm_head.weight"),
            "lm_head.weight"
        );
    }

    fn hubert_source_root() -> Option<PathBuf> {
        [Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/models/hubert-large-ls960-ft-source")]
        .into_iter()
        .find(|p| p.join("model.safetensors").exists())
    }

    /// Large "layer"-variant round-trip (HuBERT): per-conv-layer LayerNorm
    /// gamma/beta on ALL 7 layers, conv bias on every layer, the `hubert.`
    /// backbone prefix canonicalized, and the resolved config flags written.
    /// Skipped when the source is absent.
    ///
    /// Heavy: imports + quantizes hubert-large. Ignored by default; run via
    /// `cargo nextest run --run-ignored all`.
    #[test]
    #[ignore = "heavy: imports+quantizes a real model; run via --run-ignored"]
    fn imports_hubert_large_layer_variant_when_source_present() {
        let Some(source) = hubert_source_root() else {
            eprintln!("skipping: hubert-large source not present");
            return;
        };
        let output = std::env::temp_dir().join("oasr_hubert_large_roundtrip.oasr");
        let _ = std::fs::remove_file(&output);
        convert_local_wav2vec2_ctc_source_to_runtime_pack(&Wav2Vec2CtcImportRequest {
            source_root: source,
            output_root: output.clone(),
            model_id: "hubert-large-test".to_string(),
            quantization: Wav2Vec2CtcQuantizationMode::Fp16,
        })
        .expect("hubert import");

        let index = read_gguf_tensor_index(&output).expect("read back index");
        let names: BTreeSet<&str> = index.tensors().iter().map(|t| t.name.as_str()).collect();
        // "layer" variant: per-conv-layer LayerNorm + conv bias on EVERY layer.
        for layer in 0..7 {
            assert!(
                names.contains(format!("enc.fe.{layer}.gn.weight").as_str()),
                "gn {layer}"
            );
            assert!(
                names.contains(format!("enc.fe.{layer}.conv.bias").as_str()),
                "cb {layer}"
            );
        }
        // standard grouped pos-conv folded, 24 transformer layers.
        assert!(names.contains("enc.posconv.weight"));
        for suffix in ["attn.q.weight", "ffn.up.weight", "final.norm.weight"] {
            assert!(
                names.contains(enc_blk(23, suffix).as_str()),
                "missing 23.{suffix}"
            );
        }
        let _ = std::fs::remove_file(&output);
    }
}
