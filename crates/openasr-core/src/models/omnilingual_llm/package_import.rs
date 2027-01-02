//! Encoder-only importer: safetensors (423 encoder-subset tensors)
//! -> `.oasr` pack through the test-only pack seam.
//!
//! This module lives inside `models::omnilingual_llm`, which is compiled
//! only under `cfg(test)` (no production descriptor row exists yet). It
//! will be promoted with the module when the production descriptor lands
//! in a later production change.
//!
//! The positional-convolution weight-norm fold runs here in Rust via the
//! shared `nn::wav2vec2::fold_pos_conv_weight_norm`, so the two source
//! tensors `weight_g`/`weight_v` become one runtime `enc.posconv.weight`
//! (423 source tensors -> 422 runtime tensors). Decoder tensors, tokenizer
//! data, and the language table never reach this importer: the Python
//! conversion step (`tooling/omnilingual-llm/convert_omnilingual_llm_encoder.py`)
//! extracts exactly the encoder subset, and any unmapped name is an error
//! rather than a silent drop.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::VerifiedPack;
use crate::arch::OpenAsrArchitectureRegistry;
use crate::ggml_runtime::{
    GgufWriteTensor, GgufWriteTensorType, GgufWriteValue, quantize_f32_to_ggml_tensor_data,
};
use crate::models::local_source_import::{
    LocalSourceImportError, SafetensorsFile, decode_safetensors_payload_as_f32, encode_f16_bits_le,
    validate_error, validate_output_pack_extension,
};
use crate::models::oasr_metadata::{OasrPackWriter, PackEnvelope};
use crate::models::pack_quant::PackQuant;
use crate::nn::half::f32_to_f16_bits;
use crate::nn::wav2vec2::fold_pos_conv_weight_norm;

use super::language_table::validate_omnilingual_llm_language_codes;
use super::tokenizer::{OmnilingualLlmTokenizerModel, parse_omnilingual_llm_tokenizer_model_bytes};
use super::{FIXTURE_MODEL_ARCHITECTURE, FIXTURE_TENSOR_QUANTIZATION_CONTRACT};

const POS_CONV_WEIGHT_G: &str = "encoder_frontend.pos_encoder.conv.weight_g";
const POS_CONV_WEIGHT_V: &str = "encoder_frontend.pos_encoder.conv.weight_v";
const POS_CONV_BIAS: &str = "encoder_frontend.pos_encoder.conv.bias";

#[derive(Debug, Clone)]
pub(crate) struct OmnilingualLlmImportRequest {
    pub safetensors_path: PathBuf,
    pub output_root: PathBuf,
    pub model_id: String,
    pub quantization: PackQuant,
    /// Attention heads. The product with `head_dim` must equal the hidden
    /// size inferred from the source tensors. The importer stores both
    /// values as pack metadata for the graph.
    pub attention_heads: u32,
    /// Dimension of one attention head. See `attention_heads`.
    pub head_dim: u32,
    /// Diagnostic storage: write every tensor as F32 so the parity graph
    /// starts from exact fp32 weights. This is an importer-local storage
    /// choice, not a pack quantization rung.
    pub diagnostic_f32_storage: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct OmnilingualLlmImportResult {
    pub output_path: PathBuf,
    pub verified_pack: VerifiedPack,
    pub tensor_count: usize,
}

/// Dimensions inferred from the source tensors themselves. The importer
/// takes no config.json: every expected shape is derived from these and
/// validated per tensor, so a mismatched checkpoint fails closed.
#[derive(Debug, Clone, Copy)]
struct EncoderConfig {
    hidden: usize,
    ffn_dim: usize,
    n_layers: usize,
    fe_layers: usize,
    fe_channels: usize,
    proj_out: usize,
    pos_kernel: usize,
    pos_in_per_group: usize,
}

fn shape_of(safetensors: &SafetensorsFile, name: &str) -> Result<Vec<u64>, LocalSourceImportError> {
    safetensors
        .tensor(name)
        .map(|tensor| tensor.shape.clone())
        .ok_or_else(|| validate_error(format!("omnilingual-llm source is missing tensor '{name}'")))
}

fn expect_shape(
    target_name: &str,
    shape: &[u64],
    expected: &[u64],
) -> Result<(), LocalSourceImportError> {
    if shape == expected {
        Ok(())
    } else {
        Err(validate_error(format!(
            "omnilingual-llm tensor '{target_name}' has shape {shape:?}, expected {expected:?}"
        )))
    }
}

fn infer_encoder_config(
    safetensors: &SafetensorsFile,
) -> Result<EncoderConfig, LocalSourceImportError> {
    let hidden_shape = shape_of(safetensors, "encoder.layer_norm.weight")?;
    if hidden_shape.len() != 1 {
        return Err(validate_error(format!(
            "omnilingual-llm encoder.layer_norm.weight rank {} != 1",
            hidden_shape.len()
        )));
    }
    let hidden = hidden_shape[0] as usize;

    let fe_shape = shape_of(
        safetensors,
        "encoder_frontend.post_extract_layer_norm.weight",
    )?;
    if fe_shape.len() != 1 {
        return Err(validate_error(format!(
            "omnilingual-llm post_extract_layer_norm.weight rank {} != 1",
            fe_shape.len()
        )));
    }
    let fe_channels = fe_shape[0] as usize;

    let proj_shape = shape_of(safetensors, "encoder_proj.bias")?;
    if proj_shape.len() != 1 {
        return Err(validate_error(format!(
            "omnilingual-llm encoder_proj.bias rank {} != 1",
            proj_shape.len()
        )));
    }
    let proj_out = proj_shape[0] as usize;

    let n_layers = safetensors.contiguous_layers("encoder.layers", "self_attn.q_proj.weight");
    if n_layers == 0 {
        return Err(validate_error(
            "omnilingual-llm source has no encoder.layers.0.self_attn.q_proj.weight".to_string(),
        ));
    }
    let fe_layers =
        safetensors.contiguous_layers("encoder_frontend.feature_extractor.layers", "conv.weight");
    if fe_layers == 0 {
        return Err(validate_error(
            "omnilingual-llm source has no encoder_frontend.feature_extractor.layers.0.conv.weight"
                .to_string(),
        ));
    }

    let ffn_shape = shape_of(safetensors, "encoder.layers.0.ffn.inner_proj.weight")?;
    if ffn_shape.len() != 2 || ffn_shape[1] as usize != hidden {
        return Err(validate_error(format!(
            "omnilingual-llm encoder.layers.0.ffn.inner_proj.weight shape {ffn_shape:?} is not [ffn, hidden={hidden}]"
        )));
    }
    let ffn_dim = ffn_shape[0] as usize;

    let model_dim_shape = shape_of(safetensors, "encoder_frontend.model_dim_proj.weight")?;
    expect_shape(
        "encoder_frontend.model_dim_proj.weight",
        &model_dim_shape,
        &[hidden as u64, fe_channels as u64],
    )?;

    let pos_v_shape = shape_of(safetensors, POS_CONV_WEIGHT_V)?;
    if pos_v_shape.len() != 3 || pos_v_shape[0] as usize != hidden {
        return Err(validate_error(format!(
            "omnilingual-llm pos-conv weight_v shape {pos_v_shape:?} is not [hidden={hidden}, in_per_group, kernel]"
        )));
    }
    let pos_g_shape = shape_of(safetensors, POS_CONV_WEIGHT_G)?;
    expect_shape(POS_CONV_WEIGHT_G, &pos_g_shape, &[1, 1, pos_v_shape[2]])?;
    let pos_in_per_group = pos_v_shape[1] as usize;
    if pos_in_per_group == 0 || !hidden.is_multiple_of(pos_in_per_group) {
        return Err(validate_error(format!(
            "omnilingual-llm pos-conv in_per_group {pos_in_per_group} does not divide hidden {hidden}"
        )));
    }

    Ok(EncoderConfig {
        hidden,
        ffn_dim,
        n_layers,
        fe_layers,
        fe_channels,
        proj_out,
        pos_kernel: pos_v_shape[2] as usize,
        pos_in_per_group,
    })
}

/// Every source tensor the encoder subset must contain, generated from the
/// inferred layer counts. Missing names fail before any tensor is emitted.
fn expected_source_names(config: &EncoderConfig) -> Vec<String> {
    let mut names = Vec::new();
    for layer in 0..config.fe_layers {
        let base = format!("encoder_frontend.feature_extractor.layers.{layer}");
        names.push(format!("{base}.conv.weight"));
        names.push(format!("{base}.conv.bias"));
        names.push(format!("{base}.layer_norm.weight"));
        names.push(format!("{base}.layer_norm.bias"));
    }
    names.push("encoder_frontend.post_extract_layer_norm.weight".to_string());
    names.push("encoder_frontend.post_extract_layer_norm.bias".to_string());
    names.push("encoder_frontend.model_dim_proj.weight".to_string());
    names.push("encoder_frontend.model_dim_proj.bias".to_string());
    names.push(POS_CONV_BIAS.to_string());
    names.push(POS_CONV_WEIGHT_G.to_string());
    names.push(POS_CONV_WEIGHT_V.to_string());

    names.push("encoder.layer_norm.weight".to_string());
    names.push("encoder.layer_norm.bias".to_string());
    for layer in 0..config.n_layers {
        let base = format!("encoder.layers.{layer}");
        names.push(format!("{base}.self_attn_layer_norm.weight"));
        names.push(format!("{base}.self_attn_layer_norm.bias"));
        for proj in ["q_proj", "k_proj", "v_proj", "output_proj"] {
            names.push(format!("{base}.self_attn.{proj}.weight"));
            names.push(format!("{base}.self_attn.{proj}.bias"));
        }
        names.push(format!("{base}.ffn_layer_norm.weight"));
        names.push(format!("{base}.ffn_layer_norm.bias"));
        names.push(format!("{base}.ffn.inner_proj.weight"));
        names.push(format!("{base}.ffn.inner_proj.bias"));
        names.push(format!("{base}.ffn.output_proj.weight"));
        names.push(format!("{base}.ffn.output_proj.bias"));
    }

    names.push("encoder_proj.weight".to_string());
    names.push("encoder_proj.bias".to_string());
    names
}

fn layer_and_tail(rest: &str) -> Option<(usize, &str)> {
    let (layer, tail) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    Some((layer, tail))
}

/// Map an upstream encoder-subset tensor name to its runtime name under the
/// shared `enc.*` scheme. Returns `None` for names outside the subset; the
/// caller fails closed on those.
fn remap_tensor_name(source_name: &str) -> Option<String> {
    if source_name == POS_CONV_BIAS {
        return Some("enc.posconv.bias".to_string());
    }
    if let Some(rest) = source_name.strip_prefix("encoder_frontend.feature_extractor.layers.") {
        let (layer, tail) = layer_and_tail(rest)?;
        let suffix = match tail {
            "conv.weight" => "conv.weight",
            "conv.bias" => "conv.bias",
            "layer_norm.weight" => "gn.weight",
            "layer_norm.bias" => "gn.bias",
            _ => return None,
        };
        return Some(format!("enc.fe.{layer}.{suffix}"));
    }
    if let Some(rest) = source_name.strip_prefix("encoder_frontend.post_extract_layer_norm.") {
        return Some(format!("enc.fp.norm.{rest}"));
    }
    if let Some(rest) = source_name.strip_prefix("encoder_frontend.model_dim_proj.") {
        return Some(format!("enc.fp.proj.{rest}"));
    }
    if let Some(rest) = source_name.strip_prefix("encoder.layers.") {
        let (layer, tail) = layer_and_tail(rest)?;
        let suffix = match tail {
            "self_attn_layer_norm.weight" => "attn.norm.weight",
            "self_attn_layer_norm.bias" => "attn.norm.bias",
            "self_attn.q_proj.weight" => "attn.q.weight",
            "self_attn.q_proj.bias" => "attn.q.bias",
            "self_attn.k_proj.weight" => "attn.k.weight",
            "self_attn.k_proj.bias" => "attn.k.bias",
            "self_attn.v_proj.weight" => "attn.v.weight",
            "self_attn.v_proj.bias" => "attn.v.bias",
            "self_attn.output_proj.weight" => "attn.out.weight",
            "self_attn.output_proj.bias" => "attn.out.bias",
            "ffn_layer_norm.weight" => "final.norm.weight",
            "ffn_layer_norm.bias" => "final.norm.bias",
            "ffn.inner_proj.weight" => "ffn.up.weight",
            "ffn.inner_proj.bias" => "ffn.up.bias",
            "ffn.output_proj.weight" => "ffn.down.weight",
            "ffn.output_proj.bias" => "ffn.down.bias",
            _ => return None,
        };
        return Some(format!("enc.blk.{layer}.{suffix}"));
    }
    if let Some(rest) = source_name.strip_prefix("encoder.layer_norm.") {
        return Some(format!("enc.norm.{rest}"));
    }
    if source_name == "encoder_proj.weight" {
        return Some("enc.proj.weight".to_string());
    }
    if source_name == "encoder_proj.bias" {
        return Some("enc.proj.bias".to_string());
    }
    None
}

/// Norms, biases, and frontend group-norms are stored F32; every other
/// tensor goes through the shared quantization contract.
fn tensor_is_f32(target_name: &str) -> bool {
    target_name.ends_with(".bias") || target_name.contains(".norm.") || target_name.contains(".gn.")
}

fn validate_source_shape(
    target_name: &str,
    shape: &[u64],
    config: &EncoderConfig,
) -> Result<(), LocalSourceImportError> {
    let h = config.hidden as u64;
    let f = config.ffn_dim as u64;
    let c = config.fe_channels as u64;
    let vec1 = |expected: u64| expect_shape(target_name, shape, &[expected]);

    if let Some(rest) = target_name.strip_prefix("enc.fe.") {
        let (layer, tail) = layer_and_tail(rest).ok_or_else(|| {
            validate_error(format!("omnilingual-llm cannot parse '{target_name}'"))
        })?;
        return match tail {
            "conv.weight" => {
                let in_channels = if layer == 0 { 1 } else { c };
                if shape.len() != 3 || shape[0] != c || shape[1] != in_channels {
                    Err(validate_error(format!(
                        "omnilingual-llm tensor '{target_name}' shape {shape:?} is not [fe_channels={c}, in={in_channels}, kernel]"
                    )))
                } else {
                    Ok(())
                }
            }
            "conv.bias" | "gn.weight" | "gn.bias" => vec1(c),
            _ => Err(validate_error(format!(
                "omnilingual-llm unexpected frontend tensor '{target_name}'"
            ))),
        };
    }
    if target_name.starts_with("enc.fp.norm.") {
        return vec1(c);
    }
    if target_name == "enc.fp.proj.weight" {
        return expect_shape(target_name, shape, &[h, c]);
    }
    if target_name == "enc.fp.proj.bias" || target_name == "enc.posconv.bias" {
        return vec1(h);
    }
    if target_name.starts_with("enc.norm.") {
        return vec1(h);
    }
    if target_name == "enc.proj.weight" {
        return expect_shape(target_name, shape, &[config.proj_out as u64, h]);
    }
    if target_name == "enc.proj.bias" {
        return vec1(config.proj_out as u64);
    }
    if let Some(rest) = target_name.strip_prefix("enc.blk.") {
        let (_, tail) = layer_and_tail(rest).ok_or_else(|| {
            validate_error(format!("omnilingual-llm cannot parse '{target_name}'"))
        })?;
        return match tail {
            "attn.norm.weight" | "attn.norm.bias" | "final.norm.weight" | "final.norm.bias" => {
                vec1(h)
            }
            "attn.q.weight" | "attn.k.weight" | "attn.v.weight" | "attn.out.weight" => {
                expect_shape(target_name, shape, &[h, h])
            }
            "attn.q.bias" | "attn.k.bias" | "attn.v.bias" | "attn.out.bias" => vec1(h),
            "ffn.up.weight" => expect_shape(target_name, shape, &[f, h]),
            "ffn.up.bias" => vec1(f),
            "ffn.down.weight" => expect_shape(target_name, shape, &[h, f]),
            "ffn.down.bias" => vec1(h),
            _ => Err(validate_error(format!(
                "omnilingual-llm unexpected encoder tensor '{target_name}'"
            ))),
        };
    }
    Err(validate_error(format!(
        "omnilingual-llm no shape rule for '{target_name}'"
    )))
}

/// Reverse rank>=2 `.weight` dims (HF `[out, in]` -> ggml `[in, out]`; conv
/// `[OC, IC, K]` -> `[K, IC, OC]`). Buffer order is unchanged.
fn normalize_weight_dims(target_name: &str, source_shape: &[u64]) -> Vec<u64> {
    if target_name.ends_with(".weight") && source_shape.len() >= 2 {
        let mut dims = source_shape.to_vec();
        dims.reverse();
        dims
    } else {
        source_shape.to_vec()
    }
}

fn f32_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn make_write_tensor(
    target_name: String,
    target_dims: Vec<u64>,
    values: Vec<f32>,
    force_f32: bool,
    quantization: PackQuant,
    diagnostic_f32_storage: bool,
) -> Result<GgufWriteTensor, LocalSourceImportError> {
    if diagnostic_f32_storage {
        return Ok(GgufWriteTensor {
            name: target_name,
            dims: target_dims,
            tensor_type: GgufWriteTensorType::F32,
            data: f32_le_bytes(&values),
        });
    }
    let tensor_type = FIXTURE_TENSOR_QUANTIZATION_CONTRACT.import_write_type(
        &target_name,
        &target_dims,
        force_f32,
        quantization,
    );
    Ok(match tensor_type {
        Some(qtype) => {
            let quantized = quantize_f32_to_ggml_tensor_data(qtype, &target_dims, &values)
                .map_err(|error| {
                    validate_error(format!(
                        "omnilingual-llm quantization failed for '{target_name}' ({qtype:?}): {error}"
                    ))
                })?;
            GgufWriteTensor {
                name: target_name,
                dims: target_dims,
                tensor_type: qtype,
                data: quantized,
            }
        }
        None if force_f32 => GgufWriteTensor {
            name: target_name,
            dims: target_dims,
            tensor_type: GgufWriteTensorType::F32,
            data: f32_le_bytes(&values),
        },
        None => {
            let bits: Vec<u16> = values.iter().copied().map(f32_to_f16_bits).collect();
            GgufWriteTensor {
                name: target_name,
                dims: target_dims,
                tensor_type: GgufWriteTensorType::F16,
                data: encode_f16_bits_le(bits),
            }
        }
    })
}

fn fold_positional_conv(
    safetensors: &SafetensorsFile,
    config: &EncoderConfig,
    diagnostic_f32_storage: bool,
) -> Result<GgufWriteTensor, LocalSourceImportError> {
    let g_tensor = safetensors.tensor(POS_CONV_WEIGHT_G).ok_or_else(|| {
        validate_error(format!(
            "omnilingual-llm source missing '{POS_CONV_WEIGHT_G}'"
        ))
    })?;
    let v_tensor = safetensors.tensor(POS_CONV_WEIGHT_V).ok_or_else(|| {
        validate_error(format!(
            "omnilingual-llm source missing '{POS_CONV_WEIGHT_V}'"
        ))
    })?;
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
    // weight_g is [1,1,K]; flatten to [K] for the shared fold, whose norm
    // runs over (out_channels, in_per_group) per kernel position.
    let folded = fold_pos_conv_weight_norm(
        &weight_v,
        &weight_g,
        config.hidden,
        config.pos_in_per_group,
        config.pos_kernel,
    )
    .map_err(validate_error)?;
    let dims = vec![
        config.pos_kernel as u64,
        config.pos_in_per_group as u64,
        config.hidden as u64,
    ];
    if diagnostic_f32_storage {
        Ok(GgufWriteTensor {
            name: "enc.posconv.weight".to_string(),
            dims,
            tensor_type: GgufWriteTensorType::F32,
            data: f32_le_bytes(&folded),
        })
    } else {
        let bits: Vec<u16> = folded.iter().copied().map(f32_to_f16_bits).collect();
        Ok(GgufWriteTensor {
            name: "enc.posconv.weight".to_string(),
            dims,
            tensor_type: GgufWriteTensorType::F16,
            data: encode_f16_bits_le(bits),
        })
    }
}

fn build_runtime_tensors(
    safetensors: &SafetensorsFile,
    config: &EncoderConfig,
    quantization: PackQuant,
    diagnostic_f32_storage: bool,
) -> Result<Vec<GgufWriteTensor>, LocalSourceImportError> {
    let expected_names = expected_source_names(config);
    for expected in &expected_names {
        if safetensors.tensor(expected).is_none() {
            return Err(validate_error(format!(
                "omnilingual-llm source is missing tensor '{expected}'"
            )));
        }
    }
    let expected_name_set: BTreeSet<String> = expected_names.into_iter().collect();

    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for tensor in &safetensors.header().tensors {
        if !expected_name_set.contains(&tensor.name) {
            return Err(validate_error(format!(
                "omnilingual-llm source has unexpected tensor '{}' outside the encoder subset",
                tensor.name
            )));
        }
        if tensor.name == POS_CONV_WEIGHT_G || tensor.name == POS_CONV_WEIGHT_V {
            continue;
        }
        let Some(target_name) = remap_tensor_name(&tensor.name) else {
            return Err(validate_error(format!(
                "omnilingual-llm source tensor '{}' is outside the encoder subset",
                tensor.name
            )));
        };
        if !seen.insert(target_name.clone()) {
            return Err(validate_error(format!(
                "omnilingual-llm import mapped duplicate destination tensor '{target_name}'"
            )));
        }
        validate_source_shape(&target_name, &tensor.shape, config)?;
        let target_dims = normalize_weight_dims(&target_name, &tensor.shape);
        let data = safetensors.tensor_data(tensor)?;
        let values = decode_safetensors_payload_as_f32(&tensor.name, &tensor.dtype, data)?;
        let force_f32 = tensor_is_f32(&target_name);
        out.push(make_write_tensor(
            target_name,
            target_dims,
            values,
            force_f32,
            quantization,
            diagnostic_f32_storage,
        )?);
    }

    let folded = fold_positional_conv(safetensors, config, diagnostic_f32_storage)?;
    if !seen.insert("enc.posconv.weight".to_string()) {
        return Err(validate_error(
            "omnilingual-llm import produced a duplicate enc.posconv.weight".to_string(),
        ));
    }
    out.push(folded);
    Ok(out)
}

fn runtime_metadata(
    config: &EncoderConfig,
    model_id: &str,
    attention_heads: u32,
    head_dim: u32,
) -> BTreeMap<String, GgufWriteValue> {
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "openasr.model.id".to_string(),
        GgufWriteValue::String(model_id.to_string()),
    );
    let mut put_u32 = |key: &str, value: u32| {
        metadata.insert(key.to_string(), GgufWriteValue::U32(value));
    };
    put_u32("omnilingual_llm.n_layers", config.n_layers as u32);
    put_u32("omnilingual_llm.hidden_size", config.hidden as u32);
    put_u32("omnilingual_llm.n_heads", attention_heads);
    put_u32("omnilingual_llm.head_dim", head_dim);
    put_u32("omnilingual_llm.ffn_dim", config.ffn_dim as u32);
    put_u32("omnilingual_llm.n_fe_layers", config.fe_layers as u32);
    put_u32("omnilingual_llm.fe_channels", config.fe_channels as u32);
    put_u32("omnilingual_llm.proj_out_dim", config.proj_out as u32);
    put_u32("omnilingual_llm.pos_conv_kernel", config.pos_kernel as u32);
    put_u32(
        "omnilingual_llm.pos_conv_in_per_group",
        config.pos_in_per_group as u32,
    );
    put_u32(
        "omnilingual_llm.pos_conv_groups",
        (config.hidden / config.pos_in_per_group.max(1)) as u32,
    );
    metadata
}

/// Read the JSON array emitted by the tooling step and validate it.
pub(crate) fn read_omnilingual_llm_language_codes(
    path: &Path,
) -> Result<Vec<String>, LocalSourceImportError> {
    let bytes = std::fs::read(path).map_err(|error| {
        validate_error(format!(
            "omnilingual-llm language table cannot read '{}': {error}",
            path.display()
        ))
    })?;
    let codes: Vec<String> = serde_json::from_slice(&bytes).map_err(|error| {
        validate_error(format!(
            "omnilingual-llm language table '{}' is not a JSON string array: {error}",
            path.display()
        ))
    })?;
    validate_omnilingual_llm_language_codes(&codes).map_err(validate_error)?;
    Ok(codes)
}

/// Parse a SentencePiece `ModelProto` file into the family tokenizer model.
pub(crate) fn read_omnilingual_llm_tokenizer_model(
    path: &Path,
) -> Result<OmnilingualLlmTokenizerModel, LocalSourceImportError> {
    let data = std::fs::read(path).map_err(|error| {
        validate_error(format!(
            "omnilingual-llm tokenizer cannot read '{}': {error}",
            path.display()
        ))
    })?;
    parse_omnilingual_llm_tokenizer_model_bytes(&data).map_err(|error| {
        validate_error(format!(
            "omnilingual-llm tokenizer '{}': {error}",
            path.display()
        ))
    })
}

/// Convert an encoder-subset safetensors file into a verified pack through
/// the fixture registry. Tests pass
/// `omnilingual_llm_fixture_registry_for_test()`; production builtins are
/// never consulted for this architecture yet.
pub(crate) fn convert_omnilingual_llm_safetensors_to_runtime_pack(
    request: &OmnilingualLlmImportRequest,
    registry: OpenAsrArchitectureRegistry,
) -> Result<OmnilingualLlmImportResult, LocalSourceImportError> {
    validate_output_pack_extension(&request.output_root)?;
    let safetensors = SafetensorsFile::open(&request.safetensors_path)?;
    let config = infer_encoder_config(&safetensors)?;
    if request.attention_heads == 0
        || request.head_dim == 0
        || u64::from(request.attention_heads) * u64::from(request.head_dim) != config.hidden as u64
    {
        return Err(validate_error(format!(
            "attention geometry {}x{} does not cover hidden size {}",
            request.attention_heads, request.head_dim, config.hidden
        )));
    }
    let tensors = build_runtime_tensors(
        &safetensors,
        &config,
        request.quantization,
        request.diagnostic_f32_storage,
    )?;
    let metadata = runtime_metadata(
        &config,
        &request.model_id,
        request.attention_heads,
        request.head_dim,
    );

    let verified = OasrPackWriter::write_with_registry_for_test(
        &request.output_root,
        PackEnvelope::asr(FIXTURE_MODEL_ARCHITECTURE),
        metadata,
        &tensors,
        registry,
    )
    .map_err(|error| {
        validate_error(format!(
            "omnilingual-llm GGUF writer failed for '{}': {error}",
            request.output_root.display()
        ))
    })?;

    let tensor_count = verified.preflight().tensor_index().tensors().len();
    Ok(OmnilingualLlmImportResult {
        output_path: request.output_root.clone(),
        verified_pack: verified,
        tensor_count,
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::models::omnilingual_llm::omnilingual_llm_fixture_registry_for_test;

    /// Writes a minimal on-disk F32 safetensors file (8-byte LE header
    /// length, JSON header, raw tensor bytes), mirroring the firered
    /// importer test helper.
    fn write_minimal_safetensors(path: &Path, tensors: &[(&str, Vec<u64>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut blob = Vec::new();
        for (name, shape, values) in tensors {
            let start = blob.len();
            for value in values {
                blob.extend_from_slice(&value.to_le_bytes());
            }
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, blob.len()],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&blob);
        std::fs::write(path, file_bytes).unwrap();
    }

    fn values_for(shape: &[u64]) -> Vec<f32> {
        let count: u64 = shape.iter().product();
        vec![0.01; count as usize]
    }

    fn push(tensors: &mut Vec<(String, Vec<u64>, Vec<f32>)>, name: &str, shape: &[u64]) {
        tensors.push((name.to_string(), shape.to_vec(), values_for(shape)));
    }

    /// Tiny-dimension analogue of the real 423-tensor encoder subset:
    /// fe_channels=4, hidden=8, ffn=16, proj=16, 7 frontend layers,
    /// 24 encoder layers.
    fn synthetic_inventory() -> Vec<(String, Vec<u64>, Vec<f32>)> {
        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        for layer in 0..7 {
            let in_channels = if layer == 0 { 1 } else { 4 };
            push(
                &mut tensors,
                &format!("encoder_frontend.feature_extractor.layers.{layer}.conv.weight"),
                &[4, in_channels, 2],
            );
            push(
                &mut tensors,
                &format!("encoder_frontend.feature_extractor.layers.{layer}.conv.bias"),
                &[4],
            );
            push(
                &mut tensors,
                &format!("encoder_frontend.feature_extractor.layers.{layer}.layer_norm.weight"),
                &[4],
            );
            push(
                &mut tensors,
                &format!("encoder_frontend.feature_extractor.layers.{layer}.layer_norm.bias"),
                &[4],
            );
        }
        push(
            &mut tensors,
            "encoder_frontend.post_extract_layer_norm.weight",
            &[4],
        );
        push(
            &mut tensors,
            "encoder_frontend.post_extract_layer_norm.bias",
            &[4],
        );
        push(
            &mut tensors,
            "encoder_frontend.model_dim_proj.weight",
            &[8, 4],
        );
        push(&mut tensors, "encoder_frontend.model_dim_proj.bias", &[8]);
        push(&mut tensors, "encoder_frontend.pos_encoder.conv.bias", &[8]);
        push(
            &mut tensors,
            "encoder_frontend.pos_encoder.conv.weight_g",
            &[1, 1, 4],
        );
        push(
            &mut tensors,
            "encoder_frontend.pos_encoder.conv.weight_v",
            &[8, 2, 4],
        );

        push(&mut tensors, "encoder.layer_norm.weight", &[8]);
        push(&mut tensors, "encoder.layer_norm.bias", &[8]);
        for layer in 0..24 {
            let base = format!("encoder.layers.{layer}");
            push(
                &mut tensors,
                &format!("{base}.self_attn_layer_norm.weight"),
                &[8],
            );
            push(
                &mut tensors,
                &format!("{base}.self_attn_layer_norm.bias"),
                &[8],
            );
            for proj in ["q_proj", "k_proj", "v_proj", "output_proj"] {
                push(
                    &mut tensors,
                    &format!("{base}.self_attn.{proj}.weight"),
                    &[8, 8],
                );
                push(&mut tensors, &format!("{base}.self_attn.{proj}.bias"), &[8]);
            }
            push(&mut tensors, &format!("{base}.ffn_layer_norm.weight"), &[8]);
            push(&mut tensors, &format!("{base}.ffn_layer_norm.bias"), &[8]);
            push(
                &mut tensors,
                &format!("{base}.ffn.inner_proj.weight"),
                &[16, 8],
            );
            push(&mut tensors, &format!("{base}.ffn.inner_proj.bias"), &[16]);
            push(
                &mut tensors,
                &format!("{base}.ffn.output_proj.weight"),
                &[8, 16],
            );
            push(&mut tensors, &format!("{base}.ffn.output_proj.bias"), &[8]);
        }

        push(&mut tensors, "encoder_proj.weight", &[16, 8]);
        push(&mut tensors, "encoder_proj.bias", &[16]);
        tensors
    }

    fn write_inventory(directory: &Path, tensors: &[(String, Vec<u64>, Vec<f32>)]) -> PathBuf {
        let refs: Vec<(&str, Vec<u64>, Vec<f32>)> = tensors
            .iter()
            .map(|(name, shape, values)| (name.as_str(), shape.clone(), values.clone()))
            .collect();
        let path = directory.join("source.safetensors");
        write_minimal_safetensors(&path, &refs);
        path
    }

    fn request_for(source: &Path, output: &Path) -> OmnilingualLlmImportRequest {
        OmnilingualLlmImportRequest {
            safetensors_path: source.to_path_buf(),
            output_root: output.to_path_buf(),
            model_id: "omnilingual-llm-fixture".to_string(),
            quantization: PackQuant::Fp16,
            attention_heads: 2,
            head_dim: 4,
            diagnostic_f32_storage: false,
        }
    }

    #[test]
    fn importer_builds_verified_pack_with_422_runtime_tensors() {
        let directory = tempfile::tempdir().expect("tempdir");
        let inventory = synthetic_inventory();
        assert_eq!(inventory.len(), 423, "source subset must hold 423 tensors");
        let source = write_inventory(directory.path(), &inventory);
        let output = directory.path().join("imported.oasr");

        let result = convert_omnilingual_llm_safetensors_to_runtime_pack(
            &request_for(&source, &output),
            omnilingual_llm_fixture_registry_for_test(),
        )
        .expect("synthetic encoder subset imports through the test seam");
        assert_eq!(result.tensor_count, 422);
        assert_eq!(result.output_path, output);
        assert!(output.exists());

        let index = result.verified_pack.preflight().tensor_index();
        let names: Vec<&str> = index.tensors().iter().map(|t| t.name.as_str()).collect();
        assert!(
            names
                .iter()
                .all(|name| !name.contains("weight_g") && !name.contains("weight_v")),
            "weight-norm parameters must be folded away"
        );
        let count_prefix = |prefix: &str| names.iter().filter(|n| n.starts_with(prefix)).count();
        assert_eq!(count_prefix("enc.fe."), 28);
        assert_eq!(count_prefix("enc.blk."), 384);
        assert_eq!(count_prefix("enc.fp."), 4);
        assert_eq!(count_prefix("enc.posconv."), 2);
        assert_eq!(count_prefix("enc.norm."), 2);
        assert_eq!(count_prefix("enc.proj."), 2);

        let proj = index.get("enc.proj.weight").expect("projection weight");
        assert_eq!(proj.dims, vec![8, 16], "ggml dims reverse [out,in]");
        let posconv = index.get("enc.posconv.weight").expect("folded pos-conv");
        assert_eq!(
            posconv.dims,
            vec![4, 2, 8],
            "ggml dims [K, in_per_group, out]"
        );
        let fe0 = index.get("enc.fe.0.conv.weight").expect("frontend conv 0");
        assert_eq!(fe0.dims, vec![2, 1, 4]);
    }

    #[test]
    fn importer_rejects_tensors_outside_the_encoder_subset() {
        let directory = tempfile::tempdir().expect("tempdir");
        let mut inventory = synthetic_inventory();
        push(&mut inventory, "llama_decoder.embed_tokens.weight", &[4, 4]);
        let source = write_inventory(directory.path(), &inventory);
        let output = directory.path().join("imported.oasr");

        let error = convert_omnilingual_llm_safetensors_to_runtime_pack(
            &request_for(&source, &output),
            omnilingual_llm_fixture_registry_for_test(),
        )
        .expect_err("decoder tensors must fail closed");
        assert!(
            error.to_string().contains("outside the encoder subset"),
            "unexpected error: {error}"
        );
        assert!(!output.exists());
    }

    #[test]
    fn importer_rejects_unexpected_tensor_names() {
        let directory = tempfile::tempdir().expect("tempdir");
        let mut inventory = synthetic_inventory();
        push(&mut inventory, "encoder.layer_norm.extra", &[8]);
        let source = write_inventory(directory.path(), &inventory);
        let output = directory.path().join("imported.oasr");

        let error = convert_omnilingual_llm_safetensors_to_runtime_pack(
            &request_for(&source, &output),
            omnilingual_llm_fixture_registry_for_test(),
        )
        .expect_err("unexpected tensor names must fail closed");
        assert!(
            error
                .to_string()
                .contains("unexpected tensor 'encoder.layer_norm.extra'"),
            "unexpected error: {error}"
        );
        assert!(!output.exists());
    }

    #[test]
    fn importer_rejects_a_missing_encoder_tensor() {
        let directory = tempfile::tempdir().expect("tempdir");
        let mut inventory = synthetic_inventory();
        inventory.retain(|(name, _, _)| name != "encoder.layers.7.ffn.inner_proj.weight");
        assert_eq!(inventory.len(), 422);
        let source = write_inventory(directory.path(), &inventory);
        let output = directory.path().join("imported.oasr");

        let error = convert_omnilingual_llm_safetensors_to_runtime_pack(
            &request_for(&source, &output),
            omnilingual_llm_fixture_registry_for_test(),
        )
        .expect_err("a missing encoder tensor must fail closed");
        assert!(
            error
                .to_string()
                .contains("encoder.layers.7.ffn.inner_proj.weight"),
            "unexpected error: {error}"
        );
        assert!(!output.exists());
    }

    #[test]
    fn importer_rejects_a_wrong_projection_shape() {
        let directory = tempfile::tempdir().expect("tempdir");
        let mut inventory = synthetic_inventory();
        for (name, shape, values) in &mut inventory {
            if name == "encoder_proj.weight" {
                *shape = vec![8, 8];
                *values = values_for(shape);
            }
        }
        let source = write_inventory(directory.path(), &inventory);
        let output = directory.path().join("imported.oasr");

        let error = convert_omnilingual_llm_safetensors_to_runtime_pack(
            &request_for(&source, &output),
            omnilingual_llm_fixture_registry_for_test(),
        )
        .expect_err("a wrong projection shape must fail closed");
        assert!(
            error.to_string().contains("enc.proj.weight"),
            "unexpected error: {error}"
        );
        assert!(!output.exists());
    }
}
