//! Local, network-free conversion of public Cohere Transcribe 2 checkpoints.
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::Deserialize;

use crate::VerifiedPack;
use crate::arch::{COHERE_V2_GGML_ARCHITECTURE_ID, hparams};
use crate::audio::nemo_filterbank::{FE_MEL_FB, FE_WINDOW};
use crate::ggml_runtime::{GgufWriteTensor, GgufWriteTensorType, quantize_f32_to_ggml_tensor_data};
use crate::models::cohere_v2::runtime_contract::{
    COHERE_V2_COMPACT_CONFORMER_POINTWISE_LAYOUT_VERSION_KEY,
    COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY,
};
use crate::models::local_source_import::{
    LocalSourceImportError, SafetensorsFile, compose_model_id, decode_safetensors_payload_as_f32,
    encode_mapped_tensor, f32_tensor, read_source_json_file, tensor_element_count, validate_error,
    validate_output_pack_extension,
};
use crate::models::oasr_metadata::{
    OasrMetadataBuilder, OasrPackWriter, PackEnvelope, TOKENIZER_GGML_MODEL_KEY,
    TOKENIZER_GGML_TOKENS_KEY,
};
use crate::models::pack_quant::{PackQuant, QuantizedAxis, TensorQuantizationContract, TensorRole};

pub type CohereV2LocalSourceError = LocalSourceImportError;
pub type CohereV2RuntimeQuantizationMode = PackQuant;
const CONFIG: &str = "config.json";
const PROCESSOR: &str = "processor_config.json";
const TOKENIZER: &str = "tokenizer.json";
const WEIGHTS: &str = "model.safetensors";
const FUSED_PROJECTIONS_LAYOUT_VERSION: u32 = 2;
const COMPACT_CONFORMER_POINTWISE_LAYOUT_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CohereV2LocalSourceImportRequest {
    pub source_root: PathBuf,
    pub output_root: PathBuf,
    pub package_id: String,
    pub package_variant: Option<String>,
    pub source_name: String,
    pub source_revision: String,
    pub license_name: String,
    pub license_source: String,
    pub quantization: CohereV2RuntimeQuantizationMode,
}
#[derive(Debug, Clone, PartialEq)]
pub struct CohereV2LocalSourceImportResult {
    pub output_path: PathBuf,
    pub verified_pack: VerifiedPack,
    pub model_id: String,
    pub tensor_count: usize,
}
#[derive(Deserialize)]
struct Config {
    model_type: String,
    vocab_size: usize,
    decoder_start_token_id: usize,
    eos_token_id: usize,
    bos_token_id: usize,
    pad_token_id: usize,
    tie_word_embeddings: bool,
    encoder_config: Encoder,
    decoder_config: Decoder,
}
#[derive(Deserialize)]
struct Encoder {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    conv_kernel_size: usize,
    subsampling_factor: usize,
    subsampling_conv_channels: usize,
    hidden_act: String,
    attention_bias: bool,
    mlp_bias: bool,
    rms_norm_eps: f64,
    rope_parameters: Rope,
    convolution_bias: bool,
    feed_forward_residual_scale: f64,
    qk_norm: bool,
    subsampling_act: String,
}
#[derive(Deserialize)]
struct Decoder {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    hidden_act: String,
    attention_bias: bool,
    mlp_bias: bool,
    rms_norm_eps: f64,
    rope_parameters: Rope,
}
#[derive(Deserialize)]
struct Processor {
    feature_extractor: FeatureExtractor,
}
#[derive(Deserialize)]
struct FeatureExtractor {
    feature_size: usize,
    sampling_rate: u32,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    preemphasis: f64,
    dither: f64,
}
#[derive(Deserialize)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
}
#[derive(Deserialize)]
struct Tokenizer {
    model: TokenizerModel,
}
#[derive(Deserialize)]
struct TokenizerModel {
    vocab: BTreeMap<String, usize>,
}

pub fn convert_local_cohere_v2_source_to_runtime_pack(
    request: &CohereV2LocalSourceImportRequest,
) -> Result<CohereV2LocalSourceImportResult, CohereV2LocalSourceError> {
    validate_request(request)?;
    if !matches!(
        request.quantization,
        PackQuant::Fp16 | PackQuant::Q8_0 | PackQuant::Q4_K
    ) {
        return Err(validate_error(format!(
            "cohere-v2 local-source converter supports fp16, q8_0 and q4_k, not {:?}",
            request.quantization
        )));
    }
    let config: Config = read_source_json_file(&request.source_root, CONFIG)?;
    let processor: Processor = read_source_json_file(&request.source_root, PROCESSOR)?;
    if config.model_type != hparams::COHERE_V2_ARCHITECTURE_VALUE {
        return Err(validate_error(format!(
            "cohere-v2 config model_type must be cohere_asr_v2, got '{}'",
            config.model_type
        )));
    }
    validate_config(&config, &processor.feature_extractor)?;
    let tokenizer: Tokenizer = read_source_json_file(&request.source_root, TOKENIZER)?;
    let tokens = vocab_tokens(&tokenizer.model.vocab, config.vocab_size)?;
    let weights = SafetensorsFile::open(request.source_root.join(WEIGHTS))?;
    let tensors = fuse_new_layout_tensors(
        read_mapped_tensors(&weights, request.quantization)?,
        &config,
    )?;
    let model_id = compose_model_id(&request.package_id, request.package_variant.as_deref());
    let verified = OasrPackWriter::write(
        &request.output_root,
        PackEnvelope::asr(COHERE_V2_GGML_ARCHITECTURE_ID),
        metadata(
            &config,
            &processor.feature_extractor,
            request,
            &model_id,
            &tokens,
            request.quantization,
        )?,
        &tensors,
    )
    .map_err(|e| validate_error(format!("cohere-v2 OASR writer failed: {e}")))?;
    Ok(CohereV2LocalSourceImportResult {
        output_path: request.output_root.clone(),
        tensor_count: verified.preflight().tensor_index().tensors().len(),
        verified_pack: verified,
        model_id,
    })
}

fn read_mapped_tensors(
    source: &SafetensorsFile,
    quant: PackQuant,
) -> Result<Vec<GgufWriteTensor>, LocalSourceImportError> {
    let mut names = BTreeSet::new();
    let mut out = Vec::new();
    for tensor in &source.header().tensors {
        let Some((name, dims, f32_required)) = map_tensor(&tensor.name, &tensor.shape, quant)?
        else {
            continue;
        };
        if !names.insert(name.clone()) {
            return Err(validate_error(format!(
                "cohere-v2 source maps duplicate target '{name}'"
            )));
        }
        let data = source.tensor_data(tensor)?;
        let typ = quant_type(&name, &dims, f32_required, quant);
        out.push(if let Some(typ) = typ {
            let values = decode_safetensors_payload_as_f32(&tensor.name, &tensor.dtype, data)?;
            if values.len() != tensor_element_count(&tensor.name, &dims)? {
                return Err(validate_error(format!(
                    "cohere-v2 tensor '{}' shape/value mismatch",
                    tensor.name
                )));
            }
            let data = quantize_f32_to_ggml_tensor_data(typ, &dims, &values).map_err(|e| {
                validate_error(format!(
                    "cohere-v2 quantization failed for '{}': {e}",
                    tensor.name
                ))
            })?;
            GgufWriteTensor {
                name,
                dims,
                tensor_type: typ,
                data,
            }
        } else {
            encode_mapped_tensor("cohere-v2", tensor, data, name, dims, None, f32_required)?
        });
    }
    Ok(out)
}

/// Materialize the new encoder/decoder projection layout without changing a
/// component's storage representation.  GGML's rows are the final dimension
/// of these reversed 2-D shapes, so appending the already-materialized data
/// preserves each original row, including its quantization scales.
fn fuse_new_layout_tensors(
    tensors: Vec<GgufWriteTensor>,
    config: &Config,
) -> Result<Vec<GgufWriteTensor>, LocalSourceImportError> {
    let mut by_name = BTreeMap::new();
    for tensor in tensors {
        if by_name.insert(tensor.name.clone(), tensor).is_some() {
            return Err(validate_error(
                "cohere-v2 fused layout received duplicate tensor name",
            ));
        }
    }
    for layer in 0..config.encoder_config.num_hidden_layers {
        let prefix = format!("enc.blk.{layer}");
        fuse_named_tensors(
            &mut by_name,
            format!("{prefix}.ff1.gate_up.weight"),
            &[
                format!("{prefix}.ff1.gate.weight"),
                format!("{prefix}.ff1.up.weight"),
            ],
        )?;
        fuse_named_tensors(
            &mut by_name,
            format!("{prefix}.ff1.gate_up.bias"),
            &[
                format!("{prefix}.ff1.gate.bias"),
                format!("{prefix}.ff1.up.bias"),
            ],
        )?;
        fuse_named_tensors(
            &mut by_name,
            format!("{prefix}.ff2.gate_up.weight"),
            &[
                format!("{prefix}.ff2.gate.weight"),
                format!("{prefix}.ff2.up.weight"),
            ],
        )?;
        fuse_named_tensors(
            &mut by_name,
            format!("{prefix}.ff2.gate_up.bias"),
            &[
                format!("{prefix}.ff2.gate.bias"),
                format!("{prefix}.ff2.up.bias"),
            ],
        )?;
        fuse_named_tensors(
            &mut by_name,
            format!("{prefix}.attn.qkv.weight"),
            &[
                format!("{prefix}.attn.q.weight"),
                format!("{prefix}.attn.k.weight"),
                format!("{prefix}.attn.v.weight"),
            ],
        )?;
        fold_encoder_convolution_constants(&mut by_name, &prefix)?;
    }
    for layer in 0..config.decoder_config.num_hidden_layers {
        let block_prefix = format!("dec.blk.{layer}");
        let prefix = format!("{block_prefix}.ffn");
        fuse_named_tensors(
            &mut by_name,
            format!("{prefix}.gate_up.weight"),
            &[
                format!("{prefix}.gate.weight"),
                format!("{prefix}.up.weight"),
            ],
        )?;
        fuse_named_tensors(
            &mut by_name,
            format!("{block_prefix}.self.qkv.weight"),
            &[
                format!("{block_prefix}.self.q.weight"),
                format!("{block_prefix}.self.k.weight"),
                format!("{block_prefix}.self.v.weight"),
            ],
        )?;
        fuse_named_tensors(
            &mut by_name,
            format!("{block_prefix}.cross.kv.weight"),
            &[
                format!("{block_prefix}.cross.k.weight"),
                format!("{block_prefix}.cross.v.weight"),
            ],
        )?;
    }
    Ok(by_name.into_values().collect())
}

fn fuse_named_tensors(
    by_name: &mut BTreeMap<String, GgufWriteTensor>,
    fused_name: String,
    component_names: &[String],
) -> Result<(), LocalSourceImportError> {
    let mut components = Vec::with_capacity(component_names.len());
    for name in component_names {
        components.push(by_name.remove(name).ok_or_else(|| {
            validate_error(format!(
                "cohere-v2 fused tensor '{fused_name}' is missing component '{name}'"
            ))
        })?);
    }
    let first = components.first().ok_or_else(|| {
        validate_error(format!(
            "cohere-v2 fused tensor '{fused_name}' has no components"
        ))
    })?;
    if first.dims.len() > 2 || first.dims.is_empty() {
        return Err(validate_error(format!(
            "cohere-v2 fused tensor '{fused_name}' components must be vectors or matrices"
        )));
    }
    let mut dims = first.dims.clone();
    let output_axis = dims.len() - 1;
    dims[output_axis] = 0;
    let tensor_type = first.tensor_type;
    let mut data = Vec::new();
    for component in components {
        if component.tensor_type != tensor_type {
            return Err(validate_error(format!(
                "cohere-v2 fused tensor '{fused_name}' components have incompatible storage types"
            )));
        }
        if component.dims.len() != dims.len() || (dims.len() == 2 && component.dims[0] != dims[0]) {
            return Err(validate_error(format!(
                "cohere-v2 fused tensor '{fused_name}' components have incompatible shapes"
            )));
        }
        dims[output_axis] = dims[output_axis]
            .checked_add(component.dims[output_axis])
            .ok_or_else(|| {
                validate_error(format!(
                    "cohere-v2 fused tensor '{fused_name}' output width overflows"
                ))
            })?;
        data.extend_from_slice(&component.data);
    }
    if by_name
        .insert(
            fused_name.clone(),
            GgufWriteTensor {
                name: fused_name.clone(),
                dims,
                tensor_type,
                data,
            },
        )
        .is_some()
    {
        return Err(validate_error(format!(
            "cohere-v2 fused tensor '{fused_name}' conflicts with an existing tensor"
        )));
    }
    Ok(())
}

fn fold_encoder_convolution_constants(
    by_name: &mut BTreeMap<String, GgufWriteTensor>,
    prefix: &str,
) -> Result<(), LocalSourceImportError> {
    let dw_bias = take_f32_vector(by_name, &format!("{prefix}.conv.dw.bias"))?;
    let gamma = take_f32_vector(by_name, &format!("{prefix}.conv.bn.weight"))?;
    let beta = take_f32_vector(by_name, &format!("{prefix}.conv.bn.bias"))?;
    let mean = take_f32_vector(by_name, &format!("{prefix}.conv.bn.mean"))?;
    let variance = take_f32_vector(by_name, &format!("{prefix}.conv.bn.var"))?;
    let channels = usize::try_from(dw_bias.dims[0]).map_err(|_| {
        validate_error(format!(
            "cohere-v2 {prefix}.conv depthwise bias channels do not fit usize"
        ))
    })?;
    for (name, tensor) in [
        ("bn.weight", &gamma),
        ("bn.bias", &beta),
        ("bn.mean", &mean),
        ("bn.var", &variance),
    ] {
        if tensor.dims != vec![channels as u64] {
            return Err(validate_error(format!(
                "cohere-v2 {prefix}.conv.{name} does not match depthwise bias channels"
            )));
        }
    }
    let dw_bias = f32_values(&dw_bias)?;
    let gamma = f32_values(&gamma)?;
    let beta = f32_values(&beta)?;
    let mean = f32_values(&mean)?;
    let variance = f32_values(&variance)?;
    let mut scale = Vec::with_capacity(channels);
    let mut offset = Vec::with_capacity(channels);
    for channel in 0..channels {
        let values = [
            dw_bias[channel],
            gamma[channel],
            beta[channel],
            mean[channel],
            variance[channel],
        ];
        if values.iter().any(|value| !value.is_finite()) || variance[channel] < 0.0 {
            return Err(validate_error(format!(
                "cohere-v2 {prefix}.conv batch-norm constants must be finite with non-negative variance"
            )));
        }
        let folded_scale = gamma[channel] / (variance[channel] + 1e-5).sqrt();
        let folded_offset = (dw_bias[channel] - mean[channel]) * folded_scale + beta[channel];
        if !folded_scale.is_finite() || !folded_offset.is_finite() {
            return Err(validate_error(format!(
                "cohere-v2 {prefix}.conv folded batch-norm constants must be finite"
            )));
        }
        scale.push(folded_scale);
        offset.push(folded_offset);
    }
    insert_f32_vector(by_name, format!("{prefix}.conv.bn.scale"), scale)?;
    insert_f32_vector(by_name, format!("{prefix}.conv.bn.offset"), offset)
}

fn take_f32_vector(
    by_name: &mut BTreeMap<String, GgufWriteTensor>,
    name: &str,
) -> Result<GgufWriteTensor, LocalSourceImportError> {
    let tensor = by_name.remove(name).ok_or_else(|| {
        validate_error(format!("cohere-v2 fused layout is missing tensor '{name}'"))
    })?;
    if tensor.tensor_type != GgufWriteTensorType::F32 || tensor.dims.len() != 1 {
        return Err(validate_error(format!(
            "cohere-v2 fused layout tensor '{name}' must be an f32 vector"
        )));
    }
    Ok(tensor)
}

fn f32_values(tensor: &GgufWriteTensor) -> Result<Vec<f32>, LocalSourceImportError> {
    let element_count = usize::try_from(tensor.dims[0]).map_err(|_| {
        validate_error(format!(
            "cohere-v2 f32 tensor '{}' length does not fit usize",
            tensor.name
        ))
    })?;
    let expected_bytes = element_count
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            validate_error(format!(
                "cohere-v2 f32 tensor '{}' byte length overflows usize",
                tensor.name
            ))
        })?;
    if tensor.data.len() != expected_bytes {
        return Err(validate_error(format!(
            "cohere-v2 f32 tensor '{}' byte length does not match its shape",
            tensor.name
        )));
    }
    Ok(tensor
        .data
        .chunks_exact(std::mem::size_of::<f32>())
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 chunk size is exact")))
        .collect())
}

fn insert_f32_vector(
    by_name: &mut BTreeMap<String, GgufWriteTensor>,
    name: String,
    values: Vec<f32>,
) -> Result<(), LocalSourceImportError> {
    let tensor = f32_tensor(name.clone(), vec![values.len() as u64], &values);
    if by_name.insert(name.clone(), tensor).is_some() {
        return Err(validate_error(format!(
            "cohere-v2 folded tensor '{name}' conflicts with an existing tensor"
        )));
    }
    Ok(())
}

fn map_tensor(
    source: &str,
    shape: &[u64],
    quant: PackQuant,
) -> Result<Option<(String, Vec<u64>, bool)>, LocalSourceImportError> {
    if source == "preprocessor.featurizer.fb" {
        if shape.len() != 3 || shape[0] != 1 {
            return Err(validate_error(format!(
                "cohere-v2 mel filterbank must be [1,n_mels,n_fft_bins], got {shape:?}"
            )));
        }
        return Ok(Some((FE_MEL_FB.into(), vec![shape[2], shape[1]], true)));
    }
    if source == "preprocessor.featurizer.window" {
        return Ok(Some((FE_WINDOW.into(), shape.to_vec(), true)));
    }
    if let Some(tail) = source.strip_prefix("encoder.pre_encode.conv.") {
        return Ok(Some(mapped(format!("enc.pre.conv.{tail}"), shape)));
    }
    let fixed = match source {
        "encoder.pre_encode.out.weight" => "enc.pre.out.weight",
        "encoder.pre_encode.out.bias" => "enc.pre.out.bias",
        "encoder.final_norm.weight" => "enc.final_norm.weight",
        "transf_decoder._decoder.encoder_bridge.weight" => "dec.bridge.weight",
        "transf_decoder._decoder.final_norm.weight" => "dec.final_norm.weight",
        _ => "",
    };
    if source == "transf_decoder._decoder.embedding.token_embedding.weight" {
        // HF stores this tied embedding [vocab, d_model]; GGUF reads [d_model, vocab].
        return Ok(Some(mapped("dec.emb.weight".into(), shape)));
    }
    if !fixed.is_empty() {
        return Ok(Some(mapped(fixed.into(), shape)));
    }
    if let Some(rest) = source.strip_prefix("encoder.layers.") {
        let (layer, tail) = layer_tail(rest)?;
        if matches!(
            tail,
            "conv.pointwise_conv1.weight" | "conv.pointwise_conv2.weight"
        ) && quant == PackQuant::Q4_K
        {
            let output = if tail == "conv.pointwise_conv1.weight" {
                "pw1"
            } else {
                "pw2"
            };
            return Ok(Some(compact_pointwise_weight(layer, output, shape)?));
        }
        let tail = match tail {
            "norm_feed_forward1.weight" => "ff1.norm.weight",
            "norm_self_att.weight" => "attn.norm.weight",
            "norm_conv.weight" => "conv.norm.weight",
            "norm_feed_forward2.weight" => "ff2.norm.weight",
            "feed_forward1.gate_proj.weight" => "ff1.gate.weight",
            "feed_forward1.gate_proj.bias" => "ff1.gate.bias",
            "feed_forward1.up_proj.weight" => "ff1.up.weight",
            "feed_forward1.up_proj.bias" => "ff1.up.bias",
            "feed_forward1.down_proj.weight" => "ff1.down.weight",
            "feed_forward1.down_proj.bias" => "ff1.down.bias",
            "feed_forward2.gate_proj.weight" => "ff2.gate.weight",
            "feed_forward2.gate_proj.bias" => "ff2.gate.bias",
            "feed_forward2.up_proj.weight" => "ff2.up.weight",
            "feed_forward2.up_proj.bias" => "ff2.up.bias",
            "feed_forward2.down_proj.weight" => "ff2.down.weight",
            "feed_forward2.down_proj.bias" => "ff2.down.bias",
            "self_attn.q_norm.weight" => "attn.q_norm.weight",
            "self_attn.k_norm.weight" => "attn.k_norm.weight",
            "self_attn.linear_q.weight" => "attn.q.weight",
            "self_attn.linear_k.weight" => "attn.k.weight",
            "self_attn.linear_v.weight" => "attn.v.weight",
            "self_attn.linear_out.weight" => "attn.out.weight",
            "self_attn.linear_out.bias" => "attn.out.bias",
            "conv.pointwise_conv1.weight" => "conv.pw1.weight",
            "conv.pointwise_conv1.bias" => "conv.pw1.bias",
            "conv.depthwise_conv.weight" => "conv.dw.weight",
            "conv.depthwise_conv.bias" => "conv.dw.bias",
            "conv.pointwise_conv2.weight" => "conv.pw2.weight",
            "conv.pointwise_conv2.bias" => "conv.pw2.bias",
            "conv.batch_norm.weight" => "conv.bn.weight",
            "conv.batch_norm.bias" => "conv.bn.bias",
            "conv.batch_norm.running_mean" => "conv.bn.mean",
            "conv.batch_norm.running_var" => "conv.bn.var",
            "conv.batch_norm.num_batches_tracked" => return Ok(None),
            _ => return Ok(None),
        };
        return Ok(Some(mapped(format!("enc.blk.{layer}.{tail}"), shape)));
    }
    if let Some(rest) = source.strip_prefix("transf_decoder._decoder.layers.") {
        let (layer, tail) = layer_tail(rest)?;
        let tail = match tail {
            "self_norm.weight" => "self.norm.weight",
            "cross_norm.weight" => "cross.norm.weight",
            "ffn_norm.weight" => "ffn.norm.weight",
            "self_attention.q_norm.weight" => "self.q_norm.weight",
            "self_attention.k_norm.weight" => "self.k_norm.weight",
            "self_attention.q_proj.weight" => "self.q.weight",
            "self_attention.k_proj.weight" => "self.k.weight",
            "self_attention.v_proj.weight" => "self.v.weight",
            "self_attention.o_proj.weight" => "self.o.weight",
            "cross_attention.q_norm.weight" => "cross.q_norm.weight",
            "cross_attention.k_norm.weight" => "cross.k_norm.weight",
            "cross_attention.q_proj.weight" => "cross.q.weight",
            "cross_attention.k_proj.weight" => "cross.k.weight",
            "cross_attention.v_proj.weight" => "cross.v.weight",
            "cross_attention.o_proj.weight" => "cross.o.weight",
            "ffn.gate_proj.weight" => "ffn.gate.weight",
            "ffn.up_proj.weight" => "ffn.up.weight",
            "ffn.down_proj.weight" => "ffn.down.weight",
            _ => return Ok(None),
        };
        return Ok(Some(mapped(format!("dec.blk.{layer}.{tail}"), shape)));
    }
    Ok(None)
}
fn mapped(name: String, shape: &[u64]) -> (String, Vec<u64>, bool) {
    let mut dims = shape.to_vec();
    if dims.len() >= 2 {
        dims.reverse();
    }
    let f32_required = name == "enc.final_norm.weight"
        || name == "dec.final_norm.weight"
        || name.ends_with(".bias")
        || name.contains(".norm.")
        || name.contains(".q_norm.")
        || name.contains(".k_norm.")
        || name.contains(".bn.");
    (name, dims, f32_required)
}
fn layer_tail(value: &str) -> Result<(usize, &str), LocalSourceImportError> {
    let (index, tail) = value
        .split_once('.')
        .ok_or_else(|| validate_error(format!("invalid cohere-v2 layer tensor '{value}'")))?;
    Ok((
        index
            .parse()
            .map_err(|e| validate_error(format!("invalid cohere-v2 layer index '{index}': {e}")))?,
        tail,
    ))
}
fn quant_type(
    name: &str,
    dims: &[u64],
    f32_required: bool,
    quant: PackQuant,
) -> Option<GgufWriteTensorType> {
    if f32_required
        || quant == PackQuant::Fp16
        || (name.contains(".conv.") && !is_compact_pointwise_weight(name))
        || dims.len() != 2
        || !name.ends_with(".weight")
    {
        return None;
    }
    TENSOR_QUANTIZATION_CONTRACT.target_write_type(name, dims, quant)
}
pub(crate) const TENSOR_QUANTIZATION_CONTRACT: TensorQuantizationContract =
    TensorQuantizationContract::SemanticRolesV1 {
        model_architecture: COHERE_V2_GGML_ARCHITECTURE_ID,
        classify: classify_cohere_v2_quant_tensor_role,
        quantized_axis: QuantizedAxis::First,
    };
fn classify_cohere_v2_quant_tensor_role(name: &str) -> TensorRole {
    if is_request_quantizable_encoder_matrix(name) {
        TensorRole::RequestQuantizableAcousticMatrix
    } else if name.starts_with("enc.") && name.ends_with(".weight") {
        TensorRole::AcousticEncoderMatrix
    } else if name.ends_with(".weight") {
        TensorRole::TextDecoderMatrix
    } else {
        TensorRole::NonQuantizable
    }
}

fn is_compact_pointwise_weight(name: &str) -> bool {
    name.starts_with("enc.blk.")
        && matches!(
            name.rsplit_once('.'),
            Some((prefix, "weight"))
                if prefix.ends_with(".conv.pw1") || prefix.ends_with(".conv.pw2")
        )
}

fn is_request_quantizable_encoder_matrix(name: &str) -> bool {
    name.starts_with("enc.")
        && name.ends_with(".weight")
        && !name.starts_with("enc.pre.conv.")
        && !name.contains(".conv.dw.")
}

fn compact_pointwise_weight(
    layer: usize,
    output: &str,
    shape: &[u64],
) -> Result<(String, Vec<u64>, bool), LocalSourceImportError> {
    let [cout, cin, 1] = *shape else {
        return Err(validate_error(format!(
            "cohere-v2 compact conformer pointwise weight must be [cout,cin,1], got {shape:?}"
        )));
    };
    if cin == 0 || cout == 0 {
        return Err(validate_error(
            "cohere-v2 compact conformer pointwise dimensions must be positive",
        ));
    }
    Ok((
        format!("enc.blk.{layer}.conv.{output}.weight"),
        vec![cin, cout],
        false,
    ))
}

fn metadata(
    config: &Config,
    processor: &FeatureExtractor,
    req: &CohereV2LocalSourceImportRequest,
    model_id: &str,
    tokens: &[String],
    quant: PackQuant,
) -> Result<BTreeMap<String, crate::ggml_runtime::GgufWriteValue>, LocalSourceImportError> {
    let e = &config.encoder_config;
    let d = &config.decoder_config;
    if e.num_attention_heads == 0 || !e.hidden_size.is_multiple_of(e.num_attention_heads) {
        return Err(validate_error("cohere-v2 encoder dimensions are invalid"));
    }
    let u = |name: &str, value: usize| {
        u32::try_from(value)
            .map_err(|_| validate_error(format!("cohere-v2 {name} does not fit u32")))
    };
    let mut metadata = OasrMetadataBuilder::new()
        .str("openasr.model.id", model_id)
        .str("openasr.provenance.source_name", &req.source_name)
        .str("openasr.provenance.source_revision", &req.source_revision)
        .str("openasr.license.name", &req.license_name)
        .str("openasr.license.source", &req.license_source)
        .str(TOKENIZER_GGML_MODEL_KEY, "llama")
        .string_array(TOKENIZER_GGML_TOKENS_KEY, tokens)
        .u32(
            hparams::COHERE_V2_VOCAB_SIZE_KEY,
            u("vocab_size", config.vocab_size)?,
        )
        .u32(
            hparams::COHERE_V2_ENCODER_LAYERS_KEY,
            u("encoder layers", e.num_hidden_layers)?,
        )
        .u32(
            hparams::COHERE_V2_ENCODER_D_MODEL_KEY,
            u("encoder d_model", e.hidden_size)?,
        )
        .u32(
            hparams::COHERE_V2_ENCODER_HEADS_KEY,
            u("encoder heads", e.num_attention_heads)?,
        )
        .u32(
            hparams::COHERE_V2_ENCODER_HEAD_DIM_KEY,
            u("encoder head_dim", e.hidden_size / e.num_attention_heads)?,
        )
        .u32(
            hparams::COHERE_V2_ENCODER_FFN_DIM_KEY,
            u("encoder ffn", e.intermediate_size)?,
        )
        .u32(
            hparams::COHERE_V2_ENCODER_CONV_KERNEL_KEY,
            u("encoder conv", e.conv_kernel_size)?,
        )
        .u32(
            hparams::COHERE_V2_ENCODER_SUBSAMPLING_CHANNELS_KEY,
            u("encoder subsampling channels", e.subsampling_conv_channels)?,
        )
        .u32(
            hparams::COHERE_V2_ENCODER_SUBSAMPLING_FACTOR_KEY,
            u("encoder subsampling factor", e.subsampling_factor)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_LAYERS_KEY,
            u("decoder layers", d.num_hidden_layers)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_D_MODEL_KEY,
            u("decoder d_model", d.hidden_size)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_HEADS_KEY,
            u("decoder heads", d.num_attention_heads)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_KV_HEADS_KEY,
            u("decoder kv heads", d.num_key_value_heads)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_HEAD_DIM_KEY,
            u("decoder head_dim", d.head_dim)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_FFN_DIM_KEY,
            u("decoder ffn", d.intermediate_size)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_MAX_CONTEXT_KEY,
            u("decoder max context", d.max_position_embeddings)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_START_TOKEN_ID_KEY,
            u("decoder start", config.decoder_start_token_id)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_EOS_TOKEN_ID_KEY,
            u("decoder eos", config.eos_token_id)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_BOS_TOKEN_ID_KEY,
            u("decoder bos", config.bos_token_id)?,
        )
        .u32(
            hparams::COHERE_V2_DECODER_PAD_TOKEN_ID_KEY,
            u("decoder pad", config.pad_token_id)?,
        )
        .u32(
            hparams::COHERE_V2_AUDIO_SAMPLE_RATE_KEY,
            processor.sampling_rate,
        )
        .u32(
            hparams::COHERE_V2_AUDIO_MELS_COUNT_KEY,
            u("audio mels", processor.feature_size)?,
        )
        .u32(
            hparams::COHERE_V2_AUDIO_N_FFT_KEY,
            u("audio fft", processor.n_fft)?,
        )
        .u32(
            hparams::COHERE_V2_AUDIO_HOP_LENGTH_KEY,
            u("audio hop", processor.hop_length)?,
        )
        .u32(
            hparams::COHERE_V2_AUDIO_WIN_LENGTH_KEY,
            u("audio window", processor.win_length)?,
        )
        .u32(
            COHERE_V2_FUSED_PROJECTIONS_LAYOUT_VERSION_KEY,
            FUSED_PROJECTIONS_LAYOUT_VERSION,
        );
    if quant == PackQuant::Q4_K {
        metadata = metadata.u32(
            COHERE_V2_COMPACT_CONFORMER_POINTWISE_LAYOUT_VERSION_KEY,
            COMPACT_CONFORMER_POINTWISE_LAYOUT_VERSION,
        );
    }
    Ok(metadata.build_family_metadata())
}
fn vocab_tokens(
    vocab: &BTreeMap<String, usize>,
    size: usize,
) -> Result<Vec<String>, LocalSourceImportError> {
    let mut out = vec![String::new(); size];
    for (token, &id) in vocab {
        let slot = out.get_mut(id).ok_or_else(|| {
            validate_error(format!(
                "cohere-v2 tokenizer id {id} exceeds vocab_size {size}"
            ))
        })?;
        if !slot.is_empty() {
            return Err(validate_error(format!(
                "cohere-v2 tokenizer duplicates id {id}"
            )));
        }
        *slot = token.clone();
    }
    if out.iter().any(String::is_empty) {
        return Err(validate_error("cohere-v2 tokenizer vocabulary is sparse"));
    }
    Ok(out)
}
fn validate_config(c: &Config, p: &FeatureExtractor) -> Result<(), LocalSourceImportError> {
    for (n, v) in [
        ("vocab", c.vocab_size),
        ("encoder layers", c.encoder_config.num_hidden_layers),
        ("encoder hidden", c.encoder_config.hidden_size),
        ("decoder layers", c.decoder_config.num_hidden_layers),
        ("decoder hidden", c.decoder_config.hidden_size),
        ("mel bins", p.feature_size),
        ("fft", p.n_fft),
        ("hop", p.hop_length),
        ("window", p.win_length),
    ] {
        if v == 0 {
            return Err(validate_error(format!("cohere-v2 {n} must be positive")));
        }
    }
    if p.sampling_rate == 0 {
        return Err(validate_error("cohere-v2 sample rate must be positive"));
    }
    let e = &c.encoder_config;
    let d = &c.decoder_config;
    if !c.tie_word_embeddings
        || e.hidden_act != "silu"
        || d.hidden_act != "silu"
        || e.attention_bias
        || d.attention_bias
        || !e.mlp_bias
        || d.mlp_bias
        || !e.convolution_bias
        || !e.qk_norm
        || e.subsampling_act != "silu"
        || e.rope_parameters.rope_type != "default"
        || d.rope_parameters.rope_type != "default"
        || e.rope_parameters.rope_theta != 10_000.0
        || d.rope_parameters.rope_theta != 10_000.0
        || e.feed_forward_residual_scale != 0.5
        || e.rms_norm_eps != 2.441_406_25e-10
        || d.rms_norm_eps != 2.441_406_25e-10
        || c.bos_token_id != 4
        || c.pad_token_id != 2
        || p.preemphasis != 0.97
        || p.dither != 0.00001
    {
        return Err(validate_error(
            "cohere-v2 source config has graph/frontend semantics not supported by this converter",
        ));
    }
    Ok(())
}
fn validate_request(r: &CohereV2LocalSourceImportRequest) -> Result<(), LocalSourceImportError> {
    for (n, v) in [
        ("package_id", &r.package_id),
        ("source_name", &r.source_name),
        ("source_revision", &r.source_revision),
        ("license_name", &r.license_name),
        ("license_source", &r.license_source),
    ] {
        if v.trim().is_empty() {
            return Err(validate_error(format!(
                "cohere-v2 converter requires non-empty {n}"
            )));
        }
    }
    validate_output_pack_extension(&r.output_root)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_tensor(
        name: &str,
        dims: Vec<u64>,
        tensor_type: GgufWriteTensorType,
        data: Vec<u8>,
    ) -> GgufWriteTensor {
        GgufWriteTensor {
            name: name.to_string(),
            dims,
            tensor_type,
            data,
        }
    }

    fn f32_vector(name: &str, values: &[f32]) -> GgufWriteTensor {
        f32_tensor(name, vec![values.len() as u64], values)
    }

    #[test]
    fn tensor_import_rejects_non_finite_f16_when_writing_f32_or_quantizing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(WEIGHTS);
        for (name, shape, count, quant) in [
            (
                "preprocessor.featurizer.window",
                vec![1],
                1,
                PackQuant::Fp16,
            ),
            (
                "encoder.pre_encode.out.weight",
                vec![2, 32],
                64,
                PackQuant::Q8_0,
            ),
        ] {
            let header = serde_json::to_vec(&BTreeMap::from([(
                name,
                serde_json::json!({"dtype": "F16", "shape": shape, "data_offsets": [0, 2 * count]}),
            )]))
            .unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(&header);
            bytes.resize(bytes.len() + 2 * count, 0);
            for bits in [0x7e00u16, 0x7c00, 0xfc00] {
                let last_value = bytes.len() - 2;
                bytes[last_value..].copy_from_slice(&bits.to_le_bytes());
                std::fs::write(&path, &bytes).unwrap();
                let source = SafetensorsFile::open(&path).unwrap();
                assert!(matches!(
                    read_mapped_tensors(&source, quant),
                    Err(LocalSourceImportError::Validate(message))
                        if message == format!("safetensors tensor '{name}' contains non-finite F16 value")
                ));
            }
        }
    }

    #[test]
    fn mapping_reverses_dims_but_not_data() {
        assert_eq!(
            map_tensor(
                "preprocessor.featurizer.fb",
                &[1, 128, 257],
                PackQuant::Fp16
            )
            .unwrap(),
            Some(("fe.mel_fb".into(), vec![257, 128], true))
        );
        assert_eq!(
            map_tensor(
                "encoder.layers.2.conv.pointwise_conv1.weight",
                &[1536, 768, 1],
                PackQuant::Fp16,
            )
            .unwrap(),
            Some((
                "enc.blk.2.conv.pw1.weight".into(),
                vec![1, 768, 1536],
                false
            ))
        );
        assert_eq!(
            map_tensor(
                "transf_decoder._decoder.layers.1.cross_attention.k_proj.weight",
                &[512, 1024],
                PackQuant::Fp16,
            )
            .unwrap(),
            Some(("dec.blk.1.cross.k.weight".into(), vec![1024, 512], false))
        );
    }

    #[test]
    fn q4_compact_pointwise_normalizes_only_official_conformer_layout() {
        assert_eq!(
            map_tensor(
                "encoder.layers.2.conv.pointwise_conv1.weight",
                &[2560, 1280, 1],
                PackQuant::Q4_K,
            )
            .unwrap(),
            Some(("enc.blk.2.conv.pw1.weight".into(), vec![1280, 2560], false,))
        );
        assert_eq!(
            map_tensor(
                "encoder.layers.2.conv.pointwise_conv2.weight",
                &[1280, 1280, 1],
                PackQuant::Q4_K,
            )
            .unwrap(),
            Some(("enc.blk.2.conv.pw2.weight".into(), vec![1280, 1280], false,))
        );
        for shape in [
            &[1, 1280, 2560][..],
            &[2560, 1, 1280][..],
            &[2560, 1280][..],
        ] {
            assert!(
                map_tensor(
                    "encoder.layers.2.conv.pointwise_conv1.weight",
                    shape,
                    PackQuant::Q4_K,
                )
                .is_err()
            );
        }
        assert_eq!(
            quant_type(
                "enc.blk.2.conv.pw1.weight",
                &[1280, 2560],
                false,
                PackQuant::Q4_K,
            ),
            Some(GgufWriteTensorType::Q4_K)
        );
        assert_eq!(
            quant_type(
                "enc.blk.2.conv.dw.weight",
                &[1280, 9],
                false,
                PackQuant::Q4_K,
            ),
            None
        );
        assert_eq!(
            quant_type("enc.pre.conv.0.weight", &[32, 32], false, PackQuant::Q4_K,),
            None
        );
    }

    #[test]
    fn q4_qualifies_encoder_matrices_without_relabeling_them_as_decoder() {
        assert_eq!(
            classify_cohere_v2_quant_tensor_role("enc.blk.0.ff1.down.weight"),
            TensorRole::RequestQuantizableAcousticMatrix
        );
        assert_eq!(
            classify_cohere_v2_quant_tensor_role("enc.blk.0.conv.dw.weight"),
            TensorRole::AcousticEncoderMatrix
        );
        assert_eq!(
            classify_cohere_v2_quant_tensor_role("dec.blk.0.ffn.down.weight"),
            TensorRole::TextDecoderMatrix
        );
    }

    #[test]
    fn fusing_output_rows_preserves_prequantized_q8_data_and_removes_components() {
        let mut tensors = BTreeMap::from([
            (
                "enc.blk.0.attn.q.weight".to_string(),
                write_tensor(
                    "enc.blk.0.attn.q.weight",
                    vec![32, 2],
                    GgufWriteTensorType::Q8_0,
                    vec![1, 2],
                ),
            ),
            (
                "enc.blk.0.attn.k.weight".to_string(),
                write_tensor(
                    "enc.blk.0.attn.k.weight",
                    vec![32, 1],
                    GgufWriteTensorType::Q8_0,
                    vec![3],
                ),
            ),
            (
                "enc.blk.0.attn.v.weight".to_string(),
                write_tensor(
                    "enc.blk.0.attn.v.weight",
                    vec![32, 3],
                    GgufWriteTensorType::Q8_0,
                    vec![4, 5, 6],
                ),
            ),
        ]);
        fuse_named_tensors(
            &mut tensors,
            "enc.blk.0.attn.qkv.weight".to_string(),
            &[
                "enc.blk.0.attn.q.weight".to_string(),
                "enc.blk.0.attn.k.weight".to_string(),
                "enc.blk.0.attn.v.weight".to_string(),
            ],
        )
        .unwrap();

        assert_eq!(tensors.len(), 1);
        let fused = &tensors["enc.blk.0.attn.qkv.weight"];
        assert_eq!(fused.dims, vec![32, 6]);
        assert_eq!(fused.tensor_type, GgufWriteTensorType::Q8_0);
        assert_eq!(fused.data, vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn fusing_decoder_attention_preserves_q8_rows_and_removes_components() {
        let mut tensors = BTreeMap::from([
            (
                "dec.blk.0.self.q.weight".to_string(),
                write_tensor(
                    "dec.blk.0.self.q.weight",
                    vec![1024, 1024],
                    GgufWriteTensorType::Q8_0,
                    vec![1],
                ),
            ),
            (
                "dec.blk.0.self.k.weight".to_string(),
                write_tensor(
                    "dec.blk.0.self.k.weight",
                    vec![1024, 512],
                    GgufWriteTensorType::Q8_0,
                    vec![2],
                ),
            ),
            (
                "dec.blk.0.self.v.weight".to_string(),
                write_tensor(
                    "dec.blk.0.self.v.weight",
                    vec![1024, 512],
                    GgufWriteTensorType::Q8_0,
                    vec![3],
                ),
            ),
            (
                "dec.blk.0.cross.k.weight".to_string(),
                write_tensor(
                    "dec.blk.0.cross.k.weight",
                    vec![1024, 1024],
                    GgufWriteTensorType::Q8_0,
                    vec![4],
                ),
            ),
            (
                "dec.blk.0.cross.v.weight".to_string(),
                write_tensor(
                    "dec.blk.0.cross.v.weight",
                    vec![1024, 1024],
                    GgufWriteTensorType::Q8_0,
                    vec![5],
                ),
            ),
        ]);

        fuse_named_tensors(
            &mut tensors,
            "dec.blk.0.self.qkv.weight".to_string(),
            &[
                "dec.blk.0.self.q.weight".to_string(),
                "dec.blk.0.self.k.weight".to_string(),
                "dec.blk.0.self.v.weight".to_string(),
            ],
        )
        .unwrap();
        fuse_named_tensors(
            &mut tensors,
            "dec.blk.0.cross.kv.weight".to_string(),
            &[
                "dec.blk.0.cross.k.weight".to_string(),
                "dec.blk.0.cross.v.weight".to_string(),
            ],
        )
        .unwrap();

        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors["dec.blk.0.self.qkv.weight"].dims, vec![1024, 2048]);
        assert_eq!(tensors["dec.blk.0.self.qkv.weight"].data, vec![1, 2, 3]);
        assert_eq!(tensors["dec.blk.0.cross.kv.weight"].dims, vec![1024, 2048]);
        assert_eq!(tensors["dec.blk.0.cross.kv.weight"].data, vec![4, 5]);
    }

    #[test]
    fn folding_encoder_batch_norm_emits_only_scale_and_offset() {
        let prefix = "enc.blk.0";
        let mut tensors = BTreeMap::from([
            (
                format!("{prefix}.conv.dw.bias"),
                f32_vector(&format!("{prefix}.conv.dw.bias"), &[5.0, -1.0]),
            ),
            (
                format!("{prefix}.conv.bn.weight"),
                f32_vector(&format!("{prefix}.conv.bn.weight"), &[2.0, 4.0]),
            ),
            (
                format!("{prefix}.conv.bn.bias"),
                f32_vector(&format!("{prefix}.conv.bn.bias"), &[1.0, 3.0]),
            ),
            (
                format!("{prefix}.conv.bn.mean"),
                f32_vector(&format!("{prefix}.conv.bn.mean"), &[1.0, 2.0]),
            ),
            (
                format!("{prefix}.conv.bn.var"),
                f32_vector(&format!("{prefix}.conv.bn.var"), &[3.0, 7.0]),
            ),
        ]);
        fold_encoder_convolution_constants(&mut tensors, prefix).unwrap();

        assert_eq!(tensors.len(), 2);
        let scale = f32_values(&tensors[&format!("{prefix}.conv.bn.scale")]).unwrap();
        let offset = f32_values(&tensors[&format!("{prefix}.conv.bn.offset")]).unwrap();
        for (actual, expected) in scale
            .iter()
            .zip([2.0 / 3.00001_f32.sqrt(), 4.0 / 7.00001_f32.sqrt()])
        {
            assert!((actual - expected).abs() < 1e-6);
        }
        assert!((offset[0] - ((5.0 - 1.0) * scale[0] + 1.0)).abs() < 1e-6);
        assert!((offset[1] - ((-1.0 - 2.0) * scale[1] + 3.0)).abs() < 1e-6);
    }

    #[test]
    fn folding_encoder_batch_norm_rejects_negative_variance() {
        let prefix = "enc.blk.0";
        let mut tensors = BTreeMap::from([
            (
                format!("{prefix}.conv.dw.bias"),
                f32_vector(&format!("{prefix}.conv.dw.bias"), &[0.0]),
            ),
            (
                format!("{prefix}.conv.bn.weight"),
                f32_vector(&format!("{prefix}.conv.bn.weight"), &[1.0]),
            ),
            (
                format!("{prefix}.conv.bn.bias"),
                f32_vector(&format!("{prefix}.conv.bn.bias"), &[0.0]),
            ),
            (
                format!("{prefix}.conv.bn.mean"),
                f32_vector(&format!("{prefix}.conv.bn.mean"), &[0.0]),
            ),
            (
                format!("{prefix}.conv.bn.var"),
                f32_vector(&format!("{prefix}.conv.bn.var"), &[-1.0]),
            ),
        ]);
        assert!(fold_encoder_convolution_constants(&mut tensors, prefix).is_err());
    }

    #[test]
    fn folding_encoder_batch_norm_rejects_non_finite_constants() {
        let prefix = "enc.blk.0";
        let mut tensors = BTreeMap::from([
            (
                format!("{prefix}.conv.dw.bias"),
                f32_vector(&format!("{prefix}.conv.dw.bias"), &[0.0]),
            ),
            (
                format!("{prefix}.conv.bn.weight"),
                f32_vector(&format!("{prefix}.conv.bn.weight"), &[f32::NAN]),
            ),
            (
                format!("{prefix}.conv.bn.bias"),
                f32_vector(&format!("{prefix}.conv.bn.bias"), &[0.0]),
            ),
            (
                format!("{prefix}.conv.bn.mean"),
                f32_vector(&format!("{prefix}.conv.bn.mean"), &[0.0]),
            ),
            (
                format!("{prefix}.conv.bn.var"),
                f32_vector(&format!("{prefix}.conv.bn.var"), &[1.0]),
            ),
        ]);
        assert!(fold_encoder_convolution_constants(&mut tensors, prefix).is_err());
    }
}
