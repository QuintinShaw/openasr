//! Import an extracted local Canary-180M-Flash NeMo checkpoint as an OASR pack.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::Deserialize;

use crate::VerifiedPack;
use crate::arch::CANARY_GGML_ARCHITECTURE_ID;
use crate::ggml_runtime::{GgufWriteTensor, GgufWriteValue};
use crate::models::local_source_import::{
    LocalSourceImportError, SafetensorsFile, encode_mapped_tensor, read_source_json_file,
    validate_error, validate_output_pack_extension,
};
use crate::models::oasr_metadata::{
    OasrPackWriter, PackEnvelope, TOKENIZER_GGML_MODEL_KEY, TOKENIZER_GGML_TOKENS_KEY,
};
use crate::models::pack_quant::{PackQuant, QuantizedAxis, TensorQuantizationContract, TensorRole};

use super::runtime_contract::{
    CANARY_N_MELS, CanaryExecutionMetadata, CanaryTensorStorage,
    TOKENIZER_GGML_MODEL_VALUE_UNIGRAM, canary_matrix_storage, canary_runtime_tensors,
    canary_tensor_storage, validate_canary_tokens,
};

pub type CanaryQuantizationMode = PackQuant;

#[derive(Debug, Clone)]
pub struct CanaryImportRequest {
    pub source_root: PathBuf,
    pub output_root: PathBuf,
    pub model_id: String,
    pub quantization: CanaryQuantizationMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CanaryImportResult {
    pub output_path: PathBuf,
    pub verified_pack: VerifiedPack,
    pub tensor_count: usize,
    pub vocab_size: usize,
}

#[derive(Deserialize)]
struct SourceConfig {
    model_type: String,
    sample_rate: u32,
    prompt_format: String,
    preprocessor: SourceFrontend,
    encoder: SourceEncoder,
    transf_encoder: SourceTransformerEncoder,
    transf_decoder: SourceTransformerDecoder,
    head: SourceHead,
}

#[derive(Deserialize)]
struct SourceFrontend {
    sample_rate: u32,
    features: usize,
    n_fft: usize,
    window: String,
    window_size: f64,
    window_stride: f64,
    normalize: String,
    log: bool,
    frame_splicing: usize,
    pad_to: usize,
    pad_value: f64,
    preemph: Option<f64>,
}

#[derive(Deserialize)]
struct SourceEncoder {
    n_layers: usize,
    d_model: usize,
    n_heads: usize,
    ff_expansion_factor: usize,
    subsampling: String,
    subsampling_factor: usize,
    subsampling_conv_channels: usize,
    causal_downsampling: bool,
    reduction: Option<String>,
    self_attention_model: String,
    att_context_size: [i32; 2],
    xscaling: bool,
    untie_biases: bool,
    conv_kernel_size: usize,
    conv_norm_type: String,
    conv_context_size: Option<[i32; 2]>,
}

#[derive(Deserialize)]
struct SourceTransformerEncoder {
    num_layers: usize,
}

#[derive(Deserialize)]
struct SourceTransformerDecoder {
    pre_ln_final_layer_norm: bool,
    config_dict: SourceDecoder,
}

#[derive(Deserialize)]
struct SourceDecoder {
    num_layers: usize,
    hidden_size: usize,
    inner_size: usize,
    num_attention_heads: usize,
    max_sequence_length: usize,
    hidden_act: String,
    learn_positional_encodings: bool,
    num_token_types: usize,
    pre_ln: bool,
}

#[derive(Deserialize)]
struct SourceHead {
    num_layers: usize,
    hidden_size: usize,
    num_classes: usize,
    log_softmax: bool,
}

#[derive(Deserialize)]
struct SourceTokenizer {
    pieces: Vec<String>,
    token_id_offset: BTreeMap<String, usize>,
    special_ids: SourceSpecialIds,
}

#[derive(Deserialize)]
struct SourceSpecialIds {
    unk: u32,
    pad: u32,
    bos: u32,
    eos: u32,
}

impl SourceConfig {
    fn execution_metadata(
        &self,
        tokenizer: &SourceTokenizer,
    ) -> Result<CanaryExecutionMetadata, LocalSourceImportError> {
        let fe = &self.preprocessor;
        // Checkpoint dither is a training option. The inference frontend uses
        // the checkpoint's stored filterbank/window and never adds noise.
        if self.model_type != "canary-180m-flash"
            || self.prompt_format != "canary2"
            || self.sample_rate != 16000
            || fe.sample_rate != self.sample_rate
            || fe.features != CANARY_N_MELS
            || fe.n_fft != 512
            || fe.window != "hann"
            || fe.window_size != 0.025
            || fe.window_stride != 0.01
            || fe.normalize != "per_feature"
            || !fe.log
            || fe.frame_splicing != 1
            || fe.pad_to != 0
            || fe.pad_value != 0.0
            || fe.preemph.unwrap_or(0.97) != 0.97
        {
            return Err(validate_error(
                "expected the Canary-180M-Flash canary2 prompt and mel frontend",
            ));
        }
        let enc = &self.encoder;
        if [
            enc.n_layers,
            enc.d_model,
            enc.n_heads,
            enc.ff_expansion_factor,
            enc.conv_kernel_size,
            enc.subsampling_factor,
            enc.subsampling_conv_channels,
        ] != [17, 512, 8, 4, 9, 8, 256]
            || enc.subsampling != "dw_striding"
            || enc.causal_downsampling
            || enc.reduction.is_some()
            || enc.self_attention_model != "rel_pos"
            || enc.att_context_size != [-1, -1]
            || enc.xscaling
            || !enc.untie_biases
            || enc.conv_norm_type != "batch_norm"
            || enc.conv_context_size.is_some()
            || self.transf_encoder.num_layers != 0
        {
            return Err(validate_error(
                "expected the Canary-180M-Flash unscaled FastConformer encoder",
            ));
        }
        let dec = &self.transf_decoder.config_dict;
        if [
            dec.num_layers,
            dec.hidden_size,
            dec.inner_size,
            dec.num_attention_heads,
            dec.max_sequence_length,
            self.head.num_layers,
            self.head.hidden_size,
            self.head.num_classes,
        ] != [4, 1024, 4096, 8, 1024, 1, 1024, 5248]
            || dec.hidden_act != "relu"
            || dec.learn_positional_encodings
            || dec.num_token_types != 0
            || !dec.pre_ln
            || !self.transf_decoder.pre_ln_final_layer_norm
            || !self.head.log_softmax
        {
            return Err(validate_error(
                "expected the Canary-180M-Flash ReLU pre-LN decoder and untied head",
            ));
        }
        let ids = &tokenizer.special_ids;
        let offsets = [
            ("spl_tokens", 0),
            ("en", 1152),
            ("de", 2176),
            ("es", 3200),
            ("fr", 4224),
        ];
        if tokenizer.token_id_offset.len() != offsets.len()
            || offsets
                .iter()
                .any(|(lang, id)| tokenizer.token_id_offset.get(*lang) != Some(id))
            || [ids.unk, ids.pad, ids.eos, ids.bos] != [0, 2, 3, 4]
        {
            return Err(validate_error(
                "unexpected Canary aggregate tokenizer offsets or special ids",
            ));
        }
        let metadata = CanaryExecutionMetadata {
            encoder_n_layers: enc.n_layers,
            encoder_d_model: enc.d_model,
            encoder_n_heads: enc.n_heads,
            encoder_ffn_dim: enc.d_model * enc.ff_expansion_factor,
            conv_channels: enc.subsampling_conv_channels,
            conv_kernel_size: enc.conv_kernel_size,
            decoder_n_layers: dec.num_layers,
            d_model: dec.hidden_size,
            decoder_n_heads: dec.num_attention_heads,
            decoder_ffn_dim: dec.inner_size,
            vocab_size: self.head.num_classes,
            bos_token_id: ids.bos,
            pad_token_id: ids.pad,
            eos_token_id: ids.eos,
            unk_token_id: ids.unk,
            // 40 s of 100 Hz mel frames, after 8x encoder subsampling.
            max_source_positions: 500,
            max_target_positions: dec.max_sequence_length,
            max_generated_tokens: 512,
            n_mels: fe.features,
        };
        metadata
            .validate()
            .map_err(|error| validate_error(error.to_string()))?;
        validate_canary_tokens(&tokenizer.pieces, &metadata).map_err(validate_error)?;
        Ok(metadata)
    }
}

pub fn convert_local_canary_source_to_runtime_pack(
    request: &CanaryImportRequest,
) -> Result<CanaryImportResult, LocalSourceImportError> {
    validate_output_pack_extension(&request.output_root)?;
    if request.model_id.trim().is_empty() {
        return Err(validate_error(
            "Canary importer requires a non-empty model_id",
        ));
    }
    if !matches!(request.quantization, PackQuant::Fp16 | PackQuant::Q8_0) {
        return Err(validate_error(format!(
            "Canary importer supports only fp16 and q8_0, got '{}'",
            request.quantization.label()
        )));
    }
    let config: SourceConfig = read_source_json_file(&request.source_root, "config.json")?;
    let tokenizer: SourceTokenizer = read_source_json_file(&request.source_root, "tokenizer.json")?;
    let metadata = config.execution_metadata(&tokenizer)?;
    let source = SafetensorsFile::open(request.source_root.join("model.safetensors"))?;
    let tensors = build_runtime_tensors(&source, &metadata, request.quantization)?;
    let mut fields = BTreeMap::from([
        (
            "openasr.model.id".to_string(),
            GgufWriteValue::String(request.model_id.clone()),
        ),
        (
            TOKENIZER_GGML_MODEL_KEY.to_string(),
            GgufWriteValue::String(TOKENIZER_GGML_MODEL_VALUE_UNIGRAM.to_string()),
        ),
        (
            TOKENIZER_GGML_TOKENS_KEY.to_string(),
            GgufWriteValue::StringArray(tokenizer.pieces),
        ),
    ]);
    metadata.write_gguf_fields(&mut fields);
    let verified_pack = OasrPackWriter::write(
        &request.output_root,
        PackEnvelope::asr(CANARY_GGML_ARCHITECTURE_ID),
        fields,
        &tensors,
    )
    .map_err(|error| {
        validate_error(format!(
            "Canary OASR writer failed for '{}': {error}",
            request.output_root.display()
        ))
    })?;
    Ok(CanaryImportResult {
        output_path: request.output_root.clone(),
        tensor_count: verified_pack.preflight().tensor_index().tensors().len(),
        verified_pack,
        vocab_size: metadata.vocab_size,
    })
}

fn build_runtime_tensors(
    source: &SafetensorsFile,
    metadata: &CanaryExecutionMetadata,
    quantization: PackQuant,
) -> Result<Vec<GgufWriteTensor>, LocalSourceImportError> {
    let mut consumed = BTreeSet::new();
    let mut tensors = Vec::new();
    for (name, dims) in canary_runtime_tensors(metadata) {
        let source_name = nemo_tensor_name(&name).ok_or_else(|| {
            validate_error(format!(
                "no NeMo mapping for required Canary tensor '{name}'"
            ))
        })?;
        let tensor = source.tensor(&source_name).ok_or_else(|| {
            validate_error(format!("Canary source is missing tensor '{source_name}'"))
        })?;
        let mut expected: Vec<_> = dims.iter().copied().rev().collect();
        // These source-only unit dimensions do not change row-major storage.
        if name == "fe.mel_fb" {
            expected.insert(0, 1);
        } else if name.ends_with(".conv.pw1.weight") || name.ends_with(".conv.pw2.weight") {
            expected.push(1);
        }
        if tensor.shape != expected || tensor.dtype != "F32" {
            return Err(validate_error(format!(
                "Canary source tensor '{source_name}' has {} {:?}, expected F32 {expected:?}",
                tensor.dtype, tensor.shape,
            )));
        }
        let force_f32 = canary_tensor_storage(&name, &dims) == CanaryTensorStorage::F32;
        let quantized =
            TENSOR_QUANTIZATION_CONTRACT.import_write_type(&name, &dims, force_f32, quantization);
        tensors.push(encode_mapped_tensor(
            "canary",
            tensor,
            source.tensor_data(tensor)?,
            name,
            dims,
            quantized,
            force_f32,
        )?);
        consumed.insert(source_name);
    }
    for tensor in &source.header().tensors {
        let batch_count = tensor
            .name
            .strip_prefix("encoder.layers.")
            .and_then(|name| name.strip_suffix(".conv.batch_norm.num_batches_tracked"))
            .is_some_and(|layer| {
                layer
                    .parse::<usize>()
                    .is_ok_and(|layer| layer < metadata.encoder_n_layers)
                    && tensor.shape.is_empty()
                    && tensor.dtype == "I64"
            });
        if !(consumed.contains(&tensor.name) || batch_count) {
            return Err(validate_error(format!(
                "unexpected Canary source tensor '{}'",
                tensor.name
            )));
        }
    }
    Ok(tensors)
}

fn nemo_tensor_name(name: &str) -> Option<String> {
    let exact = match name {
        "fe.window" => "preprocessor.featurizer.window",
        "fe.mel_fb" => "preprocessor.featurizer.fb",
        "enc.proj.weight" => "encoder_decoder_proj.weight",
        "enc.proj.bias" => "encoder_decoder_proj.bias",
        "dec.tok_emb.weight" => "transf_decoder._embedding.token_embedding.weight",
        "dec.pos.weight" => "transf_decoder._embedding.position_embedding.pos_enc",
        "dec.emb_ln.weight" => "transf_decoder._embedding.layer_norm.weight",
        "dec.emb_ln.bias" => "transf_decoder._embedding.layer_norm.bias",
        "dec.out_norm.weight" => "transf_decoder._decoder.final_layer_norm.weight",
        "dec.out_norm.bias" => "transf_decoder._decoder.final_layer_norm.bias",
        "dec.head.weight" => "log_softmax.mlp.layer0.weight",
        "dec.head.bias" => "log_softmax.mlp.layer0.bias",
        _ => "",
    };
    if !exact.is_empty() {
        return Some(exact.to_string());
    }
    if let Some(suffix) = name.strip_prefix("enc.sub.layers.") {
        return Some(format!("encoder.pre_encode.conv.{suffix}"));
    }
    if let Some(param) = name.strip_prefix("enc.sub.linear.") {
        return Some(format!("encoder.pre_encode.out.{param}"));
    }
    if let Some(tail) = name.strip_prefix("enc.blk.") {
        let (layer, suffix) = tail.split_once('.')?;
        if matches!(suffix, "attn.pos_bias_u" | "attn.pos_bias_v") {
            let bias = suffix.strip_prefix("attn.")?;
            return Some(format!("encoder.layers.{layer}.self_attn.{bias}"));
        }
        let (component, param) = suffix.rsplit_once('.')?;
        let (component, param) = match (component, param) {
            ("ff1.norm", _) => ("norm_feed_forward1", param),
            ("ff1.up", _) => ("feed_forward1.linear1", param),
            ("ff1.down", _) => ("feed_forward1.linear2", param),
            ("ff2.norm", _) => ("norm_feed_forward2", param),
            ("ff2.up", _) => ("feed_forward2.linear1", param),
            ("ff2.down", _) => ("feed_forward2.linear2", param),
            ("attn.norm", _) => ("norm_self_att", param),
            ("attn.q", _) => ("self_attn.linear_q", param),
            ("attn.k", _) => ("self_attn.linear_k", param),
            ("attn.v", _) => ("self_attn.linear_v", param),
            ("attn.out", _) => ("self_attn.linear_out", param),
            ("attn.pos", _) => ("self_attn.linear_pos", param),
            ("conv.norm", _) => ("norm_conv", param),
            ("conv.pw1", _) => ("conv.pointwise_conv1", param),
            ("conv.dw", _) => ("conv.depthwise_conv", param),
            ("conv.pw2", _) => ("conv.pointwise_conv2", param),
            ("conv.bn", "mean") => ("conv.batch_norm", "running_mean"),
            ("conv.bn", "var") => ("conv.batch_norm", "running_var"),
            ("conv.bn", _) => ("conv.batch_norm", param),
            ("out.norm", _) => ("norm_out", param),
            _ => return None,
        };
        return Some(format!("encoder.layers.{layer}.{component}.{param}"));
    }
    let (layer, suffix) = name.strip_prefix("dec.blk.")?.split_once('.')?;
    let (sublayer, suffix) = suffix.split_once('.')?;
    let (component, param) = suffix.split_once('.')?;
    let stem = match (sublayer, component) {
        ("self_attn", "norm") => "layer_norm_1".to_string(),
        ("cross_attn", "norm") => "layer_norm_2".to_string(),
        ("ffn", "norm") => "layer_norm_3".to_string(),
        ("ffn", "up") => "third_sub_layer.dense_in".to_string(),
        ("ffn", "down") => "third_sub_layer.dense_out".to_string(),
        ("self_attn" | "cross_attn", projection) => {
            let projection = match projection {
                "q" => "query_net",
                "k" => "key_net",
                "v" => "value_net",
                "out" => "out_projection",
                _ => return None,
            };
            let branch = if sublayer == "self_attn" {
                "first_sub_layer"
            } else {
                "second_sub_layer"
            };
            format!("{branch}.{projection}")
        }
        _ => return None,
    };
    Some(format!(
        "transf_decoder._decoder.layers.{layer}.{stem}.{param}"
    ))
}

pub(crate) const TENSOR_QUANTIZATION_CONTRACT: TensorQuantizationContract =
    TensorQuantizationContract::SemanticRolesV1 {
        model_architecture: CANARY_GGML_ARCHITECTURE_ID,
        classify: |name| match canary_matrix_storage(name) {
            CanaryTensorStorage::Quantizable if name.starts_with("enc.") => {
                TensorRole::AcousticEncoderMatrix
            }
            CanaryTensorStorage::Quantizable if name == "dec.head.weight" => {
                TensorRole::OutputProjection
            }
            CanaryTensorStorage::Quantizable => TensorRole::TextDecoderMatrix,
            _ => TensorRole::NonQuantizable,
        },
        quantized_axis: QuantizedAxis::First,
    };

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::GgufWriteTensorType;

    #[test]
    fn maps_untied_head_and_loaded_position_table_separately() {
        for (runtime, source) in [
            (
                "dec.tok_emb.weight",
                "transf_decoder._embedding.token_embedding.weight",
            ),
            (
                "dec.pos.weight",
                "transf_decoder._embedding.position_embedding.pos_enc",
            ),
            ("dec.head.weight", "log_softmax.mlp.layer0.weight"),
            (
                "dec.blk.3.cross_attn.k.bias",
                "transf_decoder._decoder.layers.3.second_sub_layer.key_net.bias",
            ),
            (
                "enc.blk.16.conv.bn.var",
                "encoder.layers.16.conv.batch_norm.running_var",
            ),
        ] {
            assert_eq!(nemo_tensor_name(runtime).as_deref(), Some(source));
        }
    }

    #[test]
    fn q8_preserves_embedding_position_and_pointwise_storage() {
        for (name, expected) in [
            ("dec.tok_emb.weight", None),
            ("dec.pos.weight", None),
            ("enc.blk.0.conv.pw1.weight", None),
            ("enc.sub.linear.weight", Some(GgufWriteTensorType::Q8_0)),
            ("enc.proj.weight", Some(GgufWriteTensorType::Q8_0)),
            ("dec.head.weight", Some(GgufWriteTensorType::Q8_0)),
        ] {
            assert_eq!(
                TENSOR_QUANTIZATION_CONTRACT.target_write_type(name, &[512, 1024], PackQuant::Q8_0),
                expected
            );
        }
    }
}
