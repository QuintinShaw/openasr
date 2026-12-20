//! Native weight conversion. Keep source names so the importer and post-build
//! audit classify each matrix using exactly the same inventory.
use super::runtime_contract::HPARAMS;
use super::tensors::{StorageRole, inventory, validate_source};
use super::tokenizer::{BLANK, PROMPTS, validate_tokens};
use crate::VerifiedPack;
use crate::arch::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID;
use crate::ggml_runtime::{GgufWriteTensor, GgufWriteValue};
use crate::models::local_source_import::{
    LocalSourceImportError, SafetensorsFile, encode_mapped_tensor, read_source_json_file,
    validate_error, validate_output_pack_extension,
};
use crate::models::oasr_metadata::{OasrPackWriter, PackEnvelope, TOKENIZER_GGML_TOKENS_KEY};
use crate::models::pack_quant::{PackQuant, QuantizedAxis, TensorQuantizationContract, TensorRole};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

static SCHEMA: LazyLock<BTreeMap<String, super::tensors::SourceTensor>> = LazyLock::new(inventory);

fn classify(name: &str) -> TensorRole {
    match SCHEMA.get(name).map(|s| s.role) {
        Some(StorageRole::Acoustic) => TensorRole::RequestQuantizableAcousticMatrix,
        Some(StorageRole::Predictor) => TensorRole::PrecisionCriticalMatrix,
        Some(StorageRole::Table) => TensorRole::EmbeddingTable,
        Some(StorageRole::Classifier) => TensorRole::OutputProjection,
        Some(StorageRole::Vector | StorageRole::Frontend) | None => TensorRole::NonQuantizable,
    }
}

pub(crate) const TENSOR_QUANTIZATION_CONTRACT: TensorQuantizationContract =
    TensorQuantizationContract::SemanticRolesV1 {
        model_architecture: NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID,
        classify,
        quantized_axis: QuantizedAxis::First,
    };

pub(crate) fn convert_tensors(
    file: &SafetensorsFile,
    quant: PackQuant,
) -> Result<Vec<GgufWriteTensor>, LocalSourceImportError> {
    if !matches!(quant, PackQuant::Fp16 | PackQuant::Q8_0 | PackQuant::Q4_K) {
        return Err(validate_error(
            "unsupported Nemotron streaming quantization".to_owned(),
        ));
    }
    let tensors = &file.header().tensors;
    validate_source(
        tensors
            .iter()
            .map(|t| (t.name.as_str(), t.shape.as_slice())),
    )
    .map_err(validate_error)?;
    tensors
        .iter()
        .map(|t| {
            let spec = SCHEMA
                .get(&t.name)
                .ok_or_else(|| validate_error("unknown Nemotron streaming tensor".to_owned()))?;
            let dims = spec.runtime_dims();
            let f32_required = matches!(spec.role, StorageRole::Frontend | StorageRole::Vector);
            let kind =
                TENSOR_QUANTIZATION_CONTRACT.import_write_type(&t.name, &dims, f32_required, quant);
            encode_mapped_tensor(
                "nemotron-streaming",
                t,
                file.tensor_data(t)?,
                t.name.clone(),
                dims,
                kind,
                f32_required,
            )
        })
        .collect()
}

pub type NemotronStreamingQuantizationMode = PackQuant;

#[derive(Debug, Clone)]
pub struct NemotronStreamingImportRequest {
    pub source_root: PathBuf,
    pub output_root: PathBuf,
    pub model_id: String,
    pub quantization: NemotronStreamingQuantizationMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NemotronStreamingImportResult {
    pub output_path: PathBuf,
    pub verified_pack: VerifiedPack,
    pub tensor_count: usize,
    pub blank_token_id: u32,
}

fn check_fields(
    actual: &Value,
    expected: &Value,
    section: &str,
) -> Result<(), LocalSourceImportError> {
    for (key, value) in expected
        .as_object()
        .ok_or_else(|| validate_error("invalid config schema"))?
    {
        if actual.get(key) != Some(value) {
            return Err(validate_error(format!(
                "incompatible Nemotron streaming {section}.{key}"
            )));
        }
    }
    Ok(())
}

fn validate_config(config: &Value, processor: &Value) -> Result<(), LocalSourceImportError> {
    check_fields(
        config,
        &json!({
            "model_type":"nemotron3_5_asr","architectures":["Nemotron3_5AsrForRNNT"],
            "blank_token_id":BLANK,"vocab_size":13088,"durations":[],"decoder_hidden_size":640,
            "hidden_act":"relu","num_decoder_layers":2,"max_symbols_per_step":10,
            "num_prompts":128,"default_prompt_id":101,"prompt_intermediate_size":2048
        }),
        "config",
    )?;
    let streaming =
        json!({"default_num_lookahead_tokens":3,"supported_num_lookahead_tokens":[3,0,6,13]});
    let encoder = &config["encoder_config"];
    check_fields(encoder, &streaming, "encoder_config")?;
    check_fields(
        encoder,
        &json!({
            "model_type":"nemotron_asr_streaming_encoder","attention_bias":false,"convolution_bias":false,
            "hidden_act":"silu","hidden_size":1024,"intermediate_size":4096,"num_hidden_layers":24,
            "num_attention_heads":8,"num_key_value_heads":8,"conv_kernel_size":9,"sliding_window":57,
            "num_mel_bins":128,"scale_input":false,"subsampling_conv_channels":256,
            "subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,"subsampling_factor":8
        }),
        "encoder_config",
    )?;
    check_fields(processor, &streaming, "processor")?;
    check_fields(
        processor,
        &json!({"blank_token":"<blank>","num_prompts":128,"processor_class":"Nemotron3_5AsrProcessor"}),
        "processor",
    )?;
    check_fields(
        &processor["feature_extractor"],
        &json!({
            "feature_extractor_type":"NemotronAsrStreamingFeatureExtractor","feature_size":128,"sampling_rate":16000,
            "hop_length":160,"n_fft":512,"win_length":400,"preemphasis":0.97,"padding_side":"right","padding_value":0.0
        }),
        "feature_extractor",
    )?;
    for &(locale, id) in PROMPTS {
        if processor["prompt_dictionary"][locale] != id {
            return Err(validate_error(format!(
                "invalid Nemotron prompt for {locale}"
            )));
        }
    }
    Ok(())
}

fn load_source_tokens(root: &Path) -> Result<Vec<String>, LocalSourceImportError> {
    let source: Value = read_source_json_file(root, "tokenizer.json")?;
    project_tokens(&source)
}

fn project_tokens(source: &Value) -> Result<Vec<String>, LocalSourceImportError> {
    check_fields(
        &source["decoder"],
        &json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"always"}),
        "decoder",
    )?;
    check_fields(&source["model"], &json!({"type":"BPE"}), "tokenizer")?;
    let vocab = source["model"]["vocab"]
        .as_object()
        .filter(|v| v.len() == BLANK as usize)
        .ok_or_else(|| validate_error("invalid Nemotron BPE vocab"))?;
    let mut tokens = vec![String::new(); BLANK as usize];
    for (token, id) in vocab {
        let index = id
            .as_u64()
            .filter(|&i| i < u64::from(BLANK))
            .ok_or_else(|| validate_error("out-of-range Nemotron BPE id"))?;
        tokens[index as usize].clone_from(token);
    }
    // The HF tokenizer adds <pad> at 13087 and <blank> at 13088, but
    // the RNNT classifier has only 13088 rows and emits blank at 13087.
    // Never overlay the text tokenizer's added IDs onto the classifier.
    tokens.push("<blank>".into());
    validate_tokens(&tokens).map_err(validate_error)?;
    Ok(tokens)
}

pub fn convert_local_nemotron_streaming_source_to_runtime_pack(
    request: &NemotronStreamingImportRequest,
) -> Result<NemotronStreamingImportResult, LocalSourceImportError> {
    validate_output_pack_extension(&request.output_root)?;
    validate_config(
        &read_source_json_file(&request.source_root, "config.json")?,
        &read_source_json_file(&request.source_root, "processor_config.json")?,
    )?;
    let tokens = load_source_tokens(&request.source_root)?;
    let file = SafetensorsFile::open(request.source_root.join("model.safetensors"))?;
    let tensors = convert_tensors(&file, request.quantization)?;
    let mut metadata: BTreeMap<_, _> = HPARAMS
        .iter()
        .map(|&(k, v)| (k.to_owned(), GgufWriteValue::U32(v)))
        .collect();
    metadata.insert(
        "openasr.model.id".to_owned(),
        GgufWriteValue::String(request.model_id.clone()),
    );
    metadata.insert(
        TOKENIZER_GGML_TOKENS_KEY.to_owned(),
        GgufWriteValue::StringArray(tokens),
    );
    let verified_pack = OasrPackWriter::write(
        &request.output_root,
        PackEnvelope::asr(NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID),
        metadata,
        &tensors,
    )
    .map_err(|e| validate_error(format!("Nemotron streaming OASR writer failed: {e}")))?;
    Ok(NemotronStreamingImportResult {
        output_path: request.output_root.clone(),
        tensor_count: verified_pack.preflight().tensor_index().tensors().len(),
        verified_pack,
        blank_token_id: BLANK,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifier_uses_model_blank_not_tokenizer_added_ids() {
        let mut vocab = serde_json::Map::new();
        for id in 0..BLANK {
            let token = match id {
                0 => "<unk>".to_owned(),
                2 => "▁".to_owned(),
                _ => format!("t{id}"),
            };
            vocab.insert(token, Value::from(id));
        }
        let mut source = json!({
            "decoder":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always"},
            "model":{"type":"BPE","vocab":vocab},
            "added_tokens":[{"id":13087,"content":"<pad>"},{"id":13088,"content":"<blank>"}]
        });
        let tokens = project_tokens(&source).unwrap();
        assert_eq!(tokens.len(), 13088);
        assert_eq!(tokens[13087], "<blank>");
        source["model"]["vocab"]["t1"] = json!(0);
        assert!(project_tokens(&source).is_err());
        source["model"]["vocab"]["t1"] = json!(13087);
        assert!(project_tokens(&source).is_err());
    }
}
