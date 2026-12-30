//! Convert a local `nvidia/parakeet-tdt-*` HF source (safetensors + config.json
//! + tokenizer.json) into an OpenASR `.oasr` (GGUF-v0) runtime pack.
//!
//! Mirrors `parakeet_ctc::package_import` for the FastConformer encoder (the
//! SAME `enc.blk.{i}.*` / `enc.sub.*` conventions consumed by the shared
//! `nn::encoder::conformer_block`), with the v3 checkpoint's data differences:
//! no attention/conv/FFN biases, 128 mel bins, `scale_input: false`. The new TDT
//! tensors are the encoder joint projection (`enc.proj.*`), the 2-layer LSTM
//! prediction network (`dec.*`), the joint predictor projection
//! (`joint.pred.*`) and the fused `[vocab+blank | durations]` joint head
//! (`joint.out.*`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;

use crate::VerifiedPack;
use crate::arch::PARAKEET_TDT_GGML_ARCHITECTURE_ID;
use crate::ggml_runtime::GgufWriteValue;
use crate::models::fastconformer::{
    load_vocab_tokens,
    parakeet::Parakeet,
    parakeet_import::{MappedTensor, TensorStorage, build_runtime_tensors, map_encoder, mapped},
};
use crate::models::local_source_import::{
    LocalSourceImportError, SafetensorsFile, read_source_json_file, validate_error,
    validate_output_pack_extension,
};
use crate::models::oasr_metadata::{OasrPackWriter, PackEnvelope, TOKENIZER_GGML_TOKENS_KEY};
use crate::models::pack_quant::{PackQuant, QuantizedAxis, TensorQuantizationContract, TensorRole};

use super::runtime_contract::{
    KEYS, PARAKEET_TDT_BLANK_TOKEN_ID_KEY, PARAKEET_TDT_DURATIONS_KEY,
    PARAKEET_TDT_JOINT_HIDDEN_KEY, PARAKEET_TDT_MAX_SYMBOLS_PER_STEP_KEY,
    PARAKEET_TDT_N_DURATIONS_KEY, PARAKEET_TDT_PRED_HIDDEN_KEY, PARAKEET_TDT_PRED_LAYERS_KEY,
    PARAKEET_TDT_SCALE_INPUT_KEY,
};
const SOURCE_CONFIG_JSON: &str = "config.json";
const SOURCE_MODEL_SAFETENSORS: &str = "model.safetensors";

pub type ParakeetTdtQuantizationMode = PackQuant;

#[derive(Debug, Clone)]
pub struct ParakeetTdtImportRequest {
    pub source_root: PathBuf,
    pub output_root: PathBuf,
    pub model_id: String,
    pub quantization: ParakeetTdtQuantizationMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParakeetTdtImportResult {
    pub output_path: PathBuf,
    pub verified_pack: VerifiedPack,
    pub tensor_count: usize,
    pub blank_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct ParakeetTdtConfigJson {
    encoder_config: ParakeetTdtEncoderConfigJson,
    vocab_size: usize,
    blank_token_id: u32,
    decoder_hidden_size: usize,
    num_decoder_layers: usize,
    durations: Vec<u32>,
    max_symbols_per_step: usize,
}

#[derive(Debug, Deserialize)]
struct ParakeetTdtEncoderConfigJson {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    conv_kernel_size: usize,
    num_mel_bins: usize,
    subsampling_factor: usize,
    subsampling_conv_channels: usize,
    scale_input: bool,
}

pub fn convert_local_parakeet_tdt_source_to_runtime_pack(
    request: &ParakeetTdtImportRequest,
) -> Result<ParakeetTdtImportResult, LocalSourceImportError> {
    validate_output_pack_extension(&request.output_root)?;
    let config: ParakeetTdtConfigJson =
        read_source_json_file(&request.source_root, SOURCE_CONFIG_JSON)?;
    let vocab_tokens = load_vocab_tokens(&request.source_root, config.vocab_size, "parakeet-tdt")?;
    let model_path = request.source_root.join(SOURCE_MODEL_SAFETENSORS);
    let safetensors = SafetensorsFile::open(&model_path)?;

    // The TDT decode loop uses the duration argmax INDEX as the frame skip;
    // that is only sound when the trained duration bins are exactly 0..n.
    // v3 ships [0,1,2,3,4]; fail closed on anything else.
    let contiguous = config
        .durations
        .iter()
        .enumerate()
        .all(|(index, &value)| value as usize == index);
    if config.durations.is_empty() || !contiguous {
        return Err(validate_error(format!(
            "parakeet-tdt durations {:?} must be the contiguous range 0..n",
            config.durations
        )));
    }
    if (config.blank_token_id as usize) + 1 != config.vocab_size {
        return Err(validate_error(format!(
            "parakeet-tdt blank_token_id {} must be the last vocab slot (vocab_size {})",
            config.blank_token_id, config.vocab_size
        )));
    }
    if config.num_decoder_layers != 2 {
        return Err(validate_error(format!(
            "parakeet-tdt importer supports the 2-layer LSTM predictor only, got {}",
            config.num_decoder_layers
        )));
    }

    let tensors = build_runtime_tensors(
        Parakeet::Tdt,
        TENSOR_QUANTIZATION_CONTRACT,
        remap_parakeet_tdt_tensor_name,
        &safetensors,
        request.quantization,
    )?;
    let metadata = parakeet_tdt_runtime_gguf_metadata(&config, request, &vocab_tokens);

    let verified = OasrPackWriter::write(
        &request.output_root,
        PackEnvelope::asr(PARAKEET_TDT_GGML_ARCHITECTURE_ID),
        metadata,
        &tensors,
    )
    .map_err(|error| {
        validate_error(format!(
            "parakeet-tdt OASR writer failed for '{}': {error}",
            request.output_root.display()
        ))
    })?;

    let tensor_count = verified.preflight().tensor_index().tensors().len();
    Ok(ParakeetTdtImportResult {
        output_path: request.output_root.clone(),
        verified_pack: verified,
        tensor_count,
        blank_token_id: config.blank_token_id,
    })
}

/// Map a parakeet-tdt HF tensor name to its `.oasr` target name + storage
/// class. Returns `None` to drop a tensor (e.g. `num_batches_tracked`).
/// The v3 checkpoint has NO biases for the encoder projections/convs
/// (`attention_bias`/`convolution_bias`/FFN bias all absent), so unlike
/// parakeet-ctc there are no `.bias` arms for those here; the shared
/// conformer block accepts bias-free projections.
fn remap_parakeet_tdt_tensor_name(source_name: &str) -> Option<MappedTensor> {
    // ----- TDT joint + prediction network -----
    match source_name {
        "encoder_projector.weight" => {
            return mapped("enc.proj.weight".to_string(), TensorStorage::F16Quantizable);
        }
        "encoder_projector.bias" => return mapped("enc.proj.bias".to_string(), TensorStorage::F32),
        "decoder.embedding.weight" => {
            return mapped("dec.embed.weight".to_string(), TensorStorage::F16);
        }
        "decoder.decoder_projector.weight" => {
            return mapped("joint.pred.weight".to_string(), TensorStorage::F16);
        }
        "decoder.decoder_projector.bias" => {
            return mapped("joint.pred.bias".to_string(), TensorStorage::F32);
        }
        "joint.head.weight" => return mapped("joint.out.weight".to_string(), TensorStorage::F16),
        "joint.head.bias" => return mapped("joint.out.bias".to_string(), TensorStorage::F32),
        _ => {}
    }
    if let Some(rest) = source_name.strip_prefix("decoder.lstm.") {
        // PyTorch LSTM naming: weight_ih_l{n} / weight_hh_l{n} / bias_ih_l{n} /
        // bias_hh_l{n}, gates packed [i|f|g|o] x hidden rows.
        let (kind, layer) = rest.rsplit_once("_l")?;
        let layer: usize = layer.parse().ok()?;
        let (target, storage) = match kind {
            "weight_ih" => ("w_ih", TensorStorage::F16),
            "weight_hh" => ("w_hh", TensorStorage::F16),
            "bias_ih" => ("b_ih", TensorStorage::F32),
            "bias_hh" => ("b_hh", TensorStorage::F32),
            _ => return None,
        };
        return mapped(format!("dec.lstm.{layer}.{target}"), storage);
    }
    map_encoder(source_name, Parakeet::Tdt)
}

/// Runtime tensor name prefix for the parakeet-tdt conformer encoder
/// (`enc.*`). Shared with `models::pack_quant_audit`'s encoder-floor rule --
/// the single source of truth for "which parakeet-tdt tensors are
/// audio-encoder".
pub(crate) const AUDIO_ENCODER_TENSOR_NAME_PREFIXES: &[&str] = &["enc."];

pub(crate) const TENSOR_QUANTIZATION_CONTRACT: TensorQuantizationContract =
    TensorQuantizationContract::SemanticRolesV1 {
        model_architecture: PARAKEET_TDT_GGML_ARCHITECTURE_ID,
        classify: |name| {
            TensorRole::weight_by_encoder_prefix(name, AUDIO_ENCODER_TENSOR_NAME_PREFIXES)
        },
        quantized_axis: QuantizedAxis::First,
    };

fn parakeet_tdt_runtime_gguf_metadata(
    config: &ParakeetTdtConfigJson,
    request: &ParakeetTdtImportRequest,
    vocab_tokens: &[String],
) -> BTreeMap<String, GgufWriteValue> {
    let enc = &config.encoder_config;
    let head_dim = enc.hidden_size / enc.num_attention_heads.max(1);
    let mut metadata = BTreeMap::new();
    let mut put_str = |key: &str, value: &str| {
        metadata.insert(key.to_string(), GgufWriteValue::String(value.to_string()));
    };
    put_str("openasr.model.id", &request.model_id);

    let mut put_u32 = |key: &str, value: u32| {
        metadata.insert(key.to_string(), GgufWriteValue::U32(value));
    };
    put_u32(KEYS.n_layers, enc.num_hidden_layers as u32);
    put_u32(KEYS.hidden_size, enc.hidden_size as u32);
    put_u32(KEYS.n_heads, enc.num_attention_heads as u32);
    put_u32(KEYS.head_dim, head_dim as u32);
    put_u32(KEYS.ffn_dim, enc.intermediate_size as u32);
    put_u32(KEYS.conv_kernel, enc.conv_kernel_size as u32);
    put_u32(KEYS.n_mels, enc.num_mel_bins as u32);
    put_u32(KEYS.subsampling_factor, enc.subsampling_factor as u32);
    put_u32(
        KEYS.subsampling_channels,
        enc.subsampling_conv_channels as u32,
    );
    put_u32(PARAKEET_TDT_SCALE_INPUT_KEY, u32::from(enc.scale_input));
    put_u32(KEYS.vocab_size, config.vocab_size as u32);
    put_u32(PARAKEET_TDT_BLANK_TOKEN_ID_KEY, config.blank_token_id);
    put_u32(
        PARAKEET_TDT_PRED_HIDDEN_KEY,
        config.decoder_hidden_size as u32,
    );
    put_u32(
        PARAKEET_TDT_PRED_LAYERS_KEY,
        config.num_decoder_layers as u32,
    );
    // The joint hidden width equals the predictor projection output width
    // (both projections land in the same 640-wide joint space for v3).
    put_u32(
        PARAKEET_TDT_JOINT_HIDDEN_KEY,
        config.decoder_hidden_size as u32,
    );
    put_u32(PARAKEET_TDT_N_DURATIONS_KEY, config.durations.len() as u32);
    put_u32(
        PARAKEET_TDT_MAX_SYMBOLS_PER_STEP_KEY,
        config.max_symbols_per_step as u32,
    );
    metadata.insert(
        PARAKEET_TDT_DURATIONS_KEY.to_string(),
        GgufWriteValue::U32Array(config.durations.clone()),
    );
    metadata.insert(
        TOKENIZER_GGML_TOKENS_KEY.to_string(),
        GgufWriteValue::StringArray(vocab_tokens.to_vec()),
    );
    metadata
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::GgufWriteTensorType;
    use crate::models::fastconformer::parakeet_import::{
        normalize_weight_dims, quantized_tensor_type_for_tensor,
    };
    use std::path::Path;

    fn fixture_config() -> ParakeetTdtConfigJson {
        ParakeetTdtConfigJson {
            encoder_config: ParakeetTdtEncoderConfigJson {
                hidden_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                intermediate_size: 32,
                conv_kernel_size: 9,
                num_mel_bins: 128,
                subsampling_factor: 8,
                subsampling_conv_channels: 16,
                scale_input: false,
            },
            vocab_size: 5,
            blank_token_id: 4,
            decoder_hidden_size: 8,
            num_decoder_layers: 2,
            durations: vec![0, 1, 2, 3, 4],
            max_symbols_per_step: 10,
        }
    }

    #[test]
    fn remaps_tdt_predictor_and_joint_tensors() {
        let cases = [
            ("encoder_projector.weight", "enc.proj.weight"),
            ("decoder.embedding.weight", "dec.embed.weight"),
            ("decoder.lstm.weight_ih_l0", "dec.lstm.0.w_ih"),
            ("decoder.lstm.weight_hh_l1", "dec.lstm.1.w_hh"),
            ("decoder.lstm.bias_ih_l0", "dec.lstm.0.b_ih"),
            ("decoder.decoder_projector.weight", "joint.pred.weight"),
            ("joint.head.weight", "joint.out.weight"),
            ("joint.head.bias", "joint.out.bias"),
        ];
        for (source, expected) in cases {
            let mapped = remap_parakeet_tdt_tensor_name(source).expect(source);
            assert_eq!(mapped.target_name, expected);
        }
    }

    #[test]
    fn drops_bn_counter_and_unknown_tensors() {
        assert!(
            remap_parakeet_tdt_tensor_name("encoder.layers.0.conv.norm.num_batches_tracked")
                .is_none()
        );
        assert!(remap_parakeet_tdt_tensor_name("some.unknown.weight").is_none());
    }

    #[test]
    fn encoder_linears_are_quantizable_but_host_tensors_stay_f16() {
        let up = remap_parakeet_tdt_tensor_name("encoder.layers.3.feed_forward1.linear1.weight")
            .expect("ff1 up");
        assert_eq!(up.storage, TensorStorage::F16Quantizable);
        // Encoder linears are quantizable but carry the Q8_0 floor: a q4_k
        // request clamps to q8_0 so the acoustic encoder never goes sub-Q8.
        assert_eq!(
            quantized_tensor_type_for_tensor(
                TENSOR_QUANTIZATION_CONTRACT,
                &up.target_name,
                &[1024, 4096],
                up.storage,
                ParakeetTdtQuantizationMode::Q4_K,
            ),
            Some(GgufWriteTensorType::Q8_0)
        );
        let head = remap_parakeet_tdt_tensor_name("joint.head.weight").expect("joint head");
        assert_eq!(head.storage, TensorStorage::F16);
        assert_eq!(
            quantized_tensor_type_for_tensor(
                TENSOR_QUANTIZATION_CONTRACT,
                &head.target_name,
                &[640, 8198],
                head.storage,
                ParakeetTdtQuantizationMode::Q4_K,
            ),
            None
        );
    }

    #[test]
    fn reverses_projection_and_lstm_dims() {
        assert_eq!(
            normalize_weight_dims(Parakeet::Tdt, "enc.proj.weight", &[640, 1024]),
            vec![1024, 640]
        );
        assert_eq!(
            normalize_weight_dims(Parakeet::Tdt, "dec.lstm.0.w_ih", &[2560, 640]),
            vec![640, 2560]
        );
        assert_eq!(
            normalize_weight_dims(Parakeet::Tdt, "joint.out.bias", &[8198]),
            vec![8198]
        );
    }

    #[test]
    fn metadata_declares_tdt_contract_keys() {
        let metadata = parakeet_tdt_runtime_gguf_metadata(
            &fixture_config(),
            &ParakeetTdtImportRequest {
                source_root: PathBuf::from("/tmp/src"),
                output_root: PathBuf::from("/tmp/out.oasr"),
                model_id: "parakeet-tdt-test".to_string(),
                quantization: ParakeetTdtQuantizationMode::Fp16,
            },
            &["a".to_string()],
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
        assert_eq!(
            metadata.get(PARAKEET_TDT_BLANK_TOKEN_ID_KEY),
            Some(&GgufWriteValue::U32(4))
        );
        assert_eq!(
            metadata.get(PARAKEET_TDT_DURATIONS_KEY),
            Some(&GgufWriteValue::U32Array(vec![0, 1, 2, 3, 4]))
        );
        assert_eq!(
            metadata.get(PARAKEET_TDT_SCALE_INPUT_KEY),
            Some(&GgufWriteValue::U32(0))
        );
    }

    /// Producer (run with `--ignored`) that writes the host-local fp16 pack the
    /// encoder smoke + transcription gates consume. Not a gate; emits the file.
    #[test]
    #[ignore = "produces the host-local parakeet-tdt-0.6b-v3 .oasr pack"]
    fn produce_parakeet_tdt_06b_v3_fp16_pack() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/models/parakeet-tdt-0.6b-v3-source");
        if !source.join(SOURCE_MODEL_SAFETENSORS).exists() {
            eprintln!("skipping: parakeet-tdt-0.6b-v3 source not present");
            return;
        }
        let output = source.join("openasr/parakeet-tdt-0.6b-v3-fp16.oasr");
        std::fs::create_dir_all(output.parent().unwrap()).unwrap();
        let result = convert_local_parakeet_tdt_source_to_runtime_pack(&ParakeetTdtImportRequest {
            source_root: source,
            output_root: output.clone(),
            model_id: "parakeet-tdt-0.6b-v3".to_string(),
            quantization: ParakeetTdtQuantizationMode::Fp16,
        })
        .expect("parakeet-tdt fp16 pack");
        eprintln!(
            "wrote {} ({} tensors, blank {})",
            output.display(),
            result.tensor_count,
            result.blank_token_id
        );
    }
}
