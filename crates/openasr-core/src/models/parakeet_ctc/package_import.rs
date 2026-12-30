//! Convert a local `nvidia/parakeet-ctc-*` HF source (safetensors + config.json
//! + tokenizer.json) into an OpenASR `.oasr` (GGUF-v0) runtime pack.
//!
//! Mirrors `cohere::package_import` (the same safetensors→GGUF path) — the
//! conformer encoder-layer tensors map onto the SAME `enc.blk.{i}.*` convention
//! the shared `nn::encoder::conformer_block` consumes (so the per-layer math is
//! the already-proven cohere block). The genuinely-new tensors are the
//! dw-striding subsampling prelude (`enc.sub.*`), the CTC head (`ctc.head.*`),
//! and the BatchNorm tensors folded into the depthwise at runtime load.

// The importer is exercised by the round-trip test + the #[ignore] pack producer
// until S4 wires a `model-pack import-parakeet-ctc` CLI command + the executor.
#![allow(dead_code)]

use super::runtime_contract::KEYS;
use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;

use crate::VerifiedPack;
use crate::arch::PARAKEET_CTC_GGML_ARCHITECTURE_ID;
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

const SOURCE_CONFIG_JSON: &str = "config.json";
const SOURCE_MODEL_SAFETENSORS: &str = "model.safetensors";

pub type ParakeetCtcQuantizationMode = PackQuant;

#[derive(Debug, Clone)]
pub struct ParakeetCtcImportRequest {
    pub source_root: PathBuf,
    pub output_root: PathBuf,
    pub model_id: String,
    pub quantization: ParakeetCtcQuantizationMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParakeetCtcImportResult {
    pub output_path: PathBuf,
    pub verified_pack: VerifiedPack,
    pub tensor_count: usize,
    pub blank_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct ParakeetConfigJson {
    encoder_config: ParakeetEncoderConfigJson,
    vocab_size: usize,
    pad_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct ParakeetEncoderConfigJson {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    conv_kernel_size: usize,
    num_mel_bins: usize,
    subsampling_factor: usize,
    subsampling_conv_channels: usize,
}

pub fn convert_local_parakeet_ctc_source_to_runtime_pack(
    request: &ParakeetCtcImportRequest,
) -> Result<ParakeetCtcImportResult, LocalSourceImportError> {
    validate_output_pack_extension(&request.output_root)?;
    let config: ParakeetConfigJson =
        read_source_json_file(&request.source_root, SOURCE_CONFIG_JSON)?;
    let vocab_tokens = load_vocab_tokens(&request.source_root, config.vocab_size, "parakeet-ctc")?;
    let model_path = request.source_root.join(SOURCE_MODEL_SAFETENSORS);
    let safetensors = SafetensorsFile::open(&model_path)?;

    let blank_token_id = config.pad_token_id;
    let tensors = build_runtime_tensors(
        Parakeet::Ctc,
        TENSOR_QUANTIZATION_CONTRACT,
        remap_parakeet_tensor_name,
        &safetensors,
        request.quantization,
    )?;
    let metadata = parakeet_runtime_gguf_metadata(&config, request, &vocab_tokens);

    let verified = OasrPackWriter::write(
        &request.output_root,
        PackEnvelope::asr(PARAKEET_CTC_GGML_ARCHITECTURE_ID),
        metadata,
        &tensors,
    )
    .map_err(|error| {
        validate_error(format!(
            "parakeet-ctc OASR writer failed for '{}': {error}",
            request.output_root.display()
        ))
    })?;
    let tensor_count = verified.preflight().tensor_index().tensors().len();
    Ok(ParakeetCtcImportResult {
        output_path: request.output_root.clone(),
        verified_pack: verified,
        tensor_count,
        blank_token_id,
    })
}

fn remap_parakeet_tensor_name(source_name: &str) -> Option<MappedTensor> {
    match source_name {
        "ctc_head.weight" => mapped("ctc.head.weight".to_string(), TensorStorage::F16Quantizable),
        "ctc_head.bias" => mapped("ctc.head.bias".to_string(), TensorStorage::F32),
        _ => map_encoder(source_name, Parakeet::Ctc),
    }
}

/// Runtime tensor name prefix for the parakeet-ctc conformer encoder
/// (`enc.*`). Shared with `models::pack_quant_audit`'s encoder-floor rule --
/// the single source of truth for "which parakeet-ctc tensors are
/// audio-encoder".
pub(crate) const AUDIO_ENCODER_TENSOR_NAME_PREFIXES: &[&str] = &["enc."];

pub(crate) const TENSOR_QUANTIZATION_CONTRACT: TensorQuantizationContract =
    TensorQuantizationContract::SemanticRolesV1 {
        model_architecture: PARAKEET_CTC_GGML_ARCHITECTURE_ID,
        classify: |name| {
            TensorRole::weight_by_encoder_prefix(name, AUDIO_ENCODER_TENSOR_NAME_PREFIXES)
        },
        quantized_axis: QuantizedAxis::First,
    };

fn parakeet_runtime_gguf_metadata(
    config: &ParakeetConfigJson,
    request: &ParakeetCtcImportRequest,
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
    put_u32(KEYS.vocab_size, config.vocab_size as u32);
    put_u32(
        super::runtime_contract::PARAKEET_CTC_BLANK_TOKEN_ID_KEY,
        config.pad_token_id,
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
    use crate::ggml_runtime::read_gguf_tensor_index;
    use crate::models::fastconformer::parakeet_import::enc_blk;
    use std::collections::BTreeSet;
    use std::path::Path;

    fn fixture_request() -> ParakeetCtcImportRequest {
        ParakeetCtcImportRequest {
            source_root: PathBuf::from("/tmp/parakeet-src"),
            output_root: PathBuf::from("/tmp/parakeet-out.oasr"),
            model_id: "parakeet-ctc-test".to_string(),
            quantization: ParakeetCtcQuantizationMode::Q8_0,
        }
    }

    fn fixture_config() -> ParakeetConfigJson {
        ParakeetConfigJson {
            encoder_config: ParakeetEncoderConfigJson {
                hidden_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                intermediate_size: 32,
                conv_kernel_size: 9,
                num_mel_bins: 80,
                subsampling_factor: 8,
                subsampling_conv_channels: 16,
            },
            vocab_size: 4,
            pad_token_id: 3,
        }
    }

    #[test]
    fn parakeet_runtime_metadata_leaves_envelope_keys_to_shared_writer() {
        let metadata = parakeet_runtime_gguf_metadata(
            &fixture_config(),
            &fixture_request(),
            &["<blank>".to_string(), "a".to_string(), "b".to_string()],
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

    /// End-to-end round-trip on the real downloaded pack (skipped when absent so
    /// CI without host-local weights still passes). Gates the S2 importer: every
    /// expected conformer-layer tensor + subsampling + ctc head present, with
    /// projection dims reversed to ggml `[in, out]`, blank id 1024.
    ///
    /// Heavy (>60s): imports + quantizes the full multi-GB safetensors. Ignored by
    /// default to keep the suite fast; run on a host with the pack via
    /// `cargo nextest run --run-ignored all -E 'test(imports_parakeet_ctc_06b_round_trip)'`.
    #[test]
    #[ignore = "heavy: imports+quantizes a multi-GB model (>60s); run via --run-ignored"]
    fn imports_parakeet_ctc_06b_round_trip_when_pack_present() {
        let source_root = Path::new("../../tmp/models/parakeet-ctc-0.6b");
        let abs = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/models/parakeet-ctc-0.6b");
        let source = if source_root.join("model.safetensors").exists() {
            source_root.to_path_buf()
        } else if abs.join("model.safetensors").exists() {
            abs
        } else {
            eprintln!("skipping: parakeet-ctc-0.6b pack not present");
            return;
        };

        let output = std::env::temp_dir().join("oasr_parakeet_ctc_roundtrip.oasr");
        let _ = std::fs::remove_file(&output);
        let result = convert_local_parakeet_ctc_source_to_runtime_pack(&ParakeetCtcImportRequest {
            source_root: source,
            output_root: output.clone(),
            model_id: "parakeet-ctc-0.6b-test".to_string(),
            quantization: ParakeetCtcQuantizationMode::Fp16,
        })
        .expect("parakeet import");
        assert_eq!(result.blank_token_id, 1024);
        let index = read_gguf_tensor_index(&output).expect("read back semantic tensor index");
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

        // 24 conformer layers, each with the full ConformerBlockWeights set.
        for layer in 0..24 {
            for suffix in [
                "ff1.norm.weight",
                "ff1.up.weight",
                "ff1.down.weight",
                "attn.norm.weight",
                "attn.q.weight",
                "attn.k.weight",
                "attn.v.weight",
                "attn.out.weight",
                "attn.pos.weight",
                "attn.pos_bias_u",
                "attn.pos_bias_v",
                "conv.norm.weight",
                "conv.pw1.weight",
                "conv.dw.weight",
                "conv.bn.weight",
                "conv.bn.mean",
                "conv.bn.var",
                "conv.pw2.weight",
                "ff2.norm.weight",
                "ff2.up.weight",
                "ff2.down.weight",
                "out.norm.weight",
            ] {
                assert!(
                    names.contains(enc_blk(layer, suffix).as_str()),
                    "missing {layer}.{suffix}"
                );
            }
        }
        // Parakeet dims reversed to ggml [in, out].
        // Linear projections reversed HF [out,in] -> ggml [in,out].
        assert_eq!(dims_of(&enc_blk(0, "ff1.up.weight")), vec![1024, 4096]);
        assert_eq!(dims_of(&enc_blk(0, "ff1.down.weight")), vec![4096, 1024]);
        assert_eq!(dims_of(&enc_blk(0, "attn.q.weight")), vec![1024, 1024]);
        // pos_bias_u/v reversed [heads, head_dim] -> [head_dim, heads] (matches cohere).
        assert_eq!(dims_of(&enc_blk(0, "attn.pos_bias_u")), vec![128, 8]);
        // Subsampling conv0 reversed HF [OC,IC,kh,kw] -> ggml [kw,kh,IC,OC].
        assert!(names.contains("enc.sub.linear.weight"));
        assert_eq!(dims_of("enc.sub.layers.0.weight"), vec![3, 3, 1, 256]);
        // CTC head reversed; element count is vocab*hidden regardless of squeeze.
        assert_eq!(
            dims_of("ctc.head.weight").iter().product::<u64>(),
            1025 * 1024
        );
        assert_eq!(dims_of("ctc.head.bias"), vec![1025]);

        let _ = std::fs::remove_file(&output);
    }

    /// Producer (run with `--ignored`) that writes the canonical fp16 `.oasr` pack
    /// used by the S3 encoder smoke + S4 WER gate. Not a gate; just emits the file.
    #[test]
    #[ignore = "produces the host-local parakeet-ctc-0.6b .oasr pack"]
    fn produce_parakeet_ctc_06b_fp16_pack() {
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/models/parakeet-ctc-0.6b");
        let output = source.join("openasr/parakeet-ctc-0.6b-fp16.oasr");
        std::fs::create_dir_all(output.parent().unwrap()).unwrap();
        let result = convert_local_parakeet_ctc_source_to_runtime_pack(&ParakeetCtcImportRequest {
            source_root: source,
            output_root: output.clone(),
            model_id: "parakeet-ctc-0.6b".to_string(),
            quantization: ParakeetCtcQuantizationMode::Fp16,
        })
        .expect("parakeet fp16 pack");
        eprintln!(
            "wrote {} ({} tensors, blank {})",
            output.display(),
            result.tensor_count,
            result.blank_token_id
        );
    }
}
