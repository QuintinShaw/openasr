//! Local GigaAM-v4 import through the shared transactional pack writer.

use super::ffn_permutation::FfnPermutations;
use super::tokenizer::{CtcTokenizer, GigaamHead, RnntTokenizer};
use super::{quantization, tensor_names};
#[cfg(test)]
use crate::ggml_runtime::GgufWriteTensor;
use crate::ggml_runtime::{
    GgufStreamTensorSpec, GgufWriteError, GgufWriteTensorType, GgufWriteValue,
    write_gguf_file_streaming_v0,
};
use crate::models::local_source_import::{
    LocalSourceImportError, SafetensorsFile, validate_error, validate_output_pack_extension,
};
use crate::models::oasr_metadata::{OasrPackWriter, PackEnvelope};
use crate::models::pack_quant::PackQuant;
use crate::models::pack_requant::requantize_tensor_rows;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Contracts are for the official GigaAM-v4 CTC revision
/// 5b81216afa29c8b5a1a3e64c424c8416e18c1e5b and RNNT revision
/// 9fe3ebf50c9e0cce5eed60d546938632238b6a96, not arbitrary Zapformer
/// configurations. The files contain metadata only, never weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SourceVariant {
    Ctc,
    Rnnt,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum TensorNameSpace {
    Source,
    #[cfg(test)]
    Compact,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SourceTensorError {
    UnknownOrDuplicateName,
    MissingOrExtraTensor,
    DtypeOrShapeMismatch,
    InvalidContract,
    InvalidPayload,
    #[cfg(test)]
    PayloadRead,
}

pub(super) struct TensorSpec<'a> {
    pub(super) dtype: &'a str,
    pub(super) shape: Vec<u64>,
}

pub(super) fn source_specs_text(variant: SourceVariant) -> &'static str {
    match variant {
        SourceVariant::Ctc => include_str!("tensor_specs_v4_ctc.txt"),
        SourceVariant::Rnnt => include_str!("tensor_specs_v4_rnnt.txt"),
    }
}

pub(super) fn source_specs(
    variant: SourceVariant,
) -> Result<BTreeMap<String, TensorSpec<'static>>, SourceTensorError> {
    let text = source_specs_text(variant);
    let mut specs = BTreeMap::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let id = fields.next().ok_or(SourceTensorError::InvalidContract)?;
        let dtype = fields.next().ok_or(SourceTensorError::InvalidContract)?;
        let shape_text = fields.next().ok_or(SourceTensorError::InvalidContract)?;
        // A dash represents a rank-zero tensor; no dimension is implied.
        let shape = if shape_text == "-" {
            Vec::new()
        } else {
            shape_text
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<u64>, _>>()
                .map_err(|_| SourceTensorError::InvalidContract)?
        };
        let compact = format!("g4.{id}");
        if fields.next().is_some()
            || tensor_names::expand_name(&compact).is_err()
            || specs.insert(compact, TensorSpec { dtype, shape }).is_some()
        {
            return Err(SourceTensorError::InvalidContract);
        }
    }
    Ok(specs)
}

/// Validate identities, dtypes and exact source-order dimensions after the
/// shared safetensors parser has validated the file's byte ranges. This does
/// not create a pack or certify a converter or a runtime tensor layout.
pub(crate) fn validate_source_tensors(
    source: &SafetensorsFile,
    variant: SourceVariant,
) -> Result<(), SourceTensorError> {
    validate_tensor_metadata(
        source
            .header()
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.dtype.as_str(), t.shape.as_slice())),
        variant,
        TensorNameSpace::Source,
    )
}

/// Also checks compact identities before a future writer/reader consumes them;
/// dimensions here remain safetensors (source) order, not GGUF order.
pub(crate) fn validate_tensor_metadata<'a>(
    tensors: impl IntoIterator<Item = (&'a str, &'a str, &'a [u64])>,
    variant: SourceVariant,
    namespace: TensorNameSpace,
) -> Result<(), SourceTensorError> {
    let specs = source_specs(variant)?;
    let mut seen = BTreeSet::new();
    for (name, dtype, shape) in tensors {
        let compact = match namespace {
            TensorNameSpace::Source => tensor_names::compact_name(name),
            #[cfg(test)]
            TensorNameSpace::Compact => tensor_names::expand_name(name).map(|_| name.to_owned()),
        }
        .map_err(|_| SourceTensorError::UnknownOrDuplicateName)?;
        if !seen.insert(compact.clone()) {
            return Err(SourceTensorError::UnknownOrDuplicateName);
        }
        let spec = specs
            .get(&compact)
            .ok_or(SourceTensorError::MissingOrExtraTensor)?;
        if dtype != spec.dtype || shape != spec.shape {
            return Err(SourceTensorError::DtypeOrShapeMismatch);
        }
    }
    if seen.len() != specs.len() {
        return Err(SourceTensorError::MissingOrExtraTensor);
    }
    Ok(())
}

/// Convert one validated checkpoint at a time without accumulating all weights.
/// This is a data-layout seam only: it does not write or admit a pack. Source
/// PyTorch dimensions are row-major and GGML dimensions are fastest-first;
/// reversing dimensions therefore preserves the element bytes without a
/// transpose. GGML has no rank-zero tensor, so a scalar is represented as [1].
/// The eventual runtime must apply this same convention, including for mel,
/// rotary tables, embeddings and convolution kernels. A later invalid payload
/// or consumer error may follow earlier callbacks; consumers must not expose
/// their output before the entire operation succeeds.
#[cfg(test)]
pub(crate) fn for_each_native_source_tensor(
    source: &SafetensorsFile,
    variant: SourceVariant,
    mut consume: impl FnMut(GgufWriteTensor) -> Result<(), SourceTensorError>,
) -> Result<(), SourceTensorError> {
    validate_source_tensors(source, variant)?;
    for tensor in &source.header().tensors {
        let bytes = source
            .tensor_data(tensor)
            .map_err(|_| SourceTensorError::PayloadRead)?;
        let output = native_tensor(&tensor.name, &tensor.dtype, &tensor.shape, bytes)?;
        consume(output)?;
    }
    Ok(())
}

#[cfg(test)]
fn native_tensor(
    source_name: &str,
    dtype: &str,
    shape: &[u64],
    bytes: &[u8],
) -> Result<GgufWriteTensor, SourceTensorError> {
    let (spec, tensor_type) =
        tensor_layout(source_name, dtype, shape, bytes.len(), PackQuant::Fp16)?;
    if !quantization::finite_payload(spec.ggml_type, bytes) {
        return Err(SourceTensorError::InvalidPayload);
    }
    Ok(GgufWriteTensor {
        name: spec.name,
        dims: spec.dims,
        tensor_type,
        data: bytes.to_vec(),
    })
}

fn tensor_layout(
    source_name: &str,
    dtype: &str,
    shape: &[u64],
    byte_len: usize,
    tier: PackQuant,
) -> Result<(GgufStreamTensorSpec, GgufWriteTensorType), SourceTensorError> {
    let name = tensor_names::compact_name(source_name)
        .map_err(|_| SourceTensorError::UnknownOrDuplicateName)?;
    if shape.len() > 4 || shape.contains(&0) || shape.iter().any(|&d| d > i64::MAX as u64) {
        return Err(SourceTensorError::InvalidPayload);
    }
    let (tensor_type, width) = match dtype {
        "F16" => (GgufWriteTensorType::F16, 2_usize),
        "F32" => (GgufWriteTensorType::F32, 4_usize),
        _ => return Err(SourceTensorError::DtypeOrShapeMismatch),
    };
    let count = shape
        .iter()
        .try_fold(1_usize, |count, &dim| {
            usize::try_from(dim)
                .ok()
                .and_then(|dim| count.checked_mul(dim))
        })
        .and_then(|count| count.checked_mul(width))
        .ok_or(SourceTensorError::InvalidPayload)?;
    if byte_len != count {
        return Err(SourceTensorError::InvalidPayload);
    }
    let dims = if shape.is_empty() {
        vec![1]
    } else {
        shape.iter().rev().copied().collect()
    };
    let target = quantization::write_type(&name, &dims, tier, tensor_type)
        .map_err(|_| SourceTensorError::InvalidContract)?;
    Ok((
        GgufStreamTensorSpec {
            name,
            dims,
            ggml_type: target.ggml_type(),
        },
        tensor_type,
    ))
}

// Canonical semantic config for the pinned official revisions. CTC vocabulary
// arrays are checked separately by CtcTokenizer before comparing this value.
const CTC_CONFIG_WITHOUT_VOCABULARIES: &str = r#"
{
  "architectures": [
    "GigaAMModel"
  ],
  "auto_map": {
    "AutoConfig": "modeling_gigaam.GigaAMConfig",
    "AutoModel": "modeling_gigaam.GigaAMModel"
  },
  "cfg": {
    "decodings": {
      "e2e": {
        "_target_": "gigaam.decoding.CTCGreedyDecoding",
        "model_path": null
      },
      "raw": {
        "_target_": "gigaam.decoding.CTCGreedyDecoding",
        "model_path": null
      }
    },
    "encoder": {
      "_target_": "gigaam.encoder.ZapformerEncoder",
      "activation": "SiLU",
      "causal_frontend": true,
      "chunk_size": [
        -1,
        4,
        8,
        16
      ],
      "conv_params": "5,0,5",
      "downsampling_factor": "1,2,1",
      "dual_mode": true,
      "encoder_dim": "768,1024,768",
      "feedforward_multiple": "4,4,4",
      "frontend_channels": "16,32,64",
      "in_channels": 64,
      "num_encoder_layers": "4,11,4",
      "num_heads": "12,16,12",
      "query_head_dim": "32,32,32",
      "value_head_dim": "32,32,32",
      "window_size": [
        [
          -1,
          -1
        ],
        [
          32,
          0
        ],
        [
          32,
          0
        ],
        [
          32,
          0
        ]
      ]
    },
    "encoder_autocast_dtype": "float32",
    "heads": {
      "e2e": {
        "_target_": "gigaam.decoder.CTCHead",
        "feat_in": 768,
        "num_classes": 146
      },
      "raw": {
        "_target_": "gigaam.decoder.CTCHead",
        "feat_in": 768,
        "num_classes": 61
      }
    },
    "model_name": "ctc",
    "preprocessor": {
      "_target_": "gigaam.preprocess.FeatureExtractor",
      "center": false,
      "features": 64,
      "highfreq": 8000,
      "hop_length": 160,
      "lowfreq": 0,
      "mel_norm": null,
      "mel_scale": "htk",
      "n_fft": 320,
      "sample_rate": 16000,
      "win_length": 320
    },
    "streaming": {
      "contexts": [
        {
          "future_context_ms": 160,
          "left_context": 32
        },
        {
          "future_context_ms": 320,
          "left_context": 32
        },
        {
          "future_context_ms": 640,
          "left_context": 32
        }
      ]
    }
  },
  "dtype": "float32",
  "model_type": "gigaam",
  "transformers_version": "4.57.1"
}
"#;
const RNNT_CONFIG_WITHOUT_VOCABULARIES: &str = r#"
{
  "architectures": [
    "GigaAMModel"
  ],
  "auto_map": {
    "AutoConfig": "modeling_gigaam.GigaAMConfig",
    "AutoModel": "modeling_gigaam.GigaAMModel"
  },
  "cfg": {
    "decodings": {
      "e2e": {
        "_target_": "gigaam.decoding.RNNTGreedyDecoding",
        "max_symbols_per_step": 10,
        "model_path": "e2e_tokenizer.model"
      },
      "raw": {
        "_target_": "gigaam.decoding.RNNTGreedyDecoding",
        "max_symbols_per_step": 10,
        "model_path": "raw_tokenizer.model"
      }
    },
    "encoder": {
      "_target_": "gigaam.encoder.ZapformerEncoder",
      "activation": "SiLU",
      "causal_frontend": true,
      "chunk_size": [
        -1,
        4,
        8,
        16
      ],
      "conv_params": "5,0,5",
      "downsampling_factor": "1,2,1",
      "dual_mode": true,
      "encoder_dim": "768,1024,768",
      "feedforward_multiple": "4,4,4",
      "frontend_channels": "16,32,64",
      "in_channels": 64,
      "num_encoder_layers": "4,11,4",
      "num_heads": "12,16,12",
      "query_head_dim": "32,32,32",
      "value_head_dim": "32,32,32",
      "window_size": [
        [
          -1,
          -1
        ],
        [
          32,
          0
        ],
        [
          32,
          0
        ],
        [
          32,
          0
        ]
      ]
    },
    "encoder_autocast_dtype": "float32",
    "heads": {
      "e2e": {
        "_target_": "gigaam.decoder.RNNTHead",
        "decoder": {
          "num_classes": 1025,
          "pred_hidden": 320,
          "pred_rnn_layers": 1
        },
        "joint": {
          "enc_hidden": 768,
          "joint_hidden": 320,
          "num_classes": 1025,
          "pred_hidden": 320
        }
      },
      "raw": {
        "_target_": "gigaam.decoder.RNNTHead",
        "decoder": {
          "num_classes": 1025,
          "pred_hidden": 320,
          "pred_rnn_layers": 1
        },
        "joint": {
          "enc_hidden": 768,
          "joint_hidden": 320,
          "num_classes": 1025,
          "pred_hidden": 320
        }
      }
    },
    "model_name": "rnnt",
    "preprocessor": {
      "_target_": "gigaam.preprocess.FeatureExtractor",
      "center": false,
      "features": 64,
      "highfreq": 8000,
      "hop_length": 160,
      "lowfreq": 0,
      "mel_norm": null,
      "mel_scale": "htk",
      "n_fft": 320,
      "sample_rate": 16000,
      "win_length": 320
    },
    "streaming": {
      "contexts": [
        {
          "future_context_ms": 160,
          "left_context": 32
        },
        {
          "future_context_ms": 320,
          "left_context": 32
        },
        {
          "future_context_ms": 640,
          "left_context": 32
        }
      ]
    }
  },
  "dtype": "float32",
  "model_type": "gigaam",
  "transformers_version": "4.57.1"
}
"#;

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_TOKENIZER_BYTES: u64 = 16 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SourceConfigError {
    Read,
    TooLarge,
    InvalidConfig,
    InvalidVocabulary,
}

/// Original bytes remain bound to their selected head; these are not pack
/// authentication and do not by themselves admit a model to execution.
pub(crate) enum SourceVocabulary {
    Ctc(Vec<String>),
    Rnnt(Vec<u8>),
}

pub(crate) struct SourceHeadAssets {
    pub classes: u32,
    pub blank: u32,
    pub vocabulary: SourceVocabulary,
}

pub(crate) struct SourceTextAssets {
    pub raw: SourceHeadAssets,
    pub e2e: SourceHeadAssets,
}

fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>, SourceConfigError> {
    let file = std::fs::File::open(path).map_err(|_| SourceConfigError::Read)?;
    let mut bytes = Vec::new();
    file.take(max + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| SourceConfigError::Read)?;
    if bytes.len() as u64 > max {
        return Err(SourceConfigError::TooLarge);
    }
    Ok(bytes)
}

/// Validate the whole fixed configuration, including unknown keys, before any
/// tokenizer assets can be accepted. JSON whitespace and key order are not
/// significant; duplicate keys are never accepted.
fn parse_source_config(
    bytes: &[u8],
    variant: SourceVariant,
) -> Result<Option<(Vec<String>, Vec<String>)>, SourceConfigError> {
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err(SourceConfigError::TooLarge);
    }
    let text = std::str::from_utf8(bytes).map_err(|_| SourceConfigError::InvalidConfig)?;
    crate::models::safetensors_json::reject_duplicate_json_keys(text)
        .map_err(|_| SourceConfigError::InvalidConfig)?;
    let mut config: serde_json::Value =
        serde_json::from_str(text).map_err(|_| SourceConfigError::InvalidConfig)?;
    let vocabularies = if variant == SourceVariant::Ctc {
        let decodings = config
            .get_mut("cfg")
            .and_then(|v| v.get_mut("decodings"))
            .and_then(serde_json::Value::as_object_mut)
            .ok_or(SourceConfigError::InvalidConfig)?;
        let mut take = |head: &str| -> Result<Vec<String>, SourceConfigError> {
            let value = decodings
                .get_mut(head)
                .and_then(serde_json::Value::as_object_mut)
                .and_then(|head| head.remove("vocabulary"))
                .ok_or(SourceConfigError::InvalidConfig)?;
            serde_json::from_value(value).map_err(|_| SourceConfigError::InvalidConfig)
        };
        let raw = take("raw")?;
        let e2e = take("e2e")?;
        CtcTokenizer::new(GigaamHead::Raw, raw.clone())
            .map_err(|_| SourceConfigError::InvalidVocabulary)?;
        CtcTokenizer::new(GigaamHead::E2e, e2e.clone())
            .map_err(|_| SourceConfigError::InvalidVocabulary)?;
        Some((raw, e2e))
    } else {
        None
    };
    let expected = match variant {
        SourceVariant::Ctc => CTC_CONFIG_WITHOUT_VOCABULARIES,
        SourceVariant::Rnnt => RNNT_CONFIG_WITHOUT_VOCABULARIES,
    };
    let expected: serde_json::Value =
        serde_json::from_str(expected).map_err(|_| SourceConfigError::InvalidConfig)?;
    if config != expected {
        return Err(SourceConfigError::InvalidConfig);
    }
    Ok(vocabularies)
}

fn validate_rnnt_models(raw: Vec<u8>, e2e: Vec<u8>) -> Result<SourceTextAssets, SourceConfigError> {
    RnntTokenizer::new(GigaamHead::Raw, &raw).map_err(|_| SourceConfigError::InvalidVocabulary)?;
    RnntTokenizer::new(GigaamHead::E2e, &e2e).map_err(|_| SourceConfigError::InvalidVocabulary)?;
    Ok(SourceTextAssets {
        raw: SourceHeadAssets {
            classes: 1025,
            blank: 1024,
            vocabulary: SourceVocabulary::Rnnt(raw),
        },
        e2e: SourceHeadAssets {
            classes: 1025,
            blank: 1024,
            vocabulary: SourceVocabulary::Rnnt(e2e),
        },
    })
}

/// Only fixed local names are opened. Configuration, both heads, their exact
/// vocabularies and blank IDs are checked; no source pack is produced.
pub(crate) fn load_source_text_assets(
    root: &Path,
    variant: SourceVariant,
) -> Result<SourceTextAssets, SourceConfigError> {
    let config = read_bounded(&root.join("config.json"), MAX_CONFIG_BYTES)?;
    let vocabularies = parse_source_config(&config, variant)?;
    match (variant, vocabularies) {
        (SourceVariant::Ctc, Some((raw, e2e))) => Ok(SourceTextAssets {
            raw: SourceHeadAssets {
                classes: 61,
                blank: 60,
                vocabulary: SourceVocabulary::Ctc(raw),
            },
            e2e: SourceHeadAssets {
                classes: 146,
                blank: 145,
                vocabulary: SourceVocabulary::Ctc(e2e),
            },
        }),
        (SourceVariant::Rnnt, None) => validate_rnnt_models(
            read_bounded(&root.join("raw_tokenizer.model"), MAX_TOKENIZER_BYTES)?,
            read_bounded(&root.join("e2e_tokenizer.model"), MAX_TOKENIZER_BYTES)?,
        ),
        _ => Err(SourceConfigError::InvalidConfig),
    }
}

/// Dual-head metadata keys. These do not replace the protected
/// envelope and are not an admission decision.
pub(super) const META_VARIANT: &str = "gigaam.v4.variant";
// Use the shared quant key so the common requantizer cannot leave a stale
// family-specific precision tag behind when it rewrites a pack.
pub(super) const META_STORAGE: &str = "openasr.pack.quant";
pub(super) const META_RAW_CLASSES: &str = "gigaam.v4.raw.classes";
pub(super) const META_RAW_BLANK: &str = "gigaam.v4.raw.blank";
pub(super) const META_RAW_TOKENS: &str = "gigaam.v4.raw.tokenizer";
pub(super) const META_E2E_CLASSES: &str = "gigaam.v4.e2e.classes";
pub(super) const META_E2E_BLANK: &str = "gigaam.v4.e2e.blank";
pub(super) const META_E2E_TOKENS: &str = "gigaam.v4.e2e.tokenizer";
pub(super) const CANDIDATE_METADATA_KEYS: [&str; 8] = [
    META_VARIANT,
    META_STORAGE,
    META_RAW_CLASSES,
    META_RAW_BLANK,
    META_RAW_TOKENS,
    META_E2E_CLASSES,
    META_E2E_BLANK,
    META_E2E_TOKENS,
];

/// RNNT model bytes use a u32 array because the shared GGUF metadata seam
/// has no byte-array type. Every element must fit u8 when decoded.
fn candidate_metadata(
    variant: SourceVariant,
    assets: &SourceTextAssets,
    tier: PackQuant,
) -> Result<BTreeMap<String, GgufWriteValue>, String> {
    let mut metadata = BTreeMap::new();
    metadata.insert(
        META_VARIANT.into(),
        GgufWriteValue::String(
            match variant {
                SourceVariant::Ctc => "ctc",
                SourceVariant::Rnnt => "rnnt",
            }
            .into(),
        ),
    );
    metadata.insert(
        META_STORAGE.into(),
        GgufWriteValue::String(quantization::storage(tier)?.into()),
    );
    for (head, asset, classes_key, blank_key, tokenizer_key) in [
        (
            GigaamHead::Raw,
            &assets.raw,
            META_RAW_CLASSES,
            META_RAW_BLANK,
            META_RAW_TOKENS,
        ),
        (
            GigaamHead::E2e,
            &assets.e2e,
            META_E2E_CLASSES,
            META_E2E_BLANK,
            META_E2E_TOKENS,
        ),
    ] {
        let (classes, blank) = match (variant, head) {
            (SourceVariant::Ctc, GigaamHead::Raw) => (61, 60),
            (SourceVariant::Ctc, GigaamHead::E2e) => (146, 145),
            (SourceVariant::Rnnt, _) => (1025, 1024),
        };
        if asset.classes != classes || asset.blank != blank {
            return Err("invalid GigaAM head geometry".into());
        }
        let vocab = match (variant, &asset.vocabulary) {
            (SourceVariant::Ctc, SourceVocabulary::Ctc(vocab)) => {
                CtcTokenizer::new(head, vocab.clone())
                    .map_err(|_| "invalid GigaAM CTC tokenizer")?;
                GgufWriteValue::StringArray(vocab.clone())
            }
            (SourceVariant::Rnnt, SourceVocabulary::Rnnt(model)) => {
                RnntTokenizer::new(head, model).map_err(|_| "invalid GigaAM RNNT tokenizer")?;
                GgufWriteValue::U32Array(model.iter().map(|&byte| u32::from(byte)).collect())
            }
            _ => return Err("GigaAM tokenizer variant mismatch".into()),
        };
        metadata.insert(classes_key.into(), GgufWriteValue::U32(classes));
        metadata.insert(blank_key.into(), GgufWriteValue::U32(blank));
        metadata.insert(tokenizer_key.into(), vocab);
    }
    Ok(metadata)
}

pub type GigaamQuantizationMode = PackQuant;

#[derive(Debug, Clone)]
pub struct GigaamImportRequest {
    pub source_root: PathBuf,
    pub output_root: PathBuf,
    pub model_id: String,
    pub quantization: GigaamQuantizationMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GigaamImportResult {
    pub output_path: PathBuf,
    pub verified_pack: crate::VerifiedPack,
    pub tensor_count: usize,
}

pub(super) const META_MODEL_ID: &str = "openasr.model.id";

pub(super) fn validate_model_id(
    id: &str,
    variant: SourceVariant,
    tier: PackQuant,
) -> Result<(), String> {
    let parsed = crate::parse_model_ref(id).map_err(|e| e.to_string())?;
    let incompatible = match variant {
        SourceVariant::Ctc => "gigaam-v4-rnnt",
        SourceVariant::Rnnt => "gigaam-v4-ctc",
    };
    if parsed.family.trim().eq_ignore_ascii_case(incompatible) {
        return Err("GigaAM model ID and variant disagree".into());
    }
    if let Some(tag) = parsed.tag
        && crate::canonical_quant_tag(&tag) != tier.label()
    {
        return Err("GigaAM model ID and storage disagree".into());
    }
    Ok(())
}

fn write_payload(
    spec: &GgufStreamTensorSpec,
    source: GgufWriteTensorType,
    bytes: &[u8],
    sink: &mut dyn std::io::Write,
) -> Result<(), GgufWriteError> {
    let invalid = |reason: String| GgufWriteError::TensorStreamingProducer {
        name: spec.name.clone(),
        reason,
    };
    if !quantization::finite_payload(source.ggml_type(), bytes) {
        return Err(invalid("nonfinite GigaAM source tensor".into()));
    }
    if spec.ggml_type == source.ggml_type() {
        sink.write_all(bytes).map_err(|e| invalid(e.to_string()))
    } else {
        requantize_tensor_rows(spec, source.ggml_type(), bytes, sink)
    }
}

/// The source geometry selects the variant, never the user-supplied ID.
pub fn convert_local_gigaam_source_to_runtime_pack(
    request: &GigaamImportRequest,
) -> Result<GigaamImportResult, LocalSourceImportError> {
    let tier = request.quantization;
    quantization::storage(tier).map_err(validate_error)?;
    validate_output_pack_extension(&request.output_root)?;
    let source = SafetensorsFile::open(request.source_root.join("model.safetensors"))?;
    let variant = [SourceVariant::Ctc, SourceVariant::Rnnt]
        .into_iter()
        .find(|&variant| validate_source_tensors(&source, variant).is_ok())
        .ok_or_else(|| validate_error("invalid GigaAM source tensors"))?;
    validate_model_id(&request.model_id, variant, tier).map_err(validate_error)?;
    // Quantized imports pair each feed-forward hidden unit deterministically
    // before block quantization; FP16 packs stay byte-identical to source.
    let ffn_permutations = if tier == PackQuant::Fp16 {
        None
    } else {
        Some(FfnPermutations::from_source(&source).map_err(validate_error)?)
    };
    let assets = load_source_text_assets(&request.source_root, variant)
        .map_err(|e| validate_error(format!("GigaAM source text: {e:?}")))?;
    let mut metadata = candidate_metadata(variant, &assets, tier).map_err(validate_error)?;
    metadata.insert(
        META_MODEL_ID.into(),
        GgufWriteValue::String(request.model_id.trim().into()),
    );
    // Keep the same source mapping through both passes. Only the header and
    // one quantization row are materialized, not a second model-sized Vec.
    let mut specs = Vec::new();
    let mut native = Vec::new();
    for t in &source.header().tensors {
        let (spec, ty) = tensor_layout(
            &t.name,
            &t.dtype,
            &t.shape,
            source.tensor_data(t)?.len(),
            tier,
        )
        .map_err(|e| validate_error(format!("GigaAM tensor layout: {e:?}")))?;
        specs.push(spec);
        native.push(ty);
    }
    let transaction = OasrPackWriter::begin(
        &request.output_root,
        PackEnvelope::asr(crate::arch::GIGAAM_GGML_ARCHITECTURE_ID),
        metadata,
    )
    .map_err(|e| validate_error(format!("GigaAM pack staging: {e}")))?;
    write_gguf_file_streaming_v0(
        transaction.staging_path(),
        transaction.sealed_metadata(),
        &specs,
        |i, spec, sink| {
            let tensor = &source.header().tensors[i];
            let bytes = source.tensor_data(tensor).map_err(|e| {
                GgufWriteError::TensorStreamingProducer {
                    name: spec.name.clone(),
                    reason: e.to_string(),
                }
            })?;
            let permuted = match ffn_permutations.as_ref() {
                Some(permutations) => permutations
                    .transform(&tensor.name, &tensor.dtype, &tensor.shape, bytes)
                    .map_err(|reason| GgufWriteError::TensorStreamingProducer {
                        name: spec.name.clone(),
                        reason,
                    })?,
                None => None,
            };
            write_payload(spec, native[i], permuted.as_deref().unwrap_or(bytes), sink)
        },
    )
    .map_err(|e| validate_error(format!("GigaAM pack writer: {e}")))?;
    let verified_pack = transaction
        .commit()
        .map_err(|e| validate_error(format!("GigaAM verification: {e}")))?;
    Ok(GigaamImportResult {
        output_path: request.output_root.clone(),
        tensor_count: verified_pack.preflight().tensor_index().tensors().len(),
        verified_pack,
    })
}

#[cfg(test)]
mod source_tensor_tests {
    use super::*;
    use crate::ggml_runtime::{GgufMetadata, GgufMetadataValue};

    fn metadata_view(values: BTreeMap<String, GgufWriteValue>) -> GgufMetadata {
        let values = values
            .into_iter()
            .map(|(key, value)| {
                let value = match value {
                    GgufWriteValue::String(v) => GgufMetadataValue::String(v),
                    GgufWriteValue::U32(v) => GgufMetadataValue::U32(v),
                    GgufWriteValue::StringArray(v) => GgufMetadataValue::StringArray(v),
                    GgufWriteValue::U32Array(v) => GgufMetadataValue::U32Array(v),
                    _ => panic!("unexpected candidate metadata type"),
                };
                (key, value)
            })
            .collect();
        GgufMetadata::from_values_for_test(values)
    }

    #[test]
    fn pack_verifier_rejects_cross_variant_identity_before_publication() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("mismatch.oasr");
        for (variant, wrong_id) in [("ctc", "gigaam-v4-rnnt"), ("rnnt", "gigaam-v4-ctc")] {
            for tier in [PackQuant::Fp16, PackQuant::Q8_0, PackQuant::Q4_K] {
                let metadata = BTreeMap::from([
                    (META_VARIANT.into(), GgufWriteValue::String(variant.into())),
                    (
                        META_MODEL_ID.into(),
                        GgufWriteValue::String(wrong_id.into()),
                    ),
                    (
                        META_STORAGE.into(),
                        GgufWriteValue::String(tier.label().into()),
                    ),
                ]);
                let err = OasrPackWriter::write(
                    &output,
                    PackEnvelope::asr(crate::arch::GIGAAM_GGML_ARCHITECTURE_ID),
                    metadata,
                    &[GgufWriteTensor {
                        name: "g4.9".into(),
                        dims: vec![1],
                        tensor_type: GgufWriteTensorType::F16,
                        data: vec![0; 2],
                    }],
                )
                .unwrap_err();
                assert!(
                    matches!(err, crate::models::oasr_metadata::OasrPackWriteError::Verification {
                    source: crate::PackVerificationError::RuntimeContract { ref reason, .. }
                } if reason == "GigaAM model ID and variant disagree"),
                    "{err}"
                );
                assert!(!output.exists());
            }
        }
    }

    #[test]
    fn missing_source_never_publishes_a_pack() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("candidate.oasr");
        for quantization in [PackQuant::Fp16, PackQuant::Q8_0, PackQuant::Q4_K] {
            let err = convert_local_gigaam_source_to_runtime_pack(&GigaamImportRequest {
                source_root: dir.path().into(),
                output_root: output.clone(),
                model_id: "gigaam-v4-ctc".into(),
                quantization,
            })
            .unwrap_err();
            assert!(matches!(err, LocalSourceImportError::Read { .. }));
            assert!(!output.exists());
        }
    }

    #[test]
    #[ignore = "requires local official GIGAAM_CTC and GIGAAM_RNNT safetensors paths"]
    fn official_packs_verify_and_reject_corrupt_variant_for_each_tier() {
        use std::io::{Seek, SeekFrom, Write};
        for (key, variant) in [("GIGAAM_CTC", "ctc"), ("GIGAAM_RNNT", "rnnt")] {
            let source = PathBuf::from(std::env::var_os(key).expect("set checkpoint path"));
            for quantization in [PackQuant::Fp16, PackQuant::Q8_0, PackQuant::Q4_K] {
                let directory = tempfile::tempdir().unwrap();
                let output = directory.path().join("verified.oasr");
                let result = convert_local_gigaam_source_to_runtime_pack(&GigaamImportRequest {
                    source_root: source.parent().unwrap().to_owned(),
                    output_root: output.clone(),
                    model_id: format!("gigaam-v4-{variant}:{}", quantization.label()),
                    quantization,
                })
                .unwrap();
                assert!(result.verified_pack.proves_asr_family("gigaam", "gigaam"));
                let metadata = result.verified_pack.preflight().metadata();
                assert_eq!(metadata.get_string(META_VARIANT), Some(variant));
                assert_eq!(
                    metadata.get_string(META_STORAGE),
                    Some(quantization.label())
                );
                drop(result);
                // Corrupt only the variant value, preserving the GGUF wire type and length.
                let mut file = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&output)
                    .unwrap();
                let mut header = vec![0; 1024 * 1024];
                file.read_exact(&mut header).unwrap();
                let key_offset = header
                    .windows(META_VARIANT.len())
                    .position(|v| v == META_VARIANT.as_bytes())
                    .unwrap();
                let offset = key_offset + META_VARIANT.len() + 4 + 8;
                assert_eq!(&header[offset..offset + variant.len()], variant.as_bytes());
                file.seek(SeekFrom::Start(offset as u64)).unwrap();
                file.write_all(b"?").unwrap();
                drop(file);
                let err = crate::PackVerifier
                    .verify_candidate(crate::PackCandidate::new(output))
                    .unwrap_err();
                assert!(err.to_string().contains("invalid GigaAM variant"), "{err}");
            }
        }
    }

    #[test]
    fn storage_requires_an_exact_supported_tag() {
        use super::super::runtime_contract::candidate_quantization;
        let read = |value| {
            candidate_quantization(&metadata_view(BTreeMap::from([(
                META_STORAGE.into(),
                value,
            )])))
        };
        for (tag, tier) in [
            ("fp16", PackQuant::Fp16),
            ("q8_0", PackQuant::Q8_0),
            ("q4_k", PackQuant::Q4_K),
        ] {
            assert_eq!(read(GgufWriteValue::String(tag.into())).unwrap(), tier);
        }
        assert!(candidate_quantization(&metadata_view(BTreeMap::new())).is_err());
        assert!(read(GgufWriteValue::U32(4)).is_err());
        for tag in ["q3_k", "q4_k ", "Q8_0", ""] {
            assert!(read(GgufWriteValue::String(tag.into())).is_err());
        }
    }

    #[test]
    fn catalog_identity_must_match_source() {
        let ctc = |id| validate_model_id(id, SourceVariant::Ctc, PackQuant::Q4_K);
        for id in [
            "gigaam-v4-rnnt",
            "GiGaAM-v4-RNNT:q4",
            "gigaam-v4-ctc:q8_0",
            "custom:fp16",
            "custom:unknown",
            "GIGAAM-V4-CTC:Q4",
            " ",
        ] {
            assert!(ctc(id).is_err(), "{id}");
        }
        for id in [
            "custom",
            "gigaam-v4-ctc:q4_k",
            "GIGAAM-V4-CTC:q4",
            "custom:q4km",
        ] {
            assert!(ctc(id).is_ok(), "{id}");
        }
        assert!(
            validate_model_id("GIGAAM-V4-CTC:q4_k", SourceVariant::Rnnt, PackQuant::Q4_K).is_err()
        );
    }

    #[test]
    fn pack_identity_is_checked_before_loading_tokenizers() {
        for (id, reason) in [
            ("GIGAAM-V4-RNNT", "GigaAM model ID and variant disagree"),
            ("gigaam-v4-ctc:q8_0", "GigaAM model ID and storage disagree"),
        ] {
            let metadata = metadata_view(BTreeMap::from([
                (META_VARIANT.into(), GgufWriteValue::String("ctc".into())),
                (META_STORAGE.into(), GgufWriteValue::String("q4_k".into())),
                (META_MODEL_ID.into(), GgufWriteValue::String(id.into())),
            ]));
            assert_eq!(
                super::super::runtime_contract::validate_candidate_text_metadata(&metadata)
                    .err()
                    .as_deref(),
                Some(reason)
            );
        }
    }

    #[test]
    fn native_blocks_use_the_input_axis_and_never_demote_ffn() {
        let name = tensor_names::expand_name("g4.9").unwrap();
        let data: Vec<_> = (0..512u16)
            .flat_map(|i| (0x3000 + i).to_le_bytes())
            .collect();
        let layout = |shape: &[u64], tier| tensor_layout(name, "F16", shape, data.len(), tier);
        for (tier, ty, bytes) in [
            (PackQuant::Q8_0, GgufWriteTensorType::Q8_0, 16 * 34),
            (PackQuant::Q4_K, GgufWriteTensorType::Q4_K, 2 * 144),
        ] {
            let (spec, source) = layout(&[2, 256], tier).unwrap();
            let mut out = Vec::new();
            write_payload(&spec, source, &data, &mut out).unwrap();
            assert_eq!(spec.ggml_type, ty.ggml_type());
            assert_eq!(spec.dims, [256, 2]);
            assert_eq!(out.len(), bytes);
            assert!(out.iter().any(|&b| b != 0));
            let mut bad = data.clone();
            bad[1] = 0x7c;
            assert!(write_payload(&spec, source, &bad, &mut Vec::new()).is_err());
        }
        assert!(layout(&[2, 256], PackQuant::Q3_K).is_err());
        assert!(layout(&[4, 128], PackQuant::Q4_K).is_err());
    }

    fn valid(variant: SourceVariant) -> Vec<(String, String, Vec<u64>)> {
        source_specs(variant)
            .unwrap()
            .into_iter()
            .map(|(n, s)| (n, s.dtype.to_owned(), s.shape))
            .collect()
    }

    fn check(
        rows: &[(String, String, Vec<u64>)],
        variant: SourceVariant,
        ns: TensorNameSpace,
    ) -> Result<(), SourceTensorError> {
        validate_tensor_metadata(
            rows.iter()
                .map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())),
            variant,
            ns,
        )
    }

    #[test]
    fn both_name_spaces_and_variant_contracts() {
        for variant in [SourceVariant::Ctc, SourceVariant::Rnnt] {
            let mut rows = valid(variant);
            assert_eq!(
                rows.len(),
                if variant == SourceVariant::Ctc {
                    355
                } else {
                    373
                }
            );
            assert_eq!(check(&rows, variant, TensorNameSpace::Compact), Ok(()));
            for row in &mut rows {
                row.0 = tensor_names::expand_name(&row.0).unwrap().to_owned();
            }
            assert_eq!(check(&rows, variant, TensorNameSpace::Source), Ok(()));
            let other = if variant == SourceVariant::Ctc {
                SourceVariant::Rnnt
            } else {
                SourceVariant::Ctc
            };
            assert!(check(&rows, other, TensorNameSpace::Source).is_err());
        }
    }

    #[test]
    fn rejects_corrupt_metadata() {
        let variant = SourceVariant::Ctc;
        let original = valid(variant);
        let mut rows = original.clone();
        rows.pop();
        assert_eq!(
            check(&rows, variant, TensorNameSpace::Compact),
            Err(SourceTensorError::MissingOrExtraTensor)
        );
        let mut rows = original.clone();
        let extra = valid(SourceVariant::Rnnt)
            .into_iter()
            .find(|row| !original.iter().any(|existing| existing.0 == row.0))
            .unwrap();
        rows.push(extra);
        assert_eq!(
            check(&rows, variant, TensorNameSpace::Compact),
            Err(SourceTensorError::MissingOrExtraTensor)
        );
        let mut rows = original.clone();
        rows.push(rows[0].clone());
        assert_eq!(
            check(&rows, variant, TensorNameSpace::Compact),
            Err(SourceTensorError::UnknownOrDuplicateName)
        );
        let mut rows = original.clone();
        rows[0].0 = "g4.000".into();
        assert_eq!(
            check(&rows, variant, TensorNameSpace::Compact),
            Err(SourceTensorError::UnknownOrDuplicateName)
        );
        let mut rows = original.clone();
        rows[0].1 = "F64".into();
        assert_eq!(
            check(&rows, variant, TensorNameSpace::Compact),
            Err(SourceTensorError::DtypeOrShapeMismatch)
        );
        let mut rows = original.clone();
        rows[0].2.push(u64::MAX);
        assert_eq!(
            check(&rows, variant, TensorNameSpace::Compact),
            Err(SourceTensorError::DtypeOrShapeMismatch)
        );
        let mut rows = original.clone();
        rows[0].2[0] ^= 1;
        assert_eq!(
            check(&rows, variant, TensorNameSpace::Compact),
            Err(SourceTensorError::DtypeOrShapeMismatch)
        );
        let mut rows = original.clone();
        rows.push(("model.encoder.bad\0".into(), "F16".into(), vec![1]));
        assert!(check(&rows, variant, TensorNameSpace::Source).is_err());
    }

    #[test]
    fn shared_parser_rejects_independent_corrupt_files() {
        use crate::models::local_source_import::parse_safetensors_header;
        let path = std::path::Path::new("synthetic.safetensors");
        for header in [
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            r#"{"x":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,4]}}"#,
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        ] {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(&[0; 4]);
            assert!(parse_safetensors_header(path, &bytes).is_err(), "{header}");
        }
        assert!(parse_safetensors_header(path, &u64::MAX.to_le_bytes()).is_err());
    }

    #[test]
    fn native_tensor_preserves_layout_and_rejects_invalid_input() {
        let name = "model.encoder.encoder.out_norm.scale";
        let source = [0x0000_u16, 0x8000, 0x0001, 0x3c00, 0x4000, 0x4200];
        let bytes: Vec<_> = source.into_iter().flat_map(u16::to_le_bytes).collect();
        let tensor = native_tensor(name, "F16", &[2, 3], &bytes).unwrap();
        assert_eq!(tensor.dims, [3, 2]);
        assert_eq!(tensor.tensor_type, GgufWriteTensorType::F16);
        // Row-major source [row, col] corresponds to GGML [col, row].
        for row in 0..2 {
            for col in 0..3 {
                let offset = 2 * (row * 3 + col);
                assert_eq!(&tensor.data[offset..offset + 2], &bytes[offset..offset + 2]);
            }
        }
        let scalar = native_tensor(name, "F32", &[], &(-0.0_f32).to_le_bytes()).unwrap();
        assert_eq!(scalar.dims, [1]);
        assert_eq!(scalar.data, (-0.0_f32).to_le_bytes());
        for (dtype, shape, data) in [
            ("F16", vec![0], vec![]),
            ("F16", vec![1, 1, 1, 1, 1], vec![0, 0]),
            ("F16", vec![u64::MAX], vec![0, 0]),
            ("F16", vec![1], vec![0]),
            ("F16", vec![1], vec![0, 0x7c]),
            ("F16", vec![1], vec![1, 0x7e]),
            ("F32", vec![1], f32::NAN.to_le_bytes().to_vec()),
            ("BF16", vec![1], vec![0, 0]),
        ] {
            assert!(native_tensor(name, dtype, &shape, &data).is_err());
        }
        assert!(native_tensor("unknown", "F16", &[1], &[0, 0]).is_err());
    }

    #[test]
    fn config_rejects_tampering_and_missing_files() {
        let good = RNNT_CONFIG_WITHOUT_VOCABULARIES.as_bytes();
        assert!(matches!(
            parse_source_config(good, SourceVariant::Rnnt),
            Ok(None)
        ));
        let template: serde_json::Value = serde_json::from_slice(good).unwrap();
        for (pointer, value) in [
            (
                "/cfg/encoder/encoder_dim",
                serde_json::json!("768,1024,769"),
            ),
            ("/cfg/encoder/num_heads", serde_json::json!(12)),
            ("/cfg/heads/raw/joint/num_classes", serde_json::json!(1024)),
            (
                "/cfg/heads/e2e/decoder/pred_rnn_layers",
                serde_json::json!(2),
            ),
            (
                "/cfg/decodings/raw/model_path",
                serde_json::json!("e2e_tokenizer.model"),
            ),
            ("/cfg/preprocessor/sample_rate", serde_json::json!(16001)),
            ("/cfg/model_name", serde_json::json!("ctc")),
        ] {
            let mut altered = template.clone();
            *altered.pointer_mut(pointer).unwrap() = value;
            assert!(
                parse_source_config(&serde_json::to_vec(&altered).unwrap(), SourceVariant::Rnnt)
                    .is_err(),
                "{pointer}"
            );
        }
        let mut altered = template.clone();
        altered["cfg"].as_object_mut().unwrap().remove("heads");
        assert!(
            parse_source_config(&serde_json::to_vec(&altered).unwrap(), SourceVariant::Rnnt)
                .is_err()
        );
        let mut altered = template;
        altered["unexpected"] = serde_json::json!(true);
        assert!(
            parse_source_config(&serde_json::to_vec(&altered).unwrap(), SourceVariant::Rnnt)
                .is_err()
        );
        assert!(parse_source_config(br#"{"cfg":{},"cfg":{}}"#, SourceVariant::Rnnt).is_err());
        assert!(parse_source_config(&[0xff], SourceVariant::Rnnt).is_err());
        assert_eq!(
            parse_source_config(
                &vec![b' '; MAX_CONFIG_BYTES as usize + 1],
                SourceVariant::Rnnt
            )
            .err(),
            Some(SourceConfigError::TooLarge)
        );
        let dir = tempfile::tempdir().unwrap();
        assert!(matches!(
            load_source_text_assets(dir.path(), SourceVariant::Rnnt),
            Err(SourceConfigError::Read)
        ));
        std::fs::write(dir.path().join("config.json"), good).unwrap();
        assert!(matches!(
            load_source_text_assets(dir.path(), SourceVariant::Rnnt),
            Err(SourceConfigError::Read)
        ));
        std::fs::write(
            dir.path().join("raw_tokenizer.model"),
            vec![0; MAX_TOKENIZER_BYTES as usize + 1],
        )
        .unwrap();
        assert!(matches!(
            load_source_text_assets(dir.path(), SourceVariant::Rnnt),
            Err(SourceConfigError::TooLarge)
        ));
    }

    #[test]
    #[ignore = "requires local verified official checkpoint paths in GIGAAM_CTC and GIGAAM_RNNT"]
    fn official_text_assets_and_head_swaps() {
        for (key, variant) in [
            ("GIGAAM_CTC", SourceVariant::Ctc),
            ("GIGAAM_RNNT", SourceVariant::Rnnt),
        ] {
            let path =
                std::path::PathBuf::from(std::env::var_os(key).expect("set checkpoint path"));
            let root = path.parent().unwrap();
            let assets = load_source_text_assets(root, variant).unwrap();
            let candidate = candidate_metadata(variant, &assets, PackQuant::Fp16).unwrap();
            let (decoded_variant, decoded) =
                super::super::runtime_contract::validate_candidate_text_metadata(&metadata_view(
                    candidate.clone(),
                ))
                .unwrap();
            assert_eq!(decoded_variant, variant);
            for (original, restored) in [
                (&assets.raw.vocabulary, &decoded.raw.vocabulary),
                (&assets.e2e.vocabulary, &decoded.e2e.vocabulary),
            ] {
                match (original, restored) {
                    (SourceVocabulary::Ctc(a), SourceVocabulary::Ctc(b)) => assert_eq!(a, b),
                    (SourceVocabulary::Rnnt(a), SourceVocabulary::Rnnt(b)) => assert_eq!(a, b),
                    _ => panic!("metadata tokenizer variant changed"),
                }
            }
            assert_eq!(
                (
                    decoded.raw.classes,
                    decoded.raw.blank,
                    decoded.e2e.classes,
                    decoded.e2e.blank
                ),
                (
                    assets.raw.classes,
                    assets.raw.blank,
                    assets.e2e.classes,
                    assets.e2e.blank
                )
            );
            let mut bad = candidate.clone();
            bad.remove(META_E2E_TOKENS);
            assert!(
                super::super::runtime_contract::validate_candidate_text_metadata(&metadata_view(
                    bad
                ))
                .is_err()
            );
            let mut bad = candidate.clone();
            bad.insert(META_RAW_BLANK.into(), GgufWriteValue::U32(0));
            assert!(
                super::super::runtime_contract::validate_candidate_text_metadata(&metadata_view(
                    bad
                ))
                .is_err()
            );
            let mut bad = candidate.clone();
            bad.insert(
                META_RAW_CLASSES.into(),
                GgufWriteValue::String("invalid".into()),
            );
            assert!(
                super::super::runtime_contract::validate_candidate_text_metadata(&metadata_view(
                    bad
                ))
                .is_err()
            );
            let mut bad = candidate.clone();
            bad.insert("gigaam.v4.extra".into(), GgufWriteValue::U32(0));
            assert!(
                super::super::runtime_contract::validate_candidate_text_metadata(&metadata_view(
                    bad
                ))
                .is_err()
            );
            let mut bad = candidate.clone();
            let raw = bad.remove(META_RAW_TOKENS).unwrap();
            let e2e = bad.insert(META_E2E_TOKENS.into(), raw).unwrap();
            bad.insert(META_RAW_TOKENS.into(), e2e);
            assert!(
                super::super::runtime_contract::validate_candidate_text_metadata(&metadata_view(
                    bad
                ))
                .is_err()
            );
            if variant == SourceVariant::Rnnt {
                let mut bad = candidate;
                if let Some(GgufWriteValue::U32Array(bytes)) = bad.get_mut(META_RAW_TOKENS) {
                    bytes[0] = 256;
                } else {
                    panic!("wrong metadata type");
                }
                assert!(
                    super::super::runtime_contract::validate_candidate_text_metadata(
                        &metadata_view(bad)
                    )
                    .is_err()
                );
            }
            let config = std::fs::read(root.join("config.json")).unwrap();
            let other = if variant == SourceVariant::Ctc {
                SourceVariant::Rnnt
            } else {
                SourceVariant::Ctc
            };
            assert!(parse_source_config(&config, other).is_err());
            match (assets.raw.vocabulary, assets.e2e.vocabulary) {
                (SourceVocabulary::Ctc(raw), SourceVocabulary::Ctc(e2e)) => {
                    assert_eq!(
                        (assets.raw.classes, assets.raw.blank, raw.len()),
                        (61, 60, 60)
                    );
                    assert_eq!(
                        (assets.e2e.classes, assets.e2e.blank, e2e.len()),
                        (146, 145, 145)
                    );
                    let mut altered: serde_json::Value = serde_json::from_slice(&config).unwrap();
                    altered["cfg"]["decodings"]["raw"]["vocabulary"] = serde_json::json!(e2e);
                    altered["cfg"]["decodings"]["e2e"]["vocabulary"] = serde_json::json!(raw);
                    assert!(
                        parse_source_config(&serde_json::to_vec(&altered).unwrap(), variant)
                            .is_err()
                    );
                    let mut altered: serde_json::Value = serde_json::from_slice(&config).unwrap();
                    altered["cfg"]["decodings"]["raw"]["vocabulary"][0] =
                        serde_json::json!("tampered");
                    assert!(
                        parse_source_config(&serde_json::to_vec(&altered).unwrap(), variant)
                            .is_err()
                    );
                    let mut altered: serde_json::Value = serde_json::from_slice(&config).unwrap();
                    altered["cfg"]["decodings"]["e2e"]
                        .as_object_mut()
                        .unwrap()
                        .remove("vocabulary");
                    assert!(
                        parse_source_config(&serde_json::to_vec(&altered).unwrap(), variant)
                            .is_err()
                    );
                    let mut altered: serde_json::Value = serde_json::from_slice(&config).unwrap();
                    altered["cfg"]["decodings"]["raw"]["vocabulary"][0] = serde_json::json!(7);
                    assert!(
                        parse_source_config(&serde_json::to_vec(&altered).unwrap(), variant)
                            .is_err()
                    );
                }
                (SourceVocabulary::Rnnt(raw), SourceVocabulary::Rnnt(e2e)) => {
                    assert_eq!((assets.raw.classes, assets.raw.blank), (1025, 1024));
                    assert_eq!((assets.e2e.classes, assets.e2e.blank), (1025, 1024));
                    let dir = tempfile::tempdir().unwrap();
                    std::fs::write(dir.path().join("config.json"), &config).unwrap();
                    std::fs::write(dir.path().join("raw_tokenizer.model"), &raw).unwrap();
                    assert!(matches!(
                        load_source_text_assets(dir.path(), variant),
                        Err(SourceConfigError::Read)
                    ));
                    assert!(validate_rnnt_models(e2e.clone(), raw.clone()).is_err());
                    let mut altered = raw.clone();
                    altered[0] ^= 1;
                    assert!(validate_rnnt_models(altered, e2e.clone()).is_err());
                    assert!(validate_rnnt_models(raw[..raw.len() - 1].to_vec(), e2e).is_err());
                }
                _ => panic!("wrong tokenizer variant"),
            }
        }
    }

    #[test]
    #[ignore = "requires local verified official checkpoint paths in GIGAAM_CTC and GIGAAM_RNNT"]
    fn official_source_rows_match_storage_contract() {
        use crate::ggml_runtime::{GGML_TYPE_Q4_K, GGML_TYPE_Q8_0};

        for key in ["GIGAAM_CTC", "GIGAAM_RNNT"] {
            let file = SafetensorsFile::open(std::env::var_os(key).expect("checkpoint")).unwrap();
            for (tier, expected) in [
                (PackQuant::Fp16, (0, 0)),
                (PackQuant::Q8_0, (128, 0)),
                (PackQuant::Q4_K, (74, 54)),
            ] {
                let mut counts = (0, 0);
                let mut payload = Vec::new();
                for tensor in &file.header().tensors {
                    let bytes = file.tensor_data(tensor).unwrap();
                    let (spec, native) = tensor_layout(
                        &tensor.name,
                        &tensor.dtype,
                        &tensor.shape,
                        bytes.len(),
                        tier,
                    )
                    .unwrap();
                    payload.clear();
                    write_payload(&spec, native, bytes, &mut payload).unwrap();
                    let elements = spec.dims.iter().product::<u64>();
                    let size = match spec.ggml_type {
                        GGML_TYPE_Q8_0 => {
                            counts.0 += 1;
                            elements / 32 * 34
                        }
                        GGML_TYPE_Q4_K => {
                            counts.1 += 1;
                            elements / 256 * 144
                        }
                        _ => {
                            assert_eq!(spec.ggml_type, native.ggml_type());
                            assert!(payload == bytes, "{} changed", spec.name);
                            bytes.len() as u64
                        }
                    };
                    assert_eq!(payload.len() as u64, size, "{}", spec.name);
                    assert!(quantization::finite_payload(spec.ggml_type, &payload));
                }
                assert_eq!(counts, expected, "{key} {tier:?}");
            }
        }
    }

    #[test]
    #[ignore = "requires local verified official checkpoint paths in GIGAAM_CTC and GIGAAM_RNNT"]
    fn official_safetensors_pass_shared_parser_and_contract() {
        for (key, variant) in [
            ("GIGAAM_CTC", SourceVariant::Ctc),
            ("GIGAAM_RNNT", SourceVariant::Rnnt),
        ] {
            let path = std::env::var_os(key).expect("set checkpoint path");
            let file = SafetensorsFile::open(path).expect("shared safetensors parser");
            assert_eq!(validate_source_tensors(&file, variant), Ok(()));
            let other = if variant == SourceVariant::Ctc {
                SourceVariant::Rnnt
            } else {
                SourceVariant::Ctc
            };
            let mut called = false;
            assert!(
                for_each_native_source_tensor(&file, other, |_| {
                    called = true;
                    Ok(())
                })
                .is_err()
            );
            assert!(!called);
            let mut count = 0;
            let (mut mel, mut conv, mut conv2d, mut rope, mut scalar, mut embed) =
                (0, 0, 0, 0, 0, 0);
            for_each_native_source_tensor(&file, variant, |output| {
                let name = tensor_names::expand_name(&output.name).unwrap();
                let original = file.tensor(name).unwrap();
                let input = file.tensor_data(original).unwrap();
                let expected_dims: Vec<_> = if original.shape.is_empty() {
                    vec![1]
                } else {
                    original.shape.iter().rev().copied().collect()
                };
                assert_eq!(output.dims, expected_dims, "{name}");
                assert_eq!(
                    output.tensor_type,
                    if original.dtype == "F16" {
                        GgufWriteTensorType::F16
                    } else {
                        GgufWriteTensorType::F32
                    },
                    "{name}"
                );
                // Exact byte equality establishes every element's bitwise round trip.
                assert_eq!(output.data, input, "{name}");
                if name.ends_with("mel_scale.fb") {
                    assert_eq!(output.dims, [64, 161]);
                    mel += 1;
                }
                if name.ends_with("depthwise_conv.weight") && original.shape == [768, 1, 5] {
                    assert_eq!(output.dims, [5, 1, 768]);
                    conv += 1;
                }
                if name.ends_with("convnext.depthwise_conv.weight") {
                    assert_eq!(output.dims, [3, 3, 1, 64]);
                    conv2d += 1;
                }
                if name.contains("rope_bank.tables") {
                    assert_eq!(output.dims, [16, 10000, 1, 1]);
                    rope += 1;
                }
                if name.ends_with("decoder.embed.weight") {
                    assert_eq!(output.dims, [320, 1025]);
                    embed += 1;
                }
                if original.shape.is_empty() {
                    assert_eq!(output.dims, [1]);
                    scalar += 1;
                }
                count += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!((mel, conv2d, rope, scalar), (1, 1, 8, 2));
            assert!(conv > 0);
            assert_eq!(embed, if variant == SourceVariant::Rnnt { 2 } else { 0 });
            assert_eq!(
                count,
                if variant == SourceVariant::Ctc {
                    355
                } else {
                    373
                }
            );
        }
    }
}
