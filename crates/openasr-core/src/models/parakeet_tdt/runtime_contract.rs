//! parakeet-tdt execution metadata + runtime tensor contract parsed from the
//! `.oasr` GGUF header. The validator is depth-complete: a pack must satisfy
//! the metadata contract AND the full runtime tensor binding (the shared
//! bias-free FastConformer encoder plus the joint encoder projection, LSTM
//! predictor, and fused joint head) before it can be admitted, so a malformed
//! pack fails closed at verification instead of deep inside the weight loader.

use crate::GgufTensorIndex;
use crate::ggml_runtime::GgufMetadata;
use crate::models::fastconformer::{
    FastConformerContractGeometry, fastconformer_encoder_tensor_descriptors,
    parakeet::Parakeet,
    parakeet_contract::{EncoderKeys, TensorContractError},
};
use crate::models::runtime_contract::{
    MetadataContractError, required_u64_scalar, u64_to_u32, u64_to_usize,
};
use crate::models::tensor_binding::{TensorBindingDescriptor, TensorBindingDescriptorRequirement};

pub(crate) const PARAKEET_TDT_SUBSAMPLING_FACTOR_KEY: &str = "parakeet-tdt.subsampling_factor";
pub(crate) const PARAKEET_TDT_SCALE_INPUT_KEY: &str = "parakeet-tdt.scale_input";
pub(crate) const PARAKEET_TDT_BLANK_TOKEN_ID_KEY: &str = "parakeet-tdt.blank_token_id";
pub(crate) const PARAKEET_TDT_PRED_HIDDEN_KEY: &str = "parakeet-tdt.pred_hidden";
pub(crate) const PARAKEET_TDT_PRED_LAYERS_KEY: &str = "parakeet-tdt.pred_layers";
pub(crate) const PARAKEET_TDT_JOINT_HIDDEN_KEY: &str = "parakeet-tdt.joint_hidden";
pub(crate) const PARAKEET_TDT_N_DURATIONS_KEY: &str = "parakeet-tdt.n_durations";
pub(crate) const PARAKEET_TDT_DURATIONS_KEY: &str = "parakeet-tdt.durations";
pub(crate) const PARAKEET_TDT_MAX_SYMBOLS_PER_STEP_KEY: &str = "parakeet-tdt.max_symbols_per_step";

pub(super) const KEYS: EncoderKeys = EncoderKeys {
    n_layers: "parakeet-tdt.n_layers",
    hidden_size: "parakeet-tdt.hidden_size",
    n_heads: "parakeet-tdt.n_heads",
    head_dim: "parakeet-tdt.head_dim",
    ffn_dim: "parakeet-tdt.ffn_dim",
    conv_kernel: "parakeet-tdt.conv_kernel",
    n_mels: "parakeet-tdt.n_mels",
    subsampling_factor: PARAKEET_TDT_SUBSAMPLING_FACTOR_KEY,
    subsampling_channels: "parakeet-tdt.subsampling_channels",
    vocab_size: "parakeet-tdt.vocab_size",
};

pub(crate) const PARAKEET_TDT_MAX_PRED_HIDDEN: usize = 65_536;
pub(crate) const PARAKEET_TDT_MAX_JOINT_HIDDEN: usize = 65_536;
pub(crate) const PARAKEET_TDT_MAX_N_DURATIONS: usize = 1_024;
pub(crate) const PARAKEET_TDT_MAX_SYMBOLS_PER_STEP: usize = 1_024;
/// The TDT tail tensors outside the shared FastConformer encoder: 2
/// `enc.proj`, 1 `dec.embed`, 4 LSTM tensors per predictor layer, 4 joint.
fn parakeet_tdt_tail_descriptor_count(pred_layers: usize) -> usize {
    3usize
        .saturating_add(pred_layers.saturating_mul(4))
        .saturating_add(4)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParakeetTdtExecutionMetadata {
    pub n_layers: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub conv_kernel: usize,
    pub n_mels: usize,
    pub subsampling_factor: usize,
    pub subsampling_channels: usize,
    /// NeMo/HF `scale_input`: multiply the subsampled input by sqrt(d_model)
    /// before the conformer stack. FALSE for parakeet-tdt-0.6b-v3 (the HF
    /// conversion this pack imports from does not scale); stored per pack so
    /// a future checkpoint that scales stays honest.
    pub scale_input: bool,
    /// Token vocab INCLUDING the blank (8193 for v3; blank = 8192 = last id).
    pub vocab_size: usize,
    pub blank_token_id: u32,
    pub pred_hidden: usize,
    pub pred_layers: usize,
    pub joint_hidden: usize,
    /// Number of TDT duration bins. The duration values are the CONTIGUOUS
    /// range `0..n_durations` (validated at import and again here), so the
    /// decode loop can use the argmax duration index as the frame skip.
    pub n_durations: usize,
    pub max_symbols_per_step: usize,
}

pub(crate) fn parse_parakeet_tdt_execution_metadata(
    metadata: &GgufMetadata,
) -> Result<ParakeetTdtExecutionMetadata, MetadataContractError> {
    let usize_key = |key: &'static str| -> Result<usize, MetadataContractError> {
        u64_to_usize(required_u64_scalar(metadata, key)?, key)
    };
    let parsed = ParakeetTdtExecutionMetadata {
        n_layers: usize_key(KEYS.n_layers)?,
        hidden_size: usize_key(KEYS.hidden_size)?,
        n_heads: usize_key(KEYS.n_heads)?,
        head_dim: usize_key(KEYS.head_dim)?,
        ffn_dim: usize_key(KEYS.ffn_dim)?,
        conv_kernel: usize_key(KEYS.conv_kernel)?,
        n_mels: usize_key(KEYS.n_mels)?,
        subsampling_factor: usize_key(KEYS.subsampling_factor)?,
        subsampling_channels: usize_key(KEYS.subsampling_channels)?,
        scale_input: required_u64_scalar(metadata, PARAKEET_TDT_SCALE_INPUT_KEY)? != 0,
        vocab_size: usize_key(KEYS.vocab_size)?,
        blank_token_id: u64_to_u32(
            required_u64_scalar(metadata, PARAKEET_TDT_BLANK_TOKEN_ID_KEY)?,
            PARAKEET_TDT_BLANK_TOKEN_ID_KEY,
        )?,
        pred_hidden: usize_key(PARAKEET_TDT_PRED_HIDDEN_KEY)?,
        pred_layers: usize_key(PARAKEET_TDT_PRED_LAYERS_KEY)?,
        joint_hidden: usize_key(PARAKEET_TDT_JOINT_HIDDEN_KEY)?,
        n_durations: usize_key(PARAKEET_TDT_N_DURATIONS_KEY)?,
        max_symbols_per_step: usize_key(PARAKEET_TDT_MAX_SYMBOLS_PER_STEP_KEY)?,
    };
    let ParakeetTdtExecutionMetadata {
        subsampling_factor,
        vocab_size,
        blank_token_id,
        pred_hidden,
        pred_layers,
        joint_hidden,
        n_durations,
        max_symbols_per_step,
        ..
    } = parsed;
    let geometry = parakeet_tdt_contract_geometry(&parsed);
    KEYS.validate_dimensions(
        &geometry,
        subsampling_factor,
        vocab_size,
        &[
            (
                PARAKEET_TDT_PRED_HIDDEN_KEY,
                pred_hidden,
                Some(PARAKEET_TDT_MAX_PRED_HIDDEN),
            ),
            (PARAKEET_TDT_PRED_LAYERS_KEY, pred_layers, None),
            (
                PARAKEET_TDT_JOINT_HIDDEN_KEY,
                joint_hidden,
                Some(PARAKEET_TDT_MAX_JOINT_HIDDEN),
            ),
            (
                PARAKEET_TDT_N_DURATIONS_KEY,
                n_durations,
                Some(PARAKEET_TDT_MAX_N_DURATIONS),
            ),
            (
                PARAKEET_TDT_MAX_SYMBOLS_PER_STEP_KEY,
                max_symbols_per_step,
                Some(PARAKEET_TDT_MAX_SYMBOLS_PER_STEP),
            ),
        ],
    )?;
    // The blank must be the last vocab slot (NeMo RNNT/TDT convention; the
    // vocab_size here already includes it).
    if (blank_token_id as usize).checked_add(1) != Some(vocab_size) {
        return Err(MetadataContractError::InvalidValue {
            key: PARAKEET_TDT_BLANK_TOKEN_ID_KEY,
            reason: format!(
                "blank {blank_token_id} must be the last vocab slot (vocab_size {vocab_size})"
            ),
        });
    }
    KEYS.validate_heads(&geometry)?;
    // TDT decode requires a 2-layer LSTM predictor (v3's shape); fail closed on
    // anything else rather than run a structurally different prediction net.
    if pred_layers != 2 {
        return Err(MetadataContractError::InvalidValue {
            key: PARAKEET_TDT_PRED_LAYERS_KEY,
            reason: format!("parakeet-tdt runtime supports pred_layers 2 only, got {pred_layers}"),
        });
    }
    // The decode loop uses the duration argmax INDEX as the frame skip, which
    // is only sound when the trained duration bins are exactly 0..n. Enforce
    // the stored `durations` array agrees (import wrote it from config.json).
    let durations = metadata
        .get_u32_array(PARAKEET_TDT_DURATIONS_KEY)
        .ok_or_else(|| MetadataContractError::InvalidValue {
            key: PARAKEET_TDT_DURATIONS_KEY,
            reason: "missing durations array".to_string(),
        })?;
    let contiguous = durations.len() == n_durations
        && durations
            .iter()
            .enumerate()
            .all(|(index, &value)| value as usize == index);
    if !contiguous {
        return Err(MetadataContractError::InvalidValue {
            key: PARAKEET_TDT_DURATIONS_KEY,
            reason: format!(
                "durations {durations:?} must be the contiguous range 0..{n_durations}"
            ),
        });
    }

    KEYS.validate_obligations(&geometry, parakeet_tdt_tail_descriptor_count(pred_layers))?;
    Ok(parsed)
}

pub(crate) fn validate_runtime_pack_contract(
    preflight: &crate::GgufRuntimeSourcePreflight,
) -> Result<(), String> {
    let metadata =
        parse_parakeet_tdt_execution_metadata(preflight.metadata()).map_err(|error| {
            crate::models::runtime_pack_contract::metadata_validation_error("parakeet-tdt", error)
        })?;
    validate_parakeet_tdt_runtime_tensors_with_index(preflight.tensor_index(), &metadata)
        .map_err(crate::models::runtime_pack_contract::tensor_validation_error)
}

fn parakeet_tdt_contract_geometry(
    metadata: &ParakeetTdtExecutionMetadata,
) -> FastConformerContractGeometry {
    FastConformerContractGeometry {
        n_layers: metadata.n_layers,
        hidden_size: metadata.hidden_size,
        ffn_dim: metadata.ffn_dim,
        conv_kernel: metadata.conv_kernel,
        n_heads: metadata.n_heads,
        head_dim: metadata.head_dim,
        n_mels: metadata.n_mels,
        subsampling_channels: metadata.subsampling_channels,
        // v3 ships no attn/conv/FFN bias tensors.
        bias_present: false,
    }
}

/// The runtime tensor contract for one parakeet-tdt pack: the shared
/// FastConformer encoder (subsampling prelude + bias-free conformer stack),
/// the joint encoder projection, the LSTM prediction network, and the fused
/// joint head the family executor materializes. Derived extents use
/// saturating arithmetic: parsing already caps every input, so saturation is
/// unreachable defense in depth that stays fail-closed at validation (no pack
/// tensor can match a saturated requirement) instead of wrapping.
pub(crate) fn parakeet_tdt_runtime_tensor_binding_descriptors(
    metadata: &ParakeetTdtExecutionMetadata,
) -> Vec<TensorBindingDescriptor> {
    let mut descriptors =
        fastconformer_encoder_tensor_descriptors(&parakeet_tdt_contract_geometry(metadata));
    let hidden = metadata.hidden_size;
    let joint = metadata.joint_hidden;
    let pred = metadata.pred_hidden;
    let out_rows = metadata.vocab_size.saturating_add(metadata.n_durations);
    let gate_dim = pred.saturating_mul(4);
    let mut push =
        |tensor_name: &str, requirement: TensorBindingDescriptorRequirement, reason: &str| {
            descriptors.push(TensorBindingDescriptor {
                tensor_name: tensor_name.to_string(),
                requirement,
                reason: reason.to_string(),
            });
        };
    // TDT tail storage matches the packer reverse of HF [out, in] -> ggml
    // [in, out]. Both device graph mul_mat and the CPU scalar oracle pin that
    // ordered layout; embed/LSTM keep the reversed GGUF dims even though the
    // CPU oracle's flat host buffer is still HF row-major.
    push(
        "enc.proj.weight",
        TensorBindingDescriptorRequirement::ExactDims(vec![hidden, joint]),
        "joint encoder projection must be ggml [hidden_size, joint_hidden]",
    );
    push(
        "enc.proj.bias",
        TensorBindingDescriptorRequirement::VectorLen(joint),
        "joint encoder projection bias must span joint_hidden",
    );
    push(
        "dec.embed.weight",
        TensorBindingDescriptorRequirement::ExactDims(vec![pred, metadata.vocab_size]),
        "predictor embedding must be ggml [pred_hidden, vocab_size]",
    );
    for layer in 0..metadata.pred_layers {
        for suffix in ["w_ih", "w_hh"] {
            push(
                &format!("dec.lstm.{layer}.{suffix}"),
                TensorBindingDescriptorRequirement::ExactDims(vec![pred, gate_dim]),
                "LSTM gate weight must be ggml [pred_hidden, 4*pred_hidden]",
            );
        }
        for suffix in ["b_ih", "b_hh"] {
            push(
                &format!("dec.lstm.{layer}.{suffix}"),
                TensorBindingDescriptorRequirement::VectorLen(gate_dim),
                "LSTM gate bias must span 4*pred_hidden",
            );
        }
    }
    push(
        "joint.pred.weight",
        TensorBindingDescriptorRequirement::ExactDims(vec![pred, joint]),
        "predictor projection must be ggml [pred_hidden, joint_hidden]",
    );
    push(
        "joint.pred.bias",
        TensorBindingDescriptorRequirement::VectorLen(joint),
        "predictor projection bias must span joint_hidden",
    );
    push(
        "joint.out.weight",
        TensorBindingDescriptorRequirement::ExactDims(vec![joint, out_rows]),
        "fused joint head must be ggml [joint_hidden, vocab + durations]",
    );
    push(
        "joint.out.bias",
        TensorBindingDescriptorRequirement::VectorLen(out_rows),
        "fused joint head bias must span vocab + durations",
    );
    descriptors
}

/// Validate the full runtime tensor set against the pack's tensor index.
pub(crate) fn validate_parakeet_tdt_runtime_tensors_with_index(
    index: &GgufTensorIndex,
    metadata: &ParakeetTdtExecutionMetadata,
) -> Result<(), TensorContractError> {
    let descriptors = parakeet_tdt_runtime_tensor_binding_descriptors(metadata);
    Parakeet::Tdt.validate_tensors(index, &descriptors)
}

/// Projects the single tensor contract into a runtime-ready fixture tensor set
/// (pack names plus valid dims); the runtime-ready test fixture stamps exactly
/// this set, so fixture and validator agree through one enumeration.
#[cfg(any(test, feature = "testing"))]
pub(crate) fn parakeet_tdt_runtime_tensors(
    metadata: &ParakeetTdtExecutionMetadata,
) -> Vec<(String, Vec<u64>)> {
    crate::models::tensor_binding::project_fixture_tensors(
        &parakeet_tdt_runtime_tensor_binding_descriptors(metadata),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GgufMetadata, GgufMetadataValue};
    use crate::models::fastconformer::parakeet_contract as limits;
    use std::collections::BTreeMap;

    fn tdt_metadata() -> GgufMetadata {
        let mut values = BTreeMap::new();
        let mut put = |key: &str, value: u64| {
            values.insert(key.to_string(), GgufMetadataValue::U64(value));
        };
        put(KEYS.n_layers, 24);
        put(KEYS.hidden_size, 1024);
        put(KEYS.n_heads, 8);
        put(KEYS.head_dim, 128);
        put(KEYS.ffn_dim, 4096);
        put(KEYS.conv_kernel, 9);
        put(KEYS.n_mels, 128);
        put(PARAKEET_TDT_SUBSAMPLING_FACTOR_KEY, 8);
        put(KEYS.subsampling_channels, 256);
        put(PARAKEET_TDT_SCALE_INPUT_KEY, 0);
        put(KEYS.vocab_size, 8193);
        put(PARAKEET_TDT_BLANK_TOKEN_ID_KEY, 8192);
        put(PARAKEET_TDT_PRED_HIDDEN_KEY, 640);
        put(PARAKEET_TDT_PRED_LAYERS_KEY, 2);
        put(PARAKEET_TDT_JOINT_HIDDEN_KEY, 640);
        put(PARAKEET_TDT_N_DURATIONS_KEY, 5);
        put(PARAKEET_TDT_MAX_SYMBOLS_PER_STEP_KEY, 10);
        values.insert(
            PARAKEET_TDT_DURATIONS_KEY.to_string(),
            GgufMetadataValue::U32Array(vec![0, 1, 2, 3, 4]),
        );
        GgufMetadata::from_values_for_test(values)
    }

    fn with_u64(metadata: GgufMetadata, key: &str, value: u64) -> GgufMetadata {
        let mut values = metadata.values().clone();
        values.insert(key.to_string(), GgufMetadataValue::U64(value));
        GgufMetadata::from_values_for_test(values)
    }

    #[test]
    fn parses_parakeet_tdt_06b_v3_metadata() {
        let parsed = parse_parakeet_tdt_execution_metadata(&tdt_metadata()).expect("parse");
        assert_eq!(parsed.n_layers, 24);
        assert_eq!(parsed.n_mels, 128);
        assert!(!parsed.scale_input);
        assert_eq!(parsed.vocab_size, 8193);
        assert_eq!(parsed.blank_token_id, 8192);
        assert_eq!(parsed.pred_hidden, 640);
        assert_eq!(parsed.n_durations, 5);
        assert_eq!(parsed.max_symbols_per_step, 10);
    }

    #[test]
    fn rejects_blank_not_last_vocab_slot() {
        let metadata = with_u64(tdt_metadata(), PARAKEET_TDT_BLANK_TOKEN_ID_KEY, 100);
        assert!(parse_parakeet_tdt_execution_metadata(&metadata).is_err());
    }

    #[test]
    fn rejects_non_contiguous_durations() {
        let mut values = tdt_metadata().values().clone();
        values.insert(
            PARAKEET_TDT_DURATIONS_KEY.to_string(),
            GgufMetadataValue::U32Array(vec![0, 2, 3, 4, 8]),
        );
        let metadata = GgufMetadata::from_values_for_test(values);
        assert!(parse_parakeet_tdt_execution_metadata(&metadata).is_err());
    }

    #[test]
    fn rejects_unsupported_pred_layers() {
        let metadata = with_u64(tdt_metadata(), PARAKEET_TDT_PRED_LAYERS_KEY, 1);
        assert!(parse_parakeet_tdt_execution_metadata(&metadata).is_err());
    }

    // --- Runtime tensor contract ---

    fn tiny_execution_metadata() -> ParakeetTdtExecutionMetadata {
        ParakeetTdtExecutionMetadata {
            n_layers: 1,
            hidden_size: 16,
            n_heads: 2,
            head_dim: 8,
            ffn_dim: 32,
            conv_kernel: 9,
            n_mels: 128,
            subsampling_factor: 8,
            subsampling_channels: 24,
            scale_input: false,
            vocab_size: 12,
            blank_token_id: 11,
            pred_hidden: 20,
            pred_layers: 2,
            joint_hidden: 24,
            n_durations: 5,
            max_symbols_per_step: 10,
        }
    }

    fn tensor_index_from_shapes(shapes: &[(String, Vec<u64>)]) -> crate::GgufTensorIndex {
        let tensors = shapes
            .iter()
            .enumerate()
            .map(|(index, (name, dims))| crate::GgufTensorMetadata {
                name: name.clone(),
                dims: dims.clone(),
                ggml_type: 0,
                type_name: "f32".to_string(),
                size_bytes: 0,
                offset_bytes: index as u64,
            })
            .collect();
        crate::GgufTensorIndex::from_snapshot(crate::ggml_runtime::GgufTensorIndexSnapshot {
            path: std::path::PathBuf::from("parakeet-tdt-contract-test.oasr"),
            data_section_offset_bytes: 0,
            tensors,
        })
        .expect("unique tensor names")
    }

    /// Structural pins on the production geometry (parakeet-tdt-0.6b-v3: 24
    /// bias-free layers). The loader-equivalence evidence lives in
    /// `full_loader_read_trace_equals_the_descriptor_set` (encoder_weights);
    /// this test holds the enumeration's production shape stable: the
    /// bias-free encoder contributes 12 subsampling + 28 per-layer tensors
    /// (24 always-loaded + 4 BatchNorm-fold statistics, no projection
    /// biases), plus the 15-tensor TDT tail (2 enc.proj, 1 embed, 8 LSTM,
    /// 4 joint).
    #[test]
    fn descriptor_set_stays_pinned_on_production_geometry() {
        let parsed = parse_parakeet_tdt_execution_metadata(&tdt_metadata()).expect("parse");
        assert_eq!(parsed.subsampling_factor, limits::SUBSAMPLING_FACTOR);
        let descriptors = parakeet_tdt_runtime_tensor_binding_descriptors(&parsed);
        assert_eq!(descriptors.len(), 12 + 24 * 28 + 15);
        let names: std::collections::BTreeSet<&str> = descriptors
            .iter()
            .map(|descriptor| descriptor.tensor_name.as_str())
            .collect();
        assert_eq!(names.len(), descriptors.len(), "names must be unique");
        // The bias-free checkpoint must NOT be required to carry projection
        // biases: their additions are omitted from the graph.
        for forbidden in ["enc.blk.0.ff1.up.bias", "enc.blk.0.attn.q.bias"] {
            assert!(
                !names.contains(forbidden),
                "bias-free contract must not require {forbidden}"
            );
        }
    }

    #[test]
    fn rejects_a_subsampling_factor_the_shared_graph_cannot_express() {
        for factor in [1u64, 2, 4, 16, 32] {
            let metadata = with_u64(tdt_metadata(), PARAKEET_TDT_SUBSAMPLING_FACTOR_KEY, factor);
            let error = parse_parakeet_tdt_execution_metadata(&metadata).expect_err(
                "the shared graph fixes three stride-2 stages; only factor 8 is admissible",
            );
            assert!(matches!(
                error,
                MetadataContractError::InvalidValue {
                    key: PARAKEET_TDT_SUBSAMPLING_FACTOR_KEY,
                    ..
                }
            ));
        }
    }

    /// Architecture ceilings fail closed on untrusted metadata, keeping
    /// contract construction allocation-bounded and overflow-free.
    #[test]
    fn rejects_geometry_above_architecture_ceilings() {
        for (key, value) in [
            (KEYS.n_layers, limits::MAX_N_LAYERS as u64 + 1),
            (KEYS.ffn_dim, limits::MAX_FFN_DIM as u64 + 1),
            (KEYS.conv_kernel, limits::MAX_CONV_KERNEL as u64 + 1),
            (KEYS.n_mels, limits::MAX_N_MELS as u64 + 1),
            (
                KEYS.subsampling_channels,
                limits::MAX_SUBSAMPLING_CHANNELS as u64 + 1,
            ),
            (
                PARAKEET_TDT_PRED_HIDDEN_KEY,
                PARAKEET_TDT_MAX_PRED_HIDDEN as u64 + 1,
            ),
            (
                PARAKEET_TDT_JOINT_HIDDEN_KEY,
                PARAKEET_TDT_MAX_JOINT_HIDDEN as u64 + 1,
            ),
            (
                PARAKEET_TDT_MAX_SYMBOLS_PER_STEP_KEY,
                PARAKEET_TDT_MAX_SYMBOLS_PER_STEP as u64 + 1,
            ),
        ] {
            let metadata = with_u64(tdt_metadata(), key, value);
            assert!(
                parse_parakeet_tdt_execution_metadata(&metadata).is_err(),
                "must reject {key} = {value} above its ceiling"
            );
        }
        // vocab ceiling keeps the blank-last-slot invariant consistent.
        let vocab = limits::MAX_VOCAB_SIZE as u64 + 1;
        let mut metadata = with_u64(tdt_metadata(), KEYS.vocab_size, vocab);
        metadata = with_u64(metadata, PARAKEET_TDT_BLANK_TOKEN_ID_KEY, vocab - 1);
        assert!(parse_parakeet_tdt_execution_metadata(&metadata).is_err());
    }

    /// Boundary: geometry exactly at the ceilings stays admissible (the
    /// ceilings bound, they do not shrink the production envelope).
    #[test]
    fn accepts_geometry_at_the_architecture_ceilings() {
        let mut metadata = with_u64(tdt_metadata(), KEYS.n_layers, limits::MAX_N_LAYERS as u64);
        metadata = with_u64(metadata, KEYS.ffn_dim, limits::MAX_FFN_DIM as u64);
        assert!(parse_parakeet_tdt_execution_metadata(&metadata).is_ok());
    }

    /// Overflowing head geometry must fail closed through checked arithmetic
    /// instead of wrapping into an accidentally satisfying product.
    #[test]
    fn rejects_overflowing_head_geometry_without_wrapping() {
        let mut metadata = with_u64(tdt_metadata(), KEYS.head_dim, u64::MAX);
        metadata = with_u64(metadata, KEYS.n_heads, u64::MAX);
        // The head_dim ceiling fires first; either way parse fails closed
        // without panicking or wrapping the product.
        assert!(parse_parakeet_tdt_execution_metadata(&metadata).is_err());
    }

    #[test]
    fn validates_the_projected_tiny_tensor_set() {
        let metadata = tiny_execution_metadata();
        let shapes = parakeet_tdt_runtime_tensors(&metadata);
        let index = tensor_index_from_shapes(&shapes);
        validate_parakeet_tdt_runtime_tensors_with_index(&index, &metadata)
            .expect("projected tensor set must satisfy the contract");
    }

    #[test]
    fn rejects_a_missing_required_tensor() {
        let metadata = tiny_execution_metadata();
        let mut shapes = parakeet_tdt_runtime_tensors(&metadata);
        shapes.retain(|(name, _)| name != "joint.out.weight");
        let index = tensor_index_from_shapes(&shapes);
        let error = validate_parakeet_tdt_runtime_tensors_with_index(&index, &metadata)
            .expect_err("missing joint head must fail closed");
        assert!(
            matches!(error, TensorContractError::MissingRequiredTensor { ref name, .. } if name == "joint.out.weight"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn rejects_a_wrong_shape() {
        let metadata = tiny_execution_metadata();
        let mut shapes = parakeet_tdt_runtime_tensors(&metadata);
        for (name, dims) in shapes.iter_mut() {
            if name == "dec.lstm.0.w_ih" {
                *dims = vec![3];
            }
        }
        let index = tensor_index_from_shapes(&shapes);
        let error = validate_parakeet_tdt_runtime_tensors_with_index(&index, &metadata)
            .expect_err("corrupted LSTM gate weight must fail closed");
        assert!(
            matches!(error, TensorContractError::InvalidTensorShape { ref name, .. } if name == "dec.lstm.0.w_ih"),
            "unexpected error: {error}"
        );
    }

    /// Ordered ExactDims must reject HF [out, in] orientation that Rank2EitherDims
    /// used to admit. Covers enc.proj plus the predictor/joint tensors consumed
    /// by both the CPU oracle and accelerated graphs, so a pack cannot ship the
    /// wrong dim order.
    #[test]
    fn rejects_transposed_tdt_tail_weights() {
        let metadata = tiny_execution_metadata();
        let gate_dim = metadata.pred_hidden * 4;
        let out_rows = metadata.vocab_size + metadata.n_durations;
        for (tensor_name, transposed) in [
            (
                "enc.proj.weight",
                vec![metadata.joint_hidden as u64, metadata.hidden_size as u64],
            ),
            (
                "dec.embed.weight",
                vec![metadata.vocab_size as u64, metadata.pred_hidden as u64],
            ),
            (
                "dec.lstm.0.w_ih",
                vec![gate_dim as u64, metadata.pred_hidden as u64],
            ),
            (
                "joint.pred.weight",
                vec![metadata.joint_hidden as u64, metadata.pred_hidden as u64],
            ),
            (
                "joint.out.weight",
                vec![out_rows as u64, metadata.joint_hidden as u64],
            ),
        ] {
            let mut shapes = parakeet_tdt_runtime_tensors(&metadata);
            let tensor = shapes
                .iter_mut()
                .find(|(name, _)| name == tensor_name)
                .unwrap_or_else(|| panic!("missing {tensor_name}"));
            tensor.1 = transposed;
            let index = tensor_index_from_shapes(&shapes);
            let error = validate_parakeet_tdt_runtime_tensors_with_index(&index, &metadata)
                .expect_err("transposed weight must fail closed");
            assert!(
                matches!(
                    error,
                    TensorContractError::InvalidTensorShape { ref name, .. }
                        if name == tensor_name
                ),
                "unexpected error for {tensor_name}: {error}"
            );
        }
    }
}
