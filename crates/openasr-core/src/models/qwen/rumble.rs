//! Rumble-2-Flash shares the Qwen3-ASR graph but has its own token contract.
pub(crate) mod longform;
use crate::models::pack_quant::{TensorQuantizationContract, TensorRole};

/// Only the Rumble decoder down projections need the extra precision.
/// On Mandarin, Q4_K here can replace common nouns with brand names.
pub(crate) fn tensor_role(name: &str) -> TensorRole {
    if name.starts_with("blk.") && name.ends_with(".ffn_down.weight") {
        TensorRole::PrecisionCriticalMatrix
    } else {
        super::package_import::qwen_tensor_role(name)
    }
}

/// Header-only audit has tensor geometry but no numeric tokenizer fields.
/// Check both tied weights and the embedding shape for audit and requantization.
pub(crate) fn pack_policy<'a>(
    rule: TensorQuantizationContract,
    tensors: impl Iterator<Item = (&'a str, &'a [u64])>,
) -> TensorQuantizationContract {
    if rule.model_architecture() != crate::QWEN3_ASR_GGML_ARCHITECTURE_ID {
        return rule;
    }
    let mut matches_embedding = false;
    for (name, dims) in tensors {
        if name == super::tensor_names::OUTPUT_WEIGHT {
            return rule;
        }
        if name == super::tensor_names::TOKEN_EMBD_WEIGHT {
            matches_embedding = dims == [1024, VOCAB_SIZE as u64];
        }
    }
    if matches_embedding {
        return TensorQuantizationContract::SemanticRolesV1 {
            model_architecture: crate::QWEN3_ASR_GGML_ARCHITECTURE_ID,
            classify: tensor_role,
            quantized_axis: super::package_import::QWEN_QUANTIZED_AXIS,
        };
    }
    rule
}

pub(crate) const AUDIO_START: u32 = 99_588;
pub(crate) const AUDIO_END: u32 = 99_589;
pub(crate) const AUDIO_PAD: u32 = 99_595;
pub(crate) const EOS: u32 = 99_564;
pub(crate) const PAD: u32 = 99_562;
pub(super) const VOCAB_SIZE: usize = 99_630;

pub(crate) const DEFAULT_FILE_POLICY: crate::arch::DefaultFilePolicy =
    crate::arch::DefaultFilePolicy::Conditional {
        provenance: "core.native.longform.policy:rumble-recording-joins",
        matches: matches_variant,
        plan: longform::plan_joined_audio,
    };

fn matches_variant(metadata: &std::collections::BTreeMap<String, String>) -> bool {
    metadata
        .get(crate::arch::hparams::QWEN3_AUDIO_START_TOKEN_ID_KEY)
        .and_then(|s| s.parse().ok())
        == Some(AUDIO_START)
}

pub(crate) fn supports_controls(
    architecture: &str,
    metadata: &std::collections::BTreeMap<String, String>,
) -> bool {
    architecture == crate::QWEN3_ASR_GGML_ARCHITECTURE_ID && matches_variant(metadata)
}

pub(crate) fn validate_controls(
    options: crate::RumbleOptions,
    supported: bool,
) -> Result<(), crate::BackendError> {
    if options != crate::RumbleOptions::default() && !supported {
        return Err(crate::BackendError::NativeFailClosed {
            reason: "digits, filler and verbatim require a Rumble-2-Flash pack".into(),
        });
    }
    Ok(())
}

pub(super) fn matches_vocab(tokens: &[String]) -> bool {
    tokens.len() == 99_630
        && [
            (99_562, "<|endoftext|>"),
            (99_563, "<|im_start|>"),
            (99_564, "<|im_end|>"),
            (99_588, "<|audio_start|>"),
            (99_589, "<|audio_end|>"),
            (99_595, "<|audio_pad|>"),
            (99_623, "<asr_text>"),
            (99_624, "<digits>"),
            (99_625, "<nodigits>"),
            (99_626, "<filler>"),
            (99_627, "<nofiller>"),
            (99_628, "<verbatim>"),
            (99_629, "<noverbatim>"),
        ]
        .iter()
        .all(|(id, text)| tokens[*id] == *text)
}

pub(super) fn control_ids(options: crate::RumbleOptions) -> [u32; 3] {
    [
        if options.digits.unwrap_or(true) {
            99_624
        } else {
            99_625
        },
        if options.filler.unwrap_or(false) {
            99_626
        } else {
            99_627
        },
        if options.verbatim.unwrap_or(true) {
            99_628
        } else {
            99_629
        },
    ]
}

// Three stride-two convolutions per 100-frame chunk. Only real rows
// of the final chunk participate in attention or replace audio placeholders.
pub(super) fn audio_rows(frames: usize) -> usize {
    frames / 100 * 13 + (frames % 100).div_ceil(8)
}

// n_window_infer covers eight 100-frame chunks of 13 encoder rows each.
pub(super) const WINDOW_CHUNKS: usize = 8;

pub(super) fn mask_windows(mask: &mut [f32], width: usize, valid: usize) {
    const WINDOW: usize = WINDOW_CHUNKS * 13;
    for (i, row) in mask.chunks_exact_mut(width).enumerate() {
        let start = (i.min(valid - 1) / WINDOW) * WINDOW;
        row[..start].fill(f32::NEG_INFINITY);
        row[(start + WINDOW).min(valid)..].fill(f32::NEG_INFINITY);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extra_precision_is_limited_to_rumble_down_projections() {
        let base = crate::models::qwen::TENSOR_QUANTIZATION_CONTRACT;
        let policy = |size| {
            pack_policy(
                base,
                std::iter::once(("token_embd.weight", [1024, size].as_slice())),
            )
        };
        let down = "blk.0.ffn_down.weight";
        let untied = pack_policy(
            base,
            [
                ("token_embd.weight", [1024, 99_630].as_slice()),
                ("output.weight", [1024, 99_630].as_slice()),
            ]
            .into_iter(),
        );
        assert_eq!(
            untied.tensor_role(down),
            Some(TensorRole::TextDecoderMatrix)
        );
        assert_eq!(
            policy(99_630).tensor_role(down),
            Some(TensorRole::PrecisionCriticalMatrix)
        );
        assert_eq!(
            policy(151_936).tensor_role(down),
            Some(TensorRole::TextDecoderMatrix)
        );
        assert_eq!(
            policy(99_630).tensor_role("blk.0.attn_v.weight"),
            Some(TensorRole::TextDecoderMatrix)
        );
    }

    #[test]
    fn rumble_partial_chunk_keeps_real_rows_and_isolates_attention_windows() {
        assert_eq!(audio_rows(800), 104);
        assert_eq!(audio_rows(801), 105);
        assert_eq!(audio_rows(899), 117);
        let mut mask = vec![0.0; 117 * 117];
        mask_windows(&mut mask, 117, 105);
        for (i, row) in mask.chunks_exact(117).enumerate() {
            let keys: Vec<_> = row
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .map(|(j, _)| j)
                .collect();
            assert_eq!(
                keys,
                if i < 104 {
                    (0..104).collect()
                } else {
                    vec![104]
                }
            );
        }
    }

    #[test]
    fn rumble_default_and_all_explicit_controls() {
        assert_eq!(control_ids(Default::default()), [99624, 99627, 99628]);
        for mask in 0..8 {
            let ids = control_ids(crate::RumbleOptions {
                digits: Some(mask & 1 != 0),
                filler: Some(mask & 2 != 0),
                verbatim: Some(mask & 4 != 0),
            });
            assert_eq!(
                ids,
                [
                    99625 - (mask & 1),
                    99627 - ((mask >> 1) & 1),
                    99629 - ((mask >> 2) & 1)
                ]
            );
        }
    }
}
