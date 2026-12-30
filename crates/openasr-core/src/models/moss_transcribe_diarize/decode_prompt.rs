//! ChatML decode prompt construction, ported one-for-one from upstream
//! `processing_moss_transcribe_diarize.py`
//! (`MossTranscribeDiarizeProcessor.__call__` / `expand_audio_token` /
//! `_audio_span_ids`), verified against the real golden fixtures'
//! `prompt_input_ids` (`tmp/moss-td/golden/*.json`) token-for-token
//! (`jfk.json`/`en_zh_mixed.json`/`aishell4_multispeaker_3min.json`, decoded
//! with the real tokenizer -- see this module's tests).
//!
//! Fixed literal template (verified against the golden fixtures' decoded
//! text, not assumed):
//!
//! ```text
//! <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
//! <|im_start|>user\n<|audio_start|>{audio_span}<|audio_end|>\n{instruction}<|im_end|>\n
//! <|im_start|>assistant\n
//! ```
//!
//! `{audio_span}` is `<|audio_pad|>` repeated once per adaptor output token,
//! with a numeric time anchor (the seconds elapsed, one BPE token per digit)
//! spliced in every `time_marker_every_seconds` seconds -- NOT a contiguous
//! run, so the audio-row splice (see `executor.rs`) must scatter by an
//! explicit sparse position list, unlike `crate::nn::causal_lm::build_qwen3_prompt_embeddings_with_audio_splice`'s
//! contiguous-range assumption (qwen3-asr's own `<|audio_pad|>` span has no
//! markers interrupting it).
//!
//! No `enable_thinking` scaffold (`<think>...</think>`) -- verified absent
//! from the golden fixtures' `prompt_input_ids` tail (`...<|im_start|>assistant\n`
//! is the literal end of the prompt).

use thiserror::Error;

use super::tokenizer::MossTdTokenizer;
use crate::PhraseBiasConfig;

/// `MossTranscribeDiarizeProcessor.__init__`'s defaults (`audio_tokens_per_second`,
/// `time_marker_every_seconds`) and the checkpoint's own `processor_config.json`
/// (`enable_time_marker: true`) -- not per-pack metadata, verified against the
/// real checkpoint's `processor_config.json` rather than assumed. Not
/// user-configurable: the LLM decoder was fine-tuned against this exact anchor
/// cadence. `pub(crate)` because the capacity derivation shares both facts
/// (it counts the marker track's digit tokens and drives its marker cadence
/// from the same numbers -- see `super::capacity`); 12.5 is itself the
/// capacity frontend registry's derived rate for this family's frontend id,
/// pinned equal there.
pub(crate) const AUDIO_TOKEN_RATE_NUMERATOR: usize = 25;
pub(crate) const AUDIO_TOKEN_RATE_DENOMINATOR: usize = 2;
pub(crate) const AUDIO_TOKENS_PER_SECOND: f32 =
    AUDIO_TOKEN_RATE_NUMERATOR as f32 / AUDIO_TOKEN_RATE_DENOMINATOR as f32;
pub(crate) const TIME_MARKER_EVERY_SECONDS: u32 = 5;

/// Upstream's hard-coded ChatML system turn (`processing_moss_transcribe_diarize.py`
/// has no system-prompt parameter; this is the literal text baked into every
/// golden fixture's `prompt_input_ids`, verified by decoding them with the real
/// tokenizer -- see this module's tests).
const SYSTEM_TEXT: &str = "You are a helpful assistant.";
/// The fixed instruction appended after `<|audio_end|>` in every golden
/// fixture -- verified byte-for-byte by decoding `prompt_input_ids`, not
/// guessed. Asks for per-segment `[S01]`/`[S02]`/... speaker labels and
/// start/end timestamps around each segment's transcript.
const INSTRUCTION_TEXT: &str = "请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。";

// OpenMOSS's examples/prompts.md appends this label directly to the instruction.
const HOTWORD_HINT: &str = "热词提示：";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MossTdDecodePrompt {
    pub token_ids: Vec<u32>,
    /// Positions in `token_ids` holding a literal `<|audio_pad|>` token, in
    /// order -- the executor scatters adaptor output rows into exactly these
    /// positions (never a contiguous range: `_audio_span_ids` interrupts the
    /// run with digit-marker tokens).
    pub audio_pad_positions: Vec<usize>,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub(crate) enum MossTdDecodePromptError {
    #[error("moss-transcribe-diarize decode prompt requires at least one audio token")]
    EmptyAudioTokens,
    #[error(
        "moss-transcribe-diarize accepts a hotword list without boost weights; omit --hotword-boost on the CLI or hotword_boost/phrase_bias_boost in the API"
    )]
    ExplicitHotwordBoost,
    #[error("moss-transcribe-diarize hotword list contains a reserved prompt token")]
    HotwordPromptToken,
    #[error("moss-transcribe-diarize decode prompt tokenization failed: {reason}")]
    TokenizationFailed { reason: String },
    #[error("moss-transcribe-diarize decode prompt shape arithmetic overflowed during {operation}")]
    ArithmeticOverflow { operation: &'static str },
}

/// Integer marker clock shared by prompt construction and capacity planning.
/// The trained 12.5-token/s rate is represented as 25/2, so no floating-point
/// duration rounding can make the two paths disagree at a boundary.
pub(crate) fn moss_td_time_marker_seconds(
    audio_token_count: usize,
) -> Result<Vec<usize>, MossTdDecodePromptError> {
    let whole_seconds = audio_token_count
        .checked_mul(AUDIO_TOKEN_RATE_DENOMINATOR)
        .ok_or(MossTdDecodePromptError::ArithmeticOverflow {
            operation: "audio tokens to whole seconds",
        })?
        / AUDIO_TOKEN_RATE_NUMERATOR;
    Ok((TIME_MARKER_EVERY_SECONDS as usize..=whole_seconds)
        .step_by(TIME_MARKER_EVERY_SECONDS as usize)
        .collect())
}

/// Port of `MossTranscribeDiarizeProcessor._audio_span_ids`: returns the
/// full audio-span token id sequence (pad tokens interrupted by digit-token
/// time anchors every `TIME_MARKER_EVERY_SECONDS` seconds) plus the list of
/// indices (relative to the returned `Vec`'s start) holding a literal pad
/// token.
fn audio_span_ids(
    tokenizer: &MossTdTokenizer,
    audio_token_count: usize,
) -> Result<(Vec<u32>, Vec<usize>), MossTdDecodePromptError> {
    let tokens_per_marker = AUDIO_TOKEN_RATE_NUMERATOR
        .checked_mul(TIME_MARKER_EVERY_SECONDS as usize)
        .ok_or(MossTdDecodePromptError::ArithmeticOverflow {
            operation: "audio tokens per marker",
        })?
        / AUDIO_TOKEN_RATE_DENOMINATOR;
    if audio_token_count == 0 || tokens_per_marker == 0 {
        let ids = vec![tokenizer.audio_pad_token_id; audio_token_count];
        let positions = (0..audio_token_count).collect();
        return Ok((ids, positions));
    }

    let mut ids = Vec::with_capacity(audio_token_count + audio_token_count / 40);
    let mut pad_positions = Vec::with_capacity(audio_token_count);
    let mut consumed = 0usize;
    for (marker_index, sec) in moss_td_time_marker_seconds(audio_token_count)?
        .into_iter()
        .enumerate()
    {
        let pos = (marker_index + 1).checked_mul(tokens_per_marker).ok_or(
            MossTdDecodePromptError::ArithmeticOverflow {
                operation: "time marker audio position",
            },
        )?;
        let segment_len =
            pos.checked_sub(consumed)
                .ok_or(MossTdDecodePromptError::ArithmeticOverflow {
                    operation: "monotone time marker positions",
                })?;
        if segment_len > 0 {
            for _ in 0..segment_len {
                pad_positions.push(ids.len());
                ids.push(tokenizer.audio_pad_token_id);
            }
            consumed = consumed.checked_add(segment_len).ok_or(
                MossTdDecodePromptError::ArithmeticOverflow {
                    operation: "time marker consumed audio tokens",
                },
            )?;
        }
        for ch in sec.to_string().chars() {
            let digit = ch.to_digit(10).expect("decimal digit") as usize;
            ids.push(tokenizer.digit_token_ids[digit]);
        }
    }
    let remainder = audio_token_count.checked_sub(consumed).ok_or(
        MossTdDecodePromptError::ArithmeticOverflow {
            operation: "audio span remainder",
        },
    )?;
    if remainder > 0 {
        for _ in 0..remainder {
            pad_positions.push(ids.len());
            ids.push(tokenizer.audio_pad_token_id);
        }
    }
    Ok((ids, pad_positions))
}

pub(crate) fn build_moss_td_decode_prompt(
    tokenizer: &MossTdTokenizer,
    audio_token_count: usize,
    phrase_bias: Option<&PhraseBiasConfig>,
) -> Result<MossTdDecodePrompt, MossTdDecodePromptError> {
    if audio_token_count == 0 {
        return Err(MossTdDecodePromptError::EmptyAudioTokens);
    }
    let encode = |text: &str| -> Result<Vec<u32>, MossTdDecodePromptError> {
        tokenizer.encode_prompt_text(text).map_err(|error| {
            MossTdDecodePromptError::TokenizationFailed {
                reason: error.to_string(),
            }
        })
    };

    let prefix = format!("<|im_start|>system\n{SYSTEM_TEXT}<|im_end|>\n<|im_start|>user\n");
    let mut suffix = format!("\n{INSTRUCTION_TEXT}");
    if let Some(config) = phrase_bias.filter(|config| !config.is_empty()) {
        if config.has_explicit_boost() {
            return Err(MossTdDecodePromptError::ExplicitHotwordBoost);
        }
        let phrases = config
            .entries()
            .iter()
            .map(|entry| entry.phrase())
            .collect::<Vec<_>>()
            .join(", ");
        if tokenizer.contains_prompt_special_token(&phrases) {
            return Err(MossTdDecodePromptError::HotwordPromptToken);
        }
        suffix.push_str(HOTWORD_HINT);
        suffix.push_str(&phrases);
    }
    suffix.push_str("<|im_end|>\n<|im_start|>assistant\n");

    let prefix_ids = encode(&prefix)?;
    let suffix_ids = encode(&suffix)?;
    let (span_ids, span_pad_positions) = audio_span_ids(tokenizer, audio_token_count)?;

    let mut token_ids =
        Vec::with_capacity(prefix_ids.len() + 1 + span_ids.len() + 1 + suffix_ids.len());
    token_ids.extend(prefix_ids.iter().copied());
    token_ids.push(tokenizer.audio_start_token_id);
    let span_start = token_ids.len();
    token_ids.extend(span_ids.iter().copied());
    token_ids.push(tokenizer.audio_end_token_id);
    token_ids.extend(suffix_ids.iter().copied());

    let audio_pad_positions = span_pad_positions
        .into_iter()
        .map(|position| span_start + position)
        .collect();

    Ok(MossTdDecodePrompt {
        token_ids,
        audio_pad_positions,
    })
}

/// Exact count of the tokenizer-dependent ChatML and instruction tokens,
/// including the hotword hint and audio start/end delimiters but excluding the audio span and
/// its duration-dependent marker digits. Capacity planning calls this on the
/// loaded pack; execution calls the same prompt builder below, so a legal BPE
/// merge-table change cannot invalidate an `Exact` topology proof.
pub(crate) fn moss_td_fixed_prompt_token_count(
    tokenizer: &MossTdTokenizer,
    phrase_bias: Option<&PhraseBiasConfig>,
) -> Result<usize, MossTdDecodePromptError> {
    let one_audio_token = build_moss_td_decode_prompt(tokenizer, 1, phrase_bias)?;
    one_audio_token.token_ids.len().checked_sub(1).ok_or(
        MossTdDecodePromptError::TokenizationFailed {
            reason: "one-token prompt did not contain its audio span".to_string(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::models::moss_transcribe_diarize::runtime_contract::{
        LLM_AUDIO_END_TOKEN_ID_KEY, LLM_AUDIO_PAD_TOKEN_ID_KEY, LLM_AUDIO_START_TOKEN_ID_KEY,
        LLM_VOCAB_SIZE_KEY,
    };
    use crate::models::oasr_metadata::{
        TOKENIZER_GGML_MERGES_KEY, TOKENIZER_GGML_MODEL_KEY, TOKENIZER_GGML_TOKENS_KEY,
    };
    use crate::{GgufMetadata, GgufMetadataValue};

    #[test]
    fn audio_span_matches_reference_marker_placement_for_short_clip() {
        // 12.5 tokens/sec * 11s clip = 138 tokens (jfk.json's real
        // audio_pad_count): TWO markers fire inside an 11s clip (5s and 10s,
        // not just 10s -- verified directly against the real golden
        // fixture's decoded `prompt_input_ids` span between `<|audio_start|>`
        // and `<|audio_end|>`, which is 141 tokens long with non-pad values
        // at span-relative positions 62 (single digit '5') and 125/126
        // (digits '1'/'0' for "10"), not 140/a single marker).
        let tokenizer = tokenizer_fixture();
        let (ids, positions) = audio_span_ids(&tokenizer, 138).expect("audio span");
        assert_eq!(positions.len(), 138);
        // Two markers: 3 extra (digit) tokens ('5', '1', '0') beyond the 138
        // pad tokens.
        assert_eq!(ids.len(), 141);
        assert_eq!(ids[62], tokenizer.digit_token_ids[5]);
        assert_eq!(ids[125], tokenizer.digit_token_ids[1]);
        assert_eq!(ids[126], tokenizer.digit_token_ids[0]);
        // The three non-pad ids are the digit tokens for '5', '1', and '0'.
        let non_pad: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|id| *id != tokenizer.audio_pad_token_id)
            .collect();
        assert_eq!(
            non_pad,
            vec![
                tokenizer.digit_token_ids[5],
                tokenizer.digit_token_ids[1],
                tokenizer.digit_token_ids[0],
            ]
        );
    }

    #[test]
    fn integer_marker_clock_is_exact_at_half_token_boundaries() {
        assert_eq!(
            moss_td_time_marker_seconds(62).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(moss_td_time_marker_seconds(63).unwrap(), vec![5]);
        assert_eq!(moss_td_time_marker_seconds(124).unwrap(), vec![5]);
        assert_eq!(moss_td_time_marker_seconds(125).unwrap(), vec![5, 10]);
    }

    #[test]
    fn builds_full_chatml_prompt_with_audio_span() {
        let tokenizer = tokenizer_fixture();
        let prompt = build_moss_td_decode_prompt(&tokenizer, 4, None).expect("prompt");
        assert_eq!(prompt.audio_pad_positions.len(), 4);
        for position in &prompt.audio_pad_positions {
            assert_eq!(prompt.token_ids[*position], tokenizer.audio_pad_token_id);
        }
        assert_eq!(
            prompt.token_ids[prompt.audio_pad_positions[0] - 1],
            tokenizer.audio_start_token_id
        );
        assert_eq!(
            moss_td_fixed_prompt_token_count(&tokenizer, None).unwrap(),
            build_moss_td_decode_prompt(&tokenizer, 1, None)
                .unwrap()
                .token_ids
                .len()
                - 1
        );
    }

    #[test]
    fn hotword_list_matches_upstream_suffix_and_keeps_audio_splice() {
        let tokenizer = tokenizer_fixture();
        let unhinted = build_moss_td_decode_prompt(&tokenizer, 138, None).unwrap();
        let empty = PhraseBiasConfig::default();
        assert_eq!(
            unhinted,
            build_moss_td_decode_prompt(&tokenizer, 138, Some(&empty)).unwrap()
        );

        let phrases = PhraseBiasConfig::from_phrases_with_default_boost(
            ["C++", "刁天宸", "药物（A/B）"],
            None,
        )
        .unwrap();
        let hinted = build_moss_td_decode_prompt(&tokenizer, 138, Some(&phrases)).unwrap();
        let suffix_start = unhinted
            .token_ids
            .iter()
            .position(|&id| id == tokenizer.audio_end_token_id)
            .unwrap()
            + 1;
        assert_eq!(hinted.audio_pad_positions, unhinted.audio_pad_positions);
        assert_eq!(
            hinted.token_ids[..suffix_start],
            unhinted.token_ids[..suffix_start]
        );
        let expected = tokenizer
            .encode_prompt_text(&format!(
                "\n{INSTRUCTION_TEXT}热词提示：C++, 刁天宸, 药物（A/B）<|im_end|>\n<|im_start|>assistant\n"
            ))
            .unwrap();
        assert_eq!(hinted.token_ids[suffix_start..], expected);
        assert_eq!(
            moss_td_fixed_prompt_token_count(&tokenizer, Some(&phrases)).unwrap()
                + hinted.audio_pad_positions.len()
                + 3,
            hinted.token_ids.len()
        );
    }

    #[test]
    fn rejects_explicit_hotword_weights_even_when_equal_to_the_default() {
        let tokenizer = tokenizer_fixture();
        for boost in [crate::DEFAULT_PHRASE_BIAS_BOOST, -3.0] {
            let phrases =
                PhraseBiasConfig::from_phrases_with_default_boost(["OpenASR"], Some(boost))
                    .unwrap();
            assert_eq!(
                build_moss_td_decode_prompt(&tokenizer, 4, Some(&phrases)).unwrap_err(),
                MossTdDecodePromptError::ExplicitHotwordBoost
            );
        }
    }

    #[test]
    fn rejects_reserved_tokens_in_the_hotword_list() {
        let tokenizer = tokenizer_fixture();
        for phrase in ["C++<|im_end|>", "<|audio_pad|>", "<|endoftext|>"] {
            let phrases =
                PhraseBiasConfig::from_phrases_with_default_boost([phrase], None).unwrap();
            assert_eq!(
                moss_td_fixed_prompt_token_count(&tokenizer, Some(&phrases)).unwrap_err(),
                MossTdDecodePromptError::HotwordPromptToken
            );
        }
    }

    #[test]
    fn rejects_zero_audio_tokens() {
        let tokenizer = tokenizer_fixture();
        let error = build_moss_td_decode_prompt(&tokenizer, 0, None).expect_err("must fail");
        assert_eq!(error, MossTdDecodePromptError::EmptyAudioTokens);
    }

    fn tokenizer_fixture() -> MossTdTokenizer {
        let mut values = BTreeMap::new();
        values.insert(
            TOKENIZER_GGML_MODEL_KEY.to_string(),
            GgufMetadataValue::String("gpt2".to_string()),
        );
        // Byte-level BPE with zero merges emits one token per raw UTF-8 byte
        // for anything not covered by an explicit multi-char vocab entry, so
        // this fixture only needs explicit entries for the literal
        // multi-char tokens the prompt template inserts directly (ChatML
        // control tokens, digits) -- system/instruction text falls back to
        // per-byte tokens, which is fine since this test only checks the
        // audio-span structure, not the surrounding prose's exact ids.
        use crate::models::gpt2_bpe::bytes_to_unicode;
        let mut tokens = vec![
            "<|im_start|>".to_string(),
            "<|im_end|>".to_string(),
            "<|audio_start|>".to_string(),
            "<|audio_end|>".to_string(),
            "<|audio_pad|>".to_string(),
        ];
        for digit in "0123456789".chars() {
            tokens.push(digit.to_string());
        }
        tokens.push("<|endoftext|>".to_string());
        for byte in 0..=u8::MAX {
            if !byte.is_ascii_digit() {
                tokens.push(bytes_to_unicode(&[byte]));
            }
        }
        let vocab_size = tokens.len() as u32;
        values.insert(
            TOKENIZER_GGML_TOKENS_KEY.to_string(),
            GgufMetadataValue::StringArray(tokens),
        );
        values.insert(
            TOKENIZER_GGML_MERGES_KEY.to_string(),
            // A real pack's merge list is never empty (byte-level BPE always
            // has real merges); this fixture only needs one placeholder entry
            // to satisfy `MossTdTokenizer::from_gguf_metadata`'s non-empty
            // check, since byte-level encode with zero merges applied still
            // falls back to per-byte tokens for anything this test's prose
            // doesn't have an explicit multi-char vocab entry for.
            GgufMetadataValue::StringArray(vec!["z z".to_string()]),
        );
        values.insert(
            LLM_VOCAB_SIZE_KEY.to_string(),
            GgufMetadataValue::U32(vocab_size),
        );
        values.insert(
            LLM_AUDIO_START_TOKEN_ID_KEY.to_string(),
            GgufMetadataValue::U32(2),
        );
        values.insert(
            LLM_AUDIO_END_TOKEN_ID_KEY.to_string(),
            GgufMetadataValue::U32(3),
        );
        values.insert(
            LLM_AUDIO_PAD_TOKEN_ID_KEY.to_string(),
            GgufMetadataValue::U32(4),
        );
        MossTdTokenizer::from_gguf_metadata(&GgufMetadata::from_values_for_test(values))
            .expect("tokenizer")
    }

    /// Real converted local pack (see `package_import`'s own
    /// `golden_diff_converted_pack_tensors_match_source_checkpoint_bit_for_bit`
    /// for the tensor-parity half of this pack's provenance), not committed to
    /// the repo. It is an opt-in weight-bearing fixture, so tests using it stay
    /// outside weight-free CI.
    fn dev_pack_path() -> Option<std::path::PathBuf> {
        match crate::testing::external_test_fixture_path(
            "OPENASR_MOSS_TRANSCRIBE_DIARIZE_PACK",
            "MOSS Transcribe Diarize .oasr pack",
        ) {
            Ok(path) => Some(path),
            Err(skip) => {
                eprintln!("skipping: {skip}");
                None
            }
        }
    }

    /// Regression test for the `models::gpt2_bpe` pretokenizer fix: builds
    /// the real jfk.wav decode prompt against the real converted pack's real
    /// vocab/merges and asserts it matches
    /// `tmp/moss-td/golden/jfk.json`'s real `prompt_input_ids` token-for-
    /// token (227 tokens: 14-token ChatML prefix + audio-start + 141-token
    /// audio span + audio-end + 70-token instruction/ChatML suffix). Before
    /// the pretokenizer fix this diverged at the instruction text's first
    /// `"[S01]"` marker (index 22 of the suffix span: an anomalous merged
    /// `"[S"` token instead of separate `"["`/`"S"` tokens).
    #[test]
    fn builds_the_real_golden_jfk_prompt_token_for_token() {
        let Some(pack_path) = dev_pack_path() else {
            return;
        };
        if !pack_path.exists() {
            eprintln!("skipping: {} not present", pack_path.display());
            return;
        }
        let metadata = crate::ggml_runtime::read_gguf_metadata(&pack_path).expect("read metadata");
        let tokenizer = MossTdTokenizer::from_gguf_metadata(&metadata).expect("tokenizer");
        // jfk.wav is 11.0s @ 12.5 audio tokens/sec = 138 audio tokens (the
        // real checkpoint's own `get_audio_features` output length,
        // independently verified against the real encoder+adaptor forward
        // pass -- see this module's own executor-level diagnostics).
        let prompt = build_moss_td_decode_prompt(&tokenizer, 138, None).expect("prompt");
        let golden_prompt_input_ids: Vec<u32> = vec![
            151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198,
            151669, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 20, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 16, 15, 151671, 151671, 151671, 151671, 151671,
            151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151671, 151670, 198,
            14880, 44063, 111268, 46670, 61443, 17714, 108704, 3837, 73157, 104383, 58362, 23031,
            71618, 26606, 20450, 111420, 33108, 104283, 17340, 72640, 9909, 58, 50, 15, 16, 60,
            5373, 58, 50, 15, 17, 60, 5373, 58, 50, 15, 18, 60, 1940, 7552, 111749, 3837, 110644,
            17714, 110019, 105761, 43815, 90395, 18493, 37474, 100072, 111066, 80565, 20450,
            111420, 3837, 23031, 104542, 117932, 75882, 37474, 105761, 101121, 1773, 151645, 198,
            151644, 77091, 198,
        ];
        assert_eq!(prompt.token_ids.len(), golden_prompt_input_ids.len());
        assert_eq!(prompt.token_ids, golden_prompt_input_ids);
        assert_eq!(
            moss_td_fixed_prompt_token_count(&tokenizer, None).expect("fixed prompt count"),
            super::super::capacity::MOSS_TD_SHIPPED_FIXED_PROMPT_TOKENS,
            "86 is a shipped-tokenizer regression anchor, not a production formula input"
        );
    }
}
