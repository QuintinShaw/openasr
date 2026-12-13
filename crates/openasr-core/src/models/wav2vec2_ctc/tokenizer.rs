//! wav2vec2-ctc character-CTC detokenizer.
//!
//! wav2vec2's CTC vocab is a character vocab (e.g. `E`, `T`, `'`) plus a `|`
//! word delimiter and the special tokens `<pad>` (= the CTC blank), `<s>`,
//! `</s>`, `<unk>`. Detokenize = concatenate the (already blank-collapsed) ids'
//! characters, map `|` → space, drop the special tokens, collapse repeated
//! spaces, and trim. The vocab is embedded in the pack as `tokenizer.ggml.tokens`.

use crate::models::token_table::TokenTable;

use crate::api::backend::WordTimestamp;
use crate::ggml_runtime::GgufMetadata;
use crate::models::ctc_greedy_decode::CtcTokenFrameSpan;
use crate::models::phrase_bias_decode::{
    PhraseBiasTokenEncoder, encode_character_ctc_phrase_bias_tokens,
};

const WORD_DELIMITER: &str = "|";
const SPECIAL_TOKENS: [&str; 4] = ["<pad>", "<s>", "</s>", "<unk>"];

pub(crate) struct Wav2Vec2Tokenizer(TokenTable);

impl Wav2Vec2Tokenizer {
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        self.0
            .retained_system_memory_bytes()
            .map_err(|reason| format!("wav2vec2-ctc tokenizer {reason}"))
    }

    pub(crate) fn from_metadata(metadata: &GgufMetadata) -> Result<Self, String> {
        TokenTable::from_metadata(metadata)
            .map(Self)
            .map_err(|reason| format!("wav2vec2-ctc {reason}"))
    }

    /// Character-CTC detokenize: ids are already blank-collapsed. Map each id to
    /// its character, turn `|` into a space, skip special tokens, then collapse
    /// repeated spaces + trim.
    pub(crate) fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut raw = String::new();
        for &id in ids {
            let token = self.0.token(id)?;
            if SPECIAL_TOKENS.contains(&token) {
                continue;
            }
            if token == WORD_DELIMITER {
                raw.push(' ');
            } else {
                raw.push_str(token);
            }
        }
        // Collapse repeated whitespace and trim (a `|`-terminated word followed
        // by another `|`, or trailing delimiters, would otherwise leave doubled
        // spaces).
        let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        Ok(collapsed)
    }

    pub(crate) fn word_timestamps_from_token_spans(
        &self,
        token_spans: &[CtcTokenFrameSpan],
        duration_seconds: f32,
        frame_count: usize,
    ) -> Result<Vec<WordTimestamp>, String> {
        if token_spans.is_empty() || frame_count == 0 || !duration_seconds.is_finite() {
            return Ok(Vec::new());
        }

        let mut words = Vec::new();
        let mut current_word = String::new();
        let mut current_start = 0.0_f32;
        let mut current_end = 0.0_f32;
        let mut current_probability_sum = 0.0_f32;
        let mut current_probability_count = 0_usize;

        for span in token_spans {
            let token = self.0.token(span.token_id)?;
            if SPECIAL_TOKENS.contains(&token) {
                continue;
            }
            if token == WORD_DELIMITER {
                push_word_timestamp(
                    &mut words,
                    &mut current_word,
                    current_start,
                    current_end,
                    &mut current_probability_sum,
                    &mut current_probability_count,
                );
                continue;
            }
            let start = frame_to_seconds(span.start_frame, frame_count, duration_seconds);
            let end = frame_to_seconds(span.end_frame, frame_count, duration_seconds).max(start);
            if current_word.is_empty() {
                current_start = start;
            }
            current_word.push_str(token);
            current_end = end;
            current_probability_sum += span.probability;
            current_probability_count += 1;
        }
        push_word_timestamp(
            &mut words,
            &mut current_word,
            current_start,
            current_end,
            &mut current_probability_sum,
            &mut current_probability_count,
        );
        Ok(words)
    }
}

impl PhraseBiasTokenEncoder for Wav2Vec2Tokenizer {
    fn encode_phrase_bias_tokens(&self, phrase: &str) -> Result<Option<Vec<u32>>, String> {
        encode_character_ctc_phrase_bias_tokens(
            phrase,
            self.0.token_ids(),
            WORD_DELIMITER,
            true,
            "wav2vec2-ctc",
        )
    }
}

fn push_word_timestamp(
    words: &mut Vec<WordTimestamp>,
    current_word: &mut String,
    start: f32,
    end: f32,
    probability_sum: &mut f32,
    probability_count: &mut usize,
) {
    if current_word.trim().is_empty() {
        current_word.clear();
        return;
    }
    let confidence = (*probability_count > 0)
        .then(|| (*probability_sum / *probability_count as f32).clamp(0.0, 1.0));
    words.push(WordTimestamp {
        word: current_word.trim().to_string(),
        start,
        end: end.max(start),
        confidence,
    });
    current_word.clear();
    *probability_sum = 0.0;
    *probability_count = 0;
}

fn frame_to_seconds(frame: usize, frame_count: usize, duration_seconds: f32) -> f32 {
    duration_seconds.max(0.0) * frame.min(frame_count) as f32 / frame_count as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> Wav2Vec2Tokenizer {
        // The wav2vec2-base-960h vocab order (ids 0..=31).
        let chars = [
            "<pad>", "<s>", "</s>", "<unk>", "|", "E", "T", "A", "O", "N", "I", "H", "S", "R", "D",
            "L", "U", "M", "W", "C", "F", "G", "Y", "P", "B", "V", "K", "'", "X", "J", "Q", "Z",
        ];
        Wav2Vec2Tokenizer(
            TokenTable::from_tokens(chars.iter().map(|s| s.to_string()).collect()).unwrap(),
        )
    }

    #[test]
    fn decodes_chars_word_delimiter_to_space() {
        let tk = tokenizer();
        // "THE|CAT" -> ids: T=6,H=11,E=5,|=4,C=19,A=7,T=6
        let out = tk.decode(&[6, 11, 5, 4, 19, 7, 6]).expect("decode");
        assert_eq!(out, "THE CAT");
    }

    #[test]
    fn drops_special_tokens_and_collapses_spaces() {
        let tk = tokenizer();
        // <s> A | | T </s>  ->  "A T"
        let out = tk.decode(&[1, 7, 4, 4, 6, 2]).expect("decode");
        assert_eq!(out, "A T");
    }

    #[test]
    fn rejects_out_of_range_id() {
        let tk = tokenizer();
        assert!(tk.decode(&[99]).is_err());
    }

    #[test]
    fn builds_word_timestamps_from_ctc_frame_spans() {
        let tk = tokenizer();
        let words = tk
            .word_timestamps_from_token_spans(
                &[
                    CtcTokenFrameSpan {
                        token_id: 6,
                        start_frame: 0,
                        end_frame: 1,

                        probability: 0.9,
                    },
                    CtcTokenFrameSpan {
                        token_id: 11,
                        start_frame: 1,
                        end_frame: 2,

                        probability: 0.7,
                    },
                    CtcTokenFrameSpan {
                        token_id: 5,
                        start_frame: 2,
                        end_frame: 3,

                        probability: 0.8,
                    },
                    CtcTokenFrameSpan {
                        token_id: 4,
                        start_frame: 3,
                        end_frame: 4,

                        probability: 0.5,
                    },
                    CtcTokenFrameSpan {
                        token_id: 19,
                        start_frame: 4,
                        end_frame: 5,

                        probability: 0.6,
                    },
                    CtcTokenFrameSpan {
                        token_id: 7,
                        start_frame: 5,
                        end_frame: 6,

                        probability: 1.0,
                    },
                    CtcTokenFrameSpan {
                        token_id: 6,
                        start_frame: 6,
                        end_frame: 8,

                        probability: 0.4,
                    },
                ],
                4.0,
                8,
            )
            .expect("word timestamps");

        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "THE");
        assert_eq!(words[0].start, 0.0);
        assert_eq!(words[0].end, 1.5);
        // T(0.9) H(0.7) E(0.8) -> mean 0.8; the "|" delimiter contributes none.
        assert!((words[0].confidence.unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(words[1].word, "CAT");
        assert_eq!(words[1].start, 2.0);
        assert_eq!(words[1].end, 4.0);
        // C(0.6) A(1.0) T(0.4) -> mean 2/3.
        assert!((words[1].confidence.unwrap() - 2.0 / 3.0).abs() < 1e-6);
    }
}
