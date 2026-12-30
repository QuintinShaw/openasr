//! parakeet-ctc SentencePiece-BPE detokenizer (goal-1 S4): map collapsed CTC
//! token ids back to text. The vocab (with the `▁` U+2581 word-start marker) is
//! embedded in the pack as `tokenizer.ggml.tokens`.

use crate::api::backend::WordTimestamp;
use crate::models::ctc_greedy_decode::CtcTokenFrameSpan;
use crate::models::fastconformer::parakeet_tokenizer::ParakeetTokenizer;

impl ParakeetTokenizer {
    pub(super) fn word_timestamps_from_token_spans(
        &self,
        token_spans: &[CtcTokenFrameSpan],
        duration_seconds: f32,
        frame_count: usize,
    ) -> Result<Vec<WordTimestamp>, String> {
        self.word_timestamps(
            token_spans.iter().map(|span| {
                (
                    span.token_id,
                    span.start_frame,
                    span.end_frame,
                    span.probability,
                )
            }),
            duration_seconds,
            frame_count,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::fastconformer::parakeet::Parakeet;

    fn tokenizer() -> ParakeetTokenizer {
        let tokens = ["▁hello", "▁wor", "ld", "▁again"]
            .iter()
            .map(|token| token.to_string())
            .collect::<Vec<_>>();
        ParakeetTokenizer::from_tokens(tokens, Parakeet::Ctc)
    }

    #[test]
    fn builds_word_timestamps_from_sentencepiece_frame_spans() {
        let words = tokenizer()
            .word_timestamps_from_token_spans(
                &[
                    CtcTokenFrameSpan {
                        token_id: 0,
                        start_frame: 0,
                        end_frame: 2,
                        probability: 0.9,
                    },
                    CtcTokenFrameSpan {
                        token_id: 1,
                        start_frame: 2,
                        end_frame: 3,
                        probability: 0.8,
                    },
                    CtcTokenFrameSpan {
                        token_id: 2,
                        start_frame: 3,
                        end_frame: 4,
                        probability: 0.4,
                    },
                    CtcTokenFrameSpan {
                        token_id: 3,
                        start_frame: 4,
                        end_frame: 6,
                        probability: 1.0,
                    },
                ],
                3.0,
                6,
            )
            .expect("word timestamps");

        assert_eq!(words.len(), 3);
        assert_eq!(words[0].word, "hello");
        assert_eq!(words[0].start, 0.0);
        assert_eq!(words[0].end, 1.0);
        assert_eq!(words[0].confidence, Some(0.9));
        assert_eq!(words[1].word, "world");
        assert_eq!(words[1].start, 1.0);
        assert_eq!(words[1].end, 2.0);
        // "world" = pieces "▁wor" (0.8) + "ld" (0.4) -> mean 0.6.
        assert!((words[1].confidence.unwrap() - 0.6).abs() < 1e-6);
        assert_eq!(words[2].word, "again");
        assert_eq!(words[2].start, 2.0);
        assert_eq!(words[2].end, 3.0);
        assert_eq!(words[2].confidence, Some(1.0));
    }
}
