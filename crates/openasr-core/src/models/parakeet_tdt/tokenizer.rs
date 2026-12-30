//! parakeet-tdt SentencePiece-BPE detokenizer: map emitted token ids back to
//! text, and assemble NATIVE word timestamps from the TDT duration head's
//! frame spans (the model's own alignment output — not a uniform
//! approximation).

use super::greedy::ParakeetTdtEmittedToken;
use crate::api::backend::WordTimestamp;
use crate::models::fastconformer::parakeet_tokenizer::ParakeetTokenizer;

impl ParakeetTokenizer {
    pub(super) fn word_timestamps_from_emitted(
        &self,
        emitted: &[ParakeetTdtEmittedToken],
        duration_seconds: f32,
        frame_count: usize,
    ) -> Result<Vec<WordTimestamp>, String> {
        self.word_timestamps(
            emitted.iter().map(|span| {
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
        let tokens = ["▁hello", "▁wor", "ld", "<blank>"]
            .iter()
            .map(|token| token.to_string())
            .collect::<Vec<_>>();
        ParakeetTokenizer::from_tokens(tokens, Parakeet::Tdt)
    }

    #[test]
    fn decodes_sentencepiece_pieces() {
        assert_eq!(tokenizer().decode(&[0, 1, 2]).unwrap(), "hello world");
    }

    #[test]
    fn builds_native_word_timestamps_from_tdt_spans() {
        let emitted = vec![
            ParakeetTdtEmittedToken {
                token_id: 0,
                start_frame: 0,
                end_frame: 2,
                probability: 0.9,
            },
            ParakeetTdtEmittedToken {
                token_id: 1,
                start_frame: 2,
                end_frame: 3,
                probability: 0.8,
            },
            ParakeetTdtEmittedToken {
                token_id: 2,
                start_frame: 3,
                end_frame: 3,
                probability: 0.4,
            },
        ];
        let words = tokenizer()
            .word_timestamps_from_emitted(&emitted, 3.0, 6)
            .expect("word timestamps");
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "hello");
        assert_eq!(words[0].start, 0.0);
        assert_eq!(words[0].end, 1.0);
        assert_eq!(words[1].word, "world");
        assert_eq!(words[1].start, 1.0);
        // "world" = "▁wor" (0.8) + "ld" (0.4) -> mean 0.6.
        assert!((words[1].confidence.unwrap() - 0.6).abs() < 1e-6);
    }
}
