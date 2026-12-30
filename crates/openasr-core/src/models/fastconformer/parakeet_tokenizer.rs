//! SentencePiece decoding after blank removal and family-specific alignment.
use super::parakeet::Parakeet;
use crate::api::backend::WordTimestamp;
use crate::ggml_runtime::GgufMetadata;
use crate::models::phrase_bias_decode::{
    PhraseBiasTokenEncoder, encode_sentencepiece_phrase_bias_tokens,
};
use crate::models::sentencepiece_word_timestamps::{
    TimedSentencePieceToken, assemble_sentencepiece_word_timestamps, frame_to_seconds,
};
use crate::models::spm_decoder::{SpmDecoderConfig, decode_spm_pieces};
use crate::models::token_table::TokenTable;

pub(crate) struct ParakeetTokenizer {
    table: TokenTable,
    variant: Parakeet,
}

impl ParakeetTokenizer {
    pub(crate) fn from_metadata(
        metadata: &GgufMetadata,
        variant: Parakeet,
    ) -> Result<Self, String> {
        let table = TokenTable::from_metadata(metadata)
            .map_err(|reason| format!("{} {reason}", variant.name()))?;
        Ok(Self { table, variant })
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        self.table
            .retained_system_memory_bytes()
            .map_err(|reason| format!("{} tokenizer {reason}", self.variant.name()))
    }

    pub(crate) fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut pieces = Vec::with_capacity(ids.len());
        for &id in ids {
            let token = self.table.token(id)?;
            pieces.push(token);
        }
        Ok(decode_spm_pieces(pieces, SpmDecoderConfig::PLAIN_UNIGRAM))
    }

    pub(crate) fn word_timestamps(
        &self,
        token_spans: impl ExactSizeIterator<Item = (u32, usize, usize, f32)>,
        duration_seconds: f32,
        frame_count: usize,
    ) -> Result<Vec<WordTimestamp>, String> {
        if token_spans.len() == 0 || frame_count == 0 || !duration_seconds.is_finite() {
            return Ok(Vec::new());
        }

        let mut timed = Vec::with_capacity(token_spans.len());
        for (id, start, end, probability) in token_spans {
            let token = self.table.token(id)?;
            let start_seconds = frame_to_seconds(start, frame_count, duration_seconds);
            let end_seconds =
                frame_to_seconds(end, frame_count, duration_seconds).max(start_seconds);
            timed.push(TimedSentencePieceToken {
                token,
                start_seconds,
                end_seconds,
                probability: Some(probability),
            });
        }
        Ok(assemble_sentencepiece_word_timestamps(timed))
    }

    #[cfg(test)]
    pub(crate) fn from_tokens(tokens: Vec<String>, variant: Parakeet) -> Self {
        Self {
            table: TokenTable::from_tokens(tokens).unwrap(),
            variant,
        }
    }
}

impl PhraseBiasTokenEncoder for ParakeetTokenizer {
    fn encode_phrase_bias_tokens(&self, phrase: &str) -> Result<Option<Vec<u32>>, String> {
        encode_sentencepiece_phrase_bias_tokens(phrase, self.table.token_ids(), self.variant.name())
    }
}
