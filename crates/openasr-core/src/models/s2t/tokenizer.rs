//! S2T SentencePiece-BPE detokenizer over the pack-baked token array.
//!
//! Mirrors the official `Speech2TextTokenizer` decode path observed against the
//! shared checkpoint: special `<s>` / `<pad>` / `</s>` / `<unk>` tokens are
//! dropped, the SentencePiece word marker `\u{2581}` becomes a space, `<0xXX>`
//! byte-fallback pieces fuse into UTF-8, and one leading space is stripped.

#![allow(dead_code)]

use crate::NativeAsrError;
use crate::ggml_runtime::GgufMetadata;
use crate::models::oasr_metadata::{
    TOKENIZER_GGML_MODEL_KEY, TOKENIZER_GGML_TOKENS_KEY, required_metadata_string,
    required_metadata_string_array,
};
use crate::models::spm_decoder::{SpmDecoderConfig, decode_spm_pieces};

use super::runtime_contract::{S2T_VOCAB_SIZE_KEY, TOKENIZER_GGML_MODEL_VALUE_LLAMA};

const S2T_TOKENIZER_FAMILY: &str = "S2T";

#[derive(Debug, Clone)]
pub(crate) struct S2tTokenizer {
    tokens: Vec<String>,
}

impl S2tTokenizer {
    pub(super) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_vec(&self.tokens, "s2t tokenizer tokens")?;
        for token in &self.tokens {
            bytes.add_string(token, "s2t tokenizer token text")?;
        }
        Ok(bytes.finish())
    }

    pub(crate) fn from_metadata(metadata: &GgufMetadata) -> Result<Self, NativeAsrError> {
        let model =
            required_metadata_string(metadata, TOKENIZER_GGML_MODEL_KEY, S2T_TOKENIZER_FAMILY)?;
        if model != TOKENIZER_GGML_MODEL_VALUE_LLAMA {
            return Err(NativeAsrError::UnsupportedModelPack {
                reason: format!(
                    "S2T GGUF tokenizer key '{TOKENIZER_GGML_MODEL_KEY}' must be '{TOKENIZER_GGML_MODEL_VALUE_LLAMA}', got '{model}'"
                ),
            });
        }
        let tokens = required_metadata_string_array(
            metadata,
            TOKENIZER_GGML_TOKENS_KEY,
            S2T_TOKENIZER_FAMILY,
        )?;
        if tokens.is_empty() {
            return Err(NativeAsrError::UnsupportedModelPack {
                reason: format!(
                    "S2T GGUF tokenizer key '{TOKENIZER_GGML_TOKENS_KEY}' cannot be empty"
                ),
            });
        }
        let vocab_size = metadata
            .get_u64(S2T_VOCAB_SIZE_KEY)
            .or_else(|| metadata.get_u32(S2T_VOCAB_SIZE_KEY).map(u64::from))
            .ok_or_else(|| NativeAsrError::UnsupportedModelPack {
                reason: format!("S2T GGUF metadata is missing required key '{S2T_VOCAB_SIZE_KEY}'"),
            })?;
        if usize::try_from(vocab_size).ok() != Some(tokens.len()) {
            return Err(NativeAsrError::UnsupportedModelPack {
                reason: format!(
                    "S2T tokenizer token array length {} does not match s2t.vocab_size {vocab_size}",
                    tokens.len()
                ),
            });
        }
        Ok(Self {
            tokens: tokens.to_vec(),
        })
    }

    pub(crate) fn decode_text_token_ids(
        &self,
        token_ids: &[u32],
    ) -> Result<String, NativeAsrError> {
        let mut pieces = Vec::with_capacity(token_ids.len());
        for &token_id in token_ids {
            let index = usize::try_from(token_id).map_err(|_| NativeAsrError::SessionFailed {
                message: format!("S2T tokenizer id {token_id} does not fit into usize"),
            })?;
            let Some(token) = self.tokens.get(index) else {
                return Err(NativeAsrError::SessionFailed {
                    message: format!(
                        "S2T tokenizer id {token_id} is outside the vocab of {} tokens",
                        self.tokens.len()
                    ),
                });
            };
            pieces.push(token.as_str());
        }
        Ok(decode_spm_pieces(
            pieces,
            SpmDecoderConfig::BYTE_FALLBACK_BPE,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::ggml_runtime::GgufMetadataValue;

    use super::*;

    fn metadata_with_tokens_and_vocab(
        model: &str,
        tokens: Vec<String>,
        vocab_size: u32,
    ) -> GgufMetadata {
        let mut values = BTreeMap::new();
        values.insert(
            TOKENIZER_GGML_MODEL_KEY.to_string(),
            GgufMetadataValue::String(model.to_string()),
        );
        values.insert(
            TOKENIZER_GGML_TOKENS_KEY.to_string(),
            GgufMetadataValue::StringArray(tokens),
        );
        values.insert(
            S2T_VOCAB_SIZE_KEY.to_string(),
            GgufMetadataValue::U32(vocab_size),
        );
        GgufMetadata::from_values_for_test(values)
    }

    fn metadata_with_tokens(model: &str, tokens: Vec<String>) -> GgufMetadata {
        let vocab_size = u32::try_from(tokens.len()).expect("test vocab fits u32");
        metadata_with_tokens_and_vocab(model, tokens, vocab_size)
    }

    #[test]
    fn decodes_specials_word_markers_and_byte_fallback() {
        let metadata = metadata_with_tokens(
            TOKENIZER_GGML_MODEL_VALUE_LLAMA,
            vec![
                "<s>".to_string(),
                "<pad>".to_string(),
                "</s>".to_string(),
                "<unk>".to_string(),
                "\u{2581}hello".to_string(),
                "\u{2581}world".to_string(),
                "<0xE4>".to_string(),
                "<0xBD>".to_string(),
                "<0xA0>".to_string(),
            ],
        );
        let tokenizer = S2tTokenizer::from_metadata(&metadata).expect("tokenizer");
        assert_eq!(
            tokenizer
                .decode_text_token_ids(&[0, 1, 4, 5, 2])
                .expect("decode"),
            "hello world"
        );
        assert_eq!(
            tokenizer
                .decode_text_token_ids(&[4, 6, 7, 8, 2])
                .expect("byte fallback decode"),
            "hello\u{4f60}"
        );
        assert_eq!(
            tokenizer
                .decode_text_token_ids(&[0, 1, 2, 3])
                .expect("only specials"),
            ""
        );
    }

    #[test]
    fn decodes_real_librispeech_greedy_ids_from_round1() {
        // Same id layout as the shared checkpoint vocab, with placeholder
        // tokens outside the ids exercised by the reference transcript.
        let mut tokens = vec!["<unused>".to_string(); 10_000];
        for (id, token) in [
            (0, "<s>"),
            (1, "<pad>"),
            (2, "</s>"),
            (3, "<unk>"),
            (4, "\u{2581}the"),
            (5, "s"),
            (6, "\u{2581}and"),
            (8, "\u{2581}of"),
            (9, "\u{2581}to"),
            (20, "\u{2581}his"),
            (30, "\u{2581}is"),
            (52, "\u{2581}we"),
            (60, "\u{2581}are"),
            (66, "er"),
            (129, "\u{2581}mister"),
            (534, "\u{2581}glad"),
            (1080, "\u{2581}middle"),
            (1524, "\u{2581}welcome"),
            (3353, "\u{2581}classe"),
            (5517, "\u{2581}gospel"),
            (5878, "\u{2581}apostle"),
            (8053, "\u{2581}quilt"),
        ] {
            tokens[id] = token.to_string();
        }
        let metadata = metadata_with_tokens(TOKENIZER_GGML_MODEL_VALUE_LLAMA, tokens);
        let tokenizer = S2tTokenizer::from_metadata(&metadata).expect("tokenizer");
        let text = tokenizer
            .decode_text_token_ids(&[
                2, 129, 8053, 66, 30, 4, 5878, 8, 4, 1080, 3353, 5, 6, 52, 60, 534, 9, 1524, 20,
                5517, 2,
            ])
            .expect("decode");
        assert_eq!(
            text,
            "mister quilter is the apostle of the middle classes and we are glad to welcome his gospel"
        );
    }

    #[test]
    fn rejects_out_of_range_id() {
        let metadata = metadata_with_tokens(
            TOKENIZER_GGML_MODEL_VALUE_LLAMA,
            vec!["<s>".to_string(), "\u{2581}hi".to_string()],
        );
        let tokenizer = S2tTokenizer::from_metadata(&metadata).expect("tokenizer");
        assert!(matches!(
            tokenizer.decode_text_token_ids(&[2]),
            Err(NativeAsrError::SessionFailed { .. })
        ));
    }

    #[test]
    fn rejects_wrong_model_and_vocab_length_mismatch() {
        let tokens = vec!["<s>".to_string(), "</s>".to_string()];
        let wrong_model = metadata_with_tokens("gpt2", tokens.clone());
        assert!(matches!(
            S2tTokenizer::from_metadata(&wrong_model),
            Err(NativeAsrError::UnsupportedModelPack { .. })
        ));
        let bad_len = metadata_with_tokens_and_vocab(TOKENIZER_GGML_MODEL_VALUE_LLAMA, tokens, 3);
        assert!(matches!(
            S2tTokenizer::from_metadata(&bad_len),
            Err(NativeAsrError::UnsupportedModelPack { .. })
        ));
    }
}
