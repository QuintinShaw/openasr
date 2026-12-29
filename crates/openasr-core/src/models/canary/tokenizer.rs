//! Aggregate SentencePiece IDs are offsets into one ordered table. The same
//! piece may occur in several languages; deduplicating would change the IDs.

use crate::GgmlAsrExecutionOptions;
use crate::ggml_runtime::GgufMetadata;
use crate::models::oasr_metadata::{TOKENIZER_GGML_TOKENS_KEY, required_metadata_string_array};
use crate::models::spm_decoder::{SpmDecoderConfig, decode_spm_pieces};
use crate::models::system_memory_owner::SystemMemoryCapacity;

use super::prompt::build_prompt;
use super::runtime_contract::CANARY_PROMPT_LENGTH;

pub(super) struct CanaryTokenizer {
    tokens: Vec<String>,
}

impl CanaryTokenizer {
    pub(super) fn from_metadata(metadata: &GgufMetadata) -> Result<Self, String> {
        let tokens = required_metadata_string_array(metadata, TOKENIZER_GGML_TOKENS_KEY, "canary")
            .map_err(|error| error.to_string())?;
        // Pack admission has already checked count, control IDs and uniqueness.
        Ok(Self {
            tokens: tokens.to_vec(),
        })
    }

    pub(super) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add_vec(&self.tokens, "canary tokenizer pieces")?;
        for token in &self.tokens {
            bytes.add_string(token, "canary tokenizer text")?;
        }
        Ok(bytes.finish())
    }

    pub(super) fn prompt(
        &self,
        options: &GgmlAsrExecutionOptions,
    ) -> Result<[u32; CANARY_PROMPT_LENGTH], String> {
        build_prompt(&self.tokens, options)
    }

    pub(super) fn decode_text_token_ids(&self, ids: &[u32]) -> Result<String, String> {
        let mut pieces = Vec::with_capacity(ids.len());
        for &id in ids {
            let token = self
                .tokens
                .get(id as usize)
                .ok_or_else(|| format!("Canary token {id} is outside the vocabulary"))?;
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
    use super::*;
    use crate::ggml_runtime::GgufMetadataValue;

    #[test]
    fn repeated_language_pieces_keep_their_ids_and_control_tokens_are_hidden() {
        let pieces = [
            "<|startofcontext|>",
            "▁ja",
            "▁ja",
            "!",
            "<|endoftext|>",
            "<0xC3>",
            "<0xA9>",
        ];
        let metadata = GgufMetadata::from_values_for_test(
            [(
                TOKENIZER_GGML_TOKENS_KEY.into(),
                GgufMetadataValue::StringArray(pieces.map(str::to_owned).to_vec()),
            )]
            .into_iter()
            .collect(),
        );
        let tokenizer = CanaryTokenizer::from_metadata(&metadata).unwrap();
        assert_eq!(
            tokenizer.decode_text_token_ids(&[0, 1, 2, 3, 4]).unwrap(),
            "ja ja!"
        );
        assert_eq!(tokenizer.decode_text_token_ids(&[5, 6]).unwrap(), "é");
        assert!(tokenizer.decode_text_token_ids(&[7]).is_err());
    }
}
