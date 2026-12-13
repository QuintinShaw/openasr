//! Ordered vocabularies whose reverse lookup keeps the first ID per spelling.
//! Detokenization, phrase matching and frame semantics stay in each family.

use super::oasr_metadata::TOKENIZER_GGML_TOKENS_KEY;
use crate::ggml_runtime::GgufMetadata;
use std::collections::BTreeMap;

pub(super) struct TokenTable {
    tokens: Vec<String>,
    token_to_id: BTreeMap<String, u32>,
}

impl TokenTable {
    pub(super) fn from_metadata(metadata: &GgufMetadata) -> Result<Self, String> {
        let tokens = metadata
            .get_string_array(TOKENIZER_GGML_TOKENS_KEY)
            .ok_or_else(|| "pack missing tokenizer.ggml.tokens".to_string())?;
        Self::from_tokens(tokens.to_vec())
    }

    pub(super) fn from_tokens(tokens: Vec<String>) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("tokenizer vocab is empty".to_string());
        }
        let mut token_to_id = BTreeMap::new();
        for (index, token) in tokens.iter().enumerate() {
            let id = u32::try_from(index).map_err(|_| "token index exceeds u32".to_string())?;
            token_to_id.entry(token.clone()).or_insert(id);
        }
        Ok(Self {
            tokens,
            token_to_id,
        })
    }

    pub(super) fn token(&self, id: u32) -> Result<&str, String> {
        self.tokens
            .get(id as usize)
            .map(String::as_str)
            .ok_or_else(|| format!("token id {id} out of range (vocab {})", self.tokens.len()))
    }

    pub(super) fn token_ids(&self) -> &BTreeMap<String, u32> {
        &self.token_to_id
    }

    pub(super) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_vec(&self.tokens, "token table")?;
        for token in &self.tokens {
            bytes.add_string(token, "token text")?;
        }
        bytes.add_usize(
            self.token_to_id
                .len()
                .checked_mul(std::mem::size_of::<(String, u32)>())
                .ok_or_else(|| "map bytes overflowed".to_string())?,
            "map entries",
        )?;
        for token in self.token_to_id.keys() {
            bytes.add_string(token, "map key")?;
        }
        Ok(bytes.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_lookup_keeps_first_id_without_collapsing_the_forward_table() {
        let table = TokenTable::from_tokens(vec!["a".into(), "b".into(), "a".into()]).unwrap();
        assert_eq!(table.token_ids().get("a"), Some(&0));
        assert_eq!(table.token_ids().get("b"), Some(&1));
        assert_eq!(table.token(2).unwrap(), "a");
        assert_eq!(
            table.token(3).unwrap_err(),
            "token id 3 out of range (vocab 3)"
        );
        assert!(TokenTable::from_tokens(Vec::new()).is_err());
    }
}
