//! Granite Speech's byte-level GPT2-BPE tokenizer (`tokenizer.json` /
//! `vocab.json` + `merges.txt`, granite-4.0 vocabulary, `vocab_size=100353`).
//!
//! Reuses the shared byte-level BPE primitives in `models::gpt2_bpe` (the
//! same ones `qwen::tokenizer::Qwen3AsrTokenizer` wraps) verbatim -- this is a
//! stock GPT2-style tokenizer, no family-specific merge/byte-mapping logic.
//!
//! `from_source_files` (dev/test constructor, reads `vocab.json`/
//! `merges.txt` directly from an HF source tree) and `from_gguf_metadata`
//! (production constructor, reads the same `tokenizer.ggml.tokens`/
//! `tokenizer.ggml.merges` keys `package_import.rs` now writes into the
//! `.oasr` pack -- mirrors `Qwen3AsrTokenizer::from_gguf_metadata` exactly,
//! since both wrap the same stock GPT2-BPE shape) produce byte-identical
//! tokenizers for the same checkpoint.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::Path;

use crate::NativeAsrError;
use crate::ggml_runtime::GgufMetadata;
use crate::models::gpt2_bpe::{
    build_merge_rank, build_token_to_id, encode_prompt_text, token_to_bytes,
};
use crate::models::oasr_metadata::{required_metadata_string, required_metadata_string_array};

const GRANITE_SPEECH_TOKENIZER_FAMILY: &str = "granite-speech";
const TOKENIZER_GGML_MODEL_KEY: &str = "tokenizer.ggml.model";
const TOKENIZER_GGML_MODEL_VALUE_GPT2: &str = "gpt2";
const TOKENIZER_GGML_TOKENS_KEY: &str = "tokenizer.ggml.tokens";
const TOKENIZER_GGML_MERGES_KEY: &str = "tokenizer.ggml.merges";

#[derive(Debug, thiserror::Error)]
pub(crate) enum GraniteSpeechTokenizerError {
    #[error("granite-speech tokenizer failed to read '{path}': {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("granite-speech tokenizer failed to parse '{path}': {source}")]
    Parse {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("granite-speech tokenizer: {0}")]
    Validate(String),
    #[error("granite-speech tokenizer encode/decode failed: {0}")]
    Bpe(#[from] crate::NativeAsrError),
}

#[derive(Debug, Clone)]
pub(crate) struct GraniteSpeechTokenizer {
    id_to_token: TokenTable,
    token_to_id: BTreeMap<String, u32>,
    merge_rank: BTreeMap<String, usize>,
}

#[derive(Debug, Clone)]
enum TokenTable {
    Owned(Vec<Option<String>>),
    Preflight(std::sync::Arc<GgufMetadata>),
}

impl GraniteSpeechTokenizer {
    pub(crate) fn quoted_retained_system_memory_bytes(
        metadata: &GgufMetadata,
    ) -> Result<u64, NativeAsrError> {
        let tokens = required_metadata_string_array(
            metadata,
            TOKENIZER_GGML_TOKENS_KEY,
            GRANITE_SPEECH_TOKENIZER_FAMILY,
        )?;
        let merges = required_metadata_string_array(
            metadata,
            TOKENIZER_GGML_MERGES_KEY,
            GRANITE_SPEECH_TOKENIZER_FAMILY,
        )?;
        tokenizer_capacity_from_lengths(tokens, merges, true).map_err(|reason| {
            NativeAsrError::UnsupportedModelPack {
                reason: format!("granite-speech tokenizer memory quote failed: {reason}"),
            }
        })
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        if let TokenTable::Owned(table) = &self.id_to_token {
            bytes.add_vec(table, "granite tokenizer id table")?;
            for token in table.iter().flatten() {
                bytes.add_string(token, "granite tokenizer id token")?;
            }
        }
        bytes.add_usize(
            self.token_to_id
                .len()
                .checked_mul(std::mem::size_of::<(String, u32)>())
                .ok_or_else(|| "granite tokenizer token map byte count overflowed".to_string())?,
            "granite tokenizer token map entries",
        )?;
        for token in self.token_to_id.keys() {
            bytes.add_string(token, "granite tokenizer token map key")?;
        }
        bytes.add_usize(
            self.merge_rank
                .len()
                .checked_mul(std::mem::size_of::<(String, usize)>())
                .ok_or_else(|| "granite tokenizer merge map byte count overflowed".to_string())?,
            "granite tokenizer merge map entries",
        )?;
        for merge in self.merge_rank.keys() {
            bytes.add_string(merge, "granite tokenizer merge map key")?;
        }
        Ok(bytes.finish())
    }

    /// Dev/test constructor: loads `vocab.json` (token -> id) + `merges.txt`
    /// (BPE merge rules, `#version: ...` header line skipped) directly from
    /// an HF source checkout. See module doc for why this is not yet the
    /// GGUF-backed path every other builtin tokenizer uses.
    pub(crate) fn from_source_files(
        source_root: &Path,
    ) -> Result<Self, GraniteSpeechTokenizerError> {
        let vocab_path = source_root.join("vocab.json");
        let vocab_bytes =
            std::fs::read(&vocab_path).map_err(|source| GraniteSpeechTokenizerError::Read {
                path: vocab_path.display().to_string(),
                source,
            })?;
        let vocab: BTreeMap<String, u32> =
            serde_json::from_slice(&vocab_bytes).map_err(|source| {
                GraniteSpeechTokenizerError::Parse {
                    path: vocab_path.display().to_string(),
                    source,
                }
            })?;
        let vocab_size = vocab
            .values()
            .copied()
            .max()
            .map(|max_id| max_id as usize + 1)
            .unwrap_or(0);
        let mut tokens = vec![None::<String>; vocab_size];
        for (token, id) in &vocab {
            if let Some(slot) = tokens.get_mut(*id as usize) {
                *slot = Some(token.clone());
            }
        }
        // Special tokens beyond the BPE vocab proper (e.g. the audio
        // placeholder at id 100352, `<|end_of_text|>` at 100257, etc.) are
        // absent from `vocab.json` but present in `added_tokens.json`; fill
        // any gaps with a placeholder id-string so `id_to_token` stays dense
        // (this is only needed for the encode/decode round-trip a text-only
        // decode-core test exercises -- the real pack conversion should carry
        // the full `tokenizer.json` special-token table instead).
        let added_path = source_root.join("added_tokens.json");
        let added_tokens: Option<BTreeMap<String, u32>> = std::fs::read(&added_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok());
        if let Some(added) = added_tokens {
            for (token, id) in added {
                let id = id as usize;
                if id >= tokens.len() {
                    tokens.resize(id + 1, None);
                }
                tokens[id] = Some(token);
            }
        }

        let token_strings: Vec<String> = tokens
            .iter()
            .enumerate()
            .map(|(id, token)| token.clone().unwrap_or_else(|| format!("<|unused_{id}|>")))
            .collect();
        let token_to_id = build_token_to_id(&token_strings, "granite-speech")?;
        let id_to_token = TokenTable::Owned(token_strings.into_iter().map(Some).collect());

        let merges_path = source_root.join("merges.txt");
        let merges_text = std::fs::read_to_string(&merges_path).map_err(|source| {
            GraniteSpeechTokenizerError::Read {
                path: merges_path.display().to_string(),
                source,
            }
        })?;
        let merges: Vec<String> = merges_text
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
            .map(str::to_string)
            .collect();
        let merge_rank = build_merge_rank(&merges);

        Ok(Self {
            id_to_token,
            token_to_id,
            merge_rank,
        })
    }

    /// Production constructor: reads `tokenizer.ggml.tokens`/
    /// `tokenizer.ggml.merges` from a `.oasr` pack's GGUF metadata (written
    /// by `package_import.rs`'s `granite_speech_runtime_gguf_metadata`).
    pub(crate) fn from_gguf_metadata(metadata: &GgufMetadata) -> Result<Self, NativeAsrError> {
        let (tokens, merges) = Self::validated_gguf_tables(metadata)?;
        let token_to_id = build_token_to_id(tokens, GRANITE_SPEECH_TOKENIZER_FAMILY)?;
        let id_to_token =
            TokenTable::Owned(tokens.iter().map(|token| Some(token.clone())).collect());
        let merge_rank = build_merge_rank(merges);

        Ok(Self {
            id_to_token,
            token_to_id,
            merge_rank,
        })
    }

    // The loaded model already retains and charges the dense id table.
    pub(super) fn from_preflight(
        metadata: &std::sync::Arc<GgufMetadata>,
    ) -> Result<Self, NativeAsrError> {
        let (tokens, merges) = Self::validated_gguf_tables(metadata)?;
        Ok(Self {
            token_to_id: build_token_to_id(tokens, GRANITE_SPEECH_TOKENIZER_FAMILY)?,
            merge_rank: build_merge_rank(merges),
            id_to_token: TokenTable::Preflight(metadata.clone()),
        })
    }

    pub(super) fn quoted_index_bytes(metadata: &GgufMetadata) -> Result<u64, String> {
        let (tokens, merges) = Self::validated_gguf_tables(metadata).map_err(|e| e.to_string())?;
        tokenizer_capacity_from_lengths(tokens, merges, false)
    }

    // Preflight only needs to inspect the already parsed GGUF metadata. Do
    // not materialize a second tokenizer outside the runtime's admission.
    pub(super) fn validated_gguf_tables(
        metadata: &GgufMetadata,
    ) -> Result<(&[String], &[String]), NativeAsrError> {
        let tokenizer_model = required_metadata_string(
            metadata,
            TOKENIZER_GGML_MODEL_KEY,
            GRANITE_SPEECH_TOKENIZER_FAMILY,
        )?;
        if !tokenizer_model.eq_ignore_ascii_case(TOKENIZER_GGML_MODEL_VALUE_GPT2) {
            return Err(NativeAsrError::UnsupportedModelPack {
                reason: format!(
                    "granite-speech GGUF tokenizer key '{TOKENIZER_GGML_MODEL_KEY}' must be \
                     '{TOKENIZER_GGML_MODEL_VALUE_GPT2}', got '{tokenizer_model}'"
                ),
            });
        }
        let tokens = required_metadata_string_array(
            metadata,
            TOKENIZER_GGML_TOKENS_KEY,
            GRANITE_SPEECH_TOKENIZER_FAMILY,
        )?;
        if tokens.is_empty() {
            return Err(NativeAsrError::UnsupportedModelPack {
                reason: format!(
                    "granite-speech GGUF tokenizer key '{TOKENIZER_GGML_TOKENS_KEY}' cannot be empty"
                ),
            });
        }
        let merges = required_metadata_string_array(
            metadata,
            TOKENIZER_GGML_MERGES_KEY,
            GRANITE_SPEECH_TOKENIZER_FAMILY,
        )?;

        if u32::try_from(tokens.len() - 1).is_err() {
            return Err(NativeAsrError::UnsupportedModelPack {
                reason: format!(
                    "{GRANITE_SPEECH_TOKENIZER_FAMILY} tokenizer token index {} exceeds u32 range",
                    u64::from(u32::MAX) + 1,
                ),
            });
        }
        Ok((tokens, merges))
    }

    pub(crate) fn encode_prompt_text(
        &self,
        text: &str,
    ) -> Result<Vec<u32>, GraniteSpeechTokenizerError> {
        Ok(encode_prompt_text(
            text,
            &self.token_to_id,
            &self.merge_rank,
            "granite-speech",
        )?)
    }

    pub(crate) fn decode_text_token_ids(
        &self,
        token_ids: &[u32],
    ) -> Result<String, GraniteSpeechTokenizerError> {
        let mut bytes = Vec::new();
        for &token_id in token_ids {
            let index = token_id as usize;
            let token = match &self.id_to_token {
                TokenTable::Owned(table) => table.get(index).and_then(Option::as_ref),
                TokenTable::Preflight(metadata) => metadata
                    .get_string_array(TOKENIZER_GGML_TOKENS_KEY)
                    .and_then(|tokens| tokens.get(index)),
            };
            let Some(token) = token else {
                return Err(GraniteSpeechTokenizerError::Validate(format!(
                    "granite-speech tokenizer id {token_id} is not in vocab"
                )));
            };
            bytes.extend(token_to_bytes(token));
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

fn tokenizer_capacity_from_lengths(
    tokens: &[String],
    merges: &[String],
    owned_table: bool,
) -> Result<u64, String> {
    let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
    if owned_table {
        bytes.add_usize(
            tokens
                .len()
                .checked_mul(std::mem::size_of::<Option<String>>())
                .ok_or_else(|| "granite tokenizer id table quote overflowed".to_string())?,
            "granite tokenizer id table quote",
        )?;
        bytes.add_usize(
            tokens
                .iter()
                .try_fold(0usize, |total, token| total.checked_add(token.len()))
                .ok_or_else(|| "granite tokenizer id strings quote overflowed".to_string())?,
            "granite tokenizer id strings quote",
        )?;
    }
    bytes.add_usize(
        tokens
            .len()
            .checked_mul(std::mem::size_of::<(String, u32)>())
            .ok_or_else(|| "granite tokenizer token map quote overflowed".to_string())?,
        "granite tokenizer token map quote",
    )?;
    bytes.add_usize(
        tokens
            .iter()
            .try_fold(0usize, |total, token| total.checked_add(token.len()))
            .ok_or_else(|| "granite tokenizer token keys quote overflowed".to_string())?,
        "granite tokenizer token keys quote",
    )?;
    bytes.add_usize(
        merges
            .len()
            .checked_mul(std::mem::size_of::<(String, usize)>())
            .ok_or_else(|| "granite tokenizer merge map quote overflowed".to_string())?,
        "granite tokenizer merge map quote",
    )?;
    bytes.add_usize(
        merges
            .iter()
            .try_fold(0usize, |total, merge| total.checked_add(merge.len()))
            .ok_or_else(|| "granite tokenizer merge keys quote overflowed".to_string())?,
        "granite tokenizer merge keys quote",
    )?;
    Ok(bytes.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE_ROOT_ENV: &str = "OPENASR_GRANITE_SPEECH_SOURCE_ROOT";

    fn source_root() -> Option<std::path::PathBuf> {
        let path = std::path::PathBuf::from(std::env::var_os(SOURCE_ROOT_ENV)?);
        path.join("vocab.json").exists().then_some(path)
    }

    #[test]
    #[ignore = "requires local granite-speech-4.1-2b tokenizer files under tmp/ (not committed)"]
    fn granite_speech_tokenizer_round_trips_plain_text() {
        let Some(root) = source_root() else {
            eprintln!("skip: set {SOURCE_ROOT_ENV} to a local granite-speech source tree");
            return;
        };
        let tokenizer = GraniteSpeechTokenizer::from_source_files(&root).expect("load tokenizer");
        let text = "The quick brown fox jumps over the lazy dog.";
        let ids = tokenizer.encode_prompt_text(text).expect("encode");
        assert!(!ids.is_empty());
        let decoded = tokenizer.decode_text_token_ids(&ids).expect("decode");
        assert_eq!(
            decoded, text,
            "BPE round-trip must be exact for plain ASCII text"
        );
    }
}
