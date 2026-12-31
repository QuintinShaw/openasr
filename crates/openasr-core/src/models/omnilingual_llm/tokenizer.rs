//! OmniASR LLM written-v2 tokenizer import and decode.
//!
//! The source is the SentencePiece `omniASR_tokenizer_written_v2.model`
//! (`10,288` pieces, model type UNIGRAM). The written-v2 vocabulary has no
//! `▁` word-start marker and no byte-fallback pieces: ids `0`, `1`, `2` and
//! `3` are `<s>`, `<pad>`, `</s>` and `<unk>`, id `4` is a literal space,
//! and every later piece is a single character. The importer parses the
//! `ModelProto` wire format directly (no new dependency), writes the shared
//! `tokenizer.ggml.*` keys plus the family special-token ids, and rejects
//! models that do not match this contract.
//!
//! Two details make the decoder family-owned instead of reusing
//! `models::spm_decoder`: the written-v2 model keeps spaces as ordinary
//! pieces (so leading/trailing spaces must be preserved, not trimmed or
//! rewritten from `▁`), and unknown ids decode to the SentencePiece
//! `unk_surface` (`" ⁇ "`), while control ids are skipped.

use std::collections::BTreeMap;
use std::path::Path;

use crate::ggml_runtime::{GgufMetadata, GgufWriteValue};
use crate::models::local_source_import::{LocalSourceImportError, validate_error};
use crate::models::oasr_metadata::{
    OasrMetadataBuilder, TOKENIZER_GGML_MODEL_KEY, TOKENIZER_GGML_TOKENS_KEY,
    required_metadata_string, required_metadata_string_array, required_metadata_u32,
};
use crate::models::token_table::TokenTable;

/// Local family value for the shared `tokenizer.ggml.model` key. Per the
/// shared-key contract in `oasr_metadata.rs`, only the key name is shared;
/// each family declares its accepted model value itself.
pub(crate) const TOKENIZER_GGML_MODEL_VALUE_UNIGRAM: &str = "unigram";

pub(crate) const OMNILINGUAL_LLM_BOS_TOKEN_ID_KEY: &str = "omnilingual_llm.bos_token_id";
pub(crate) const OMNILINGUAL_LLM_EOS_TOKEN_ID_KEY: &str = "omnilingual_llm.eos_token_id";
pub(crate) const OMNILINGUAL_LLM_PAD_TOKEN_ID_KEY: &str = "omnilingual_llm.pad_token_id";
pub(crate) const OMNILINGUAL_LLM_UNK_TOKEN_ID_KEY: &str = "omnilingual_llm.unk_token_id";

/// SentencePiece's default `unk_surface`, verified against the written-v2
/// model (`decode([3]) == " ⁇ "`, bytes `20 e2 81 87 20`).
pub(crate) const OMNILINGUAL_LLM_UNK_SURFACE: &str = " \u{2047} ";

const OMNILINGUAL_LLM_TOKENIZER_FAMILY: &str = "omnilingual-llm";

const SPM_MODEL_TYPE_UNIGRAM: u64 = 1;
const SPM_PIECE_TYPE_NORMAL: u64 = 1;
const SPM_PIECE_TYPE_UNKNOWN: u64 = 2;
const SPM_PIECE_TYPE_CONTROL: u64 = 3;

// TrainerSpec defaults from sentencepiece_model.proto.
const SPM_TRAINER_SPEC_DEFAULT_UNK_ID: i32 = 0;
const SPM_TRAINER_SPEC_DEFAULT_BOS_ID: i32 = 1;
const SPM_TRAINER_SPEC_DEFAULT_EOS_ID: i32 = 2;
const SPM_TRAINER_SPEC_DEFAULT_PAD_ID: i32 = -1;

/// Special token ids parsed from the SentencePiece `TrainerSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OmnilingualLlmSpecialTokenIds {
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub unk_token_id: u32,
}

/// Imported written-v2 tokenizer facts: ordered pieces and special ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OmnilingualLlmTokenizerModel {
    pub tokens: Vec<String>,
    pub special_token_ids: OmnilingualLlmSpecialTokenIds,
}

/// Parse a SentencePiece `ModelProto` file into the family tokenizer model.
pub(crate) fn read_omnilingual_llm_tokenizer_model(
    path: &Path,
) -> Result<OmnilingualLlmTokenizerModel, LocalSourceImportError> {
    let data = std::fs::read(path).map_err(|error| {
        validate_error(format!(
            "omnilingual-llm tokenizer cannot read '{}': {error}",
            path.display()
        ))
    })?;
    parse_omnilingual_llm_tokenizer_model_bytes(&data).map_err(|error| {
        validate_error(format!(
            "omnilingual-llm tokenizer '{}': {error}",
            path.display()
        ))
    })
}

/// Family-owned GGUF metadata for the imported tokenizer.
pub(crate) fn omnilingual_llm_tokenizer_runtime_metadata(
    model: &OmnilingualLlmTokenizerModel,
) -> BTreeMap<String, GgufWriteValue> {
    OasrMetadataBuilder::new()
        .str(TOKENIZER_GGML_MODEL_KEY, TOKENIZER_GGML_MODEL_VALUE_UNIGRAM)
        .string_array(TOKENIZER_GGML_TOKENS_KEY, &model.tokens)
        .u32(
            OMNILINGUAL_LLM_BOS_TOKEN_ID_KEY,
            model.special_token_ids.bos_token_id,
        )
        .u32(
            OMNILINGUAL_LLM_EOS_TOKEN_ID_KEY,
            model.special_token_ids.eos_token_id,
        )
        .u32(
            OMNILINGUAL_LLM_PAD_TOKEN_ID_KEY,
            model.special_token_ids.pad_token_id,
        )
        .u32(
            OMNILINGUAL_LLM_UNK_TOKEN_ID_KEY,
            model.special_token_ids.unk_token_id,
        )
        .build_family_metadata()
}

/// Parse the minimal SentencePiece protobuf surface the written-v2 model
/// uses. Fails closed on malformed wire data, invalid UTF-8, unsupported
/// piece/model types, and ids that do not match the vocabulary.
pub(crate) fn parse_omnilingual_llm_tokenizer_model_bytes(
    data: &[u8],
) -> Result<OmnilingualLlmTokenizerModel, String> {
    struct RawPiece {
        text: String,
        kind: u64,
    }

    struct TrainerSpec {
        model_type: u64,
        vocab_size: Option<i32>,
        unk_id: i32,
        bos_id: i32,
        eos_id: i32,
        pad_id: i32,
        unk_surface: Option<String>,
    }

    impl Default for TrainerSpec {
        fn default() -> Self {
            Self {
                model_type: SPM_MODEL_TYPE_UNIGRAM,
                vocab_size: None,
                unk_id: SPM_TRAINER_SPEC_DEFAULT_UNK_ID,
                bos_id: SPM_TRAINER_SPEC_DEFAULT_BOS_ID,
                eos_id: SPM_TRAINER_SPEC_DEFAULT_EOS_ID,
                pad_id: SPM_TRAINER_SPEC_DEFAULT_PAD_ID,
                unk_surface: None,
            }
        }
    }

    let malformed = |what: &str| format!("SentencePiece model is malformed: {what}");

    let mut pieces: Vec<RawPiece> = Vec::new();
    let mut trainer_spec: Option<TrainerSpec> = None;
    let mut reader = WireReader::new(data);
    while !reader.is_empty() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, 2) => {
                let submessage = reader.read_length_delimited()?;
                let mut piece_reader = WireReader::new(submessage);
                let mut text: Option<String> = None;
                let mut kind: Option<u64> = None;
                while !piece_reader.is_empty() {
                    let (sub_field, sub_wire) = piece_reader.read_tag()?;
                    match (sub_field, sub_wire) {
                        (1, 2) => {
                            if text.is_some() {
                                return Err(malformed("duplicate piece string"));
                            }
                            let raw = piece_reader.read_length_delimited()?;
                            let value = std::str::from_utf8(raw)
                                .map_err(|_| malformed("piece is not valid UTF-8"))?;
                            text = Some(value.to_string());
                        }
                        (3, 0) => {
                            if kind.is_some() {
                                return Err(malformed("duplicate piece type"));
                            }
                            kind = Some(piece_reader.read_varint()?);
                        }
                        (_, sub_wire) => piece_reader.skip(sub_wire)?,
                    }
                }
                let text = text.ok_or_else(|| malformed("piece is missing its string"))?;
                let kind = kind.unwrap_or(SPM_PIECE_TYPE_NORMAL);
                pieces.push(RawPiece { text, kind });
            }
            (2, 2) => {
                if trainer_spec.is_some() {
                    return Err(malformed("duplicate trainer_spec message"));
                }
                let submessage = reader.read_length_delimited()?;
                let mut spec = TrainerSpec::default();
                let mut spec_reader = WireReader::new(submessage);
                while !spec_reader.is_empty() {
                    let (sub_field, sub_wire) = spec_reader.read_tag()?;
                    match (sub_field, sub_wire) {
                        (3, 0) => spec.model_type = spec_reader.read_varint()?,
                        (4, 0) => {
                            spec.vocab_size =
                                Some(decode_int32(spec_reader.read_varint()?, "vocab_size")?);
                        }
                        (40, 0) => {
                            spec.unk_id = decode_int32(spec_reader.read_varint()?, "unk_id")?;
                        }
                        (41, 0) => {
                            spec.bos_id = decode_int32(spec_reader.read_varint()?, "bos_id")?;
                        }
                        (42, 0) => {
                            spec.eos_id = decode_int32(spec_reader.read_varint()?, "eos_id")?;
                        }
                        (43, 0) => {
                            spec.pad_id = decode_int32(spec_reader.read_varint()?, "pad_id")?;
                        }
                        (44, 2) => {
                            let raw = spec_reader.read_length_delimited()?;
                            let value = std::str::from_utf8(raw)
                                .map_err(|_| malformed("unk_surface is not valid UTF-8"))?;
                            spec.unk_surface = Some(value.to_string());
                        }
                        (_, sub_wire) => spec_reader.skip(sub_wire)?,
                    }
                }
                trainer_spec = Some(spec);
            }
            (_, wire) => reader.skip(wire)?,
        }
    }

    if pieces.is_empty() {
        return Err(malformed("no vocab pieces"));
    }
    let trainer_spec = trainer_spec.unwrap_or_default();
    if trainer_spec.model_type != SPM_MODEL_TYPE_UNIGRAM {
        return Err(format!(
            "unsupported SentencePiece model_type {} (expected UNIGRAM={SPM_MODEL_TYPE_UNIGRAM})",
            trainer_spec.model_type
        ));
    }
    if let Some(vocab_size) = trainer_spec.vocab_size
        && (vocab_size < 0 || vocab_size as usize != pieces.len())
    {
        return Err(format!(
            "trainer_spec vocab_size {vocab_size} does not match {} pieces",
            pieces.len()
        ));
    }
    if let Some(unk_surface) = &trainer_spec.unk_surface
        && unk_surface != OMNILINGUAL_LLM_UNK_SURFACE
    {
        return Err(format!(
            "unsupported unk_surface {unk_surface:?} (expected {OMNILINGUAL_LLM_UNK_SURFACE:?})"
        ));
    }

    let to_id = |value: i32, name: &str| -> Result<u32, String> {
        if value < 0 {
            return Err(format!("{name} is negative ({value})"));
        }
        u32::try_from(value).map_err(|_| format!("{name} {value} does not fit u32"))
    };
    let special_token_ids = OmnilingualLlmSpecialTokenIds {
        bos_token_id: to_id(trainer_spec.bos_id, "bos_id")?,
        eos_token_id: to_id(trainer_spec.eos_id, "eos_id")?,
        pad_token_id: to_id(trainer_spec.pad_id, "pad_id")?,
        unk_token_id: to_id(trainer_spec.unk_id, "unk_id")?,
    };
    validate_special_token_ids(&special_token_ids, pieces.len())?;

    let mut tokens = Vec::with_capacity(pieces.len());
    for (index, piece) in pieces.into_iter().enumerate() {
        let id = u32::try_from(index).map_err(|_| malformed("vocab index exceeds u32"))?;
        if piece.text.is_empty() {
            return Err(format!("piece at id {id} is empty"));
        }
        if piece.text.contains('\u{2581}') {
            return Err(format!(
                "piece at id {id} contains the unsupported '▁' word-start marker"
            ));
        }
        let expected_kind = if id == special_token_ids.unk_token_id {
            SPM_PIECE_TYPE_UNKNOWN
        } else if id == special_token_ids.bos_token_id
            || id == special_token_ids.eos_token_id
            || id == special_token_ids.pad_token_id
        {
            SPM_PIECE_TYPE_CONTROL
        } else {
            SPM_PIECE_TYPE_NORMAL
        };
        if piece.kind != expected_kind {
            return Err(format!(
                "piece at id {id} has SentencePiece type {} (expected {expected_kind})",
                piece.kind
            ));
        }
        tokens.push(piece.text);
    }

    Ok(OmnilingualLlmTokenizerModel {
        tokens,
        special_token_ids,
    })
}

fn decode_int32(value: u64, name: &str) -> Result<i32, String> {
    i32::try_from(value as i64).map_err(|_| format!("{name} does not fit int32 ({value})"))
}

fn validate_special_token_ids(
    ids: &OmnilingualLlmSpecialTokenIds,
    vocab_size: usize,
) -> Result<(), String> {
    if vocab_size == 0 {
        return Err("omnilingual-llm tokenizer vocab is empty".to_string());
    }
    let named = [
        ("bos_token_id", ids.bos_token_id),
        ("eos_token_id", ids.eos_token_id),
        ("pad_token_id", ids.pad_token_id),
        ("unk_token_id", ids.unk_token_id),
    ];
    for (index, (name, id)) in named.iter().enumerate() {
        if usize::try_from(*id).map_or(true, |id| id >= vocab_size) {
            return Err(format!(
                "omnilingual-llm special token id {name}={id} is out of range for vocab {vocab_size}"
            ));
        }
        if named[..index].iter().any(|(_, other)| other == id) {
            return Err(format!(
                "omnilingual-llm special token id {name}={id} duplicates another special token id"
            ));
        }
    }
    Ok(())
}

struct WireReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> WireReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    fn is_empty(&self) -> bool {
        self.position == self.data.len()
    }

    fn read_varint(&mut self) -> Result<u64, String> {
        let mut value = 0u64;
        let mut shift = 0u32;
        loop {
            let byte = *self
                .data
                .get(self.position)
                .ok_or_else(|| "truncated varint".to_string())?;
            self.position += 1;
            if shift == 63 && byte > 1 {
                return Err("varint overflows u64".to_string());
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
            if shift >= 64 {
                return Err("varint exceeds 10 bytes".to_string());
            }
        }
    }

    fn read_tag(&mut self) -> Result<(u64, u64), String> {
        let tag = self.read_varint()?;
        let field = tag >> 3;
        if field == 0 {
            return Err("invalid protobuf field number 0".to_string());
        }
        Ok((field, tag & 7))
    }

    fn read_length_delimited(&mut self) -> Result<&'a [u8], String> {
        let length = self.read_varint()?;
        let length = usize::try_from(length)
            .map_err(|_| "length-delimited size exceeds usize".to_string())?;
        let end = self
            .position
            .checked_add(length)
            .filter(|&end| end <= self.data.len())
            .ok_or_else(|| "length-delimited field exceeds input".to_string())?;
        let bytes = &self.data[self.position..end];
        self.position = end;
        Ok(bytes)
    }

    fn advance(&mut self, count: usize) -> Result<(), String> {
        self.position = self
            .position
            .checked_add(count)
            .filter(|&end| end <= self.data.len())
            .ok_or_else(|| "fixed-width field exceeds input".to_string())?;
        Ok(())
    }

    fn skip(&mut self, wire: u64) -> Result<(), String> {
        match wire {
            0 => {
                self.read_varint()?;
                Ok(())
            }
            1 => self.advance(8),
            2 => {
                self.read_length_delimited()?;
                Ok(())
            }
            5 => self.advance(4),
            _ => Err(format!("unsupported protobuf wire type {wire}")),
        }
    }
}

/// Family decoder over the imported written-v2 tokenizer metadata.
pub(crate) struct OmnilingualLlmTokenizer {
    table: TokenTable,
    special_token_ids: OmnilingualLlmSpecialTokenIds,
}

impl OmnilingualLlmTokenizer {
    pub(crate) fn from_metadata(metadata: &GgufMetadata) -> Result<Self, String> {
        let model = required_metadata_string(
            metadata,
            TOKENIZER_GGML_MODEL_KEY,
            OMNILINGUAL_LLM_TOKENIZER_FAMILY,
        )
        .map_err(|error| error.to_string())?;
        if model != TOKENIZER_GGML_MODEL_VALUE_UNIGRAM {
            return Err(format!(
                "omnilingual-llm GGUF tokenizer model '{model}' is not supported; expected '{TOKENIZER_GGML_MODEL_VALUE_UNIGRAM}'"
            ));
        }
        let tokens = required_metadata_string_array(
            metadata,
            TOKENIZER_GGML_TOKENS_KEY,
            OMNILINGUAL_LLM_TOKENIZER_FAMILY,
        )
        .map_err(|error| error.to_string())?;
        if tokens.is_empty() {
            return Err("omnilingual-llm GGUF tokenizer vocab is empty".to_string());
        }
        for (id, token) in tokens.iter().enumerate() {
            if token.is_empty() {
                return Err(format!(
                    "omnilingual-llm GGUF tokenizer piece at id {id} is empty"
                ));
            }
        }
        let read_id = |key: &'static str| -> Result<u32, String> {
            required_metadata_u32(metadata, key, OMNILINGUAL_LLM_TOKENIZER_FAMILY)
                .map_err(|error| error.to_string())
        };
        let special_token_ids = OmnilingualLlmSpecialTokenIds {
            bos_token_id: read_id(OMNILINGUAL_LLM_BOS_TOKEN_ID_KEY)?,
            eos_token_id: read_id(OMNILINGUAL_LLM_EOS_TOKEN_ID_KEY)?,
            pad_token_id: read_id(OMNILINGUAL_LLM_PAD_TOKEN_ID_KEY)?,
            unk_token_id: read_id(OMNILINGUAL_LLM_UNK_TOKEN_ID_KEY)?,
        };
        validate_special_token_ids(&special_token_ids, tokens.len())?;
        let table = TokenTable::from_tokens(tokens.to_vec())?;
        Ok(Self {
            table,
            special_token_ids,
        })
    }

    pub(crate) fn special_token_ids(&self) -> OmnilingualLlmSpecialTokenIds {
        self.special_token_ids
    }

    /// Concatenate piece strings literally, skipping the control ids and
    /// rendering the unknown id as the SentencePiece `unk_surface`. Edge and
    /// repeated spaces are preserved because written-v2 stores a space piece
    /// (id `4`) instead of a `▁` marker.
    pub(crate) fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut decoded = String::new();
        for &id in ids {
            let piece = self
                .table
                .token(id)
                .map_err(|reason| format!("omnilingual-llm tokenizer {reason}"))?;
            if id == self.special_token_ids.bos_token_id
                || id == self.special_token_ids.eos_token_id
                || id == self.special_token_ids.pad_token_id
            {
                continue;
            }
            if id == self.special_token_ids.unk_token_id {
                decoded.push_str(OMNILINGUAL_LLM_UNK_SURFACE);
            } else {
                decoded.push_str(piece);
            }
        }
        Ok(decoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::GgufMetadataValue;
    use std::path::PathBuf;

    const SYNTHETIC_PIECES: [(&str, u64); 10] = [
        ("<s>", SPM_PIECE_TYPE_CONTROL),
        ("<pad>", SPM_PIECE_TYPE_CONTROL),
        ("</s>", SPM_PIECE_TYPE_CONTROL),
        ("<unk>", SPM_PIECE_TYPE_UNKNOWN),
        (" ", SPM_PIECE_TYPE_NORMAL),
        ("h", SPM_PIECE_TYPE_NORMAL),
        ("e", SPM_PIECE_TYPE_NORMAL),
        ("l", SPM_PIECE_TYPE_NORMAL),
        ("o", SPM_PIECE_TYPE_NORMAL),
        ("助", SPM_PIECE_TYPE_NORMAL),
    ];

    #[derive(Clone)]
    struct SyntheticTrainerSpec {
        model_type: Option<u64>,
        vocab_size: Option<i32>,
        unk_id: i32,
        bos_id: i32,
        eos_id: i32,
        pad_id: i32,
        unk_surface: Option<Vec<u8>>,
    }

    impl SyntheticTrainerSpec {
        fn valid(piece_count: usize) -> Self {
            Self {
                model_type: Some(SPM_MODEL_TYPE_UNIGRAM),
                vocab_size: Some(piece_count as i32),
                unk_id: 3,
                bos_id: 0,
                eos_id: 2,
                pad_id: 1,
                unk_surface: None,
            }
        }
    }

    fn encode_varint(mut value: u64, out: &mut Vec<u8>) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    fn encode_varint_field(field: u64, value: u64, out: &mut Vec<u8>) {
        encode_varint(field << 3, out);
        encode_varint(value, out);
    }

    fn encode_bytes_field(field: u64, bytes: &[u8], out: &mut Vec<u8>) {
        encode_varint((field << 3) | 2, out);
        encode_varint(bytes.len() as u64, out);
        out.extend_from_slice(bytes);
    }

    fn encode_synthetic_model_with_pieces(
        pieces: &[(&str, u64)],
        spec: &SyntheticTrainerSpec,
    ) -> Vec<u8> {
        let mut model = Vec::new();
        for (text, kind) in pieces {
            let mut piece = Vec::new();
            encode_bytes_field(1, text.as_bytes(), &mut piece);
            encode_varint_field(3, *kind, &mut piece);
            encode_bytes_field(1, &piece, &mut model);
        }
        let mut trainer = Vec::new();
        if let Some(model_type) = spec.model_type {
            encode_varint_field(3, model_type, &mut trainer);
        }
        if let Some(vocab_size) = spec.vocab_size {
            encode_varint_field(4, i64::from(vocab_size) as u64, &mut trainer);
        }
        encode_varint_field(40, i64::from(spec.unk_id) as u64, &mut trainer);
        encode_varint_field(41, i64::from(spec.bos_id) as u64, &mut trainer);
        encode_varint_field(42, i64::from(spec.eos_id) as u64, &mut trainer);
        encode_varint_field(43, i64::from(spec.pad_id) as u64, &mut trainer);
        if let Some(surface) = &spec.unk_surface {
            encode_bytes_field(44, surface, &mut trainer);
        }
        encode_bytes_field(2, &trainer, &mut model);
        let mut normalizer = Vec::new();
        encode_varint_field(3, 0, &mut normalizer); // add_dummy_prefix = false
        encode_varint_field(5, 0, &mut normalizer); // escape_whitespaces = false
        encode_bytes_field(3, &normalizer, &mut model);
        model
    }

    fn encode_synthetic_model() -> Vec<u8> {
        encode_synthetic_model_with_pieces(
            &SYNTHETIC_PIECES,
            &SyntheticTrainerSpec::valid(SYNTHETIC_PIECES.len()),
        )
    }

    fn write_synthetic_model() -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("synthetic_spm.model");
        std::fs::write(&path, encode_synthetic_model()).expect("write synthetic model");
        (directory, path)
    }

    fn metadata_for_test(values: &BTreeMap<String, GgufWriteValue>) -> GgufMetadata {
        GgufMetadata::from_values_for_test(
            values
                .iter()
                .map(|(key, value)| {
                    let value = match value {
                        GgufWriteValue::String(value) => GgufMetadataValue::String(value.clone()),
                        GgufWriteValue::U32(value) => GgufMetadataValue::U32(*value),
                        GgufWriteValue::U64(value) => GgufMetadataValue::U64(*value),
                        GgufWriteValue::Bool(value) => GgufMetadataValue::Bool(*value),
                        GgufWriteValue::F32(value) => GgufMetadataValue::F32(*value),
                        GgufWriteValue::StringArray(value) => {
                            GgufMetadataValue::StringArray(value.clone())
                        }
                        GgufWriteValue::U32Array(value) => {
                            GgufMetadataValue::U32Array(value.clone())
                        }
                    };
                    (key.clone(), value)
                })
                .collect(),
        )
    }

    fn synthetic_tokenizer() -> (OmnilingualLlmTokenizerModel, OmnilingualLlmTokenizer) {
        let model = parse_omnilingual_llm_tokenizer_model_bytes(&encode_synthetic_model())
            .expect("synthetic model parses");
        let metadata = metadata_for_test(&omnilingual_llm_tokenizer_runtime_metadata(&model));
        let tokenizer =
            OmnilingualLlmTokenizer::from_metadata(&metadata).expect("synthetic metadata loads");
        (model, tokenizer)
    }

    #[test]
    fn imports_synthetic_written_v2_model_and_writes_metadata() {
        let (_directory, path) = write_synthetic_model();
        let model = read_omnilingual_llm_tokenizer_model(&path).expect("model imports");
        assert_eq!(model.tokens.len(), SYNTHETIC_PIECES.len());
        assert_eq!(
            model.special_token_ids,
            OmnilingualLlmSpecialTokenIds {
                bos_token_id: 0,
                eos_token_id: 2,
                pad_token_id: 1,
                unk_token_id: 3,
            }
        );
        assert_eq!(model.tokens[..5], ["<s>", "<pad>", "</s>", "<unk>", " "]);

        let metadata = omnilingual_llm_tokenizer_runtime_metadata(&model);
        assert_eq!(
            metadata.get(TOKENIZER_GGML_MODEL_KEY),
            Some(&GgufWriteValue::String(
                TOKENIZER_GGML_MODEL_VALUE_UNIGRAM.to_string()
            ))
        );
        let expected_tokens: Vec<String> = SYNTHETIC_PIECES
            .iter()
            .map(|(piece, _)| (*piece).to_string())
            .collect();
        assert_eq!(
            metadata.get(TOKENIZER_GGML_TOKENS_KEY),
            Some(&GgufWriteValue::StringArray(expected_tokens))
        );
        assert_eq!(
            metadata.get(OMNILINGUAL_LLM_BOS_TOKEN_ID_KEY),
            Some(&GgufWriteValue::U32(0))
        );
        assert_eq!(
            metadata.get(OMNILINGUAL_LLM_EOS_TOKEN_ID_KEY),
            Some(&GgufWriteValue::U32(2))
        );
        assert_eq!(
            metadata.get(OMNILINGUAL_LLM_PAD_TOKEN_ID_KEY),
            Some(&GgufWriteValue::U32(1))
        );
        assert_eq!(
            metadata.get(OMNILINGUAL_LLM_UNK_TOKEN_ID_KEY),
            Some(&GgufWriteValue::U32(3))
        );

        let loaded = OmnilingualLlmTokenizer::from_metadata(&metadata_for_test(&metadata))
            .expect("metadata round-trips into the family tokenizer");
        assert_eq!(loaded.special_token_ids(), model.special_token_ids);
    }

    #[test]
    fn decodes_literal_pieces_control_ids_and_unk_surface() {
        let (_model, tokenizer) = synthetic_tokenizer();
        assert_eq!(tokenizer.decode(&[]).unwrap(), "");
        assert_eq!(tokenizer.decode(&[5, 6]).unwrap(), "he");
        assert_eq!(tokenizer.decode(&[4, 5]).unwrap(), " h");
        assert_eq!(tokenizer.decode(&[5, 4]).unwrap(), "h ");
        assert_eq!(tokenizer.decode(&[4, 4, 5]).unwrap(), "  h");
        assert_eq!(tokenizer.decode(&[0, 4, 5, 2]).unwrap(), " h");
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "");
        assert_eq!(tokenizer.decode(&[0, 1, 2]).unwrap(), "");
        assert_eq!(tokenizer.decode(&[3, 5]).unwrap(), " \u{2047} h");
        assert_eq!(tokenizer.decode(&[5, 3, 5]).unwrap(), "h \u{2047} h");
        assert_eq!(tokenizer.decode(&[3]).unwrap(), " \u{2047} ");
        assert_eq!(tokenizer.decode(&[9]).unwrap(), "助");
        assert_eq!(tokenizer.decode(&[4, 9, 4]).unwrap(), " 助 ");

        let out_of_range = tokenizer.decode(&[10]).unwrap_err();
        assert!(out_of_range.contains("out of range"), "{out_of_range}");
        let marker_id = tokenizer.decode(&[10288]).unwrap_err();
        assert!(marker_id.contains("10288"), "{marker_id}");
        assert!(marker_id.contains("out of range"), "{marker_id}");
    }

    #[test]
    fn rejects_malformed_sentencepiece_bytes() {
        let truncated = parse_omnilingual_llm_tokenizer_model_bytes(&[0x0a])
            .expect_err("truncated length must fail");
        assert!(truncated.contains("truncated"), "{truncated}");

        let bad_wire = parse_omnilingual_llm_tokenizer_model_bytes(&[0x0b])
            .expect_err("group wire type must fail");
        assert!(bad_wire.contains("wire type"), "{bad_wire}");

        let mut invalid_utf8_piece = Vec::new();
        encode_bytes_field(1, &[0xff, 0xfe], &mut invalid_utf8_piece);
        let mut invalid_utf8_model = Vec::new();
        encode_bytes_field(1, &invalid_utf8_piece, &mut invalid_utf8_model);
        let error = parse_omnilingual_llm_tokenizer_model_bytes(&invalid_utf8_model)
            .expect_err("invalid UTF-8 piece must fail");
        assert!(error.contains("valid UTF-8"), "{error}");

        let mut missing_piece = Vec::new();
        encode_varint_field(3, SPM_PIECE_TYPE_NORMAL, &mut missing_piece);
        let mut missing_piece_model = Vec::new();
        encode_bytes_field(1, &missing_piece, &mut missing_piece_model);
        let error = parse_omnilingual_llm_tokenizer_model_bytes(&missing_piece_model)
            .expect_err("piece without string must fail");
        assert!(error.contains("missing its string"), "{error}");

        let error =
            parse_omnilingual_llm_tokenizer_model_bytes(&[]).expect_err("empty model must fail");
        assert!(error.contains("no vocab pieces"), "{error}");
    }

    #[test]
    fn rejects_invalid_sentencepiece_contract_fields() {
        let spec = SyntheticTrainerSpec::valid(SYNTHETIC_PIECES.len());
        let parse = |pieces: &[(&str, u64)], spec: &SyntheticTrainerSpec| {
            parse_omnilingual_llm_tokenizer_model_bytes(&encode_synthetic_model_with_pieces(
                pieces, spec,
            ))
        };

        let mut pieces = SYNTHETIC_PIECES.to_vec();
        pieces[4] = ("", SPM_PIECE_TYPE_NORMAL);
        let error = parse(&pieces, &spec).expect_err("empty piece must fail");
        assert!(error.contains("empty"), "{error}");

        let mut marker_pieces = SYNTHETIC_PIECES.to_vec();
        marker_pieces[4] = ("\u{2581}h", SPM_PIECE_TYPE_NORMAL);
        let error = parse(&marker_pieces, &spec).expect_err("word marker must fail");
        assert!(error.contains("word-start marker"), "{error}");

        let mut byte_pieces = SYNTHETIC_PIECES.to_vec();
        byte_pieces[9] = ("<0xE5>", 6);
        let error = parse(&byte_pieces, &spec).expect_err("byte fallback must fail");
        assert!(error.contains("SentencePiece type 6"), "{error}");

        let mut wrong_kind_pieces = SYNTHETIC_PIECES.to_vec();
        wrong_kind_pieces[0] = ("<s>", SPM_PIECE_TYPE_NORMAL);
        let error = parse(&wrong_kind_pieces, &spec).expect_err("control type must be checked");
        assert!(error.contains("SentencePiece type 1"), "{error}");

        let mut negative_pad = spec.clone();
        negative_pad.pad_id = -1;
        let error = parse(&SYNTHETIC_PIECES, &negative_pad).expect_err("negative pad must fail");
        assert!(error.contains("negative"), "{error}");

        let mut out_of_range = spec.clone();
        out_of_range.bos_id = 10;
        let error = parse(&SYNTHETIC_PIECES, &out_of_range).expect_err("out-of-range id must fail");
        assert!(error.contains("out of range"), "{error}");

        let mut duplicate = spec.clone();
        duplicate.eos_id = 0;
        let error = parse(&SYNTHETIC_PIECES, &duplicate).expect_err("duplicate id must fail");
        assert!(error.contains("duplicates"), "{error}");

        let mut bpe = spec.clone();
        bpe.model_type = Some(2);
        let error = parse(&SYNTHETIC_PIECES, &bpe).expect_err("non-unigram model must fail");
        assert!(error.contains("model_type"), "{error}");

        let mut bad_vocab_size = spec.clone();
        bad_vocab_size.vocab_size = Some(99);
        let error =
            parse(&SYNTHETIC_PIECES, &bad_vocab_size).expect_err("vocab_size mismatch must fail");
        assert!(error.contains("vocab_size"), "{error}");

        let mut bad_unk_surface = spec;
        bad_unk_surface.unk_surface = Some("?".as_bytes().to_vec());
        let error = parse(&SYNTHETIC_PIECES, &bad_unk_surface)
            .expect_err("non-default unk_surface must fail");
        assert!(error.contains("unk_surface"), "{error}");
    }

    #[test]
    fn rejects_invalid_runtime_tokenizer_metadata() {
        let (model, _tokenizer) = synthetic_tokenizer();
        let base = metadata_for_test(&omnilingual_llm_tokenizer_runtime_metadata(&model));

        let wrong_model = GgufMetadata::from_values_for_test(
            base.values()
                .iter()
                .map(|(key, value)| {
                    let value = if key == TOKENIZER_GGML_MODEL_KEY {
                        GgufMetadataValue::String("gpt2".to_string())
                    } else {
                        value.clone()
                    };
                    (key.clone(), value)
                })
                .collect(),
        );
        let error = match OmnilingualLlmTokenizer::from_metadata(&wrong_model) {
            Ok(_) => panic!("wrong tokenizer.ggml.model must fail"),
            Err(error) => error,
        };
        assert!(error.contains("not supported"), "{error}");

        let without_key = |key: &str| {
            GgufMetadata::from_values_for_test(
                base.values()
                    .iter()
                    .filter(|(candidate, _)| candidate.as_str() != key)
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
            )
        };
        assert!(
            OmnilingualLlmTokenizer::from_metadata(&without_key(TOKENIZER_GGML_MODEL_KEY)).is_err()
        );

        let mut empty_tokens = base.values().clone();
        empty_tokens.insert(
            TOKENIZER_GGML_TOKENS_KEY.to_string(),
            GgufMetadataValue::StringArray(Vec::new()),
        );
        let error = match OmnilingualLlmTokenizer::from_metadata(
            &GgufMetadata::from_values_for_test(empty_tokens),
        ) {
            Ok(_) => panic!("empty tokenizer vocab must fail"),
            Err(error) => error,
        };
        assert!(error.contains("empty"), "{error}");

        let mut empty_piece = base.values().clone();
        empty_piece.insert(
            TOKENIZER_GGML_TOKENS_KEY.to_string(),
            GgufMetadataValue::StringArray(vec!["<s>".to_string(), String::new()]),
        );
        let error = match OmnilingualLlmTokenizer::from_metadata(
            &GgufMetadata::from_values_for_test(empty_piece),
        ) {
            Ok(_) => panic!("empty tokenizer piece must fail"),
            Err(error) => error,
        };
        assert!(error.contains("empty"), "{error}");

        let mut out_of_range = base.values().clone();
        out_of_range.insert(
            OMNILINGUAL_LLM_BOS_TOKEN_ID_KEY.to_string(),
            GgufMetadataValue::U32(10),
        );
        let error = match OmnilingualLlmTokenizer::from_metadata(
            &GgufMetadata::from_values_for_test(out_of_range),
        ) {
            Ok(_) => panic!("out-of-range special id must fail"),
            Err(error) => error,
        };
        assert!(error.contains("out of range"), "{error}");

        let mut duplicate = base.values().clone();
        duplicate.insert(
            OMNILINGUAL_LLM_EOS_TOKEN_ID_KEY.to_string(),
            GgufMetadataValue::U32(0),
        );
        let error = match OmnilingualLlmTokenizer::from_metadata(
            &GgufMetadata::from_values_for_test(duplicate),
        ) {
            Ok(_) => panic!("duplicate special id must fail"),
            Err(error) => error,
        };
        assert!(error.contains("duplicates"), "{error}");
    }

    /// Real written-v2 model check. Opt-in: set
    /// `OMNILINGUAL_LLM_TOKENIZER_MODEL` to the local
    /// `omniASR_tokenizer_written_v2.model` file. The expected hash, piece
    /// count and decode outputs were verified against both the upstream
    /// `sentencepiece` package and fairseq2 `RawSentencePieceTokenizer`
    /// (`skip_special_tokens=True`).
    #[test]
    #[ignore = "requires the local omniASR_tokenizer_written_v2.model file"]
    fn real_written_v2_tokenizer_matches_verified_reference() {
        use sha2::{Digest, Sha256};

        let path = std::env::var_os("OMNILINGUAL_LLM_TOKENIZER_MODEL").expect(
            "set OMNILINGUAL_LLM_TOKENIZER_MODEL to the omniASR_tokenizer_written_v2.model file",
        );
        let path = PathBuf::from(path);
        let bytes = std::fs::read(&path).expect("read real tokenizer model");
        assert_eq!(bytes.len(), 91481);
        let hash: String = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            hash,
            "8aa11a1092142ef472537476ef6e76541123e2f0d789b79f3ebd119008240b1e"
        );

        let model = read_omnilingual_llm_tokenizer_model(&path).expect("real model imports");
        assert_eq!(model.tokens.len(), 10288);
        assert_eq!(
            model.special_token_ids,
            OmnilingualLlmSpecialTokenIds {
                bos_token_id: 0,
                eos_token_id: 2,
                pad_token_id: 1,
                unk_token_id: 3,
            }
        );
        assert_eq!(model.tokens[..5], ["<s>", "<pad>", "</s>", "<unk>", " "]);
        assert_eq!(model.tokens[8345], "h");
        assert_eq!(model.tokens[2802], "e");
        assert_eq!(model.tokens[10287], "助");
        for (id, token) in model.tokens.iter().enumerate().skip(4) {
            assert_eq!(
                token.chars().count(),
                1,
                "piece {id} ({token:?}) must be a single character"
            );
        }

        let metadata = metadata_for_test(&omnilingual_llm_tokenizer_runtime_metadata(&model));
        assert_eq!(
            metadata.get_string(TOKENIZER_GGML_MODEL_KEY),
            Some(TOKENIZER_GGML_MODEL_VALUE_UNIGRAM)
        );
        let tokenizer =
            OmnilingualLlmTokenizer::from_metadata(&metadata).expect("real metadata loads");
        for (ids, expected) in [
            (&[8345u32, 2802][..], "he"),
            (&[4, 8345], " h"),
            (&[8345, 4], "h "),
            (&[4, 4, 8345], "  h"),
            (&[0, 4, 8345, 2], " h"),
            (&[3, 8345], " \u{2047} h"),
            (&[8345, 3, 8345], "h \u{2047} h"),
            (&[3], " \u{2047} "),
            (&[0], ""),
            (&[1], ""),
            (&[2], ""),
            (&[0, 4, 8345, 2, 3], " h \u{2047} "),
        ] {
            assert_eq!(tokenizer.decode(ids).unwrap(), expected, "ids {ids:?}");
        }
        let error = tokenizer
            .decode(&[10288])
            .expect_err("pid 10288 is the LID marker, not a vocab piece");
        assert!(error.contains("out of range"), "{error}");
        assert!(error.contains("10288"), "{error}");
    }
}
