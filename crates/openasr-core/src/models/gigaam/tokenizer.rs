//! Text decoding for the two official GigaAM v4 heads, after blank removal.
//!
//! These fingerprints identify the exact inspected vocabularies and tokenizer
//! models; they do not authenticate an asset or replace pack verification.
//! Other SentencePiece models, including byte-fallback and additional special
//! piece types, must not be interpreted using these models' semantics.

use super::decode::DualHeads;
use super::package_import::{META_MODEL_ID, SourceVocabulary};
use super::runtime_contract::validate_candidate_text_metadata;
use crate::ggml_runtime::GgufMetadata;
use crate::models::pack_verifier::VerifiedPack;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryCapacity, SystemMemoryOwner,
};
use sha2::{Digest, Sha256};

fn digest_matches(bytes: &[u8], expected: &str) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|&b| [HEX[(b >> 4) as usize], HEX[(b & 15) as usize]])
        .eq(expected.bytes())
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum GigaamHead {
    Raw,
    E2e,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum TokenizerError {
    InvalidVocabulary,
    InvalidTokenId(u32),
}

pub(crate) struct CtcTokenizer {
    vocabulary: Vec<String>,
}

impl CtcTokenizer {
    pub(crate) fn new(head: GigaamHead, vocabulary: Vec<String>) -> Result<Self, TokenizerError> {
        let (count, expected) = match head {
            GigaamHead::Raw => (
                60,
                "17277e2dc682985ea4d24caccad9171a086d0e218a713dce859cdb5b0b49173e",
            ),
            GigaamHead::E2e => (
                145,
                "1279a1a434c4375c2f0c0e7feaeb4e8d62576b68251dc141791504f7a1fea4b5",
            ),
        };
        let mut digest = Sha256::new();
        for piece in &vocabulary {
            digest.update((piece.len() as u64).to_le_bytes());
            digest.update(piece.as_bytes());
        }
        if vocabulary.len() != count || !digest_matches(&digest.finalize(), expected) {
            return Err(TokenizerError::InvalidVocabulary);
        }
        Ok(Self { vocabulary })
    }

    #[cfg(test)]
    pub(crate) fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        TextCursor::default()
            .advance(self, ids.iter().copied())
            .map(|(_, text)| text)
    }
}

pub(crate) struct RnntTokenizer {
    vocabulary: Vec<String>,
    unknown_surface: &'static str,
}

impl RnntTokenizer {
    /// Accept only the exact official model for the selected head. This also
    /// pins the normalizer, unknown surface and all SentencePiece types, not
    /// merely their printable spellings.
    pub(crate) fn new(head: GigaamHead, model: &[u8]) -> Result<Self, TokenizerError> {
        let (size, expected, unknown_surface) = match head {
            GigaamHead::Raw => (
                15374,
                "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
                " ",
            ),
            GigaamHead::E2e => (
                14686,
                "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
                " ⁇ ",
            ),
        };
        if model.len() != size || !digest_matches(&Sha256::digest(model), expected) {
            return Err(TokenizerError::InvalidVocabulary);
        }
        let mut vocabulary = Vec::with_capacity(1024);
        let mut remaining = model;
        while let Some(field) = next_field(&mut remaining)? {
            if let Field::Bytes(1, mut piece) = field {
                let mut text = None;
                let mut kind = None;
                while let Some(field) = next_field(&mut piece)? {
                    match field {
                        Field::Bytes(1, bytes) if text.is_none() => {
                            text = Some(
                                std::str::from_utf8(bytes)
                                    .map_err(|_| TokenizerError::InvalidVocabulary)?
                                    .to_owned(),
                            );
                        }
                        Field::Varint(3, value) if kind.is_none() => kind = Some(value),
                        Field::Bytes(1, _) | Field::Varint(3, _) => {
                            return Err(TokenizerError::InvalidVocabulary);
                        }
                        _ => {}
                    }
                }
                let text = text.ok_or(TokenizerError::InvalidVocabulary)?;
                let expected_kind = if vocabulary.is_empty() { 2 } else { 1 };
                if kind.unwrap_or(1) != expected_kind || text.is_empty() {
                    return Err(TokenizerError::InvalidVocabulary);
                }
                vocabulary.push(text);
            }
        }
        if vocabulary.len() != 1024 || vocabulary[0] != "<unk>" {
            return Err(TokenizerError::InvalidVocabulary);
        }
        Ok(Self {
            vocabulary,
            unknown_surface,
        })
    }

    #[cfg(test)]
    pub(crate) fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        TextCursor::default()
            .advance(self, ids.iter().copied())
            .map(|(_, text)| text)
    }
}

enum Loaded {
    Ctc(CtcTokenizer),
    Rnnt(RnntTokenizer),
}

pub(super) struct Tokenizer(SystemMemoryOwner<Loaded>);

impl Tokenizer {
    fn inner(&self) -> &dyn HeadTokenizer {
        match &*self.0 {
            Loaded::Ctc(t) => t,
            Loaded::Rnnt(t) => t,
        }
    }
}

impl HeadTokenizer for Tokenizer {
    fn piece(&self, id: u32) -> Result<&str, TokenizerError> {
        self.inner().piece(id)
    }
    fn append(&self, id: u32, started: bool, text: &mut String) -> Result<(), TokenizerError> {
        self.inner().append(id, started, text)
    }
}

fn vocabulary_bytes(words: &Vec<String>) -> Result<u64, String> {
    let mut bytes = SystemMemoryCapacity::default();
    bytes.add_vec(words, "GigaAM vocabulary")?;
    for word in words {
        bytes.add_string(word, "GigaAM piece")?;
    }
    Ok(bytes.finish())
}

// runtime_contract bounds CTC pieces to 128 bytes and checks both model
// lengths before copying. Protobuf fields and SHA rendering are stack-only.
const CTC_ASSETS: usize = (60 + 145) * (size_of::<String>() + 128);
const RNNT_ASSETS: usize = 2 * (15374 + 14686); // collected byte Vecs may grow geometrically
const RNNT_HEAD: usize = 1024 * size_of::<String>() + 15374;

fn load_head(head: GigaamHead, vocabulary: &SourceVocabulary) -> Result<Tokenizer, String> {
    let bound = match vocabulary {
        SourceVocabulary::Ctc(words) => vocabulary_bytes(words)?,
        SourceVocabulary::Rnnt(_) => RNNT_HEAD as u64,
    };
    let quote = SystemMemoryAllocationQuote::new("gigaam.tokenizer.head", bound, bound)
        .map_err(|e| e.to_string())?;
    SystemMemoryOwner::try_allocate(quote, || {
        let loaded = match vocabulary {
            // The strict metadata parser has already fingerprinted this copy.
            SourceVocabulary::Ctc(words) => Loaded::Ctc(CtcTokenizer {
                vocabulary: words.clone(),
            }),
            SourceVocabulary::Rnnt(model) => {
                Loaded::Rnnt(RnntTokenizer::new(head, model).map_err(|_| "invalid RNNT tokenizer")?)
            }
        };
        let bytes = vocabulary_bytes(match &loaded {
            Loaded::Ctc(t) => &t.vocabulary,
            Loaded::Rnnt(t) => &t.vocabulary,
        })?;
        Ok(SystemMemoryAllocationOutcome::new(loaded, bytes, bytes))
    })
    .map(Tokenizer)
    .map_err(|e| e.to_string())
}

pub(super) fn load_tokenizers(pack: &VerifiedPack) -> Result<DualHeads<Tokenizer>, String> {
    load_metadata(pack.preflight().metadata())
}

fn load_metadata(metadata: &GgufMetadata) -> Result<DualHeads<Tokenizer>, String> {
    // Keep both source assets charged until both independent owners exist.
    // Validation additionally builds and discards one tokenizer at a time.
    let retained = CTC_ASSETS.max(RNNT_ASSETS);
    let scratch = CTC_ASSETS.max(RNNT_HEAD);
    let id = metadata.get_string(META_MODEL_ID).map_or(0, str::len);
    let peak = id
        .checked_mul(4)
        .and_then(|n| n.checked_add(retained + scratch))
        .ok_or("GigaAM tokenizer quote overflow")? as u64;
    let quote = SystemMemoryAllocationQuote::new("gigaam.tokenizer.assets", peak, retained as u64)
        .map_err(|e| e.to_string())?;
    let assets = SystemMemoryOwner::try_allocate_transaction(quote, || {
        let (_, assets) = validate_candidate_text_metadata(metadata)?;
        let mut bytes = SystemMemoryCapacity::default();
        for asset in [&assets.raw, &assets.e2e] {
            match &asset.vocabulary {
                SourceVocabulary::Ctc(words) => {
                    bytes.add(vocabulary_bytes(words)?, "GigaAM CTC assets")?
                }
                SourceVocabulary::Rnnt(model) => bytes.add_vec(model, "GigaAM RNNT assets")?,
            }
        }
        let actual = bytes.finish();
        Ok::<_, String>(SystemMemoryAllocationOutcome::new(
            assets,
            peak.max(actual),
            actual,
        ))
    })
    .map_err(|e| match e {
        SystemMemoryAllocationTransactionError::Allocation(reason) => reason,
        SystemMemoryAllocationTransactionError::Capacity(error) => error.to_string(),
    })?;
    Ok(DualHeads {
        raw: load_head(GigaamHead::Raw, &assets.raw.vocabulary)?,
        e2e: load_head(GigaamHead::E2e, &assets.e2e.vocabulary)?,
    })
}

pub(super) trait HeadTokenizer {
    fn piece(&self, id: u32) -> Result<&str, TokenizerError>;
    fn append(&self, id: u32, started: bool, text: &mut String) -> Result<(), TokenizerError>;
}

impl<T: HeadTokenizer> HeadTokenizer for &T {
    fn piece(&self, id: u32) -> Result<&str, TokenizerError> {
        T::piece(*self, id)
    }

    fn append(&self, id: u32, started: bool, text: &mut String) -> Result<(), TokenizerError> {
        T::append(*self, id, started, text)
    }
}

impl HeadTokenizer for CtcTokenizer {
    fn piece(&self, id: u32) -> Result<&str, TokenizerError> {
        self.vocabulary
            .get(id as usize)
            .map(String::as_str)
            .ok_or(TokenizerError::InvalidTokenId(id))
    }

    fn append(&self, id: u32, _: bool, text: &mut String) -> Result<(), TokenizerError> {
        text.push_str(self.piece(id)?);
        Ok(())
    }
}

impl HeadTokenizer for RnntTokenizer {
    fn piece(&self, id: u32) -> Result<&str, TokenizerError> {
        self.vocabulary
            .get(id as usize)
            .map(String::as_str)
            .ok_or(TokenizerError::InvalidTokenId(id))
    }

    fn append(&self, id: u32, started: bool, text: &mut String) -> Result<(), TokenizerError> {
        let piece = self.piece(id)?;
        if id == 0 {
            text.push_str(self.unknown_surface);
        } else {
            // Only the very first nonempty surface loses the dummy prefix,
            // irrespective of packet boundaries and leading standalone markers.
            let piece = if started {
                piece
            } else {
                piece.strip_prefix('▁').unwrap_or(piece)
            };
            text.extend(piece.chars().map(|ch| if ch == '▁' { ' ' } else { ch }));
        }
        Ok(())
    }
}

/// A cursor belongs to one output head. Return rather than commit the next
/// cursor so failure on the other head cannot publish half a packet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TextCursor {
    started: bool,
}

impl TextCursor {
    #[cfg(test)]
    pub(super) fn advance(
        self,
        tokenizer: &impl HeadTokenizer,
        ids: impl IntoIterator<Item = u32>,
    ) -> Result<(Self, String), TokenizerError> {
        let mut text = String::new();
        let next = self.advance_into(tokenizer, ids, &mut text)?;
        Ok((next, text))
    }

    pub(super) fn advance_into(
        self,
        tokenizer: &impl HeadTokenizer,
        ids: impl IntoIterator<Item = u32>,
        text: &mut String,
    ) -> Result<Self, TokenizerError> {
        for id in ids {
            tokenizer.append(id, self.started || !text.is_empty(), text)?;
        }
        Ok(Self {
            started: self.started || !text.is_empty(),
        })
    }
}

// Only parsed after the full model fingerprint has matched. Still use checked
// offsets and varints so malformed input never panics if this seam changes.
enum Field<'a> {
    Varint(u64, u64),
    Bytes(u64, &'a [u8]),
    Other,
}

fn next_field<'a>(input: &mut &'a [u8]) -> Result<Option<Field<'a>>, TokenizerError> {
    fn varint(input: &mut &[u8]) -> Result<u64, TokenizerError> {
        let mut value = 0u64;
        for shift in (0..70).step_by(7) {
            let (&byte, rest) = input
                .split_first()
                .ok_or(TokenizerError::InvalidVocabulary)?;
            *input = rest;
            if shift == 63 && byte > 1 {
                return Err(TokenizerError::InvalidVocabulary);
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(TokenizerError::InvalidVocabulary)
    }
    fn take<'a>(input: &mut &'a [u8], count: usize) -> Result<&'a [u8], TokenizerError> {
        if count > input.len() {
            return Err(TokenizerError::InvalidVocabulary);
        }
        let (value, rest) = input.split_at(count);
        *input = rest;
        Ok(value)
    }
    if input.is_empty() {
        return Ok(None);
    }
    let key = varint(input)?;
    if key >> 3 == 0 {
        return Err(TokenizerError::InvalidVocabulary);
    }
    Ok(Some(match key & 7 {
        0 => Field::Varint(key >> 3, varint(input)?),
        1 => {
            take(input, 8)?;
            Field::Other
        }
        2 => {
            let length =
                usize::try_from(varint(input)?).map_err(|_| TokenizerError::InvalidVocabulary)?;
            Field::Bytes(key >> 3, take(input, length)?)
        }
        5 => {
            take(input, 4)?;
            Field::Other
        }
        _ => return Err(TokenizerError::InvalidVocabulary),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::package_import::{self as import, SourceVariant};
    use crate::ggml_runtime::GgufMetadataValue as Value;

    fn metadata(variant: SourceVariant, raw: Value, e2e: Value) -> GgufMetadata {
        let (name, raw_blank, e2e_blank) = match variant {
            SourceVariant::Ctc => ("ctc", 60, 145),
            SourceVariant::Rnnt => ("rnnt", 1024, 1024),
        };
        GgufMetadata::from_values_for_test(
            [
                (import::META_STORAGE.into(), Value::String("fp16".into())),
                (import::META_VARIANT.into(), Value::String(name.into())),
                (import::META_RAW_CLASSES.into(), Value::U32(raw_blank + 1)),
                (import::META_RAW_BLANK.into(), Value::U32(raw_blank)),
                (import::META_RAW_TOKENS.into(), raw),
                (import::META_E2E_CLASSES.into(), Value::U32(e2e_blank + 1)),
                (import::META_E2E_BLANK.into(), Value::U32(e2e_blank)),
                (import::META_E2E_TOKENS.into(), e2e),
            ]
            .into(),
        )
    }

    #[test]
    fn loader_rejects_right_sized_but_unpinned_assets() {
        let ctc = metadata(
            SourceVariant::Ctc,
            Value::StringArray(vec!["a".into(); 60]),
            Value::StringArray(vec!["b".into(); 145]),
        );
        let rnnt = metadata(
            SourceVariant::Rnnt,
            Value::U32Array(vec![0; 15374]),
            Value::U32Array(vec![0; 14686]),
        );
        assert_eq!(load_metadata(&ctc).err().unwrap(), "invalid CTC vocabulary");
        assert_eq!(
            load_metadata(&rnnt).err().unwrap(),
            "invalid RNNT tokenizer"
        );
    }

    use crate::device::execution_memory::{
        DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
    };
    use crate::device::execution_policy::DefaultExecutionPolicyResolver;
    use crate::models::native_execution_services::{
        NativeExecutionServices, install_native_execution_services,
    };
    use std::sync::Arc;
    fn broker_root(
        minimum_headroom_bytes: u64,
    ) -> (Arc<DeviceMemoryBrokerSet>, NativeExecutionServices) {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10000,
            minimum_headroom_bytes,
        }));
        let root = NativeExecutionServices::new_with_broker(
            Arc::new(DefaultExecutionPolicyResolver),
            broker.clone(),
        )
        .unwrap();
        (broker, root)
    }

    #[test]
    fn broker_refuses_staging_before_metadata_validation() {
        let (broker, root) = broker_root(u64::MAX);
        let _guard = install_native_execution_services(&root);
        let error = load_metadata(&GgufMetadata::default()).err().unwrap();
        assert_ne!(error, "missing GigaAM storage");
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }

    #[test]
    #[ignore = "requires verified official checkpoints in GIGAAM_CTC and GIGAAM_RNNT"]
    fn official_tokenizers_keep_separate_heads_and_reject_swaps() {
        let (broker, root) = broker_root(0);
        let _guard = install_native_execution_services(&root);
        let used = || broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes;
        for (key, variant) in [
            ("GIGAAM_CTC", SourceVariant::Ctc),
            ("GIGAAM_RNNT", SourceVariant::Rnnt),
        ] {
            let path = std::path::PathBuf::from(std::env::var_os(key).unwrap());
            let assets = import::load_source_text_assets(path.parent().unwrap(), variant).unwrap();
            let value = |v| match v {
                SourceVocabulary::Ctc(words) => Value::StringArray(words),
                SourceVocabulary::Rnnt(model) => {
                    Value::U32Array(model.into_iter().map(u32::from).collect())
                }
            };
            let raw = value(assets.raw.vocabulary);
            let e2e = value(assets.e2e.vocabulary);
            let heads = load_metadata(&metadata(variant, raw.clone(), e2e.clone())).unwrap();
            for (head, blank) in [
                (&heads.raw, assets.raw.blank),
                (&heads.e2e, assets.e2e.blank),
            ] {
                assert!(head.piece(blank - 1).is_ok());
                assert!(head.piece(blank).is_err());
            }
            if variant == SourceVariant::Rnnt {
                let mut text = String::new();
                heads.raw.append(0, false, &mut text).unwrap();
                assert_eq!(text, " ");
                text.clear();
                heads.e2e.append(0, false, &mut text).unwrap();
                assert_eq!(text, " ⁇ ");
            }
            let both = used();
            assert!(both > 0);
            assert!(load_metadata(&metadata(variant, e2e, raw)).is_err());
            assert_eq!(used(), both);
            drop(heads.raw);
            assert!(used() > 0 && used() < both);
            drop(heads.e2e);
            assert_eq!(used(), 0);
        }
    }

    #[test]
    fn ctc_preserves_spaces_and_rejects_invalid_ids() {
        let tokenizer = CtcTokenizer {
            vocabulary: vec![" ".into(), "а".into()],
        };
        assert_eq!(tokenizer.decode(&[0, 1, 0, 0]).unwrap(), " а  ");
        assert_eq!(
            tokenizer.decode(&[2]),
            Err(TokenizerError::InvalidTokenId(2))
        );
        assert!(CtcTokenizer::new(GigaamHead::Raw, vec![" ".into()]).is_err());
    }

    #[test]
    fn rnnt_unknown_and_leading_markers_follow_sentencepiece() {
        let tokenizer = RnntTokenizer {
            vocabulary: vec!["<unk>".into(), "▁a".into(), "▁".into()],
            unknown_surface: " ⁇ ",
        };
        for (ids, expected) in [
            (&[][..], ""),
            (&[2, 2, 1], "a"),
            (&[1, 2, 2], "a  "),
            (&[2, 0, 2, 1], " ⁇   a"),
        ] {
            assert_eq!(tokenizer.decode(ids).unwrap(), expected);
            for split in 0..=ids.len() {
                let (cursor, first) = TextCursor::default()
                    .advance(&tokenizer, ids[..split].iter().copied())
                    .unwrap();
                let (_, last) = cursor
                    .advance(&tokenizer, ids[split..].iter().copied())
                    .unwrap();
                assert_eq!(first + &last, expected);
            }
        }
        assert_eq!(
            tokenizer.decode(&[3]),
            Err(TokenizerError::InvalidTokenId(3))
        );
        assert!(RnntTokenizer::new(GigaamHead::Raw, b"invalid").is_err());
    }

    #[test]
    fn rnnt_word_surfaces_use_pieces_not_decoded_unknowns() {
        use super::super::{
            decode::{DualHeads, RnntHead},
            output::Clock,
            publication::Published,
        };
        let tokenizer = RnntTokenizer {
            vocabulary: vec!["<unk>".into(), "▁a".into(), "▁".into()],
            unknown_surface: " ⁇ ",
        };
        let mut head = RnntHead::new(3, &tokenizer);
        for id in [2, 3, 0, 1, 3] {
            let mut logits = [0.; 4];
            logits[id] = 1.;
            head.prediction = Some(((), ()));
            head.select(&logits).unwrap();
        }
        let mut cursor = DualHeads {
            raw: Published::default(),
            e2e: Published::default(),
        };
        let output = cursor
            .project(
                DualHeads {
                    raw: head.emissions(),
                    e2e: head.emissions(),
                },
                Clock::Offline { samples: 960 },
                true,
                true,
            )
            .unwrap();
        assert_eq!(output.raw.text.as_str(), " ⁇  a");
        let words = &output.raw.words;
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "<unk>");
        assert_eq!((words[0].start, words[0].end), (0., 0.06));
        assert_eq!((words[1].start, words[1].end), (0.03, 0.06));
    }

    #[test]
    fn protobuf_rejects_truncated_and_overflowing_input() {
        for mut input in [
            &[0x80][..],
            &[0x0a, 0x02, 0x01],
            &[
                0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02,
            ],
            &[0x0b],
        ] {
            assert!(next_field(&mut input).is_err());
        }
    }
}
