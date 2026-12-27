//! GigaAM-v4 checkpoint names only; this is not a pack or quantization contract.
//!
//! Each line in the accompanying fixture has a permanent zero-based ID. Never
//! reorder or remove lines: the ID is the compact name shared by writer and
//! reader. Unknown checkpoints require an explicit review and fixture update.

use std::fmt::{self, Write};

const NAMES: &str = include_str!("tensor_names_v4.txt");
const MAX_NAME_BYTES: usize = 63;

/// All pinned checkpoint names fit; owner/graph construction uses this stack
/// buffer to avoid temporary, unadmitted heap strings.
pub(super) struct TensorName {
    bytes: [u8; 256],
    len: usize,
}
impl fmt::Write for TensorName {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let end = self.len.checked_add(text.len()).ok_or(fmt::Error)?;
        if end > self.bytes.len() {
            return Err(fmt::Error);
        }
        self.bytes[self.len..end].copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}
impl TensorName {
    pub(super) fn new(args: fmt::Arguments<'_>) -> Result<Self, String> {
        let mut name = Self {
            bytes: [0; 256],
            len: 0,
        };
        name.write_fmt(args)
            .map_err(|_| "GigaAM tensor name exceeds bound")?;
        Ok(name)
    }
    pub(super) fn as_str(&self) -> Result<&str, String> {
        std::str::from_utf8(&self.bytes[..self.len])
            .map_err(|_| "invalid GigaAM tensor name".into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorGroup {
    Preprocessor,
    Encoder,
    CtcHead,
    RnntEmbedding,
    RnntLstm,
    RnntJoint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorNameError {
    Unknown,
    InvalidCompact,
    Duplicate,
}

/// Classifies identity only; no dtype, shape, layout or quantization is implied.
pub(crate) fn classify_source_name(name: &str) -> Result<TensorGroup, TensorNameError> {
    source_id(name)?;
    if name.starts_with("model.preprocessor.") {
        Ok(TensorGroup::Preprocessor)
    } else if name.starts_with("model.encoder.") {
        Ok(TensorGroup::Encoder)
    } else if name.contains(".decoder_layers.") {
        Ok(TensorGroup::CtcHead)
    } else if name.contains(".decoder.embed.") {
        Ok(TensorGroup::RnntEmbedding)
    } else if name.contains(".decoder.lstm.") {
        Ok(TensorGroup::RnntLstm)
    } else if name.contains(".joint.") {
        Ok(TensorGroup::RnntJoint)
    } else {
        Err(TensorNameError::Unknown)
    }
}

fn source_id(name: &str) -> Result<usize, TensorNameError> {
    let mut matches = NAMES.lines().enumerate().filter(|(_, n)| *n == name);
    let id = matches.next().ok_or(TensorNameError::Unknown)?.0;
    if matches.next().is_some() {
        return Err(TensorNameError::Duplicate);
    }
    Ok(id)
}

pub(crate) fn compact_name(name: &str) -> Result<String, TensorNameError> {
    let compact = format!("g4.{}", source_id(name)?);
    if compact.len() > MAX_NAME_BYTES {
        return Err(TensorNameError::InvalidCompact);
    }
    Ok(compact)
}

pub(super) fn compact_stack_name(name: &str) -> Result<TensorName, TensorNameError> {
    let id = source_id(name)?;
    let compact =
        TensorName::new(format_args!("g4.{id}")).map_err(|_| TensorNameError::InvalidCompact)?;
    if compact.len > MAX_NAME_BYTES {
        return Err(TensorNameError::InvalidCompact);
    }
    Ok(compact)
}

pub(crate) fn expand_name(compact: &str) -> Result<&'static str, TensorNameError> {
    if compact.len() > MAX_NAME_BYTES {
        return Err(TensorNameError::InvalidCompact);
    }
    let number = compact
        .strip_prefix("g4.")
        .ok_or(TensorNameError::InvalidCompact)?;
    if number.is_empty()
        || !number.bytes().all(|b| b.is_ascii_digit())
        || (number.len() > 1 && number.starts_with('0'))
    {
        return Err(TensorNameError::InvalidCompact);
    }
    let id: usize = number
        .parse()
        .map_err(|_| TensorNameError::InvalidCompact)?;
    let name = NAMES
        .lines()
        .nth(id)
        .ok_or(TensorNameError::InvalidCompact)?;
    // Reject duplicate fixture entries without allocating a temporary name.
    if source_id(name)? != id {
        return Err(TensorNameError::InvalidCompact);
    }
    Ok(name)
}

/// Check a whole source header, including duplicate names, before any write.
#[cfg(test)]
pub(crate) fn compact_header_names<'a>(
    names: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<String>, TensorNameError> {
    let mut seen = std::collections::BTreeSet::new();
    let mut output = Vec::new();
    for name in names {
        let compact = compact_name(name)?;
        if !seen.insert(compact.clone()) {
            return Err(TensorNameError::Duplicate);
        }
        output.push(compact);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_tensor_name_preserves_bytes_and_rejects_overflow() {
        let name = TensorName::new(format_args!(
            "model.encoder.encoder.encoders.{}.layers.{}.norm.weight",
            2, 3
        ))
        .unwrap();
        assert_eq!(
            name.as_str().unwrap(),
            "model.encoder.encoder.encoders.2.layers.3.norm.weight"
        );
        assert!(TensorName::new(format_args!("{}", "x".repeat(257))).is_err());
        assert!(NAMES.lines().all(|name| name.len() <= 256));
    }

    #[test]
    fn fixture_is_unique_round_trips_and_is_classified() {
        let names: Vec<_> = NAMES.lines().collect();
        assert_eq!(names.len(), 377);
        let compact = compact_header_names(names.iter().copied()).unwrap();
        for (name, encoded) in names.iter().zip(compact) {
            assert!(encoded.len() <= 63);
            assert_eq!(expand_name(&encoded), Ok(*name));
            assert_eq!(compact_stack_name(name).unwrap().as_str().unwrap(), encoded);
            assert!(classify_source_name(name).is_ok());
        }
    }

    #[test]
    fn malformed_and_collision_candidates_fail_closed() {
        let first = NAMES.lines().next().unwrap();
        assert_eq!(
            compact_header_names([first, first]),
            Err(TensorNameError::Duplicate)
        );
        for invalid in [
            "", "g4", "g4.", "g4.00", "g4.+0", "g4.-1", "g4.377", "g4.0\0", "g4.０",
        ] {
            assert!(expand_name(invalid).is_err(), "{invalid:?}");
        }
        for invalid in [
            "",
            "model.encoder.unknown",
            "g4.0",
            "model.heads.e2e.decoder.embed.weight\0",
        ] {
            assert!(compact_name(invalid).is_err(), "{invalid:?}");
            assert!(classify_source_name(invalid).is_err());
        }
    }

    #[test]
    fn known_groups_are_distinct() {
        for (name, group) in [
            (
                "model.preprocessor.featurizer.0.mel_scale.fb",
                TensorGroup::Preprocessor,
            ),
            ("model.encoder.encoder.out_norm.scale", TensorGroup::Encoder),
            (
                "model.heads.e2e.decoder_layers.0.weight",
                TensorGroup::CtcHead,
            ),
            (
                "model.heads.raw.decoder.embed.weight",
                TensorGroup::RnntEmbedding,
            ),
            (
                "model.heads.raw.decoder.lstm.weight_ih_l0",
                TensorGroup::RnntLstm,
            ),
            ("model.heads.raw.joint.pred.weight", TensorGroup::RnntJoint),
        ] {
            assert_eq!(classify_source_name(name), Ok(group));
        }
    }
}
