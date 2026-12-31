//! OmniASR LLM written-v2 language table import and runtime lookup.
//!
//! The upstream language lookup parquet has `1,693` rows with columns `lang`
//! and `index` (`0..1692`, contiguous and unique). Upstream maps a lowercase
//! language code to `index + 1` and allocates `1,694` language embedding rows;
//! row `0` is the fallback for a missing, unknown, or dropped language.
//!
//! Parquet/Arrow stays in the Python tooling step
//! (`tooling/omnilingual-llm/extract_omnilingual_llm_language_table.py`),
//! which writes a JSON array of codes in index order. The importer validates
//! that list, stores it as one family metadata string array, and the runtime
//! loader builds the case-insensitive code to embedding-row map from that
//! metadata.

use std::collections::BTreeMap;
use std::path::Path;

use crate::ggml_runtime::{GgufMetadata, GgufWriteValue};
use crate::models::language::normalize_language;
use crate::models::local_source_import::{LocalSourceImportError, validate_error};
use crate::models::oasr_metadata::{OasrMetadataBuilder, required_metadata_string_array};

pub(crate) const OMNILINGUAL_LLM_LANGUAGE_CODES_KEY: &str = "omnilingual_llm.language_codes";

const OMNILINGUAL_LLM_LANGUAGE_TABLE_FAMILY: &str = "omnilingual-llm";

/// Embedding row used when the request has no language, a blank language, or
/// a code that is not in the imported table.
pub(crate) const OMNILINGUAL_LLM_LANGUAGE_FALLBACK_ROW: u32 = 0;

/// Read the JSON array emitted by the tooling step and validate it.
pub(crate) fn read_omnilingual_llm_language_codes(
    path: &Path,
) -> Result<Vec<String>, LocalSourceImportError> {
    let bytes = std::fs::read(path).map_err(|error| {
        validate_error(format!(
            "omnilingual-llm language table cannot read '{}': {error}",
            path.display()
        ))
    })?;
    let codes: Vec<String> = serde_json::from_slice(&bytes).map_err(|error| {
        validate_error(format!(
            "omnilingual-llm language table '{}' is not a JSON string array: {error}",
            path.display()
        ))
    })?;
    validate_omnilingual_llm_language_codes(&codes).map_err(validate_error)?;
    Ok(codes)
}

/// Validate a language-code list in index order: non-empty, trimmed,
/// non-empty strings, and unique after case folding (the runtime lookup is
/// case-insensitive, so case variants would make row assignment ambiguous).
pub(crate) fn validate_omnilingual_llm_language_codes(codes: &[String]) -> Result<(), String> {
    if codes.is_empty() {
        return Err("omnilingual-llm language table is empty".to_string());
    }
    let mut seen: BTreeMap<String, (usize, &str)> = BTreeMap::new();
    for (index, code) in codes.iter().enumerate() {
        if code.is_empty() {
            return Err(format!(
                "omnilingual-llm language table code at position {index} is empty"
            ));
        }
        if code.trim() != code {
            return Err(format!(
                "omnilingual-llm language table code {code:?} at position {index} has surrounding whitespace"
            ));
        }
        let normalized = normalize_language(code);
        if let Some((first_index, first_code)) = seen.get(&normalized) {
            return Err(format!(
                "omnilingual-llm language table code {code:?} at position {index} duplicates {first_code:?} at position {first_index}"
            ));
        }
        seen.insert(normalized, (index, code));
    }
    Ok(())
}

/// Family-owned GGUF metadata for the imported language table.
pub(crate) fn omnilingual_llm_language_table_runtime_metadata(
    codes: &[String],
) -> Result<BTreeMap<String, GgufWriteValue>, LocalSourceImportError> {
    validate_omnilingual_llm_language_codes(codes).map_err(validate_error)?;
    Ok(OasrMetadataBuilder::new()
        .string_array(OMNILINGUAL_LLM_LANGUAGE_CODES_KEY, codes)
        .build_family_metadata())
}

/// Runtime language table loaded from pack metadata.
pub(crate) struct OmnilingualLlmLanguageTable {
    codes: Vec<String>,
    rows: BTreeMap<String, u32>,
}

impl OmnilingualLlmLanguageTable {
    pub(crate) fn from_metadata(metadata: &GgufMetadata) -> Result<Self, String> {
        let codes = required_metadata_string_array(
            metadata,
            OMNILINGUAL_LLM_LANGUAGE_CODES_KEY,
            OMNILINGUAL_LLM_LANGUAGE_TABLE_FAMILY,
        )
        .map_err(|error| error.to_string())?;
        validate_omnilingual_llm_language_codes(codes)?;
        let mut rows = BTreeMap::new();
        for (index, code) in codes.iter().enumerate() {
            let row = u32::try_from(index + 1).map_err(|_| {
                format!(
                    "omnilingual-llm language table row {} exceeds u32",
                    index + 1
                )
            })?;
            rows.insert(normalize_language(code), row);
        }
        Ok(Self {
            codes: codes.to_vec(),
            rows,
        })
    }

    pub(crate) fn codes(&self) -> &[String] {
        &self.codes
    }

    /// Map an optional request language code to its language embedding row.
    /// List position `i` maps to row `i + 1`; unknown, blank, or absent codes
    /// map to row `0`.
    pub(crate) fn language_row(&self, requested: Option<&str>) -> u32 {
        let Some(code) = requested else {
            return OMNILINGUAL_LLM_LANGUAGE_FALLBACK_ROW;
        };
        let normalized = normalize_language(code);
        self.rows
            .get(&normalized)
            .copied()
            .unwrap_or(OMNILINGUAL_LLM_LANGUAGE_FALLBACK_ROW)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::GgufMetadataValue;
    use std::path::PathBuf;

    fn codes(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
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

    fn table_from_codes(codes: &[String]) -> OmnilingualLlmLanguageTable {
        let metadata =
            metadata_for_test(&omnilingual_llm_language_table_runtime_metadata(codes).unwrap());
        OmnilingualLlmLanguageTable::from_metadata(&metadata).unwrap()
    }

    #[test]
    fn imports_synthetic_language_table_and_writes_metadata() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("language_codes.json");
        let synthetic = codes(&["aaa_Latn", "cmn_Hans", "eng_Latn"]);
        std::fs::write(&path, serde_json::to_vec(&synthetic).unwrap()).unwrap();

        let loaded = read_omnilingual_llm_language_codes(&path).unwrap();
        assert_eq!(loaded, synthetic);
        let metadata = omnilingual_llm_language_table_runtime_metadata(&loaded).unwrap();
        assert_eq!(
            metadata.get(OMNILINGUAL_LLM_LANGUAGE_CODES_KEY),
            Some(&GgufWriteValue::StringArray(synthetic.clone()))
        );

        let table = table_from_codes(&loaded);
        assert_eq!(table.codes(), synthetic);
        assert_eq!(table.language_row(Some("aaa_Latn")), 1);
        assert_eq!(table.language_row(Some("cmn_Hans")), 2);
        assert_eq!(table.language_row(Some("eng_Latn")), 3);
    }

    #[test]
    fn lookup_is_case_insensitive_and_falls_back_to_row_zero() {
        let table = table_from_codes(&codes(&["eng_Latn", "cmn_Hans"]));
        assert_eq!(table.language_row(Some("eng_Latn")), 1);
        assert_eq!(table.language_row(Some("ENG_LATN")), 1);
        assert_eq!(table.language_row(Some("cmn_hans")), 2);
        assert_eq!(table.language_row(Some("  CmN_hAnS  ")), 2);
        assert_eq!(table.language_row(Some("unknown_Latn")), 0);
        assert_eq!(table.language_row(Some("")), 0);
        assert_eq!(table.language_row(Some("   ")), 0);
        assert_eq!(table.language_row(None), 0);
    }

    #[test]
    fn synthetic_verified_positions_map_to_rows_417_and_306() {
        let mut codes: Vec<String> = (0..417).map(|index| format!("x{index:04}_Latn")).collect();
        codes[305] = "cmn_Hans".to_string();
        codes[416] = "eng_Latn".to_string();
        let table = table_from_codes(&codes);
        assert_eq!(table.codes().len(), 417);
        assert_eq!(table.language_row(Some("eng_Latn")), 417);
        assert_eq!(table.language_row(Some("ENG_LATN")), 417);
        assert_eq!(table.language_row(Some("cmn_Hans")), 306);
        assert_eq!(table.language_row(Some("cmn_hans")), 306);
        assert_eq!(table.language_row(Some("missing_Latn")), 0);
        assert_eq!(table.language_row(None), 0);
    }

    #[test]
    fn rejects_invalid_language_tables_and_metadata() {
        assert!(validate_omnilingual_llm_language_codes(&[]).is_err());
        assert!(
            validate_omnilingual_llm_language_codes(&codes(&["eng_Latn", "ENG_LATN"]))
                .unwrap_err()
                .contains("duplicates")
        );
        assert!(
            validate_omnilingual_llm_language_codes(&codes(&[" eng_Latn"]))
                .unwrap_err()
                .contains("whitespace")
        );
        assert!(
            validate_omnilingual_llm_language_codes(&codes(&[""]))
                .unwrap_err()
                .contains("empty")
        );
        assert!(
            omnilingual_llm_language_table_runtime_metadata(&codes(&["eng_Latn", "eng_latn"]))
                .is_err()
        );

        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("bad.json");
        std::fs::write(&path, b"{\"not\":\"an array\"}").unwrap();
        assert!(read_omnilingual_llm_language_codes(&path).is_err());
        std::fs::write(&path, b"not json").unwrap();
        assert!(read_omnilingual_llm_language_codes(&path).is_err());
        std::fs::write(&path, b"[]").unwrap();
        assert!(read_omnilingual_llm_language_codes(&path).is_err());

        let missing_metadata = GgufMetadata::default();
        assert!(OmnilingualLlmLanguageTable::from_metadata(&missing_metadata).is_err());

        let empty_metadata = GgufMetadata::from_values_for_test(BTreeMap::from([(
            OMNILINGUAL_LLM_LANGUAGE_CODES_KEY.to_string(),
            GgufMetadataValue::StringArray(Vec::new()),
        )]));
        assert!(OmnilingualLlmLanguageTable::from_metadata(&empty_metadata).is_err());

        let duplicate_metadata = GgufMetadata::from_values_for_test(BTreeMap::from([(
            OMNILINGUAL_LLM_LANGUAGE_CODES_KEY.to_string(),
            GgufMetadataValue::StringArray(codes(&["eng_Latn", "ENG_LATN"])),
        )]));
        assert!(OmnilingualLlmLanguageTable::from_metadata(&duplicate_metadata).is_err());
    }

    /// Real parquet-derived table check. Opt-in: emit the JSON with
    /// `tooling/omnilingual-llm/extract_omnilingual_llm_language_table.py`
    /// from the local upstream lookup parquet, then set
    /// `OMNILINGUAL_LLM_LANGUAGE_TABLE` to that JSON file.
    #[test]
    #[ignore = "requires the JSON emitted from the local OmniASR language lookup parquet"]
    fn real_parquet_language_table_matches_verified_reference() {
        let path = std::env::var_os("OMNILINGUAL_LLM_LANGUAGE_TABLE").expect(
            "set OMNILINGUAL_LLM_LANGUAGE_TABLE to the JSON emitted from the language lookup parquet",
        );
        let path = PathBuf::from(path);
        let codes = read_omnilingual_llm_language_codes(&path).expect("real table JSON reads");
        assert_eq!(codes.len(), 1693);
        assert_eq!(codes[0], "aae_Latn");
        assert_eq!(codes[305], "cmn_Hans");
        assert_eq!(codes[416], "eng_Latn");
        assert_eq!(codes[1692], "zza_Latn");

        let metadata =
            omnilingual_llm_language_table_runtime_metadata(&codes).expect("metadata builds");
        let table = OmnilingualLlmLanguageTable::from_metadata(&metadata_for_test(&metadata))
            .expect("real metadata loads");
        assert_eq!(table.codes().len(), 1693);
        assert_eq!(table.language_row(Some("eng_Latn")), 417);
        assert_eq!(table.language_row(Some("ENG_LATN")), 417);
        assert_eq!(table.language_row(Some("cmn_Hans")), 306);
        assert_eq!(table.language_row(Some("unknown_Latn")), 0);
        assert_eq!(table.language_row(None), 0);
        for (index, code) in codes.iter().enumerate() {
            assert_eq!(
                table.language_row(Some(code)),
                u32::try_from(index + 1).unwrap(),
                "position {index} ({code})"
            );
        }
    }
}
