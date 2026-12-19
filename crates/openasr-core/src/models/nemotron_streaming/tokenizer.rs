//! Processor prompts and RNNT label projection. Only the 32 transcription-ready
//! and broad-coverage locales are exposed. The upstream prompt table also
//! contains unrelated and adaptation-only languages.
use crate::ggml_runtime::GgufMetadata;
use crate::models::oasr_metadata::TOKENIZER_GGML_TOKENS_KEY;
use std::collections::HashSet;

pub(super) const BLANK: u32 = 13087;
// The first locale for a language is the processor's default for a bare ISO code.
pub(super) const PROMPTS: &[(&str, u32)] = &[
    ("auto", 101),
    ("en-US", 0),
    ("en-GB", 1),
    ("es-US", 3),
    ("es-ES", 2),
    ("fr-FR", 8),
    ("fr-CA", 100),
    ("it-IT", 15),
    ("pt-PT", 13),
    ("pt-BR", 12),
    ("nl-NL", 16),
    ("de-DE", 9),
    ("tr-TR", 18),
    ("ru-RU", 11),
    ("ar-AR", 7),
    ("hi-IN", 6),
    ("ja-JP", 10),
    ("ko-KR", 14),
    ("vi-VN", 33),
    ("uk-UA", 19),
    ("pl-PL", 17),
    ("sv-SE", 24),
    ("cs-CZ", 22),
    ("nb-NO", 103),
    ("da-DK", 25),
    ("bg-BG", 30),
    ("fi-FI", 26),
    ("hr-HR", 29),
    ("sk-SK", 28),
    ("zh-CN", 4),
    ("hu-HU", 23),
    ("ro-RO", 20),
    ("et-EE", 60),
];

pub(super) fn prompt_id(language: Option<&str>) -> Result<u32, String> {
    let language = language.unwrap_or("auto").trim().replace('_', "-");
    PROMPTS
        .iter()
        .find(|(locale, _)| {
            locale.eq_ignore_ascii_case(&language)
                || locale
                    .split_once('-')
                    .is_some_and(|(base, _)| base.eq_ignore_ascii_case(&language))
        })
        .map(|&(_, id)| id)
        .ok_or_else(|| format!("unsupported Nemotron streaming language '{language}'"))
}

pub(super) fn validate_tokens(tokens: &[String]) -> Result<(), String> {
    if tokens.len() != BLANK as usize + 1
        || tokens[0] != "<unk>"
        || tokens[2] != "▁"
        || tokens[BLANK as usize] != "<blank>"
    {
        return Err("invalid Nemotron RNNT vocabulary or blank index".into());
    }
    let mut unique = HashSet::with_capacity(tokens.len());
    if tokens
        .iter()
        .any(|t| t.is_empty() || t.len() > 128 || t.contains('\0') || !unique.insert(t.as_str()))
    {
        return Err("invalid or duplicate Nemotron vocabulary entry".into());
    }
    Ok(())
}

pub(super) fn validate_metadata(metadata: &GgufMetadata) -> Result<&[String], String> {
    let tokens = metadata
        .get_string_array(TOKENIZER_GGML_TOKENS_KEY)
        .ok_or("missing Nemotron tokenizer")?;
    validate_tokens(tokens)?;
    Ok(tokens)
}

pub(super) fn load_tokens(metadata: &GgufMetadata) -> Result<Vec<String>, String> {
    Ok(validate_metadata(metadata)?.to_vec())
}

pub(super) fn piece(tokens: &[String], id: u32) -> Result<&str, String> {
    let token = tokens
        .get(id as usize)
        .ok_or_else(|| format!("invalid RNNT token id {id}"))?;
    if token.starts_with('<') && token.ends_with('>') {
        Ok("")
    } else {
        Ok(token)
    }
}

pub(super) fn decode(tokens: &[String], ids: &[u32]) -> Result<String, String> {
    let mut text = String::new();
    for &id in ids {
        text.push_str(piece(tokens, id)?);
    }
    Ok(text.replace('▁', " ").trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resolves_dialects_without_silent_fallback() {
        for (lang, expected) in [
            (None, 101),
            (Some("en"), 0),
            (Some("EN_gb"), 1),
            (Some("zh"), 4),
            (Some("pt"), 13),
            (Some("pt-BR"), 12),
            (Some("es"), 3),
        ] {
            assert_eq!(prompt_id(lang).unwrap(), expected);
        }
        assert!(prompt_id(Some("en-ZZ")).is_err());
        assert!(prompt_id(Some("mt-MT")).is_err());
    }

    #[test]
    fn keeps_literal_angles_and_hides_language_tags() {
        let tokens = ["▁Hello", "▁", "<", "中", ">", "<en-US>", "<blank>"].map(str::to_string);
        assert_eq!(
            decode(&tokens, &[0, 1, 2, 3, 4, 5, 6]).unwrap(),
            "Hello <中>"
        );
        assert!(decode(&tokens, &[7]).is_err());
    }
}
