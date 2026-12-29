//! Empty-context canary2 ASR prompt. The aggregate tokenizer does not insert
//! the single-SentencePiece variant's extra whitespace token.

use crate::GgmlAsrExecutionOptions;
use crate::arch::{CANARY_GGML_ARCHITECTURE_ID, OpenAsrArchitectureRegistry};
use crate::models::ggml_family_adapter::LanguageFamilyHint;

use super::runtime_contract::CANARY_PROMPT_LENGTH;

fn default_language() -> &'static str {
    let descriptor = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(CANARY_GGML_ARCHITECTURE_ID)
        .expect("registered Canary architecture");
    match descriptor.identity.language_family_hint {
        LanguageFamilyHint::SelectsViaPrompt { default_language } => default_language,
        _ => unreachable!("Canary requires a language-conditioned ASR prompt"),
    }
}

pub(super) fn build_prompt(
    tokens: &[String],
    options: &GgmlAsrExecutionOptions,
) -> Result<[u32; CANARY_PROMPT_LENGTH], String> {
    let language = options
        .language
        .as_deref()
        .unwrap_or_else(|| default_language())
        .trim()
        .to_ascii_lowercase();
    if !matches!(language.as_str(), "en" | "de" | "es" | "fr") {
        return Err(format!("unsupported Canary ASR language '{language}'"));
    }
    let id = |piece: &str| {
        tokens
            .iter()
            .position(|token| token == piece)
            .and_then(|index| u32::try_from(index).ok())
            .ok_or_else(|| format!("Canary tokenizer is missing control token '{piece}'"))
    };
    let language = id(&format!("<|{language}|>"))?;
    let punctuation = if options
        .prompt
        .as_deref()
        .is_some_and(|p| p.contains("<|nopnc|>"))
    {
        "<|nopnc|>"
    } else {
        "<|pnc|>"
    };
    Ok([
        id("<|startofcontext|>")?,
        id("<|startoftranscript|>")?,
        id("<|emo:undefined|>")?,
        language,
        language,
        id(punctuation)?,
        id("<|noitn|>")?,
        id("<|notimestamp|>")?,
        id("<|nodiarize|>")?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_prompt_uses_matching_languages_and_requires_every_control() {
        let tokens = [
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|emo:undefined|>",
            "<|en|>",
            "<|de|>",
            "<|es|>",
            "<|fr|>",
            "<|pnc|>",
            "<|nopnc|>",
            "<|noitn|>",
            "<|notimestamp|>",
            "<|nodiarize|>",
        ]
        .map(str::to_owned);
        assert_eq!(
            build_prompt(&tokens, &Default::default()).unwrap(),
            [1, 2, 3, 4, 4, 8, 10, 11, 12]
        );
        for (lang, id) in [("DE", 5), ("es", 6), ("fr", 7)] {
            let options = GgmlAsrExecutionOptions {
                language: Some(lang.into()),
                prompt: Some("<|nopnc|>".into()),
                ..Default::default()
            };
            assert_eq!(
                build_prompt(&tokens, &options).unwrap(),
                [1, 2, 3, id, id, 9, 10, 11, 12]
            );
            assert!(build_prompt(&tokens[..12], &options).is_err());
        }
        let options = GgmlAsrExecutionOptions {
            language: Some("pnc".into()),
            ..Default::default()
        };
        assert!(build_prompt(&tokens, &options).is_err());
    }
}
