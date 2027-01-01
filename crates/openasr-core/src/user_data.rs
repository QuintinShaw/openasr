//! One startup boundary for the local Core stores.

use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum UserDataError {
    #[error(transparent)]
    Selection(#[from] crate::default_selection::DefaultSelectionError),
}

#[derive(Debug, Default)]
pub struct UserDataPreparation {
    /// Migration warnings and errors that affect an individual optional store.
    pub warnings: Vec<String>,
    /// Persistent legacy artifacts; show these only in discovery or startup UI.
    pub legacy_notices: Vec<String>,
}

/// Prepare a Core home. Only config and default selection errors block startup.
/// Optional store errors are reported and the next startup retries preparation.
pub fn prepare_user_data(home: &Path) -> Result<UserDataPreparation, UserDataError> {
    let mut result = UserDataPreparation::default();
    crate::default_selection::prepare_selection_and_config(home, &mut result.warnings)?;
    let config = crate::config::load_config(home)
        .map_err(crate::default_selection::DefaultSelectionError::from)?;
    let mut history_warnings = Vec::new();
    match crate::realtime::history::history_store::prepare_history(home, &mut history_warnings) {
        Ok(()) => result.warnings.extend(history_warnings),
        Err(error) => result
            .warnings
            .push(format!("History preparation failed (continuing): {error}")),
    }
    if let Err(error) = crate::diarize::voice_id::prepare_voice_id(
        home,
        &mut result.warnings,
        &mut result.legacy_notices,
    ) {
        result
            .warnings
            .push(format!("Voice ID preparation failed (continuing): {error}"));
    }
    let root = crate::models_dir(home, &config);
    let legacy = crate::model_store_gc::legacy_install_dirs(&root).count();
    if legacy > 0 {
        result.legacy_notices.push(format!("{legacy} legacy model installation(s) in {:?} were left untouched. Download them again to use them.", root));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{HistoryRetentionPolicy, config_path, load_config_document};
    use crate::default_selection::{DefaultModelResolution, default_selection_v2_path, resolve};
    use std::fs;

    #[test]
    fn v020_user_data_startup_preserves_preferences_selection_and_custom_model_store() {
        let home = tempfile::tempdir().unwrap();
        let home = home.path();
        let models = home.join("relocated-models");
        let mut config: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/user-data/v0.2.0/config.json"
        ))
        .unwrap();
        config["models_dir"] = serde_json::to_value(&models).unwrap();
        let config_bytes = serde_json::to_vec_pretty(&config).unwrap();
        fs::write(config_path(home), &config_bytes).unwrap();
        let selection = include_bytes!("../tests/fixtures/user-data/v0.2.0/default-selection.json");
        fs::write(default_selection_v2_path(home), selection).unwrap();
        let record = include_bytes!("../tests/fixtures/user-data/v0.2.0/ref.json");
        let pack: crate::InstalledPack = serde_json::from_slice(record).unwrap();
        let object = models
            .join("objects/sha256")
            .join(&pack.sha256)
            .join("content");
        fs::create_dir_all(object.parent().unwrap()).unwrap();
        fs::write(&object, b"synthetic CAS content").unwrap();
        let reference = models.join("refs/whisper-small/q8_0.json");
        fs::create_dir_all(reference.parent().unwrap()).unwrap();
        fs::write(&reference, record).unwrap();
        let legacy = models.join("whisper-small/q8_0/installed.json");
        fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        fs::write(&legacy, record).unwrap();
        assert_eq!(prepare_user_data(home).unwrap().legacy_notices.len(), 1);
        assert!(
            matches!(resolve(home, None).unwrap(), DefaultModelResolution::Installed(p) if p.path == object)
        );
        assert_eq!(
            load_config_document(home)
                .unwrap()
                .preferences
                .language
                .as_deref(),
            Some("fr")
        );
        assert_eq!(fs::read(config_path(home)).unwrap(), config_bytes);
        assert_eq!(
            &fs::read(default_selection_v2_path(home)).unwrap(),
            selection
        );
        assert_eq!(&fs::read(reference).unwrap(), record);
        assert_eq!(&fs::read(legacy).unwrap(), record);
    }

    #[test]
    fn legacy_retention_is_rewritten_once_without_reset_or_pruning() {
        let home = tempfile::tempdir().unwrap();
        let home = home.path();
        fs::write(
            config_path(home),
            include_bytes!("../tests/fixtures/user-data/config-v0.1.6.json"),
        )
        .unwrap();
        // Embedders may read before startup preparation, which alone rewrites the file.
        assert_eq!(
            load_config_document(home)
                .unwrap()
                .preferences
                .history_retention,
            HistoryRetentionPolicy::Forever
        );
        prepare_user_data(home).unwrap();
        let prepared = load_config_document(home).unwrap();
        assert_eq!(
            prepared.preferences.history_retention,
            HistoryRetentionPolicy::Forever
        );
        assert_eq!(prepared.preferences.language.as_deref(), Some("fr"));
        let migrated = fs::read(config_path(home)).unwrap();
        prepare_user_data(home).unwrap();
        assert_eq!(fs::read(config_path(home)).unwrap(), migrated);
    }

    #[test]
    fn future_config_is_not_written_by_startup_or_settings_save() {
        let home = tempfile::tempdir().unwrap();
        let path = config_path(home.path());
        let future = br#"{"preferences":{"version":99,"history_retention":"never"}}"#;
        fs::write(&path, future).unwrap();
        assert!(matches!(
            prepare_user_data(home.path()),
            Err(UserDataError::Selection(
                crate::default_selection::DefaultSelectionError::Config(
                    crate::ConfigError::UnsupportedPreferencesVersion { found: 99, .. }
                )
            ))
        ));
        assert!(
            crate::save_config_document(home.path(), &crate::OpenAsrConfigDocument::default())
                .is_err()
        );
        assert_eq!(fs::read(path).unwrap(), future);
        assert!(!home.path().join("history/history.db").exists());
    }
}
