use super::*;

/// The product default `dictation_shortcut` for the host the test suite is
/// compiled for -- mirrors `default_dictation_shortcut()`'s own `#[cfg]`
/// split so these tests assert the SAME per-platform default the function
/// actually returns, not a single hardcoded value that would false-fail on
/// whichever platform did not get the hardcoded string.
#[cfg(windows)]
fn expected_default_dictation_shortcut() -> &'static str {
    "LControl+LCommand"
}

#[cfg(not(windows))]
fn expected_default_dictation_shortcut() -> &'static str {
    "Alt"
}

#[test]
fn concurrent_generic_config_save_leaves_v2_untouched() {
    let temp = tempfile::tempdir().unwrap();
    let initial = crate::default_selection::ActiveModelSelectionV2 {
        schema_version: crate::default_selection::ACTIVE_MODEL_SELECTION_V2_SCHEMA_VERSION,
        selection_generation: 0,
        status: crate::default_selection::ActiveModelSelectionStatus::NotInstalled,
        pull: Some("initial-model".to_string()),
        model_id: Some("initial-model".to_string()),
        quant: None,
        architecture_id: None,
        expected_pack: None,
        quant_preference: QuantPreference::Auto,
        execution_intent: "auto".to_string(),
        checksum: String::new(),
    };
    crate::default_selection::persist_v2_record(temp.path(), initial).unwrap();

    let stale = OpenAsrConfig {
        default_model: Some("stale-model".to_string()),
        ..OpenAsrConfig::default()
    };
    let updated = crate::default_selection::ActiveModelSelectionV2 {
        schema_version: crate::default_selection::ACTIVE_MODEL_SELECTION_V2_SCHEMA_VERSION,
        selection_generation: 0,
        status: crate::default_selection::ActiveModelSelectionStatus::NotInstalled,
        pull: Some("updated-model".to_string()),
        model_id: Some("updated-model".to_string()),
        quant: None,
        architecture_id: None,
        expected_pack: None,
        quant_preference: QuantPreference::Auto,
        execution_intent: "auto".to_string(),
        checksum: String::new(),
    };
    let home = temp.path().to_path_buf();
    let (ready, proceed) = std::sync::mpsc::sync_channel(0);
    let selection_home = home.clone();
    let selection = std::thread::spawn(move || {
        crate::default_selection::persist_v2_record(&selection_home, updated).unwrap();
        ready.send(()).unwrap();
    });
    let writer_home = home.clone();
    let writer = std::thread::spawn(move || {
        proceed.recv().unwrap();
        save_config(&writer_home, &stale).unwrap();
    });
    selection.join().unwrap();
    writer.join().unwrap();

    let record = crate::default_selection::read_active_model_selection_v2(&home)
        .unwrap()
        .unwrap();
    let saved = load_config(&home).unwrap();
    assert_eq!(record.model_id.as_deref(), Some("updated-model"));
    assert!(saved.default_model.is_none());
}

fn registry() -> Vec<ModelCard> {
    vec![
        crate::registry::test_model_card("qwen3-asr-0.6b"),
        crate::registry::test_model_card("whisper-large-v3-turbo"),
        crate::registry::test_model_card("whisper-small"),
    ]
}

fn variant_registry() -> Vec<ModelCard> {
    let mut card = crate::registry::test_model_card("whisper-large-v3-turbo");
    card.family = Some("whisper".to_string());
    card.default_variant = Some("candidate".to_string());
    card.variant = Some(crate::ModelVariantMetadata {
        tag: "candidate".to_string(),
        format: "oasr".to_string(),
        quantization: None,
        role: Some("default".to_string()),
    });
    vec![card]
}

fn catalog_model(id: &str, family: &str, aliases: &[&str], size: &str) -> ModelCatalog {
    let revision = "0123456789abcdef0123456789abcdef01234567";
    ModelCatalog {
        schema_version: 1,
        generated_at: "2026-06-04T00:00:00Z".to_string(),
        catalog_url: "fixture".to_string(),
        backends: Vec::new(),
        execution_approvals: None,
        language_labels: std::collections::BTreeMap::new(),
        models: vec![crate::CatalogModel {
            id: id.to_string(),
            kind: crate::CatalogModelKind::AsrModel,
            capability: None,
            experimental: false,
            display_name: id.to_string(),
            family: family.to_string(),
            aliases: aliases.iter().map(|alias| (*alias).to_string()).collect(),
            pull_alias: aliases.first().map(|alias| (*alias).to_string()),
            size: size.to_string(),
            languages: vec!["en".to_string(), "zh".to_string()],
            language_mode: None,
            language_default: None,
            source_langs: Vec::new(),
            target_langs: Vec::new(),
            vendor: None,
            license: "Apache-2.0".to_string(),
            license_url: "https://example.invalid/license".to_string(),
            license_class: crate::LicenseClass::Permissive,
            hf_repo: format!("OpenASR/{id}"),
            hf_revision: revision.to_string(),
            public: true,
            min_cli_version: "0.1.0".to_string(),
            min_core_version: None,
            recommended_quant: "q8_0".to_string(),
            pull_recommended: format!("{id}:q8"),
            sort_weight: 0,
            recommended: false,
            upstream_release_date: None,
            speaker_source: None,
            word_timestamp_source: None,
            emits_punctuation: None,
            prose: None,
            prose_locales: None,
            quants: vec![crate::CatalogQuant {
                quant: "q8_0".to_string(),
                suffix: "q8".to_string(),
                pull: format!("{id}:q8"),
                filename: format!("{id}-q8_0.oasr"),
                url: format!(
                    "https://huggingface.co/OpenASR/{id}/resolve/{revision}/{id}-q8_0.oasr"
                ),
                mirrors: Vec::new(),
                sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                    .to_string(),
                size_bytes: 1,
                recommended: true,
                perf: None,
            }],
        }],
    }
}

#[test]
fn missing_config_file_returns_default_config() {
    let temp = tempfile::tempdir().unwrap();
    let config = load_config(temp.path()).unwrap();

    // A fresh install has no persisted default -- see `default_selection` for the
    // module that turns `None` here (plus the `default.json` pointer) into an
    // actual resolved pack, and `DEFAULT_MODEL_ID` for the separate CLI
    // bare-invocation convention this field must not be conflated with.
    assert_eq!(config.default_model, None);
    assert_eq!(config.default_backend.as_deref(), Some("native"));
    assert_eq!(config.media.ffmpeg_bin, None);
}

#[test]
fn default_config_document_has_no_default_model() {
    assert_eq!(OpenAsrConfig::default().default_model, None);
}

#[test]
fn config_json_missing_default_model_field_deserializes_to_none() {
    // Simulates an older config.json written before `default_model` existed, or
    // one hand-edited to remove the key -- the field must default via serde
    // rather than fail to deserialize or silently reintroduce an implicit value.
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(config_path(temp.path()), r#"{ "default_backend": "mock" }"#).unwrap();

    let loaded = load_config_document(temp.path()).unwrap();

    assert_eq!(loaded.config.default_model, None);
    loaded
        .config
        .validate(&registry())
        .expect("None default_model must not fail validation");
}

#[test]
fn missing_config_file_returns_default_config_document_preferences() {
    let temp = tempfile::tempdir().unwrap();
    let document = load_config_document(temp.path()).unwrap();

    assert_eq!(document.config, OpenAsrConfig::default());
    assert_eq!(document.preferences.version, PREFERENCES_SCHEMA_VERSION);
    assert_eq!(document.preferences.language, None);
    assert!(!document.preferences.diarize);
    assert!(!document.preferences.word_timestamps);
    assert!(!document.preferences.auto_save);
    assert_eq!(document.preferences.hotwords, Vec::<String>::new());
    assert_eq!(document.preferences.theme, AppearanceTheme::System);
    assert_eq!(document.preferences.density, AppearanceDensity::Comfortable);
    // Product default: Option (⌥) alone on macOS/Linux, Ctrl+Win on Windows
    // (see default_dictation_shortcut's doc comment), push-to-talk on. A fresh
    // install (no config file) must land on these; the desktop first-launch
    // experience reads them straight through /v1/config.
    assert_eq!(
        document.preferences.dictation_shortcut.as_deref(),
        Some(expected_default_dictation_shortcut())
    );
    assert!(document.preferences.push_to_talk);
    assert_eq!(document.preferences.inference_threads, None);
}

#[test]
fn preferences_missing_dictation_fields_fall_back_to_product_defaults() {
    // A config file that omits the dictation trigger fields (e.g. one written by
    // an older build, or hand-edited) must still deserialize to the product
    // defaults via the serde field defaults -- not to bool's `false` or `None`.
    let document: OpenAsrConfigDocument =
        serde_json::from_str(r#"{ "config": {}, "preferences": { "language": "en" } }"#).unwrap();
    assert_eq!(
        document.preferences.dictation_shortcut.as_deref(),
        Some(expected_default_dictation_shortcut())
    );
    assert!(document.preferences.push_to_talk);
}

#[test]
fn save_and_load_config_roundtrip() {
    let temp = tempfile::tempdir().unwrap();
    let config = OpenAsrConfig {
        default_model: None,
        default_backend: Some("mock".to_string()),
        media: MediaConfig {
            ffmpeg_bin: Some("/tmp/ffmpeg".to_string()),
        },
        download_source: DownloadSourcePref::Auto,
        models_dir: None,
    };

    save_config(temp.path(), &config).unwrap();
    let loaded = load_config(temp.path()).unwrap();

    assert_eq!(loaded, config);
}

#[test]
fn save_and_load_config_document_roundtrip_preserves_preferences() {
    let temp = tempfile::tempdir().unwrap();
    let document = OpenAsrConfigDocument {
        config: OpenAsrConfig {
            default_model: None,
            default_backend: Some("mock".to_string()),
            media: MediaConfig {
                ffmpeg_bin: Some("/tmp/ffmpeg".to_string()),
            },
            download_source: DownloadSourcePref::Auto,
            models_dir: None,
        },
        preferences: Preferences {
            language: Some("en".to_string()),
            word_timestamps: true,
            auto_save: true,
            launch_at_login: true,
            tray_icon: false,
            output_dir: Some(temp.path().join("transcripts")),
            hotwords: vec!["OpenASR".to_string()],
            hotword_boost: Some(3.5),
            theme: AppearanceTheme::Dark,
            accent_color: Some("#0f766e".to_string()),
            density: AppearanceDensity::Compact,
            push_to_talk: true,
            inference_threads: Some(4),
            execution_target: ExecutionTarget::Cpu,
            history_retention: HistoryRetentionPolicy::Month,
            // Distinct from `IdleUnloadPolicy::default()` (`After10m`) so this
            // still proves the field round-trips rather than just matching
            // the default either way.
            idle_unload: IdleUnloadPolicy::After1h,
            ..Preferences::default()
        },
    };

    save_config_document(temp.path(), &document).unwrap();
    let loaded = load_config_document(temp.path()).unwrap();

    assert_eq!(loaded, document);
}

#[test]
fn legacy_config_file_defaults_config_document_preferences() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(
        config_path(temp.path()),
        r#"{
  "default_model": "whisper-small",
  "default_backend": "mock",
  "media": { "ffmpeg_bin": "/tmp/ffmpeg" }
}
"#,
    )
    .unwrap();

    let loaded = load_config_document(temp.path()).unwrap();

    assert!(loaded.config.default_model.is_none());
    assert_eq!(loaded.preferences, Preferences::default());
}

#[test]
fn voice_id_segmenter_preference_is_additive_and_roundtrips() {
    let legacy: Preferences = serde_json::from_str(r#"{"version":1}"#).unwrap();
    assert_eq!(
        legacy.voice_id_segmenter,
        crate::config::VoiceIdSegmenterPreference::Auto
    );
    assert_eq!(
        legacy.voice_id_embedder,
        crate::config::VoiceIdEmbedderPreference::ReDimNet2
    );

    let forced = Preferences {
        voice_id_segmenter: crate::config::VoiceIdSegmenterPreference::Segmentation3_0,
        ..Preferences::default()
    };
    let json = serde_json::to_string(&forced).unwrap();
    assert!(json.contains(r#""voice_id_segmenter":"segmentation_3_0""#));
    assert_eq!(serde_json::from_str::<Preferences>(&json).unwrap(), forced);
}

#[test]
fn save_config_preserves_existing_config_document_preferences() {
    let temp = tempfile::tempdir().unwrap();
    let original = OpenAsrConfigDocument {
        preferences: Preferences {
            language: Some("en".to_string()),
            hotwords: vec!["OpenASR".to_string()],
            inference_threads: Some(2),
            ..Preferences::default()
        },
        ..OpenAsrConfigDocument::default()
    };
    save_config_document(temp.path(), &original).unwrap();

    let updated_config = OpenAsrConfig {
        default_model: None,
        default_backend: Some("mock".to_string()),
        media: MediaConfig::default(),
        download_source: DownloadSourcePref::Auto,
        models_dir: None,
    };
    save_config(temp.path(), &updated_config).unwrap();
    let loaded = load_config_document(temp.path()).unwrap();

    assert_eq!(loaded.config, updated_config);
    assert_eq!(loaded.preferences, original.preferences);
}

#[test]
fn config_document_validation_rejects_bad_preferences() {
    let document = OpenAsrConfigDocument {
        preferences: Preferences {
            hotwords: vec!["OpenASR".to_string(), "openasr".to_string()],
            ..Preferences::default()
        },
        ..OpenAsrConfigDocument::default()
    };

    let error = document.validate(&registry()).unwrap_err().to_string();

    assert!(error.contains("Invalid preference 'hotwords'"));
    assert!(error.contains("duplicate normalized phrases"));
}

#[test]
fn config_document_validation_rejects_unsupported_preferences_version() {
    let document = OpenAsrConfigDocument {
        preferences: Preferences {
            version: PREFERENCES_SCHEMA_VERSION + 1,
            ..Preferences::default()
        },
        ..OpenAsrConfigDocument::default()
    };

    let error = document.validate(&registry()).unwrap_err().to_string();

    assert!(error.contains("Unsupported preferences schema version"));
}

#[test]
fn set_get_unset_supported_keys() {
    let mut config = OpenAsrConfig::default();
    let registry = registry();

    config
        .set(ConfigKey::DefaultModel, "whisper-small", &registry)
        .unwrap();
    config
        .set(ConfigKey::DefaultBackend, "mock", &registry)
        .unwrap();
    config
        .set(ConfigKey::MediaFfmpegBin, "/tmp/ffmpeg", &registry)
        .unwrap();

    assert_eq!(
        config.get(ConfigKey::DefaultModel).as_deref(),
        Some("whisper-small")
    );
    assert_eq!(
        config.get(ConfigKey::DefaultBackend).as_deref(),
        Some("mock")
    );
    assert_eq!(
        config.get(ConfigKey::MediaFfmpegBin).as_deref(),
        Some("/tmp/ffmpeg")
    );

    config.unset(ConfigKey::MediaFfmpegBin);
    assert_eq!(config.get(ConfigKey::MediaFfmpegBin), None);
}

#[test]
fn download_source_accepts_china_and_global_and_unsets_to_auto() {
    let mut config = OpenAsrConfig::default();
    let registry = registry();

    config
        .set(ConfigKey::DownloadSource, "china", &registry)
        .unwrap();
    assert_eq!(
        config.download_source,
        DownloadSourcePref::auto_region(true)
    );
    assert_eq!(
        config.get(ConfigKey::DownloadSource).as_deref(),
        Some("china")
    );

    config
        .set(ConfigKey::DownloadSource, "global", &registry)
        .unwrap();
    assert_eq!(
        config.download_source,
        DownloadSourcePref::auto_region(false)
    );
    assert_eq!(
        config.get(ConfigKey::DownloadSource).as_deref(),
        Some("global")
    );

    config.unset(ConfigKey::DownloadSource);
    assert_eq!(config.download_source, DownloadSourcePref::Auto);
}

#[test]
fn download_source_rejects_unknown_value() {
    let mut config = OpenAsrConfig::default();
    let error = config
        .set(ConfigKey::DownloadSource, "modelscope", &registry())
        .unwrap_err();
    assert!(
        matches!(error, ConfigError::UnsupportedDownloadSource(value) if value == "modelscope")
    );
}

#[test]
fn download_source_validate_rejects_hand_edited_modelscope_pin() {
    let config = OpenAsrConfig {
        download_source: DownloadSourcePref::pinned(DownloadSource::ModelScope),
        ..OpenAsrConfig::default()
    };
    let error = config.validate(&registry()).unwrap_err();
    assert!(
        matches!(error, ConfigError::UnsupportedDownloadSource(value) if value == "modelscope")
    );
}

#[test]
fn load_config_rejects_hand_edited_modelscope_pin() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(
        temp.path().join("config.json"),
        r#"{"download_source":{"mode":"pinned","source":"modelscope"}}"#,
    )
    .unwrap();
    let error = load_config(temp.path()).unwrap_err();
    assert!(
        matches!(error, ConfigError::UnsupportedDownloadSource(value) if value == "modelscope")
    );
}

#[test]
fn unknown_key_returns_friendly_error() {
    let error = "missing.key".parse::<ConfigKey>().unwrap_err().to_string();
    assert!(error.contains("Unknown config key 'missing.key'"));
    assert!(error.contains("default_model, default_backend, media.ffmpeg_bin"));
}

#[test]
fn default_backend_rejects_unknown_backend() {
    let mut config = OpenAsrConfig::default();
    let error = config
        .set(ConfigKey::DefaultBackend, "bad-backend", &registry())
        .unwrap_err()
        .to_string();

    assert_eq!(
        error,
        "Unsupported backend 'bad-backend'. Use one of: mock, native."
    );
}

#[test]
fn default_backend_accepts_native() {
    // native is the default backend now and a valid persisted default: it
    // resolves an installed pack by model id (the CLI consent-pulls a missing
    // one), so it no longer has to be passed explicitly.
    let mut config = OpenAsrConfig::default();

    config
        .set(ConfigKey::DefaultBackend, "native", &registry())
        .expect("native is a valid persisted default backend");
    assert_eq!(config.default_backend.as_deref(), Some("native"));
}

#[test]
fn default_model_rejects_unknown_registry_model() {
    let mut config = OpenAsrConfig::default();
    let error = config
        .set(ConfigKey::DefaultModel, "missing-model", &registry())
        .unwrap_err()
        .to_string();

    assert!(error.contains("Unknown model: missing-model"));
    assert!(error.contains("Run `openasr list` to see available models."));
}

#[test]
fn default_model_accepts_variant_tag() {
    let mut config = OpenAsrConfig::default();

    config
        .set(
            ConfigKey::DefaultModel,
            "whisper:candidate",
            &variant_registry(),
        )
        .unwrap();

    assert_eq!(
        config.get(ConfigKey::DefaultModel).as_deref(),
        Some("whisper:candidate")
    );
}

#[test]
fn default_model_with_catalog_preserves_user_reference() {
    let mut config = OpenAsrConfig::default();
    let registry = registry();
    let catalog = catalog_model("qwen3-asr-0.6b", "qwen", &["qwen3", "qwen3-asr"], "0.6b");

    config
        .set_with_catalog(
            ConfigKey::DefaultModel,
            "qwen:q8",
            &registry,
            Some(&catalog),
        )
        .unwrap();

    assert_eq!(
        config.get(ConfigKey::DefaultModel).as_deref(),
        Some("qwen:q8")
    );
    config
        .validate_with_catalog(&registry, Some(&catalog))
        .expect("catalog-validated default must validate with the same catalog");
}

#[test]
fn default_model_with_catalog_preserves_registry_variant_refs() {
    let mut config = OpenAsrConfig::default();
    let registry = variant_registry();
    let catalog = catalog_model("qwen3-asr-0.6b", "qwen", &["qwen3"], "0.6b");

    config
        .set_with_catalog(
            ConfigKey::DefaultModel,
            "whisper:candidate",
            &registry,
            Some(&catalog),
        )
        .unwrap();

    assert_eq!(
        config.get(ConfigKey::DefaultModel).as_deref(),
        Some("whisper:candidate")
    );
}

#[test]
fn history_retention_policy_wire_strings_and_age_windows() {
    // Wire contract: snake_case strings consumed by the desktop preferences
    // client. Adding a variant is additive; renaming any of these breaks it.
    let cases = [
        (HistoryRetentionPolicy::Off, "off", None),
        (HistoryRetentionPolicy::Last5, "last5", None),
        (HistoryRetentionPolicy::Week, "week", Some(7 * 24 * 60 * 60)),
        (
            HistoryRetentionPolicy::Month,
            "month",
            Some(30 * 24 * 60 * 60),
        ),
        (
            HistoryRetentionPolicy::Quarter,
            "quarter",
            Some(90 * 24 * 60 * 60),
        ),
        (
            HistoryRetentionPolicy::Year,
            "year",
            Some(365 * 24 * 60 * 60),
        ),
        (HistoryRetentionPolicy::Forever, "forever", None),
    ];
    for (policy, wire, max_age_seconds) in cases {
        assert_eq!(
            serde_json::to_value(policy).unwrap(),
            serde_json::Value::String(wire.to_string())
        );
        assert_eq!(
            serde_json::from_value::<HistoryRetentionPolicy>(serde_json::Value::String(
                wire.to_string()
            ))
            .unwrap(),
            policy
        );
        assert_eq!(policy.max_age_seconds(), max_age_seconds);
    }
    assert_eq!(
        HistoryRetentionPolicy::Last5.max_entries(),
        Some(5),
        "last5 keeps the five most recent entries"
    );
    // `Off` keeps zero entries, so switching to it prunes the store empty.
    assert_eq!(HistoryRetentionPolicy::Off.max_entries(), Some(0));
    assert!(!HistoryRetentionPolicy::Off.persists_new_entries());
    // Age- and keep-all policies persist new entries and do not cap the count.
    assert_eq!(HistoryRetentionPolicy::Quarter.max_entries(), None);
    assert!(HistoryRetentionPolicy::Quarter.persists_new_entries());
    assert_eq!(HistoryRetentionPolicy::Forever.max_entries(), None);
    assert!(HistoryRetentionPolicy::Forever.persists_new_entries());
    // The default is the five-most-recent policy, not keep-forever.
    assert_eq!(
        HistoryRetentionPolicy::default(),
        HistoryRetentionPolicy::Last5
    );
    // 0.1.x configs on disk carry the pre-rename `never` wire value; it must
    // keep parsing as `Forever` (read-only alias -- we always emit `forever`).
    assert_eq!(
        serde_json::from_value::<HistoryRetentionPolicy>(serde_json::Value::String(
            "never".to_string()
        ))
        .unwrap(),
        HistoryRetentionPolicy::Forever
    );
    assert_eq!(
        serde_json::to_value(HistoryRetentionPolicy::Forever).unwrap(),
        serde_json::Value::String("forever".to_string())
    );
}

#[test]
fn idle_unload_policy_wire_strings_and_thresholds() {
    use std::time::Duration;

    // Wire contract: snake_case strings consumed by the desktop preferences
    // client. Adding a variant is additive; renaming any of these breaks it.
    let cases = [
        (IdleUnloadPolicy::Never, "never", None),
        (IdleUnloadPolicy::Now, "now", Some(Duration::from_secs(5))),
        (
            IdleUnloadPolicy::After2m,
            "2m",
            Some(Duration::from_secs(2 * 60)),
        ),
        (
            IdleUnloadPolicy::After10m,
            "10m",
            Some(Duration::from_secs(10 * 60)),
        ),
        (
            IdleUnloadPolicy::After1h,
            "1h",
            Some(Duration::from_secs(60 * 60)),
        ),
    ];
    for (policy, wire, threshold) in cases {
        assert_eq!(
            serde_json::to_value(policy).unwrap(),
            serde_json::Value::String(wire.to_string())
        );
        assert_eq!(
            serde_json::from_value::<IdleUnloadPolicy>(serde_json::Value::String(wire.to_string()))
                .unwrap(),
            policy
        );
        assert_eq!(policy.idle_threshold(), threshold);
    }
    // Product decision (0.1.12-B): a bound model pack should not sit resident
    // in RAM for the daemon's whole lifetime by default any more.
    assert_eq!(IdleUnloadPolicy::default(), IdleUnloadPolicy::After10m);
}

#[test]
fn resolve_models_dir_defaults_under_home() {
    let home = PathBuf::from("/tmp/example/.openasr");
    let resolved = resolve_models_dir(&home, None, None);
    assert_eq!(resolved, PathBuf::from("/tmp/example/.openasr/models"));
}

#[test]
fn resolve_models_dir_config_override_wins_over_default() {
    let home = PathBuf::from("/tmp/example/.openasr");
    let config_override = PathBuf::from("/mnt/big-disk/openasr-models");
    let resolved = resolve_models_dir(&home, None, Some(&config_override));
    assert_eq!(resolved, config_override);
}

#[test]
fn resolve_models_dir_env_override_wins_over_config() {
    let home = PathBuf::from("/tmp/example/.openasr");
    let config_override = PathBuf::from("/mnt/big-disk/openasr-models");
    let env_override = std::ffi::OsString::from("/mnt/other-disk/models");
    let resolved = resolve_models_dir(&home, Some(env_override.clone()), Some(&config_override));
    assert_eq!(resolved, PathBuf::from(env_override));
}

#[test]
fn resolve_models_dir_ignores_empty_env_override() {
    let home = PathBuf::from("/tmp/example/.openasr");
    let resolved = resolve_models_dir(&home, Some(std::ffi::OsString::new()), None);
    assert_eq!(resolved, PathBuf::from("/tmp/example/.openasr/models"));
}

#[test]
fn models_dir_reads_the_config_field() {
    let home = PathBuf::from("/tmp/example/.openasr");
    let mut config = OpenAsrConfig::default();
    assert_eq!(models_dir(&home, &config), home.join("models"));

    config.models_dir = Some(PathBuf::from("/mnt/big-disk/openasr-models"));
    assert_eq!(
        models_dir(&home, &config),
        PathBuf::from("/mnt/big-disk/openasr-models")
    );
}

#[test]
fn validate_rejects_relative_models_dir() {
    let config = OpenAsrConfig {
        models_dir: Some(PathBuf::from("relative/models")),
        ..OpenAsrConfig::default()
    };
    let error = config.validate(&registry()).unwrap_err();
    assert!(matches!(
        error,
        ConfigError::InvalidPreference {
            field: "models_dir",
            ..
        }
    ));
}

#[test]
fn validate_accepts_absolute_models_dir_that_does_not_exist_yet() {
    let absolute_path = if cfg!(windows) {
        "D:\\not-yet-created\\openasr-models"
    } else {
        "/mnt/not-yet-created/openasr-models"
    };
    let config = OpenAsrConfig {
        models_dir: Some(PathBuf::from(absolute_path)),
        ..OpenAsrConfig::default()
    };
    config.validate(&registry()).unwrap();
}

#[test]
fn voice_id_segmenter_preference_has_stable_wire_values() {
    assert_eq!(
        serde_json::to_string(&VoiceIdSegmenterPreference::Auto).unwrap(),
        "\"auto\""
    );
    assert_eq!(
        serde_json::to_string(&VoiceIdSegmenterPreference::Segmentation3_0).unwrap(),
        "\"segmentation_3_0\""
    );
    assert_eq!(
        serde_json::from_str::<VoiceIdSegmenterPreference>("\"segmentation_3_0\"").unwrap(),
        VoiceIdSegmenterPreference::Segmentation3_0
    );
}

#[test]
fn voice_id_embedder_preference_has_stable_wire_values() {
    assert_eq!(
        serde_json::to_string(&VoiceIdEmbedderPreference::ReDimNet2).unwrap(),
        "\"redimnet2\""
    );
    let legacy: Preferences = serde_json::from_str(r#"{"version":1}"#).unwrap();
    assert_eq!(
        legacy.voice_id_embedder,
        VoiceIdEmbedderPreference::ReDimNet2
    );
}

#[test]
fn process_download_source_overrides_saved_value_only_for_downloads() {
    let config = OpenAsrConfig {
        download_source: DownloadSourcePref::pinned(DownloadSource::Hf),
        ..OpenAsrConfig::default()
    };
    for (raw, expected) in [
        (Some("china"), DownloadSourcePref::auto_region(true)),
        (None, config.download_source.clone()),
    ] {
        crate::test_process_env::with_test_process_env(
            [("OPENASR_DOWNLOAD_SOURCE", raw.map(std::ffi::OsString::from))],
            || {
                assert_eq!(config.effective_download_source(), expected);
                assert_eq!(
                    config.download_source,
                    DownloadSourcePref::pinned(DownloadSource::Hf)
                );
            },
        );
    }
}

#[test]
fn retired_embedder_preference_preserves_config_and_saved_value() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join("config.json");
    let original = r#"{"preferences":{"voice_id_embedder":"wespeaker","word_timestamps":true}}"#;
    std::fs::write(&path, original).unwrap();
    let document = load_config_document(home.path()).unwrap();
    assert!(document.preferences.word_timestamps);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
    assert_eq!(
        document.preferences.voice_id_embedder,
        VoiceIdEmbedderPreference::Unknown("wespeaker".to_owned())
    );
    save_config_document(home.path(), &document).unwrap();
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(saved["preferences"]["voice_id_embedder"], "wespeaker");
}

#[test]
fn unprepared_legacy_retention_keeps_the_custom_models_dir() {
    let home = tempfile::tempdir().unwrap();
    let models = home.path().join("elsewhere");
    let contents = serde_json::json!({
        "models_dir": models,
        "preferences": { "history_retention": "never" },
    });
    std::fs::write(config_path(home.path()), contents.to_string()).unwrap();
    let config = load_config(home.path()).unwrap();
    assert_eq!(models_dir(home.path(), &config), models);
}
