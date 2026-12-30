use super::*;
use std::fs;

#[test]
fn closed_stderr_does_not_turn_catalog_diagnostics_into_a_panic() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let home = tempfile::tempdir().unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "registry::tests::catalog::closed_stderr_catalog_child",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("OPENASR_CATALOG_STDERR_CHILD", home.path())
        .env("OPENASR_HOME", home.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    child.stdin.take().unwrap().write_all(b"go").unwrap();
    let started = std::time::Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() > std::time::Duration::from_secs(15) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("closed stderr catalog child timed out");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    assert!(
        status.success(),
        "catalog loading failed with closed stderr: {status}"
    );
    assert_eq!(
        fs::read(home.path().join("catalog-child-complete")).unwrap(),
        b"verified"
    );
}

#[test]
#[ignore = "isolated child of closed_stderr_does_not_turn_catalog_diagnostics_into_a_panic"]
fn closed_stderr_catalog_child() {
    use std::io::Read;
    let home = PathBuf::from(std::env::var_os("OPENASR_CATALOG_STDERR_CHILD").unwrap());
    let mut barrier = [0; 2];
    std::io::stdin().read_exact(&mut barrier).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&catalog_json()).unwrap();
    value["models"][0]["kind"] = serde_json::json!("future-asr-model-v999");
    let contents = serde_json::to_string(&value).unwrap();
    let filtered = parse_model_catalog(&contents, "closed-stderr-fixture").unwrap();
    assert_eq!(filtered.models.len(), 1);
    assert_eq!(filtered.models[0].id, "moonshine-base");
    value["schema_version"] = serde_json::json!(999);
    assert!(parse_model_catalog(&serde_json::to_string(&value).unwrap(), "invalid").is_err());
    // Exercise the real signature-verified embedded catalog and its normal
    // compatibility filtering too, rather than bypassing catalog security.
    assert!(
        !load_embedded_signed_catalog(&home)
            .unwrap()
            .models
            .is_empty()
    );
    fs::write(home.join("catalog-child-complete"), b"verified").unwrap();
}

fn catalog_json() -> String {
    r#"{
  "schema_version": 1,
  "generated_at": "2026-05-31T00:00:00Z",
  "catalog_url": "https://catalog.openasr.org/v1/catalog.json",
  "models": [
    {
      "id": "moonshine-tiny",
      "kind": "asr-model",
      "display_name": "Moonshine Tiny",
      "family": "moonshine",
      "speaker_source": "external",
      "aliases": ["moonshine", "ambiguous-family"],
      "pull_alias": "moonshine",
      "size": "tiny",
      "languages": ["en"],
      "vendor": "Useful Sensors",
      "license": "MIT",
      "license_url": "https://huggingface.co/UsefulSensors/moonshine-tiny",
      "license_class": "permissive",
      "hf_repo": "OpenASR/moonshine-tiny",
      "hf_revision": "0123456789abcdef0123456789abcdef01234567",
      "public": true,
      "min_cli_version": "0.1.0",
      "recommended_quant": "q8_0",
      "pull_recommended": "moonshine-tiny:q8",
      "prose": {
        "tagline": "Small English ASR",
        "overview": ["Tiny model"],
        "highlights": ["fast"]
      },
      "quants": [
        {
          "quant": "fp16",
          "suffix": "fp16",
          "pull": "moonshine-tiny:fp16",
          "filename": "moonshine-tiny-fp16.oasr",
          "url": "https://huggingface.co/OpenASR/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-fp16.oasr",
          "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
          "size_bytes": 20,
          "recommended": false,
          "perf": { "rtf_cpu": 0.2, "rtf_metal": 0.1, "peak_rss_bytes": 1000, "jfk_wer_vs_fp16": 0.0 }
        },
        {
          "quant": "q8_0",
          "suffix": "q8",
          "pull": "moonshine-tiny:q8",
          "filename": "moonshine-tiny-q8_0.oasr",
          "url": "https://huggingface.co/OpenASR/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-q8_0.oasr",
          "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
          "size_bytes": 10,
          "recommended": true,
          "perf": { "rtf_cpu": 0.1, "rtf_metal": 0.05, "peak_rss_bytes": 800, "jfk_wer_vs_fp16": 0.01 }
        }
      ]
    },
    {
      "id": "moonshine-base",
      "kind": "asr-model",
      "display_name": "Moonshine Base",
      "family": "moonshine",
      "aliases": ["moonshine", "ambiguous-family"],
      "pull_alias": "moonshine",
      "size": "base",
      "languages": ["en"],
      "vendor": "Useful Sensors",
      "license": "MIT",
      "license_url": "https://huggingface.co/UsefulSensors/moonshine-base",
      "license_class": "permissive",
      "hf_repo": "OpenASR/moonshine-base",
      "hf_revision": "0123456789abcdef0123456789abcdef01234567",
      "public": true,
      "min_cli_version": "0.1.0",
      "recommended_quant": "q8_0",
      "pull_recommended": "moonshine-base:q8",
      "quants": [
        {
          "quant": "q8_0",
          "suffix": "q8",
          "pull": "moonshine-base:q8",
          "filename": "moonshine-base-q8_0.oasr",
          "url": "https://huggingface.co/OpenASR/moonshine-base/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-base-q8_0.oasr",
          "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
          "size_bytes": 30,
          "recommended": true
        }
      ]
    }
  ]
}"#
    .to_string()
}

fn catalog_json_with_first_fp16_mirror(source: &str, url: &str) -> String {
    catalog_json().replace(
        r#""url": "https://huggingface.co/OpenASR/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-fp16.oasr",
          "sha256":"#,
        &format!(
            r#""url": "https://huggingface.co/OpenASR/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-fp16.oasr",
          "mirrors": [{{"source": "{source}", "url": "{url}"}}],
          "sha256":"#
        ),
    )
}

fn alias_contract_catalog() -> ModelCatalog {
    ModelCatalog {
        schema_version: 1,
        generated_at: "2026-06-04T00:00:00Z".to_string(),
        catalog_url: "fixture".to_string(),
        backends: Vec::new(),
        execution_approvals: None,
        language_labels: std::collections::BTreeMap::new(),
        models: vec![
            alias_contract_model(
                "qwen3-asr-0.6b",
                "Qwen3-ASR 0.6B",
                "qwen",
                &["qwen3", "qwen3-asr"],
                Some("qwen3"),
                "0.6b",
                true,
            ),
            alias_contract_model(
                "qwen3-asr-1.7b",
                "Qwen3-ASR 1.7B",
                "qwen",
                &["qwen3", "qwen3-asr"],
                Some("qwen3"),
                "1.7b",
                true,
            ),
            alias_contract_model(
                "whisper-small",
                "Whisper Small",
                "whisper",
                &[],
                Some("whisper-small"),
                "small",
                true,
            ),
        ],
    }
}

fn alias_contract_model(
    id: &str,
    display_name: &str,
    family: &str,
    aliases: &[&str],
    pull_alias: Option<&str>,
    size: &str,
    public: bool,
) -> CatalogModel {
    let revision = "0123456789abcdef0123456789abcdef01234567";
    CatalogModel {
        id: id.to_string(),
        kind: CatalogModelKind::AsrModel,
        capability: None,
        experimental: false,
        display_name: display_name.to_string(),
        family: family.to_string(),
        aliases: aliases.iter().map(|alias| (*alias).to_string()).collect(),
        pull_alias: pull_alias.map(ToOwned::to_owned),
        size: size.to_string(),
        languages: vec!["en".to_string(), "zh".to_string()],
        language_mode: None,
        language_default: None,
        source_langs: Vec::new(),
        target_langs: Vec::new(),
        vendor: None,
        license: "Apache-2.0".to_string(),
        license_url: "https://example.invalid/license".to_string(),
        license_class: LicenseClass::Permissive,
        hf_repo: format!("OpenASR/{id}"),
        hf_revision: revision.to_string(),
        public,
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
        quants: vec![
            alias_contract_quant(id, "fp16", "fp16", revision),
            alias_contract_quant(id, "q8_0", "q8", revision),
            alias_contract_quant(id, "q4_k", "q4", revision),
        ],
    }
}

fn alias_contract_quant(id: &str, quant: &str, suffix: &str, revision: &str) -> CatalogQuant {
    let peak_rss_bytes = match canonical_quant_tag(quant) {
        "fp16" => 16_u64 * 1024 * 1024 * 1024,
        "q8_0" => 8_u64 * 1024 * 1024 * 1024,
        "q4_k" => 4_u64 * 1024 * 1024 * 1024,
        _ => 0,
    };
    CatalogQuant {
        quant: quant.to_string(),
        suffix: suffix.to_string(),
        pull: format!("{id}:{suffix}"),
        filename: format!("{id}-{quant}.oasr"),
        url: format!("https://huggingface.co/OpenASR/{id}/resolve/{revision}/{id}-{quant}.oasr"),
        mirrors: Vec::new(),
        sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
        size_bytes: 1,
        recommended: quant == "q8_0",
        perf: Some(CatalogQuantPerf {
            rtf_cpu: None,
            rtf_metal: None,
            peak_rss_bytes: Some(peak_rss_bytes),
            jfk_wer_vs_fp16: None,
        }),
    }
}

fn resolve_contract_pull(catalog: &ModelCatalog, reference: &str) -> ResolvedCatalogPull {
    resolve_catalog_pull(
        catalog,
        &CatalogPullRequest {
            reference: reference.to_string(),
            quant: None,
            size: None,
        },
    )
    .unwrap()
}

fn without_qwen_per_model_aliases(mut catalog: ModelCatalog) -> ModelCatalog {
    for model in &mut catalog.models {
        if model.family == "qwen" {
            model.aliases.clear();
            model.pull_alias = None;
        }
    }
    catalog
}

fn runtime_variant_card(id: &str, quantization: &str) -> ModelCard {
    let mut card = test_model_card(id);
    card.family = Some(id.to_string());
    card.default_variant = Some("published".to_string());
    card.variant = Some(ModelVariantMetadata {
        tag: "published".to_string(),
        format: "oasr".to_string(),
        quantization: Some(quantization.to_string()),
        role: Some("default".to_string()),
    });
    card
}

fn capability_pack_model(id: &str, role: CatalogCapabilityRole) -> CatalogModel {
    capability_pack_model_with_feature(id, CATALOG_FEATURE_SPEAKER_DIARIZATION, role)
}

fn capability_pack_model_with_feature(
    id: &str,
    feature: &str,
    role: CatalogCapabilityRole,
) -> CatalogModel {
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let mut model = alias_contract_model(id, id, id, &[], None, "embedder", true);
    model.kind = CatalogModelKind::CapabilityPack;
    model.capability = Some(CatalogCapability {
        feature: feature.to_string(),
        role,
    });
    model.recommended_quant = "f32".to_string();
    model.pull_recommended = format!("{id}:f32");
    model.quants = vec![alias_contract_quant(id, "f32", "f32", revision)];
    model
}

fn translation_model(id: &str, public: bool) -> CatalogModel {
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let mut model = alias_contract_model(
        id,
        "Translation Model Fixture",
        "translator-test",
        &[],
        None,
        "test",
        public,
    );
    model.kind = CatalogModelKind::TranslationModel;
    model.experimental = true;
    model.languages = vec!["en".to_string(), "zh".to_string()];
    model.source_langs = vec!["zh".to_string()];
    model.target_langs = vec!["en".to_string()];
    model.recommended_quant = "q4_k_m".to_string();
    model.pull_recommended = format!("{id}:q4km");
    model.quants = vec![alias_contract_quant(id, "q4_k_m", "q4km", revision)];
    model
}

#[test]
fn catalog_parser_resolves_id_quant_suffix() {
    let catalog = parse_model_catalog(&catalog_json(), "fixture").unwrap();

    let resolved = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "moonshine-tiny:q8".to_string(),
            quant: None,
            size: None,
        },
    )
    .unwrap();

    assert_eq!(resolved.model_id, "moonshine-tiny");
    assert_eq!(resolved.quant, "q8_0");
    assert_eq!(resolved.suffix, "q8");
    assert_eq!(resolved.pull, "moonshine-tiny:q8");
    assert_eq!(resolved.license_class, LicenseClass::Permissive);
    assert_eq!(
        catalog.models[0].speaker_source,
        Some(CatalogSpeakerSource::External)
    );
}

#[test]
fn catalog_parser_defaults_missing_kind_to_asr_model() {
    let contents = catalog_json().replace("      \"kind\": \"asr-model\",\n", "");

    let catalog = parse_model_catalog(&contents, "fixture").unwrap();

    assert!(
        catalog
            .models
            .iter()
            .all(|model| model.kind == CatalogModelKind::AsrModel)
    );
    assert!(catalog.models.iter().all(CatalogModel::is_market_listed));
}

#[test]
fn catalog_capability_packs_are_not_market_listed_but_are_feature_queryable() {
    let mut catalog = alias_contract_catalog();
    catalog.models.push(capability_pack_model(
        "redimnet2-b6-cn",
        CatalogCapabilityRole::SpeakerEmbedder,
    ));

    super::validate_model_catalog(&catalog, "https://catalog.openasr.org/v1/catalog.json").unwrap();

    let asr_model = catalog
        .models
        .iter()
        .find(|model| model.id == "qwen3-asr-0.6b")
        .unwrap();
    let capability_pack = catalog
        .models
        .iter()
        .find(|model| model.id == "redimnet2-b6-cn")
        .unwrap();
    assert!(asr_model.is_market_listed());
    assert!(!capability_pack.is_market_listed());

    let packs = catalog.capability_packs_for_feature(CATALOG_FEATURE_SPEAKER_DIARIZATION);
    assert_eq!(packs.len(), 1);
    assert_eq!(packs[0].id, "redimnet2-b6-cn");
}

#[test]
fn catalog_kind_matrix_controls_market_listing() {
    let mut catalog = alias_contract_catalog();
    catalog.models.push(capability_pack_model(
        "redimnet2-b6-cn",
        CatalogCapabilityRole::SpeakerEmbedder,
    ));
    catalog
        .models
        .push(translation_model("translator-test", true));
    catalog
        .models
        .push(translation_model("private-translator", false));

    super::validate_model_catalog(&catalog, "https://catalog.openasr.org/v1/catalog.json").unwrap();

    let mut market_ids: Vec<_> = catalog
        .models
        .iter()
        .filter(|model| model.is_market_listed())
        .map(|model| model.id.as_str())
        .collect();
    market_ids.sort_unstable();

    assert_eq!(
        market_ids,
        vec![
            "qwen3-asr-0.6b",
            "qwen3-asr-1.7b",
            "translator-test",
            "whisper-small",
        ]
    );
}

// ---- forward-compatible catalog loading: unknown taxonomy values hide the
// affected entry instead of rejecting the whole catalog; unknown language
// codes are always tolerated verbatim. See docs/RELEASING.md#catalog-compatibility.

#[test]
fn filter_hides_model_with_unrecognized_kind_but_keeps_the_rest() {
    let mut catalog = alias_contract_catalog();
    catalog.models[0].kind = CatalogModelKind::Unknown;
    let hidden_id = catalog.models[0].id.clone();
    let kept_ids: Vec<_> = catalog.models[1..]
        .iter()
        .map(|model| model.id.clone())
        .collect();

    let notes = super::filter_forward_compatible_catalog(&mut catalog);

    assert!(!catalog.models.iter().any(|model| model.id == hidden_id));
    for id in kept_ids {
        assert!(catalog.models.iter().any(|model| model.id == id));
    }
    assert!(
        notes
            .iter()
            .any(|note| note.contains(&hidden_id) && note.contains("kind")),
        "{notes:?}"
    );
    // The rest of the catalog still loads and validates.
    super::validate_model_catalog(&catalog, "https://catalog.openasr.org/v1/catalog.json").unwrap();
}

#[test]
fn filter_hides_model_with_unrecognized_license_class_but_keeps_the_rest() {
    let mut catalog = alias_contract_catalog();
    catalog.models[1].license_class = LicenseClass::Unknown;
    let hidden_id = catalog.models[1].id.clone();

    let notes = super::filter_forward_compatible_catalog(&mut catalog);

    assert!(!catalog.models.iter().any(|model| model.id == hidden_id));
    assert_eq!(catalog.models.len(), 2);
    assert!(
        notes
            .iter()
            .any(|note| note.contains(&hidden_id) && note.contains("license_class")),
        "{notes:?}"
    );
}

#[test]
fn filter_hides_capability_pack_with_unrecognized_role_but_keeps_asr_models() {
    let mut catalog = alias_contract_catalog();
    catalog.models.push(capability_pack_model(
        "future-embedder",
        CatalogCapabilityRole::Unknown,
    ));

    let notes = super::filter_forward_compatible_catalog(&mut catalog);

    assert!(
        !catalog
            .models
            .iter()
            .any(|model| model.id == "future-embedder")
    );
    assert_eq!(catalog.models.len(), 3);
    assert!(notes.iter().any(|note| note.contains("future-embedder")));
    // Every ASR model from the original fixture survived untouched.
    for id in ["qwen3-asr-0.6b", "qwen3-asr-1.7b", "whisper-small"] {
        assert!(catalog.models.iter().any(|model| model.id == id));
    }
}

#[test]
fn filter_never_touches_unrecognized_language_codes() {
    // Unlike kind/license_class/capability role, `languages` is a plain
    // Vec<String> with no enum -- a code this build has never heard of must
    // survive filtering untouched (it is a data anomaly for NOTHING to
    // filter; display falls back to the raw code elsewhere).
    let mut catalog = alias_contract_catalog();
    catalog.models[0]
        .languages
        .push("zh-mars-colony".to_string());

    let notes = super::filter_forward_compatible_catalog(&mut catalog);

    assert!(notes.is_empty());
    assert_eq!(catalog.models.len(), 3);
    assert!(
        catalog.models[0]
            .languages
            .contains(&"zh-mars-colony".to_string())
    );
}

#[test]
fn catalog_parser_accepts_unknown_top_level_and_model_fields() {
    // Forward compat for unrecognized JSON keys: neither `ModelCatalog` nor
    // `CatalogModel` declare `#[serde(deny_unknown_fields)]`, so a future
    // field this build doesn't know about must be silently ignored, not
    // reject the catalog.
    let mut value: serde_json::Value = serde_json::from_str(&catalog_json()).unwrap();
    value["a_future_top_level_field"] = serde_json::json!("unexpected");
    value["models"][0]["a_future_model_field"] = serde_json::json!({"nested": true});
    let contents = serde_json::to_string(&value).unwrap();

    let catalog = parse_model_catalog(&contents, "fixture")
        .expect("unrecognized fields must be ignored, not fail the parse");
    assert_eq!(catalog.models.len(), 2);
}

#[test]
fn catalog_parser_hides_unrecognized_model_kind_via_full_parse_pipeline() {
    // End-to-end: an unrecognized `kind` string in the wire JSON must not
    // fail `parse_model_catalog` at all -- the model is silently dropped and
    // the rest of the catalog parses and validates normally. Before this fix,
    // `serde_json::from_str::<ModelCatalog>` errored on the very first
    // unrecognized enum string, rejecting the ENTIRE catalog.
    let contents = catalog_json().replacen(
        "\"kind\": \"asr-model\",",
        "\"kind\": \"future-model-kind\",",
        1,
    );

    let catalog = parse_model_catalog(&contents, "fixture")
        .expect("an unrecognized model kind must hide that model, not fail the whole parse");
    assert_eq!(catalog.models.len(), 1);
    assert_eq!(catalog.models[0].id, "moonshine-base");
}

#[test]
fn mixed_signed_catalog_is_readable_before_schema_filtering_by_released_clients() {
    // Frozen v0.2.4 through v0.2.10 wire type. In particular, revision and
    // headers are required even for entries the reader will subsequently hide.
    #[derive(serde::Deserialize, serde::Serialize)]
    struct ReleasedHostAbi {
        schema_version: u32,
        fingerprint: String,
        target: String,
        crt: String,
        #[serde(default)]
        toolchain: String,
        #[serde(default)]
        compile_flags_sha256: String,
        ggml_backend_api_version: u32,
        ggml_revision: String,
        ggml_headers_sha256: String,
        openasr_ffi_sha256: String,
        #[serde(default)]
        openasr_extension_sha256: String,
    }
    #[derive(serde::Deserialize)]
    struct ReleasedBackend {
        id: String,
        host_abi: ReleasedHostAbi,
    }
    #[derive(serde::Deserialize)]
    struct ReleasedCatalog {
        models: Vec<CatalogModel>,
        backends: Vec<ReleasedBackend>,
    }

    let mut mixed: ModelCatalog =
        serde_json::from_str(&catalog_json_with_backends(&valid_hip_backend_json())).unwrap();
    let mut old = mixed.backends[0].clone();
    old.id = "legacy-hip".into();
    old.host_abi.schema_version = 3;
    old.host_abi.ggml_host_surface_sha256.clear();
    old.host_abi.fingerprint = BACKEND_SHA_B.into();
    mixed.backends.push(old);
    let contents = serde_json::to_string(&mixed).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("mixed.json");
    crate::testing::write_local_dev_signed_catalog(&path, &contents, 1);
    let source = format!("file://{}", path.display());
    let current = load_model_catalog(Some(&source), temp.path().join("home")).unwrap();
    assert_eq!(current.backends.len(), 1);
    assert_eq!(current.backends[0].id, "hip-radeon");
    let mut released: ReleasedCatalog = serde_json::from_str(&contents).unwrap();
    assert_eq!(released.models.len(), current.models.len());
    assert_eq!(released.backends.len(), 2);
    released
        .backends
        .retain(|entry| entry.host_abi.schema_version == 3);
    assert_eq!(released.backends.len(), 1);
    assert_eq!(released.backends[0].id, "legacy-hip");

    for field in ["ggml_revision", "ggml_headers_sha256"] {
        let mut malformed = serde_json::to_value(&mixed).unwrap();
        malformed["backends"][0]["host_abi"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(serde_json::from_value::<ReleasedCatalog>(malformed).is_err());
    }
}

#[test]
fn catalog_rejects_invalid_surface_or_revision_provenance() {
    let contents = catalog_json_with_backends(&valid_hip_backend_json());
    for (field, value) in [
        ("ggml_revision", "".to_string()),
        ("ggml_revision", "z".repeat(40)),
        ("ggml_headers_sha256", "z".repeat(64)),
        ("ggml_host_surface_sha256", "0".repeat(63)),
        ("ggml_host_surface_sha256", "A".repeat(64)),
    ] {
        let mut invalid: serde_json::Value = serde_json::from_str(&contents).unwrap();
        invalid["backends"][0]["host_abi"][field] = value.into();
        let error = parse_model_catalog(&invalid.to_string(), "fixture").unwrap_err();
        assert!(error.to_string().contains(field));
    }
    let mut missing: serde_json::Value = serde_json::from_str(&contents).unwrap();
    missing["backends"][0]["host_abi"]
        .as_object_mut()
        .unwrap()
        .remove("ggml_host_surface_sha256");
    assert!(parse_model_catalog(&missing.to_string(), "fixture").is_err());
}

#[test]
fn catalog_abi_filter_summarizes_repeated_mismatches_per_load() {
    let contents = catalog_json_with_backends(&valid_hip_backend_json());
    let original: ModelCatalog = serde_json::from_str(&contents).unwrap();
    let mut fixture = original.clone();
    for index in 0..700 {
        let mut backend = original.backends[0].clone();
        backend.id = format!("old-backend-{index}");
        backend.host_abi.schema_version = 2;
        fixture.backends.push(backend);
    }
    for _ in 0..2 {
        let mut catalog = fixture.clone();
        let notes = super::filter_forward_compatible_catalog(&mut catalog);
        assert_eq!(catalog.backends.len(), 1);
        assert_eq!(catalog.backends[0].id, "hip-radeon");
        assert_eq!(notes.len(), 1, "one summary per load, not per backend");
        assert!(notes[0].contains("700 backend packs"), "{notes:?}");
        assert!(notes[0].contains("2: 700"), "{notes:?}");
        assert!(notes[0].contains(&format!("supports {BACKEND_HOST_ABI_SCHEMA_VERSION}")));
        super::validate_model_catalog(&catalog, "fixture").unwrap();
    }
    let parsed = parse_model_catalog(&serde_json::to_string(&fixture).unwrap(), "fixture").unwrap();
    assert_eq!(parsed.backends.len(), 1);
}

#[test]
fn catalog_abi_summary_keeps_other_compatibility_diagnostics() {
    let contents = catalog_json_with_backends(&valid_hip_backend_json());
    let mut catalog: ModelCatalog = serde_json::from_str(&contents).unwrap();
    for schema in [2, BACKEND_HOST_ABI_SCHEMA_VERSION + 1] {
        let mut backend = catalog.backends[0].clone();
        backend.id = format!("other-schema-{schema}");
        backend.host_abi.schema_version = schema;
        catalog.backends.push(backend);
    }
    let mut unknown = catalog.backends[0].clone();
    unknown.id = "future-vendor".to_string();
    unknown.vendor = CatalogBackendVendor::Unknown;
    catalog.backends.push(unknown);
    let notes = super::filter_forward_compatible_catalog(&mut catalog);
    assert_eq!(catalog.backends.len(), 1);
    assert_eq!(notes.len(), 2);
    assert!(notes.iter().any(|note| note.contains("future-vendor")));
    let summary = notes
        .iter()
        .find(|note| note.contains("2 backend packs"))
        .unwrap();
    assert!(summary.contains("2: 1"));
    assert!(summary.contains(&format!("{}: 1", BACKEND_HOST_ABI_SCHEMA_VERSION + 1)));
}

#[test]
fn catalog_parser_hides_backend_with_unrecognized_vendor_via_full_parse_pipeline() {
    let backends = format!(
        "{},\n{}",
        valid_hip_backend_json(),
        valid_hip_backend_json()
            .replace(
                "\"id\": \"hip-radeon\"",
                "\"id\": \"future-vendor-backend\""
            )
            .replace("\"vendor\": \"hip\"", "\"vendor\": \"future-vendor\"")
    );
    let contents = catalog_json_with_backends(&backends);

    let catalog = parse_model_catalog(&contents, "fixture")
        .expect("an unrecognized backend vendor must hide that backend, not fail the whole parse");
    assert_eq!(catalog.backends.len(), 1);
    assert_eq!(catalog.backends[0].id, "hip-radeon");
}

#[test]
fn catalog_parser_hides_backend_with_unrecognized_file_role_via_full_parse_pipeline() {
    let backends = format!(
        "{},\n{}",
        valid_hip_backend_json(),
        valid_hip_backend_json()
            .replace("\"id\": \"hip-radeon\"", "\"id\": \"future-role-backend\"")
            .replace("\"role\": \"archive\"", "\"role\": \"future-file-role\"")
    );
    let contents = catalog_json_with_backends(&backends);

    let catalog = parse_model_catalog(&contents, "fixture").expect(
        "an unrecognized backend file role must hide the whole pack, not fail the whole parse",
    );
    assert_eq!(catalog.backends.len(), 1);
    assert_eq!(catalog.backends[0].id, "hip-radeon");
}

#[test]
fn catalog_translation_model_requires_translation_metadata() {
    let mut catalog = alias_contract_catalog();
    let mut model = translation_model("translator-test", true);
    model.source_langs.clear();
    catalog.models.push(model);

    let error =
        super::validate_model_catalog(&catalog, "https://catalog.openasr.org/v1/catalog.json")
            .unwrap_err()
            .to_string();

    assert!(error.contains("source_langs"));
    assert!(error.contains("must not be empty"));
}

#[test]
fn catalog_translation_model_rejects_one_letter_language_code() {
    let mut catalog = alias_contract_catalog();
    let mut model = translation_model("translator-test", true);
    model.source_langs = vec!["z".to_string()];
    catalog.models.push(model);

    let error =
        super::validate_model_catalog(&catalog, "https://catalog.openasr.org/v1/catalog.json")
            .unwrap_err()
            .to_string();

    assert!(error.contains("source_langs"));
    assert!(error.contains("invalid language code 'z'"));
}

#[test]
fn catalog_non_translation_model_rejects_translation_metadata() {
    let mut catalog = alias_contract_catalog();
    catalog.models[0].source_langs = vec!["zh".to_string()];
    catalog.models[0].target_langs = vec!["en".to_string()];

    let error =
        super::validate_model_catalog(&catalog, "https://catalog.openasr.org/v1/catalog.json")
            .unwrap_err()
            .to_string();

    assert!(error.contains("translation metadata"));
    assert!(error.contains("not translation-model"));
}

#[test]
fn speaker_diarization_required_pack_is_redimnet_only() {
    let mut catalog = alias_contract_catalog();
    assert!(
        catalog
            .speaker_diarization_required_embedder_pack()
            .is_none(),
        "no embedder pack present"
    );

    catalog.models.push(capability_pack_model(
        "pyannote-segmentation-3.0",
        CatalogCapabilityRole::SpeakerSegmenter,
    ));
    assert!(
        catalog
            .speaker_diarization_required_embedder_pack()
            .is_none(),
        "segmenter alone is not an embedder"
    );

    catalog.models.push(capability_pack_model(
        "redimnet2-b6-cn",
        CatalogCapabilityRole::SpeakerEmbedder,
    ));
    let pack = catalog
        .speaker_diarization_required_embedder_pack()
        .expect("ReDimNet2-B6 required pack");
    assert_eq!(pack.id, "redimnet2-b6-cn");
}

#[test]
fn word_timestamps_forced_aligner_pack_selects_the_aligner_capability_pack() {
    let mut catalog = alias_contract_catalog();
    catalog.models.push(capability_pack_model(
        "redimnet2-b6-cn",
        CatalogCapabilityRole::SpeakerEmbedder,
    ));
    catalog.models.push(capability_pack_model_with_feature(
        "qwen3-forced-aligner-0.6b",
        CATALOG_FEATURE_WORD_TIMESTAMPS,
        CatalogCapabilityRole::ForcedAligner,
    ));

    let aligner = catalog
        .word_timestamps_forced_aligner_pack()
        .expect("forced-aligner capability pack");
    assert_eq!(aligner.id, "qwen3-forced-aligner-0.6b");
}

#[test]
fn word_timestamps_forced_aligner_pack_is_none_when_absent() {
    let mut catalog = alias_contract_catalog();
    catalog.models.push(capability_pack_model(
        "redimnet2-b6-cn",
        CatalogCapabilityRole::SpeakerEmbedder,
    ));

    assert!(catalog.word_timestamps_forced_aligner_pack().is_none());
}

#[test]
fn word_timestamps_forced_aligner_pack_ignores_staged_non_public_entries() {
    let mut catalog = alias_contract_catalog();
    let mut staged = capability_pack_model_with_feature(
        "qwen3-forced-aligner-0.6b",
        CATALOG_FEATURE_WORD_TIMESTAMPS,
        CatalogCapabilityRole::ForcedAligner,
    );
    staged.public = false;
    catalog.models.push(staged);

    assert!(catalog.word_timestamps_forced_aligner_pack().is_none());
}

#[test]
fn punctuation_restorer_pack_selects_the_punctuation_capability_pack() {
    let mut catalog = alias_contract_catalog();
    catalog.models.push(capability_pack_model_with_feature(
        "firered-punc",
        CATALOG_FEATURE_PUNCTUATION,
        CatalogCapabilityRole::PunctuationRestorer,
    ));

    let pack = catalog
        .punctuation_restorer_pack()
        .expect("punctuation capability pack");
    assert_eq!(pack.id, "firered-punc");
}

#[test]
fn punctuation_restorer_pack_ignores_staged_non_public_entries() {
    let mut catalog = alias_contract_catalog();
    let mut staged = capability_pack_model_with_feature(
        "firered-punc",
        CATALOG_FEATURE_PUNCTUATION,
        CatalogCapabilityRole::PunctuationRestorer,
    );
    staged.public = false;
    catalog.models.push(staged);

    assert!(catalog.punctuation_restorer_pack().is_none());
}

#[test]
fn catalog_capability_pack_requires_capability_metadata() {
    let mut catalog = alias_contract_catalog();
    let mut pack = capability_pack_model("redimnet2-b6-cn", CatalogCapabilityRole::SpeakerEmbedder);
    pack.capability = None;
    catalog.models.push(pack);

    let error =
        super::validate_model_catalog(&catalog, "https://catalog.openasr.org/v1/catalog.json")
            .unwrap_err()
            .to_string();

    assert!(error.contains("kind capability-pack"));
    assert!(error.contains("no capability metadata"));
}

#[test]
fn catalog_asr_model_rejects_capability_metadata() {
    let mut catalog = alias_contract_catalog();
    catalog.models[0].capability = Some(CatalogCapability {
        feature: CATALOG_FEATURE_SPEAKER_DIARIZATION.to_string(),
        role: CatalogCapabilityRole::SpeakerEmbedder,
    });

    let error =
        super::validate_model_catalog(&catalog, "https://catalog.openasr.org/v1/catalog.json")
            .unwrap_err()
            .to_string();

    assert!(error.contains("capability metadata"));
    assert!(error.contains("asr-model"));
}

#[test]
fn canonical_quant_tag_maps_release_aliases_to_disk_names() {
    assert_eq!(canonical_quant_tag("q8"), "q8_0");
    assert_eq!(canonical_quant_tag("q8_0"), "q8_0");
    assert_eq!(canonical_quant_tag("q4"), "q4_k");
    assert_eq!(canonical_quant_tag("q4_k"), "q4_k");
    assert_eq!(canonical_quant_tag("q4_k_m"), "q4_k");
    assert_eq!(canonical_quant_tag("q3"), "q3_k");
    assert_eq!(canonical_quant_tag("q3_k"), "q3_k");
    assert_eq!(canonical_quant_tag("fp16"), "fp16");
}

#[test]
fn catalog_pull_resolves_series_aliases_and_default_sizes() {
    let catalog = alias_contract_catalog();
    let cases = [
        ("qwen", "qwen3-asr-0.6b", "q8_0", "qwen3-asr-0.6b:q8"),
        ("qwen-asr", "qwen3-asr-0.6b", "q8_0", "qwen3-asr-0.6b:q8"),
        ("qwen3", "qwen3-asr-0.6b", "q8_0", "qwen3-asr-0.6b:q8"),
        ("qwen3-asr", "qwen3-asr-0.6b", "q8_0", "qwen3-asr-0.6b:q8"),
        ("qwen:q8", "qwen3-asr-0.6b", "q8_0", "qwen3-asr-0.6b:q8"),
        (
            "qwen3-asr:q4_k_m",
            "qwen3-asr-0.6b",
            "q4_k",
            "qwen3-asr-0.6b:q4",
        ),
        ("whisper", "whisper-small", "q8_0", "whisper-small:q8"),
        ("whisper-small", "whisper-small", "q8_0", "whisper-small:q8"),
        ("whisper:q8", "whisper-small", "q8_0", "whisper-small:q8"),
        (
            "whisper-small:q8_0",
            "whisper-small",
            "q8_0",
            "whisper-small:q8",
        ),
    ];

    for (reference, model_id, quant, pull) in cases {
        let resolved = resolve_contract_pull(&catalog, reference);
        assert_eq!(resolved.model_id, model_id, "{reference}");
        assert_eq!(resolved.quant, quant, "{reference}");
        assert_eq!(resolved.pull, pull, "{reference}");
    }
}

#[test]
fn catalog_series_taxonomy_resolves_without_per_model_aliases() {
    let catalog = without_qwen_per_model_aliases(alias_contract_catalog());
    for reference in ["qwen", "qwen-asr", "qwen3", "qwen3-asr"] {
        let resolved = resolve_contract_pull(&catalog, reference);
        assert_eq!(resolved.model_id, "qwen3-asr-0.6b", "{reference}");
        assert_eq!(resolved.quant, "q8_0", "{reference}");
        assert_eq!(resolved.pull, "qwen3-asr-0.6b:q8", "{reference}");
    }

    let resolved = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "qwen3-asr".to_string(),
            quant: Some("q4_k_m".to_string()),
            size: Some("1.7b".to_string()),
        },
    )
    .unwrap();

    assert_eq!(resolved.model_id, "qwen3-asr-1.7b");
    assert_eq!(resolved.quant, "q4_k");
    assert_eq!(resolved.pull, "qwen3-asr-1.7b:q4");
}

#[test]
fn runtime_model_ref_uses_catalog_series_and_quant_aliases() {
    let catalog = alias_contract_catalog();
    let cards = vec![
        runtime_variant_card("qwen3-asr-0.6b", "q8_0"),
        runtime_variant_card("qwen3-asr-1.7b", "q8_0"),
        runtime_variant_card("whisper-small", "q8_0"),
    ];
    let cases = [
        ("qwen", "qwen3-asr-0.6b", "q8_0", "qwen3-asr-0.6b:q8"),
        ("qwen:q8", "qwen3-asr-0.6b", "q8_0", "qwen3-asr-0.6b:q8"),
        (
            "qwen-asr:q8_0",
            "qwen3-asr-0.6b",
            "q8_0",
            "qwen3-asr-0.6b:q8",
        ),
        ("qwen3-asr", "qwen3-asr-0.6b", "q8_0", "qwen3-asr-0.6b:q8"),
        ("whisper", "whisper-small", "q8_0", "whisper-small:q8"),
        ("whisper-small", "whisper-small", "q8_0", "whisper-small:q8"),
        ("whisper:q8", "whisper-small", "q8_0", "whisper-small:q8"),
        (
            "whisper-small:q8_0",
            "whisper-small",
            "q8_0",
            "whisper-small:q8",
        ),
        (
            "qwen3-asr:q4_k_m",
            "qwen3-asr-0.6b",
            "q4_k",
            "qwen3-asr-0.6b:q4",
        ),
    ];

    for (reference, model_id, quant, pull) in cases {
        let resolved = resolve_runtime_model_ref(&cards, Some(&catalog), reference).unwrap();
        assert_eq!(
            resolved.source,
            RuntimeModelRefSource::Catalog,
            "{reference}"
        );
        assert_eq!(resolved.model_id, model_id, "{reference}");
        assert_eq!(resolved.quant.as_deref(), Some(quant), "{reference}");
        assert_eq!(
            resolved.runtime_model_id,
            format!("{model_id}:{quant}"),
            "{reference}"
        );
        assert_eq!(resolved.pull.as_deref(), Some(pull), "{reference}");
        assert_eq!(resolved.card.unwrap().id, model_id, "{reference}");
    }
}

#[test]
fn runtime_model_ref_falls_back_to_registry_variant_refs() {
    let catalog = alias_contract_catalog();
    let cards = vec![runtime_variant_card("qwen3-asr-0.6b", "q8_0")];

    let resolved =
        resolve_runtime_model_ref(&cards, Some(&catalog), "qwen3-asr-0.6b:published").unwrap();

    assert_eq!(resolved.source, RuntimeModelRefSource::Registry);
    assert_eq!(resolved.model_id, "qwen3-asr-0.6b");
    assert_eq!(resolved.quant.as_deref(), Some("q8_0"));
    assert_eq!(resolved.runtime_model_id, "qwen3-asr-0.6b:q8_0");
    assert_eq!(resolved.pull, None);
}

#[test]
fn catalog_pull_size_option_overrides_series_default_size() {
    let catalog = alias_contract_catalog();

    let resolved = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "qwen".to_string(),
            quant: None,
            size: Some("1.7b".to_string()),
        },
    )
    .unwrap();

    assert_eq!(resolved.model_id, "qwen3-asr-1.7b");
    assert_eq!(resolved.pull, "qwen3-asr-1.7b:q8");
}

#[test]
fn catalog_pull_treats_reference_and_option_quant_aliases_as_equivalent() {
    let catalog = alias_contract_catalog();

    let resolved = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "qwen:q4_k_m".to_string(),
            quant: Some("q4".to_string()),
            size: None,
        },
    )
    .unwrap();

    assert_eq!(resolved.model_id, "qwen3-asr-0.6b");
    assert_eq!(resolved.quant, "q4_k");
    assert_eq!(resolved.pull, "qwen3-asr-0.6b:q4");
}

#[test]
fn catalog_pull_reports_quant_conflicts_after_alias_normalization() {
    let catalog = alias_contract_catalog();

    let error = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "qwen:q8".to_string(),
            quant: Some("q4_k_m".to_string()),
            size: None,
        },
    )
    .unwrap_err()
    .to_string();

    assert!(error.contains("Conflicting quant selection"));
    assert!(error.contains("q8"));
    assert!(error.contains("q4_k_m"));
}

#[test]
fn catalog_quant_recommendation_keeps_catalog_default_when_it_fits() {
    let catalog = alias_contract_catalog();
    let model = catalog
        .models
        .iter()
        .find(|model| model.id == "qwen3-asr-0.6b")
        .unwrap();

    let quant = recommend_catalog_quant(
        model,
        CatalogQuantRecommendationProfile {
            memory_budget_bytes: Some(12 * 1024 * 1024 * 1024),
        },
    )
    .unwrap();

    assert_eq!(quant.quant, "q8_0");
}

#[test]
fn catalog_quant_recommendation_downgrades_when_default_exceeds_budget() {
    let catalog = alias_contract_catalog();
    let model = catalog
        .models
        .iter()
        .find(|model| model.id == "qwen3-asr-0.6b")
        .unwrap();

    let quant = recommend_catalog_quant(
        model,
        CatalogQuantRecommendationProfile {
            memory_budget_bytes: Some(6 * 1024 * 1024 * 1024),
        },
    )
    .unwrap();

    assert_eq!(quant.quant, "q4_k");
}

#[test]
fn catalog_quant_recommendation_falls_back_to_default_without_viable_perf_data() {
    let catalog = alias_contract_catalog();
    let model = catalog
        .models
        .iter()
        .find(|model| model.id == "qwen3-asr-0.6b")
        .unwrap();

    let quant = recommend_catalog_quant(
        model,
        CatalogQuantRecommendationProfile {
            memory_budget_bytes: Some(1024),
        },
    )
    .unwrap();

    assert_eq!(quant.quant, "q8_0");
}

#[test]
fn installation_advice_preserves_locale_budget_and_activation_boundaries() {
    let mut catalog = alias_contract_catalog();
    catalog.models[0].language_mode = Some(CatalogLanguageMode::DetectImplicit);
    catalog.models[1].language_mode = Some(CatalogLanguageMode::SpecifyOnly);
    catalog.models[2].language_mode = Some(CatalogLanguageMode::DetectAndSpecify);
    let mut bilingual = alias_contract_model(
        "xasr-zh-en",
        "X-ASR",
        "xasr-zipformer",
        &[],
        None,
        "small",
        true,
    );
    bilingual.language_mode = Some(CatalogLanguageMode::FixedMultilingual);
    catalog.models.push(bilingual);
    let tight = CatalogQuantRecommendationProfile {
        memory_budget_bytes: Some(6 << 30),
    };
    let advice = catalog.installation_advice(tight);
    assert_eq!(advice.quant_pulls[DEFAULT_MODEL_ID], "qwen3-asr-0.6b:q4");
    assert_eq!(
        advice.installed_order,
        [DEFAULT_MODEL_ID, "whisper-small", "xasr-zh-en"]
    );
    assert_eq!(advice.starter_order["zh"], ["xasr-zh-en", DEFAULT_MODEL_ID]);
    assert_eq!(advice.starter_order["en"], [DEFAULT_MODEL_ID, "xasr-zh-en"]);
    catalog.models[0].license_class = LicenseClass::Gated;
    catalog.models[2].experimental = true;
    catalog.models[3].public = false;
    let none = catalog.installation_advice(tight);
    assert!(none.installed_order.is_empty());
    assert!(none.starter_order["zh"].is_empty());
}

#[test]
fn catalog_pull_with_profile_uses_device_recommended_quant_for_bare_reference() {
    let catalog = alias_contract_catalog();
    let bare = CatalogPullRequest {
        reference: "qwen3-asr-0.6b".to_string(),
        quant: None,
        size: None,
    };

    // Roomy budget keeps the catalog default (q8_0).
    let roomy = resolve_catalog_pull_with_profile(
        &catalog,
        &bare,
        Some(CatalogQuantRecommendationProfile {
            memory_budget_bytes: Some(12 * 1024 * 1024 * 1024),
        }),
    )
    .unwrap();
    assert_eq!(roomy.quant, "q8_0");

    // Tight budget downgrades the default to q4_k.
    let tight = resolve_catalog_pull_with_profile(
        &catalog,
        &bare,
        Some(CatalogQuantRecommendationProfile {
            memory_budget_bytes: Some(6 * 1024 * 1024 * 1024),
        }),
    )
    .unwrap();
    assert_eq!(tight.quant, "q4_k");

    // An explicit quant always wins over the device profile.
    let explicit = CatalogPullRequest {
        reference: "qwen3-asr-0.6b:q4_k".to_string(),
        quant: None,
        size: None,
    };
    let pinned = resolve_catalog_pull_with_profile(
        &catalog,
        &explicit,
        Some(CatalogQuantRecommendationProfile {
            memory_budget_bytes: Some(12 * 1024 * 1024 * 1024),
        }),
    )
    .unwrap();
    assert_eq!(pinned.quant, "q4_k");

    // The plain wrapper (no profile) keeps the static catalog default.
    assert_eq!(resolve_catalog_pull(&catalog, &bare).unwrap().quant, "q8_0");
}

#[test]
fn catalog_parser_resolves_bare_id_to_recommended_quant() {
    let catalog = parse_model_catalog(&catalog_json(), "fixture").unwrap();

    let resolved = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "moonshine-tiny".to_string(),
            quant: None,
            size: None,
        },
    )
    .unwrap();

    assert_eq!(resolved.pull, "moonshine-tiny:q8");
}

#[test]
fn catalog_parser_resolves_alias_with_size_disambiguation() {
    let catalog = parse_model_catalog(&catalog_json(), "fixture").unwrap();

    let resolved = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "ambiguous-family".to_string(),
            quant: None,
            size: Some("base".to_string()),
        },
    )
    .unwrap();

    assert_eq!(resolved.pull, "moonshine-base:q8");
}

#[test]
fn catalog_parser_reports_ambiguous_aliases() {
    let catalog = parse_model_catalog(&catalog_json(), "fixture").unwrap();

    let error = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "ambiguous-family".to_string(),
            quant: None,
            size: None,
        },
    )
    .unwrap_err()
    .to_string();

    assert!(error.contains("ambiguous"));
    assert!(error.contains("moonshine-tiny:q8"));
    assert!(error.contains("moonshine-base:q8"));
}

#[test]
fn catalog_loader_caches_file_source_and_falls_back_to_cache() {
    let temp = tempfile::tempdir().unwrap();
    let source_path = temp.path().join("source-catalog.json");
    let home = temp.path().join("home");
    // A local `file://` source now requires the same signed sidecar a
    // production HTTPS catalog does; sign it with the public local-dev key.
    crate::testing::write_local_dev_signed_catalog(&source_path, &catalog_json(), 1);

    let source = format!("file://{}", source_path.display());
    let catalog = load_model_catalog(Some(&source), &home).unwrap();
    assert_eq!(catalog.models.len(), 2);
    assert!(default_catalog_cache_path(&home).exists());

    fs::remove_file(&source_path).unwrap();
    let cached = load_model_catalog(Some(&source), &home).unwrap();
    assert_eq!(cached.models[0].id, "moonshine-tiny");
}

#[test]
fn request_local_catalog_transport_preserves_signed_local_load_and_cache() {
    for preference in [
        transport::CatalogTransportPreference::Global,
        transport::CatalogTransportPreference::China,
    ] {
        let temp = tempfile::tempdir().unwrap();
        let source_path = temp.path().join("source-catalog.json");
        let home = temp.path().join("home");
        crate::testing::write_local_dev_signed_catalog(&source_path, &catalog_json(), 1);
        let source = format!("file://{}", source_path.display());
        let catalog = load_model_catalog_with_transport(Some(&source), &home, preference).unwrap();
        assert_eq!(catalog.models.len(), 2);
        assert!(default_catalog_cache_path(&home).exists());
        fs::remove_file(&source_path).unwrap();
        let cached = load_model_catalog_with_transport(Some(&source), &home, preference).unwrap();
        assert_eq!(cached.models[0].id, "moonshine-tiny");
    }
}

#[test]
fn request_local_catalog_transport_rejects_unsigned_source() {
    for preference in [
        transport::CatalogTransportPreference::Global,
        transport::CatalogTransportPreference::China,
    ] {
        let temp = tempfile::tempdir().unwrap();
        let source_path = temp.path().join("source-catalog.json");
        let home = temp.path().join("home");
        fs::write(&source_path, catalog_json()).unwrap();
        let source = format!("file://{}", source_path.display());
        let error = load_model_catalog_with_transport(Some(&source), &home, preference)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Model catalog security check failed"),
            "{error}"
        );
        assert!(!default_catalog_cache_path(&home).exists());
    }
}

#[test]
fn runtime_backend_catalog_load_uses_only_the_verified_cache() {
    let temp = tempfile::tempdir().unwrap();
    let source_path = temp.path().join("source-catalog.json");
    let home = temp.path().join("home");
    crate::testing::write_local_dev_signed_catalog(&source_path, &catalog_json(), 1);
    let source = format!("file://{}", source_path.display());
    load_model_catalog(Some(&source), &home).unwrap();
    fs::remove_file(&source_path).unwrap();

    let cached = super::load_model_catalog_from_verified_cache(Some(&source), &home);
    assert_eq!(cached.unwrap().models[0].id, "moonshine-tiny");
}

fn copy_public_catalog_into_home(home: impl AsRef<std::path::Path>) {
    let home = home.as_ref();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
    fs::create_dir_all(home).unwrap();
    fs::copy(root.join("catalog.public.json"), home.join("catalog.json")).unwrap();
    fs::copy(
        root.join("catalog.public.signature.json"),
        home.join(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
    )
    .unwrap();
}

#[test]
fn trial_requires_current_production_catalog_and_exact_entries() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    copy_public_catalog_into_home(home);
    let catalog = load_verified_home_catalog(home).unwrap().unwrap();
    let digest = verify_trial_catalog(home, &catalog).unwrap();
    assert_eq!(digest.len(), 64);
    let mut changed = catalog.clone();
    // The production catalog can contain only older ABI entries, all hidden.
    let mut injected: CatalogBackend = serde_json::from_str(&valid_hip_backend_json()).unwrap();
    injected.activation.state = CatalogBackendActivationState::LocalTrial;
    changed.backends.push(injected);
    assert!(verify_trial_catalog(home, &changed).is_err());
    catalog_security::record_catalog_epoch(home, u64::MAX - 1).unwrap();
    assert!(verify_trial_catalog(home, &catalog).is_err());
}

#[test]
fn verified_home_catalog_loads_production_signed_cache() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    copy_public_catalog_into_home(&home);

    let catalog = load_verified_home_catalog(&home)
        .expect("production-signed home catalog must verify")
        .expect("present catalog.json must produce Some");
    assert!(
        catalog
            .models
            .iter()
            .any(|model| model.id == "firered-aed-l-v2"),
        "home catalog must expose public pull ids"
    );
}

#[test]
fn verified_home_catalog_missing_file_is_none() {
    let temp = tempfile::tempdir().unwrap();
    assert!(
        load_verified_home_catalog(temp.path())
            .expect("missing home catalog is absence")
            .is_none()
    );
}

#[test]
fn verified_home_catalog_tampered_payload_fails_closed() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    copy_public_catalog_into_home(&home);
    let catalog_path = home.join("catalog.json");
    let mut bytes = fs::read(&catalog_path).unwrap();
    bytes.push(b'\n');
    fs::write(&catalog_path, bytes).unwrap();

    let error = load_verified_home_catalog(&home).unwrap_err().to_string();
    assert!(
        error.contains("Model catalog security check failed") || error.contains("rejected"),
        "{error}"
    );
}

#[test]
fn catalog_loader_falls_back_to_cache_on_network_failure() {
    let temp = tempfile::tempdir().unwrap();
    let source_path = temp.path().join("source-catalog.json");
    let home = temp.path().join("home");
    crate::testing::write_local_dev_signed_catalog(&source_path, &catalog_json(), 1);

    let seeded_source = format!("file://{}", source_path.display());
    load_model_catalog(Some(&seeded_source), &home).unwrap();

    let error = load_model_catalog(Some("https://127.0.0.1:1/catalog.json"), &home)
        .unwrap_err()
        .to_string();
    // The on-disk signed cache is bound to the catalog_url identity that
    // produced it (see the URL-mismatch test below): a DIFFERENT catalog_url
    // cannot silently reuse it, so this now fails closed on the URL-mismatch
    // check rather than the (no-signed-cache-exists) message it used to hit
    // when local sources were unsigned and never wrote a signed cache at all.
    assert!(error.contains("Could not read model catalog"), "{error}");
    assert!(error.contains("URL mismatch"), "{error}");
}

#[test]
fn local_catalog_source_fails_closed_when_signature_sidecar_is_missing() {
    // The core of this fix: a local/`file://` catalog source with no adjacent
    // `catalog.signature.json` at all must fail closed, exactly like an
    // unsigned HTTPS response would -- there is no "local path skips
    // verification" bypass left.
    let temp = tempfile::tempdir().unwrap();
    let source_path = temp.path().join("source-catalog.json");
    let home = temp.path().join("home");
    fs::write(&source_path, catalog_json()).unwrap();
    // Deliberately no signature sidecar written.

    let source = format!("file://{}", source_path.display());
    let error = load_model_catalog(Some(&source), &home)
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("Model catalog security check failed"),
        "{error}"
    );
    assert!(!default_catalog_cache_path(&home).exists());
}

#[test]
fn local_catalog_source_fails_closed_on_unknown_signing_key() {
    // A signature manifest signed by a key that is neither the production
    // root nor the public local-dev root must be rejected, not silently
    // trusted because the source happens to be local.
    let temp = tempfile::tempdir().unwrap();
    let source_path = temp.path().join("source-catalog.json");
    let home = temp.path().join("home");
    let contents = catalog_json();
    fs::write(&source_path, &contents).unwrap();
    let source = format!("file://{}", source_path.display());

    let manifest = catalog_security::render_catalog_signature_manifest(
        &contents,
        &source,
        1,
        "some-unrelated-key",
        catalog_security::LOCAL_CATALOG_DEV_SIGNING_KEY_SEED_HEX,
    )
    .unwrap();
    fs::write(
        source_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        manifest,
    )
    .unwrap();

    let error = load_model_catalog(Some(&source), &home)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Unknown catalog signature key id"),
        "{error}"
    );
}

#[test]
fn local_catalog_source_fails_closed_when_signature_bytes_do_not_verify() {
    // A structurally valid manifest (right schema, right key id, right
    // catalog_url/sha256) whose signature bytes are simply wrong must be
    // rejected -- not just a sha256/key-id mismatch, the actual ed25519
    // check must run for local sources too.
    let temp = tempfile::tempdir().unwrap();
    let source_path = temp.path().join("source-catalog.json");
    let home = temp.path().join("home");
    let contents = catalog_json();
    fs::write(&source_path, &contents).unwrap();
    let source = format!("file://{}", source_path.display());

    let manifest = catalog_security::render_catalog_signature_manifest(
        &contents,
        &source,
        1,
        catalog_security::CATALOG_SIGNATURE_LOCAL_DEV_KEY_ID,
        catalog_security::LOCAL_CATALOG_DEV_SIGNING_KEY_SEED_HEX,
    )
    .unwrap();
    // Flip a single hex nibble of the signature value, leaving everything
    // else (schema, catalog_url, catalog_sha256, key_id) intact.
    let mut parsed: serde_json::Value = serde_json::from_str(&manifest).unwrap();
    let signature_value = parsed["signature"]["value"].as_str().unwrap().to_string();
    let flipped_first_char = if &signature_value[0..1] == "0" {
        "1"
    } else {
        "0"
    };
    let tampered_value = format!("{flipped_first_char}{}", &signature_value[1..]);
    parsed["signature"]["value"] = serde_json::Value::String(tampered_value);
    let tampered_manifest = serde_json::to_string_pretty(&parsed).unwrap();
    fs::write(
        source_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        tampered_manifest,
    )
    .unwrap();

    let error = load_model_catalog(Some(&source), &home)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Model catalog security check failed"),
        "{error}"
    );
}

#[test]
fn local_catalog_source_fails_closed_on_catalog_url_mismatch() {
    // A local catalog + sidecar signed for one path must not verify when
    // copied and loaded from a different path -- the signature is bound to
    // the exact catalog_url it was issued for, same as an HTTPS catalog.
    let temp = tempfile::tempdir().unwrap();
    let dir_a = temp.path().join("dir-a");
    let dir_b = temp.path().join("dir-b");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();
    let signed_for_path = dir_a.join("catalog.json");
    let relocated_path = dir_b.join("catalog.json");
    let home = temp.path().join("home");
    let contents = catalog_json();

    crate::testing::write_local_dev_signed_catalog(&signed_for_path, &contents, 1);
    fs::copy(&signed_for_path, &relocated_path).unwrap();
    fs::copy(
        signed_for_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        relocated_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
    )
    .unwrap();

    let source = format!("file://{}", relocated_path.display());
    let error = load_model_catalog(Some(&source), &home)
        .unwrap_err()
        .to_string();
    assert!(error.contains("URL mismatch"), "{error}");
}

#[test]
fn local_dev_catalog_epoch_never_advances_or_is_blocked_by_the_shared_production_floor() {
    // B1 regression guard: a local catalog verified with the public dev key
    // must never touch the shared, cross-source anti-rollback floor in
    // $OPENASR_HOME/catalog.epoch. Before this fix, loading ONE dev-signed
    // local catalog with an inflated epoch would permanently reject every
    // subsequent production catalog load (network, on-disk cache, and the
    // embedded offline snapshot) until an operator manually deleted
    // catalog.epoch -- a persistent, self-inflicted DoS requiring no key
    // compromise at all, since the dev seed is public and derivable by
    // anyone (see the doc comment on `CATALOG_SIGNATURE_LOCAL_DEV_KEY_ID`).
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let evil_path = temp.path().join("evil-catalog.json");
    let contents = catalog_json();
    let evil_url = format!("file://{}", evil_path.display());

    fs::write(&evil_path, &contents).unwrap();
    let manifest = catalog_security::render_catalog_signature_manifest(
        &contents,
        &evil_url,
        u64::MAX,
        catalog_security::CATALOG_SIGNATURE_LOCAL_DEV_KEY_ID,
        catalog_security::LOCAL_CATALOG_DEV_SIGNING_KEY_SEED_HEX,
    )
    .unwrap();
    fs::write(
        evil_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        manifest,
    )
    .unwrap();

    load_model_catalog(Some(&evil_url), &home)
        .expect("a dev-signed local catalog at a non-production identity loads at any epoch");

    assert!(
        !catalog_security::default_catalog_epoch_path(&home).exists(),
        "a dev-key-verified local catalog must never persist a shared epoch floor"
    );

    // A subsequent production-signed load (here: the offline embedded
    // snapshot, whose real epoch is far below u64::MAX) must still succeed --
    // it must not be rejected as a rollback against the dev catalog's epoch.
    super::load_embedded_signed_catalog(&home).expect(
        "the embedded production catalog must not be bricked by a prior dev-key local catalog",
    );
}

#[test]
fn local_catalog_auto_discovery_rejects_dev_key_bound_to_production_identity() {
    // S1 regression guard: `preview_local_catalog_file_with_identity` is the
    // repo-checkout auto-discovery path, always called with the canonical
    // production `DEFAULT_CATALOG_URL` identity (see `catalog_cli.rs`). A
    // dev-key-signed manifest bound to that SAME identity must be rejected --
    // otherwise any CWD containing an attacker-controlled
    // model-registry/catalog.json + catalog.signature.json pair (no flag
    // needed) could substitute itself for the canonical production catalog,
    // since the dev signing key is public and derivable by anyone.
    let temp = tempfile::tempdir().unwrap();
    let catalog_path = temp.path().join("catalog.json");
    let home = temp.path().join("home");
    let contents = catalog_json();
    fs::write(&catalog_path, &contents).unwrap();

    let manifest = catalog_security::render_catalog_signature_manifest(
        &contents,
        DEFAULT_CATALOG_URL,
        1,
        catalog_security::CATALOG_SIGNATURE_LOCAL_DEV_KEY_ID,
        catalog_security::LOCAL_CATALOG_DEV_SIGNING_KEY_SEED_HEX,
    )
    .unwrap();
    fs::write(
        catalog_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        manifest,
    )
    .unwrap();

    let error = preview_local_catalog_file_with_identity(&catalog_path, DEFAULT_CATALOG_URL, &home)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Unknown catalog signature key id"),
        "{error}"
    );
}

#[test]
fn local_catalog_auto_discovery_accepts_the_real_production_signed_catalog() {
    // Zero-impact check for the S1 fix: the committed, production-signed
    // model-registry/catalog.json + catalog.signature.json pair -- exactly
    // what the CLI's repo-checkout auto-discovery loads via
    // `preview_local_catalog_file_with_identity` -- must still verify once
    // trust roots for the production identity are scoped to the production
    // key only.
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
    let temp = tempfile::tempdir().unwrap();
    let catalog_path = temp.path().join("catalog.json");
    let home = temp.path().join("home");
    fs::copy(root.join("catalog.json"), &catalog_path).unwrap();
    fs::copy(
        root.join(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        catalog_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
    )
    .unwrap();

    let catalog =
        preview_local_catalog_file_with_identity(&catalog_path, DEFAULT_CATALOG_URL, &home)
            .expect("the real committed production catalog + signature must still verify");
    assert!(!catalog.models.is_empty());
}

#[test]
fn preview_local_catalog_file_never_writes_the_shared_cache() {
    // The fix for the cache-pollution incident: the repo-checkout dev-preview
    // path must never persist into `$OPENASR_HOME/catalog.json` (or its
    // signature/epoch sidecars) -- that shared cache is what a REAL installed
    // OpenASR binary reads as its offline fallback, and the repo's full
    // catalog.json intentionally carries staged (unreleased) entries. See
    // docs/RELEASING.md#catalog-compatibility.
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
    let temp = tempfile::tempdir().unwrap();
    let catalog_path = temp.path().join("catalog.json");
    let home = temp.path().join("home");
    fs::copy(root.join("catalog.json"), &catalog_path).unwrap();
    fs::copy(
        root.join(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        catalog_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
    )
    .unwrap();

    let catalog =
        preview_local_catalog_file_with_identity(&catalog_path, DEFAULT_CATALOG_URL, &home)
            .expect("the real committed production catalog + signature must still verify");
    assert!(!catalog.models.is_empty());
    assert!(
        !home.exists(),
        "preview must never create/write $OPENASR_HOME at all"
    );
}

#[test]
fn bundled_production_catalog_loaded_via_file_url_as_identity_is_rejected() {
    // Reproduces the 0.1.13 desktop packaging regression: the exact
    // committed, production-signed `model-registry/catalog.json` +
    // `catalog.signature.json` pair -- byte-for-byte what desktop copies into
    // `Contents/Resources` -- loaded through `load_model_catalog` with its
    // install-path `file://` URL used as BOTH the fetch source AND the
    // expected verification identity. The signature is bound to the
    // production `https://catalog.openasr.org/v1/catalog.json` identity, not
    // to an incidental local install path, so this MUST reject -- this is
    // exactly the crash desktop hit (`sidecar.rs`'s `resolve_catalog_url`
    // building `OPENASR_CATALOG_URL=file:///Applications/.../catalog.json`).
    // See `bundled_production_catalog_via_declared_identity_loads` for the
    // fix: same bytes, declared identity decoupled from the file path.
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
    let temp = tempfile::tempdir().unwrap();
    let catalog_path = temp.path().join("catalog.json");
    let home = temp.path().join("home");
    fs::copy(root.join("catalog.json"), &catalog_path).unwrap();
    fs::copy(
        root.join(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        catalog_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
    )
    .unwrap();

    let file_url = format!("file://{}", catalog_path.display());
    let error = load_model_catalog(Some(&file_url), &home)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Catalog signature manifest URL mismatch"),
        "{error}"
    );
}

#[test]
fn bundled_production_catalog_via_declared_identity_loads() {
    // The fix side of the regression above: the SAME bundled bytes, loaded
    // through `load_local_catalog_file_with_identity` with the bytes read
    // from the local file but the verification identity declared explicitly
    // as the real production URL (what the new
    // OPENASR_CATALOG_FILE/OPENASR_CATALOG_IDENTITY server wiring does) --
    // this must succeed. This is the same call
    // `local_catalog_auto_discovery_accepts_the_real_production_signed_catalog`
    // already exercises for the CLI's repo-checkout auto-discovery path;
    // restated here under the desktop-bundling scenario's naming for
    // traceability to the regression this PR fixes.
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
    let temp = tempfile::tempdir().unwrap();
    let catalog_path = temp.path().join("catalog.json");
    let home = temp.path().join("home");
    fs::copy(root.join("catalog.json"), &catalog_path).unwrap();
    fs::copy(
        root.join(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        catalog_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
    )
    .unwrap();

    let catalog = load_local_catalog_file_with_identity(&catalog_path, DEFAULT_CATALOG_URL, &home)
        .expect("bundled catalog bytes + declared production identity must verify");
    assert!(!catalog.models.is_empty());
}

#[test]
fn local_catalog_file_with_identity_accepts_dev_key_for_a_non_production_identity() {
    // `load_local_catalog_file_with_identity` also supports a non-production
    // expected identity (any future caller besides the production-identity
    // auto-discovery path currently in `catalog_cli.rs`) -- that case stays
    // local-dev-key eligible, and (like every dev-key verification) never
    // touches the shared epoch floor.
    let temp = tempfile::tempdir().unwrap();
    let catalog_path = temp.path().join("preview-catalog.json");
    let home = temp.path().join("home");
    let contents = catalog_json();
    let identity = "file:///preview/staged-catalog.json";

    fs::write(&catalog_path, &contents).unwrap();
    let manifest = catalog_security::render_catalog_signature_manifest(
        &contents,
        identity,
        3,
        catalog_security::CATALOG_SIGNATURE_LOCAL_DEV_KEY_ID,
        catalog_security::LOCAL_CATALOG_DEV_SIGNING_KEY_SEED_HEX,
    )
    .unwrap();
    fs::write(
        catalog_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        manifest,
    )
    .unwrap();

    let catalog = load_local_catalog_file_with_identity(&catalog_path, identity, &home)
        .expect("dev key must still verify a non-production expected identity");
    assert_eq!(catalog.models.len(), 2);
    assert!(
        !catalog_security::default_catalog_epoch_path(&home).exists(),
        "a dev-key-verified identity-decoupled load must not persist a shared epoch floor"
    );
}

#[test]
fn catalog_loader_falls_back_to_last_good_cache_when_local_source_is_tampered_without_resigning() {
    // Tampering with a local catalog's bytes WITHOUT re-signing must not be
    // silently accepted: the sha256 no longer matches the sidecar, so the
    // loader falls back to the last verified-good on-disk cache instead of
    // trusting the mutated bytes -- the same behavior an HTTPS source gets on
    // a MITM/corruption. The on-disk cache stays untouched either way.
    let temp = tempfile::tempdir().unwrap();
    let source_path = temp.path().join("source-catalog.json");
    let home = temp.path().join("home");
    let source = format!("file://{}", source_path.display());
    crate::testing::write_local_dev_signed_catalog(&source_path, &catalog_json(), 1);
    load_model_catalog(Some(&source), &home).unwrap();
    let cache_path = default_catalog_cache_path(&home);
    let cached_before = fs::read_to_string(&cache_path).unwrap();

    // Mutate the catalog bytes in place without touching the signature
    // sidecar -- this is what an on-disk corruption/tamper looks like.
    fs::write(
        &source_path,
        catalog_json().replace("\"schema_version\": 1", "\"schema_version\": 99"),
    )
    .unwrap();

    let catalog = load_model_catalog(Some(&source), &home)
        .expect("tampered local source falls back to the last verified-good cache");
    assert_eq!(catalog.models.len(), 2);
    assert_eq!(fs::read_to_string(&cache_path).unwrap(), cached_before);
}

#[test]
fn embedded_catalog_snapshot_verifies_and_parses_offline() {
    // The catalog snapshot compiled into the binary is the last-resort OFFLINE
    // fallback (after the network source and the on-disk cache): it must verify
    // against its embedded signature and parse with no network and a fresh home,
    // so a device that has never been online still shows the model list.
    let home = tempfile::tempdir().unwrap();
    let catalog = super::load_embedded_signed_catalog(home.path())
        .expect("embedded catalog should verify and parse offline");
    assert!(!catalog.models.is_empty());
    assert_eq!(catalog.catalog_url, super::DEFAULT_CATALOG_URL);
}

#[test]
fn embedded_catalog_language_mode_matches_core_language_mode_per_family() {
    // The desktop/web "recognition language" selector reads `language_mode`
    // (+ `language_default`) straight off the catalog rather than reimplementing
    // core's per-family LanguageMode resolution client-side. Pin the published
    // catalog's values for one representative model per family so a future
    // catalog regenerate (tooling/publish-model/scripts/_catalog.py's
    // `language_mode_for_model`) that silently drifts from
    // crate::models::language::LanguageMode / ggml_family_adapter's
    // LanguageFamilyHint is caught here, not just in the Python drift check.
    let home = tempfile::tempdir().unwrap();
    let catalog = super::load_embedded_signed_catalog(home.path())
        .expect("embedded catalog should verify and parse offline");
    let find = |id: &str| {
        catalog
            .models
            .iter()
            .find(|model| model.id == id)
            .unwrap_or_else(|| panic!("catalog model '{id}' missing"))
    };

    // Qwen3-ASR: DetectImplicit -- self-detects, no explicit selection.
    let qwen = find("qwen3-asr-1.7b");
    assert_eq!(
        qwen.language_mode,
        Some(CatalogLanguageMode::DetectImplicit)
    );
    assert_eq!(qwen.language_default, None);

    // X-ASR zh-en: FixedMultilingual -- built-in bilingual set, no selection.
    let xasr = find("xasr-zh-en");
    assert_eq!(
        xasr.language_mode,
        Some(CatalogLanguageMode::FixedMultilingual)
    );
    assert_eq!(xasr.language_default, None);

    // Cohere transcribe: SpecifyOnly -- always conditioned, "en" default.
    let cohere = find("cohere-transcribe-03-2026");
    assert_eq!(cohere.language_mode, Some(CatalogLanguageMode::SpecifyOnly));
    assert_eq!(cohere.language_default.as_deref(), Some("en"));

    // Moonshine: FixedMonolingual -- intrinsically English.
    let moonshine = find("moonshine-tiny");
    assert_eq!(
        moonshine.language_mode,
        Some(CatalogLanguageMode::FixedMonolingual)
    );
    assert_eq!(moonshine.language_default.as_deref(), Some("en"));

    // Multilingual Whisper: DetectAndSpecify (WhisperVocabGated resolved
    // multilingual from the pack's vocab / the catalog's multi-language list).
    let whisper = find("whisper-base");
    assert_eq!(
        whisper.language_mode,
        Some(CatalogLanguageMode::DetectAndSpecify)
    );
    assert_eq!(whisper.language_default, None);

    // Whisper `*.en`: WhisperVocabGated resolved English-only -> FixedMonolingual.
    let whisper_en = find("whisper-base.en");
    assert_eq!(
        whisper_en.language_mode,
        Some(CatalogLanguageMode::FixedMonolingual)
    );
    assert_eq!(whisper_en.language_default.as_deref(), Some("en"));

    // Diarization capability packs are not GgmlFamilyAdapterDescriptor ASR
    // families -- no source-language axis, so the field is omitted rather
    // than guessed.
    for id in ["pyannote-segmentation-3.0", "redimnet2-b6-cn"] {
        let model = find(id);
        assert_eq!(model.language_mode, None, "{id} should omit language_mode");
        assert_eq!(
            model.language_default, None,
            "{id} should omit language_default"
        );
    }
}

#[test]
fn embedded_catalog_emits_punctuation_matches_family() {
    // `emits_punctuation` is a family/training-corpus property, derived at
    // catalog-authoring time (tooling/publish-model/scripts/_catalog.py's
    // `punctuation_for_model`). Pin the published catalog's values per family so a
    // future regenerate that silently drops or flips the flag is caught here, not
    // just in the Python drift check. Dolphin is the one asr-model family whose
    // training corpus has no punctuation at all -- product-decided to surface this
    // honestly in the model card and market UI rather than hide it.
    let home = tempfile::tempdir().unwrap();
    let catalog = super::load_embedded_signed_catalog(home.path())
        .expect("embedded catalog should verify and parse offline");
    let find = |id: &str| {
        catalog
            .models
            .iter()
            .find(|model| model.id == id)
            .unwrap_or_else(|| panic!("catalog model '{id}' missing"))
    };

    assert_eq!(find("qwen3-asr-1.7b").emits_punctuation, Some(true));
    assert_eq!(find("xasr-zh-en").emits_punctuation, Some(true));
    assert_eq!(
        find("cohere-transcribe-03-2026").emits_punctuation,
        Some(true)
    );
    assert_eq!(find("moonshine-tiny").emits_punctuation, Some(true));
    assert_eq!(find("sensevoice-small").emits_punctuation, Some(true));
    assert_eq!(find("whisper-base").emits_punctuation, Some(true));
    assert_eq!(
        find("dolphin-cn-dialect-small").emits_punctuation,
        Some(false),
        "dolphin's training corpus is unpunctuated; it never predicts punctuation tokens"
    );

    // Cross-check the generated catalog values against the Rust arch
    // descriptor's single declaration of this fact
    // (`arch::OpenAsrArchitectureDescriptor::emits_punctuation`, via
    // `emits_punctuation_for_model_architecture`) so the committed inventory
    // projection and catalog cannot silently drift from the compiled-in engine
    // fact for any family both sides know about.
    for (id, model_architecture) in [
        ("qwen3-asr-1.7b", crate::QWEN3_ASR_GGML_ARCHITECTURE_ID),
        (
            "xasr-zh-en",
            crate::arch::XASR_ZIPFORMER_GGML_ARCHITECTURE_ID,
        ),
        (
            "cohere-transcribe-03-2026",
            crate::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
        ),
        ("moonshine-tiny", crate::MOONSHINE_GGML_ARCHITECTURE_ID),
        (
            "sensevoice-small",
            crate::arch::SENSEVOICE_GGML_ARCHITECTURE_ID,
        ),
        ("whisper-base", crate::WHISPER_GGML_ARCHITECTURE_ID),
        (
            "dolphin-cn-dialect-small",
            crate::arch::DOLPHIN_GGML_ARCHITECTURE_ID,
        ),
    ] {
        assert_eq!(
            find(id).emits_punctuation,
            crate::arch::emits_punctuation_for_model_architecture(model_architecture),
            "'{id}' catalog emits_punctuation must match the arch descriptor's declared value"
        );
    }

    // Diarization capability packs have no ASR transcript-punctuation axis,
    // so the field is omitted rather than guessed.
    for id in ["pyannote-segmentation-3.0", "redimnet2-b6-cn"] {
        assert_eq!(
            find(id).emits_punctuation,
            None,
            "{id} should omit emits_punctuation"
        );
    }
}

#[test]
fn embedded_catalog_speaker_capabilities_match_architecture_registry() {
    let home = tempfile::tempdir().unwrap();
    let catalog = super::load_embedded_signed_catalog(home.path())
        .expect("embedded catalog should verify and parse offline");
    let architectures = crate::arch::OpenAsrArchitectureRegistry::with_builtins();

    for model in &catalog.models {
        if model.kind != CatalogModelKind::AsrModel {
            assert_eq!(
                model.speaker_source, None,
                "non-ASR model '{}' must omit speaker_source",
                model.id
            );
            assert_eq!(
                model.word_timestamp_source, None,
                "non-ASR model '{}' must omit word_timestamp_source",
                model.id
            );
            continue;
        }
        let descriptor = architectures
            .descriptors()
            .iter()
            .find(|descriptor| descriptor.identity.catalog_family_id == model.family)
            .unwrap_or_else(|| {
                panic!(
                    "ASR catalog family '{}' has no canonical architecture descriptor",
                    model.family
                )
            });
        let architecture = descriptor.identity.model_architecture;
        let expected = if descriptor
            .execution_contract
            .speaker_segmentation
            .is_in_decoder()
        {
            CatalogSpeakerSource::Native
        } else {
            CatalogSpeakerSource::External
        };
        assert_eq!(
            model.speaker_source,
            Some(expected),
            "catalog model '{}' speaker_source drifted from architecture '{}'",
            model.id,
            architecture
        );
        let expected_word_source = match descriptor.execution_contract.word_timestamp_source {
            crate::arch::WordTimestampSource::Native
            | crate::arch::WordTimestampSource::NativeApproximate
            | crate::arch::WordTimestampSource::NativeEmission => {
                CatalogWordTimestampSource::Native
            }
            crate::arch::WordTimestampSource::ForcedAligner => {
                CatalogWordTimestampSource::ForcedAligner
            }
        };
        assert_eq!(
            model.word_timestamp_source,
            Some(expected_word_source),
            "catalog model '{}' word_timestamp_source drifted from architecture '{}'",
            model.id,
            architecture
        );
    }
}

#[test]
fn embedded_catalog_resolves_bare_dolphin_aliases_to_the_intended_tiers() {
    // 2026-07: bare `dolphin` now resolves to the multilingual `dolphin-small`
    // (what a user asking for plain "dolphin" almost certainly means), and
    // `dolphin-cn` resolves to the Chinese-only `dolphin-cn-dialect-small`.
    // Before this, `dolphin`'s pull_alias pointed at the CN-only dialect tier,
    // which silently gave multilingual-audio users a model that only handles
    // Mandarin + its dialects. Pin the resolution against the real, signed,
    // embedded catalog so a future regenerate cannot silently swap these back.
    let home = tempfile::tempdir().unwrap();
    let catalog = super::load_embedded_signed_catalog(home.path())
        .expect("embedded catalog should verify and parse offline");

    let resolved = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "dolphin".to_string(),
            quant: None,
            size: None,
        },
    )
    .expect("bare 'dolphin' should resolve");
    assert_eq!(
        resolved.model_id, "dolphin-small",
        "bare 'dolphin' must resolve to the multilingual small tier, not the CN-only dialect tier"
    );

    let resolved_cn = resolve_catalog_pull(
        &catalog,
        &CatalogPullRequest {
            reference: "dolphin-cn".to_string(),
            quant: None,
            size: None,
        },
    )
    .expect("'dolphin-cn' should resolve");
    assert_eq!(
        resolved_cn.model_id, "dolphin-cn-dialect-small",
        "'dolphin-cn' must resolve to the Chinese-only dialect tier"
    );
}

#[test]
fn signed_cache_miss_falls_back_to_embedded_for_default_source() {
    // Wiring: network failed (`error`) and there is no on-disk signed cache, so for
    // the canonical default catalog the loader drops to the embedded snapshot.
    let home = tempfile::tempdir().unwrap();
    let missing_cache = home.path().join("absent-catalog.json");
    let network_error = CatalogError::ReadCatalog {
        catalog_source: DEFAULT_CATALOG_URL.to_string(),
        message: "network unreachable".to_string(),
    };
    let catalog = super::load_cached_signed_catalog(
        DEFAULT_CATALOG_URL,
        home.path(),
        &missing_cache,
        network_error,
    )
    .expect("default-source fallback should reach the embedded catalog");
    assert!(!catalog.models.is_empty());
}

#[test]
fn signed_cache_miss_does_not_substitute_embedded_for_custom_source() {
    // Scoping: an explicit OPENASR_CATALOG_URL override (source != default) must NOT
    // be silently replaced with the bundled official catalog — the original error
    // surfaces instead.
    let home = tempfile::tempdir().unwrap();
    let missing_cache = home.path().join("absent-catalog.json");
    let custom = "https://example.com/my-catalog.json";
    let network_error = CatalogError::ReadCatalog {
        catalog_source: custom.to_string(),
        message: "network unreachable".to_string(),
    };
    let error =
        super::load_cached_signed_catalog(custom, home.path(), &missing_cache, network_error)
            .unwrap_err()
            .to_string();
    assert!(error.contains("no usable signed cache"), "{error}");
}

#[test]
fn embedded_catalog_degrades_instead_of_bricking_on_epoch_rollback() {
    // Embedded fallback (docs/RELEASING.md#catalog-compatibility): this
    // machine's recorded floor sits above the embedded snapshot's own epoch --
    // e.g. an older release reinstalled over a newer one, or (the actual
    // forensic root cause of the 2026-07-16 incident) a dev/test tool
    // populating $OPENASR_HOME/catalog.epoch from an unrelated, newer catalog
    // snapshot. The embedded snapshot is the LAST-RESORT boot candidate, so it
    // must still load in a degraded state, never brick the daemon over a
    // purely local epoch-marker mismatch. Before this fix, this exact
    // scenario made `load_embedded_signed_catalog` fail closed with nothing
    // left to serve.
    let home = tempfile::tempdir().unwrap();
    let verified = crate::catalog_security::verify_catalog_signature_manifest(
        super::EMBEDDED_CATALOG_JSON,
        super::EMBEDDED_CATALOG_SIGNATURE_JSON,
        DEFAULT_CATALOG_URL,
    )
    .expect("embedded manifest verifies");
    crate::catalog_security::record_catalog_epoch(home.path(), verified.catalog_epoch + 1).unwrap();

    let catalog = super::load_embedded_signed_catalog(home.path())
        .expect("a boot-local candidate below the recorded floor must degrade, not fail closed");
    assert!(!catalog.models.is_empty());

    let status = crate::catalog_security::read_catalog_degraded_status(home.path())
        .expect("degraded status must be recorded so /health and doctor can surface it");
    assert_eq!(status.tier, "embedded");
    assert!(status.reason.contains("epoch"), "{}", status.reason);

    // The floor itself must NOT move backward: a later, genuinely fresher
    // network catalog is still held to the real (unmoved) floor -- the fix is
    // "don't brick the boot", not "relax the anti-rollback guarantee".
    assert_eq!(
        crate::catalog_security::read_catalog_epoch(
            &crate::catalog_security::default_catalog_epoch_path(home.path())
        )
        .unwrap(),
        Some(verified.catalog_epoch + 1)
    );
}

#[test]
fn bundled_local_catalog_degrades_instead_of_bricking_on_epoch_rollback() {
    // Scenario B: the same "boot-local candidate below floor" case, but for
    // `load_local_catalog_file_with_identity` -- the desktop's
    // `OPENASR_CATALOG_FILE`/`OPENASR_CATALOG_IDENTITY` bundled-catalog
    // startup path (`openasr serve`'s actual entrypoint). Uses the REAL
    // committed, production-signed `model-registry/catalog.json` + its real
    // epoch (no forged signature needed): inflating the recorded floor beyond
    // it reproduces the same forensic root cause as scenario A.
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
    let temp = tempfile::tempdir().unwrap();
    let catalog_path = temp.path().join("catalog.json");
    let home = temp.path().join("home");
    fs::copy(root.join("catalog.json"), &catalog_path).unwrap();
    fs::copy(
        root.join(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
        catalog_path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME),
    )
    .unwrap();
    let real_epoch: u64 = fs::read_to_string(root.join(catalog_security::CATALOG_EPOCH_FILE_NAME))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    fs::create_dir_all(&home).unwrap();
    catalog_security::record_catalog_epoch(&home, real_epoch + 1000).unwrap();

    let catalog = load_local_catalog_file_with_identity(&catalog_path, DEFAULT_CATALOG_URL, &home)
        .expect("a boot-local candidate below the recorded floor must degrade, not fail closed");
    assert!(!catalog.models.is_empty());

    let status = catalog_security::read_catalog_degraded_status(&home)
        .expect("degraded status must be recorded so /health and doctor can surface it");
    assert_eq!(status.tier, "local");

    // Degrade is about the epoch floor only, not distrust of the content: the
    // catalog is otherwise fully valid, so it is still cached normally.
    assert!(default_catalog_cache_path(&home).exists());

    // The floor itself must not move backward.
    assert_eq!(
        catalog_security::read_catalog_epoch(&catalog_security::default_catalog_epoch_path(&home))
            .unwrap(),
        Some(real_epoch + 1000)
    );
}

// ---- 2026-07-16 incident regression matrix: the exact repo catalog.json +
// signature from the epoch that traces to the cache-pollution incident (see
// docs/RELEASING.md#catalog-compatibility), plus the corrected root-cause scenario
// (a full, non-public catalog projection ending up in the shared cache).

fn incident_fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("tests/fixtures/catalog_incident/{name}"))
}

#[test]
fn incident_full_catalog_sample_loads_and_firered_dialect_coverage_is_visible() {
    // Regardless of the historical failure mechanism, this build must parse
    // this exact catalog sample successfully -- every model visible,
    // including firered-aed-l-v2 with its full (then-new) dialect code list,
    // and an unknown-code filter must never fire on plain `languages` codes.
    let contents = fs::read_to_string(incident_fixture_path("full_catalog.json")).unwrap();
    let catalog = parse_model_catalog(&contents, "incident-fixture")
        .expect("this build must load the incident catalog sample successfully");
    assert_eq!(catalog.models.len(), 27);

    let firered = catalog
        .models
        .iter()
        .find(|model| model.id == "firered-aed-l-v2")
        .expect("firered-aed-l-v2 must be present and visible");
    for code in ["nan", "zh-henan", "zh-hunan", "zh-jiangxi"] {
        assert!(
            firered.languages.contains(&code.to_string()),
            "missing {code} in {:?}",
            firered.languages
        );
    }

    let qwen = catalog
        .models
        .iter()
        .find(|model| model.id == "qwen3-asr-1.7b")
        .expect("qwen3-asr-1.7b must be present and visible");
    assert!(qwen.languages.contains(&"zh-zhejiang".to_string()));
}

#[test]
fn incident_public_catalog_projection_signature_verifies_under_production_identity() {
    // The public projection (what catalog.openasr.org actually serves and the
    // binary embeds) from the same incident epoch must verify and parse
    // cleanly -- the security/signing side of this epoch was never in
    // question, only client-side resilience to it.
    let contents = fs::read_to_string(incident_fixture_path("public_catalog.json")).unwrap();
    let manifest =
        fs::read_to_string(incident_fixture_path("public_catalog.signature.json")).unwrap();
    let verified = catalog_security::verify_catalog_signature_manifest(
        &contents,
        &manifest,
        DEFAULT_CATALOG_URL,
    )
    .expect("the incident epoch's public projection must verify under the production key");
    assert_eq!(verified.catalog_epoch, 2026071601);

    let catalog = parse_model_catalog(&contents, "incident-fixture-public").unwrap();
    assert!(catalog.models.iter().all(|model| model.public));
}

#[test]
fn cache_polluted_with_full_non_public_catalog_degrades_to_embedded_instead_of_bricking() {
    // The corrected 2026-07-16 incident narrative: $OPENASR_HOME/catalog.json
    // (+ its signature sidecar) ended up holding the repo's FULL, non-public
    // catalog projection -- which intentionally carries staged entries for
    // local dev preview (see `preview_local_catalog_file_with_identity`'s doc
    // comment) -- instead of the public projection the production endpoint
    // actually serves. It is validly signed under the production key (no
    // signature/epoch violation, so this is a DATA anomaly, not a security
    // one): the cache tier must refuse to trust it as the production catalog
    // and degrade to the embedded snapshot, not brick the daemon and not
    // silently serve unreleased models.
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    fs::create_dir_all(&home).unwrap();

    fs::copy(
        incident_fixture_path("full_catalog.json"),
        default_catalog_cache_path(&home),
    )
    .unwrap();
    fs::copy(
        incident_fixture_path("full_catalog.signature.json"),
        catalog_security::default_catalog_signature_cache_path(&home),
    )
    .unwrap();
    // Deliberately no epoch marker seeded: this test isolates the
    // staged-entries anomaly from the separate epoch-floor scenarios (A/B/C
    // above); the embedded snapshot in THIS build already carries this same
    // (or a newer) epoch, so no rollback interaction is exercised here.

    let network_error = CatalogError::ReadCatalog {
        catalog_source: DEFAULT_CATALOG_URL.to_string(),
        message: "offline".to_string(),
    };
    let catalog = super::load_cached_signed_catalog(
        DEFAULT_CATALOG_URL,
        &home,
        &default_catalog_cache_path(&home),
        network_error,
    )
    .expect("a polluted cache must degrade to the embedded catalog, not brick the daemon");
    // The EMBEDDED catalog is what's actually served -- it must contain no
    // staged entries (unlike the polluted cache).
    assert!(catalog.models.iter().all(|model| model.public));

    let status = catalog_security::read_catalog_degraded_status(&home)
        .expect("degraded status must be recorded so /health and doctor can surface it");
    assert_eq!(status.tier, "embedded");
    assert!(status.reason.contains("staged"), "{}", status.reason);
}

#[test]
fn parse_and_check_production_catalog_rejects_staged_entries_under_production_key() {
    let mut catalog = alias_contract_catalog();
    catalog.models[0].public = false;
    let contents = serde_json::to_string(&catalog).unwrap();
    let production = catalog_security::VerifiedCatalogSignature {
        catalog_epoch: 1,
        catalog_sha256: "0".repeat(64),
        key_id: catalog_security::CATALOG_SIGNATURE_KEY_ID.to_string(),
    };

    let error = super::parse_and_check_production_catalog("fixture", &contents, &production)
        .unwrap_err()
        .to_string();
    assert!(error.contains("staged"), "{error}");

    // The exact same payload verified under the LOCAL DEV key is exempt --
    // dev preview intentionally carries staged entries under a non-production
    // identity (see `preview_local_catalog_file_with_identity`).
    let dev = catalog_security::VerifiedCatalogSignature {
        catalog_epoch: 1,
        catalog_sha256: "0".repeat(64),
        key_id: catalog_security::CATALOG_SIGNATURE_LOCAL_DEV_KEY_ID.to_string(),
    };
    super::parse_and_check_production_catalog("fixture", &contents, &dev)
        .expect("a dev-key-verified payload may carry staged entries");
}

#[test]
fn catalog_model_available_for_current_build() {
    // The fixture's min_cli_version (0.1.0) is satisfied by the running build, so it
    // is Available — the complement of the future-min_cli_version RequiresUpdate case.
    let catalog = parse_model_catalog(&catalog_json(), "fixture").unwrap();
    assert!(matches!(
        catalog.models[0].availability(),
        ModelAvailability::Available
    ));
}

#[test]
fn catalog_loader_does_not_cache_invalid_source() {
    // A properly-signed local catalog (signature matches these exact,
    // schema-invalid bytes) still must not be cached: signature verification
    // is orthogonal to schema validation, and a schema failure must surface
    // as a hard error with no pre-existing cache to fall back to.
    let temp = tempfile::tempdir().unwrap();
    let source_path = temp.path().join("source-catalog.json");
    let home = temp.path().join("home");
    let bad_contents = catalog_json().replace("\"schema_version\": 1", "\"schema_version\": 99");
    crate::testing::write_local_dev_signed_catalog(&source_path, &bad_contents, 1);

    let source = format!("file://{}", source_path.display());
    let error = load_model_catalog(Some(&source), &home)
        .unwrap_err()
        .to_string();

    assert!(error.contains("Unsupported model catalog schema_version 99"));
    assert!(!default_catalog_cache_path(&home).exists());
}

#[test]
fn catalog_parser_rejects_unknown_schema_version() {
    let contents = catalog_json().replace("\"schema_version\": 1", "\"schema_version\": 99");

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("Unsupported model catalog schema_version 99"));
}

#[test]
fn catalog_parser_rejects_string_schema_version() {
    let contents = catalog_json().replace("\"schema_version\": 1", "\"schema_version\": \"1\"");

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("invalid type: string"));
    assert!(error.contains("expected u32"));
}

#[test]
fn catalog_parser_rejects_negative_schema_version() {
    let contents = catalog_json().replace("\"schema_version\": 1", "\"schema_version\": -1");

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("invalid value: integer `-1`"));
    assert!(error.contains("expected u32"));
}

#[test]
fn catalog_parser_rejects_missing_schema_version() {
    let contents = catalog_json().replace("  \"schema_version\": 1,\n", "");

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("missing field `schema_version`"));
}

#[test]
fn catalog_parser_rejects_branch_revision_urls() {
    let contents = catalog_json()
        .replace(
            "\"hf_revision\": \"0123456789abcdef0123456789abcdef01234567\"",
            "\"hf_revision\": \"main\"",
        )
        .replace(
            "/resolve/0123456789abcdef0123456789abcdef01234567/",
            "/resolve/main/",
        );

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("hf_revision must be a 40 hex character commit sha"));
}

#[test]
fn catalog_parser_rejects_untrusted_download_host() {
    let contents = catalog_json().replace(
        "https://huggingface.co/OpenASR/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-fp16.oasr",
        "https://evil.example/OpenASR/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-fp16.oasr",
    );

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("URL must be pinned to hf_repo, hf_revision, and filename"));
}

#[test]
fn catalog_parser_rejects_disabled_modelscope_mirror() {
    let mirror_url = "https://modelscope.cn/models/openasr/moonshine-tiny/resolve/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/moonshine-tiny-fp16.oasr";
    let contents = catalog_json_with_first_fp16_mirror("modelscope", mirror_url);

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("mirror URL host is not allowed"));
}

#[test]
fn catalog_parser_rejects_untrusted_mirror_host() {
    let contents = catalog_json_with_first_fp16_mirror(
        "modelscope",
        "https://evil.example/models/openasr/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-fp16.oasr",
    );

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("mirror URL host is not allowed"));
}

#[test]
fn catalog_parser_rejects_derived_modelscope_mirror_path() {
    let contents = catalog_json_with_first_fp16_mirror(
        "modelscope",
        "https://modelscope.cn/OpenASR/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-fp16.oasr",
    );

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("mirror URL host is not allowed"));
}

#[test]
fn catalog_parser_rejects_uppercase_modelscope_owner() {
    let contents = catalog_json_with_first_fp16_mirror(
        "modelscope",
        "https://modelscope.cn/models/OpenASR/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-fp16.oasr",
    );

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("mirror URL host is not allowed"));
}

#[test]
fn catalog_parser_rejects_modelscope_mirror_source_on_hf_url() {
    let contents = catalog_json_with_first_fp16_mirror(
        "modelscope",
        "https://huggingface.co/OpenASR/moonshine-tiny/resolve/0123456789abcdef0123456789abcdef01234567/moonshine-tiny-fp16.oasr",
    );

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("ModelScope mirrors are disabled"));
}

#[test]
fn catalog_parser_rejects_windows_separator_filenames() {
    let contents = catalog_json().replace(
        r#""filename": "moonshine-tiny-q8_0.oasr""#,
        r#""filename": "nested\\moonshine-tiny-q8_0.oasr""#,
    );

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("filename must be a local .oasr basename"));
}

#[test]
fn catalog_with_future_min_cli_version_loads_but_gates_pull() {
    let contents = catalog_json().replace(
        r#""min_cli_version": "0.1.0""#,
        r#""min_cli_version": "999.0.0""#,
    );

    // An older build must still SEE newer models: the catalog parses rather than
    // failing to load wholesale.
    let catalog = parse_model_catalog(&contents, "fixture").expect("catalog should still parse");
    let model = catalog
        .models
        .iter()
        .find(|model| model.min_cli_version == "999.0.0")
        .expect("model with future min_cli_version present");

    // It is surfaced as "requires update" (not hidden, not a load failure).
    assert!(matches!(
        model.availability(),
        ModelAvailability::RequiresUpdate { .. }
    ));

    // ...but actually pulling it is refused with a clear "update OpenASR" error.
    let request = CatalogPullRequest {
        reference: model.id.clone(),
        quant: None,
        size: None,
    };
    let error = resolve_catalog_pull(&catalog, &request)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("requires OpenASR >="),
        "expected requires-update gate, got: {error}"
    );
}

#[test]
fn catalog_with_future_min_core_version_loads_but_gates_pull() {
    // A model forward-published for a newer core runtime declares min_core_version
    // (distinct from min_cli_version, which stays at the satisfied 0.1.0). An older
    // build must still SEE it, surface it as "update to use", and refuse the pull.
    let contents = catalog_json().replace(
        r#""min_cli_version": "0.1.0","#,
        r#""min_cli_version": "0.1.0",
      "min_core_version": "999.0.0","#,
    );

    let catalog = parse_model_catalog(&contents, "fixture").expect("catalog should still parse");
    let model = catalog
        .models
        .iter()
        .find(|model| model.min_core_version.as_deref() == Some("999.0.0"))
        .expect("model with future min_core_version present");

    assert!(matches!(
        model.availability(),
        ModelAvailability::RequiresUpdate { .. }
    ));

    let request = CatalogPullRequest {
        reference: model.id.clone(),
        quant: None,
        size: None,
    };
    let error = resolve_catalog_pull(&catalog, &request)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("requires OpenASR >= 999.0.0"),
        "expected requires-update gate reporting the min_core_version floor, got: {error}"
    );
}

#[test]
fn catalog_parser_rejects_malformed_min_core_version() {
    let contents = catalog_json().replace(
        r#""min_cli_version": "0.1.0","#,
        r#""min_cli_version": "0.1.0",
      "min_core_version": "0.1","#,
    );

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("min_core_version must use major.minor.patch"),
        "expected min_core_version format rejection, got: {error}"
    );
}

#[test]
fn catalog_parser_rejects_drifted_pull_strings() {
    let contents = catalog_json().replace(
        "\"pull\": \"moonshine-tiny:q8\"",
        "\"pull\": \"moonshine:q8\"",
    );

    let error = parse_model_catalog(&contents, "fixture")
        .unwrap_err()
        .to_string();

    assert!(error.contains("pull must be '<id>:<suffix>'"));
}

// ---- backends[] : downloadable GPU plugin packs (Phase 2 catalog surface) ----

const BACKEND_SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const BACKEND_SHA_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const BACKEND_SHA_C: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

fn catalog_json_with_backends(backends_json: &str) -> String {
    catalog_json().replace(
        "  \"models\": [",
        &format!("  \"backends\": [\n{backends_json}\n  ],\n  \"models\": ["),
    )
}

fn valid_hip_backend_json() -> String {
    format!(
        r#"    {{
      "id": "hip-radeon",
      "vendor": "hip",
      "version": "0.13.1+643b5659",
      "display_name": "AMD ROCm (HIP)",
      "targets": ["gfx1200"],
      "min_cli_version": "0.1.0",
      "host_abi": {{
        "schema_version": {BACKEND_HOST_ABI_SCHEMA_VERSION},
        "fingerprint": "{BACKEND_SHA_A}",
        "target": "x86_64-pc-windows-msvc",
        "crt": "msvc-md",
        "toolchain": "msvc-v143",
        "compile_flags_sha256": "{BACKEND_SHA_A}",
        "ggml_backend_api_version": 3,
        "ggml_revision": "cccccccccccccccccccccccccccccccccccccccc",
        "ggml_headers_sha256": "{BACKEND_SHA_B}",
        "ggml_host_surface_sha256": "{BACKEND_SHA_C}",
        "openasr_ffi_sha256": "{BACKEND_SHA_A}",
        "openasr_extension_sha256": "{BACKEND_SHA_B}"
      }},
      "files": [
        {{"filename": "ggml-hip.dll", "role": "plugin", "url": "https://example.test/ggml-hip.dll", "sha256": "{BACKEND_SHA_A}", "size_bytes": 1048576}},
        {{"filename": "rocblas-library.zip", "role": "archive", "extract_subdir": "rocblas/library", "extracted_tree_sha256": "{BACKEND_SHA_A}", "url": "https://example.test/rocblas-library.zip", "sha256": "{BACKEND_SHA_B}", "size_bytes": 157286400}}
      ]
    }}"#
    )
}

#[test]
fn catalog_parser_accepts_backend_entries() {
    let catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_hip_backend_json()),
        "fixture",
    )
    .unwrap();
    assert_eq!(catalog.backends.len(), 1);
    let backend = &catalog.backends[0];
    assert_eq!(backend.id, "hip-radeon");
    assert_eq!(backend.vendor, CatalogBackendVendor::Hip);
    assert_eq!(backend.host_abi.fingerprint, BACKEND_SHA_A);
    assert_eq!(backend.targets, vec!["gfx1200".to_string()]);
    let plugin = backend
        .files
        .iter()
        .find(|file| file.role == CatalogBackendFileRole::Plugin)
        .expect("plugin file");
    assert_eq!(plugin.filename, "ggml-hip.dll");
    assert!(plugin.extract_subdir.is_none());
    let archive = backend
        .files
        .iter()
        .find(|file| file.role == CatalogBackendFileRole::Archive)
        .expect("archive file");
    assert_eq!(archive.extract_subdir.as_deref(), Some("rocblas/library"));
}

fn hip_backend_with_activation(activation: &str) -> String {
    valid_hip_backend_json().replace(
        "      \"host_abi\": {",
        &format!("      \"activation\": {activation},\n      \"host_abi\": {{"),
    )
}

fn vulkan_backend_with_activation(activation: &str) -> String {
    valid_hip_backend_json()
        .replace("\"hip-radeon\"", "\"vulkan-generic\"")
        .replace("\"vendor\": \"hip\"", "\"vendor\": \"vulkan\"")
        .replace("AMD ROCm (HIP)", "Vulkan")
        .replace("\"targets\": [\"gfx1200\"]", "\"targets\": []")
        .replace("ggml-hip.dll", "ggml-vulkan.dll")
        .replace(
            "      \"host_abi\": {",
            &format!("      \"activation\": {activation},\n      \"host_abi\": {{"),
        )
}

#[test]
fn catalog_backend_activation_state_has_non_overlapping_binding_shapes() {
    let trial = parse_model_catalog(
        &catalog_json_with_backends(&hip_backend_with_activation(r#"{"state":"local-trial"}"#)),
        "fixture",
    )
    .unwrap();
    assert_eq!(
        trial.backends[0].activation.state,
        CatalogBackendActivationState::LocalTrial
    );
    assert!(!trial.backends[0].activation.is_activated());
    let mixed =
        format!(r#"{{"state":"local-trial","hardware_evidence_sha256":"{BACKEND_SHA_A}"}}"#);
    assert!(
        parse_model_catalog(
            &catalog_json_with_backends(&hip_backend_with_activation(&mixed)),
            "fixture"
        )
        .is_err()
    );
    let qualified = format!(
        r#"{{"state":"qualified","qualification_source_catalog_sha256":"{BACKEND_SHA_A}","hardware_evidence_sha256":"{BACKEND_SHA_B}","qualified_device_target":"gfx1200","qualified_driver_version":"7.2.0"}}"#
    );
    parse_model_catalog(
        &catalog_json_with_backends(&hip_backend_with_activation(&qualified)),
        "fixture",
    )
    .expect("hardware-only qualified state");

    let activated = format!(
        r#"{{"state":"activated","qualification_source_catalog_sha256":"{BACKEND_SHA_A}","hardware_evidence_sha256":"{BACKEND_SHA_B}","qualified_device_target":"gfx1200","qualified_driver_version":"7.2.0","correctness_matrix_sha256":"{BACKEND_SHA_A}","correctness_receipts_sha256":"{BACKEND_SHA_B}"}}"#
    );
    parse_model_catalog(
        &catalog_json_with_backends(&hip_backend_with_activation(&activated)),
        "fixture",
    )
    .expect("fully bound activated state");
    parse_model_catalog(
        &catalog_json_with_backends(&hip_backend_with_activation(
            &activated.replace("activated", "revoked"),
        )),
        "fixture",
    )
    .expect("revocation preserves complete activation bindings for audit");
    parse_model_catalog(
        &catalog_json_with_backends(&hip_backend_with_activation(r#"{"state":"revoked"}"#)),
        "fixture",
    )
    .expect("a never-qualified published backend may be revoked without bindings");

    let qualified_with_correctness = activated.replace("activated", "qualified");
    let error = parse_model_catalog(
        &catalog_json_with_backends(&hip_backend_with_activation(&qualified_with_correctness)),
        "fixture",
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("target, and driver bindings only"),
        "{error}"
    );

    let activated_without_receipts = activated.replace(
        &format!(r#","correctness_receipts_sha256":"{BACKEND_SHA_B}""#),
        "",
    );
    let error = parse_model_catalog(
        &catalog_json_with_backends(&hip_backend_with_activation(&activated_without_receipts)),
        "fixture",
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("activated bindings are incomplete"),
        "{error}"
    );
    let partial_revocation = activated_without_receipts.replace("activated", "revoked");
    let error = parse_model_catalog(
        &catalog_json_with_backends(&hip_backend_with_activation(&partial_revocation)),
        "fixture",
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("revoked qualification bindings are partial"),
        "{error}"
    );
}

#[test]
fn vulkan_activation_uses_a_canonical_reusable_capability_class() {
    let target = "vk_caps_00001002_0000744c_0123456789abcdef0123456789abcdef";
    let activated = format!(
        r#"{{"state":"activated","qualification_source_catalog_sha256":"{BACKEND_SHA_A}","hardware_evidence_sha256":"{BACKEND_SHA_B}","qualified_device_target":"{target}","qualified_driver_version":"305419896","correctness_matrix_sha256":"{BACKEND_SHA_A}","correctness_receipts_sha256":"{BACKEND_SHA_B}"}}"#
    );
    let catalog = parse_model_catalog(
        &catalog_json_with_backends(&vulkan_backend_with_activation(&activated)),
        "fixture",
    )
    .expect("canonical Vulkan capability class");
    assert_eq!(catalog.backends[0].targets, Vec::<String>::new());
    assert_eq!(
        catalog.backends[0]
            .activation
            .qualified_device_target
            .as_deref(),
        Some(target)
    );

    for invalid in [
        "vk_uuid_0123456789abcdef0123456789abcdef",
        "vk_caps_1002_744c_0123456789abcdef0123456789abcdef",
        "vk_caps_00001002_0000744c_0123456789ABCDEF0123456789ABCDEF",
    ] {
        let invalid_activation = activated.replace(target, invalid);
        let error = parse_model_catalog(
            &catalog_json_with_backends(&vulkan_backend_with_activation(&invalid_activation)),
            "fixture",
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("invalid qualified target/driver identity"),
            "{error}"
        );
    }
}

#[test]
fn catalog_parser_accepts_file_backend_urls_only_for_local_catalog_identity() {
    let local = valid_hip_backend_json().replace("https://example.test/", "file://D:/hip-pack/");
    parse_model_catalog(
        &catalog_json_with_backends(&local),
        "file://D:/tmp/catalog.json",
    )
    .unwrap();
    let error = parse_model_catalog(
        &catalog_json_with_backends(&local),
        "https://catalog.openasr.org/v1/catalog.json",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("must use https://"), "{error}");
}

#[test]
fn catalog_without_backends_defaults_to_empty() {
    let catalog = parse_model_catalog(&catalog_json(), "fixture").unwrap();
    assert!(catalog.backends.is_empty());
}

#[test]
fn catalog_parser_rejects_backend_without_plugin() {
    let no_plugin =
        valid_hip_backend_json().replace("\"role\": \"plugin\"", "\"role\": \"runtime\"");
    let error = parse_model_catalog(&catalog_json_with_backends(&no_plugin), "fixture")
        .unwrap_err()
        .to_string();
    assert!(error.contains("exactly one plugin file"));
}

#[test]
fn catalog_parser_rejects_non_target_scoped_gpu_backends() {
    for targets in [
        "[]",
        "[\"gfx1100\", \"gfx1200\"]",
        "[\"sm_86\"]",
        "[\"GFX1200\"]",
        "[\"gfx90a\"]",
    ] {
        let invalid = valid_hip_backend_json().replace("[\"gfx1200\"]", targets);
        let error = parse_model_catalog(&catalog_json_with_backends(&invalid), "fixture")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("target-scoped HIP") || error.contains("non-canonical device target"),
            "unexpected validation error for {targets}: {error}"
        );
    }
}

#[test]
fn catalog_parser_rejects_noncanonical_cuda_targets() {
    let valid_cuda = valid_cuda_backend_json();
    assert!(parse_model_catalog(&catalog_json_with_backends(&valid_cuda), "fixture").is_ok());

    for targets in [
        "[]",
        "[\"sm_86\", \"sm_89\"]",
        "[\"gfx1200\"]",
        "[\"SM_89\"]",
        "[\"sm_9a\"]",
    ] {
        let invalid = valid_cuda.replace("[\"sm_89\"]", targets);
        let error = parse_model_catalog(&catalog_json_with_backends(&invalid), "fixture")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("target-scoped CUDA") || error.contains("non-canonical device target"),
            "unexpected validation error for {targets}: {error}"
        );
    }
}

#[test]
fn catalog_parser_rejects_backend_with_bad_sha256() {
    // Corrupt only the plugin payload digest. Replacing every occurrence of
    // BACKEND_SHA_A also invalidates the host ABI fields and makes this test
    // depend on validator ordering rather than the file-hash contract it is
    // meant to lock down.
    let bad = valid_hip_backend_json().replace(
        &format!("\"sha256\": \"{BACKEND_SHA_A}\", \"size_bytes\": 1048576"),
        "\"sha256\": \"tooshort\", \"size_bytes\": 1048576",
    );
    let error = parse_model_catalog(&catalog_json_with_backends(&bad), "fixture")
        .unwrap_err()
        .to_string();
    assert!(error.contains("sha256 must be 64 hex characters"));
}

#[test]
fn catalog_parser_rejects_archive_extract_subdir_traversal() {
    let evil = valid_hip_backend_json().replace("rocblas/library", "../../etc");
    let error = parse_model_catalog(&catalog_json_with_backends(&evil), "fixture")
        .unwrap_err()
        .to_string();
    assert!(error.contains("safe relative path"));
}

#[test]
fn catalog_parser_rejects_archive_without_extract_subdir() {
    let no_subdir =
        valid_hip_backend_json().replace(", \"extract_subdir\": \"rocblas/library\"", "");
    let error = parse_model_catalog(&catalog_json_with_backends(&no_subdir), "fixture")
        .unwrap_err()
        .to_string();
    assert!(error.contains("must declare extract_subdir"));
}

#[test]
fn catalog_parser_rejects_archive_without_signed_extracted_tree() {
    let no_tree = valid_hip_backend_json().replace(
        &format!(", \"extracted_tree_sha256\": \"{BACKEND_SHA_A}\""),
        "",
    );
    let error = parse_model_catalog(&catalog_json_with_backends(&no_tree), "fixture")
        .unwrap_err()
        .to_string();
    assert!(error.contains("extracted_tree_sha256"));
}

#[test]
fn catalog_parser_rejects_extracted_tree_on_non_archive() {
    let bad = valid_hip_backend_json().replace(
        "\"filename\": \"ggml-hip.dll\", \"role\": \"plugin\"",
        &format!(
            "\"filename\": \"ggml-hip.dll\", \"role\": \"plugin\", \"extracted_tree_sha256\": \"{BACKEND_SHA_A}\""
        ),
    );
    let error = parse_model_catalog(&catalog_json_with_backends(&bad), "fixture")
        .unwrap_err()
        .to_string();
    assert!(error.contains("not an archive"));
}

#[test]
fn catalog_parser_rejects_extract_subdir_on_non_archive() {
    let bad = valid_hip_backend_json().replace(
        "\"filename\": \"ggml-hip.dll\", \"role\": \"plugin\"",
        "\"filename\": \"ggml-hip.dll\", \"extract_subdir\": \"x\", \"role\": \"plugin\"",
    );
    let error = parse_model_catalog(&catalog_json_with_backends(&bad), "fixture")
        .unwrap_err()
        .to_string();
    assert!(error.contains("not an archive"));
}

#[test]
fn empty_backends_omitted_from_serialized_catalog() {
    let catalog = parse_model_catalog(&catalog_json(), "fixture").unwrap();
    let json = serde_json::to_string(&catalog).unwrap();
    assert!(!json.contains("backends"));
}

#[test]
fn present_backends_round_trip_through_serialization() {
    let catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_hip_backend_json()),
        "fixture",
    )
    .unwrap();
    let json = serde_json::to_string(&catalog).unwrap();
    let reparsed = parse_model_catalog(&json, "fixture").unwrap();
    assert_eq!(reparsed.backends, catalog.backends);
}

#[test]
fn resolve_catalog_backend_pull_returns_the_matching_pack() {
    let catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_hip_backend_json()),
        "fixture",
    )
    .unwrap();
    let resolved = resolve_catalog_backend_pull(&catalog, "hip-radeon").unwrap();
    assert_eq!(resolved.backend_id, "hip-radeon");
    assert_eq!(resolved.vendor, CatalogBackendVendor::Hip);
    assert_eq!(resolved.version, "0.13.1+643b5659");
    assert_eq!(resolved.min_cli_version, "0.1.0");
    assert_eq!(resolved.host_abi.fingerprint, BACKEND_SHA_A);
    assert_eq!(resolved.files.len(), 2);
    assert!(
        resolved
            .files
            .iter()
            .any(|file| file.role == CatalogBackendFileRole::Plugin)
    );
}

#[test]
fn future_backend_min_cli_version_loads_but_cannot_resolve() {
    let backend = valid_hip_backend_json().replace(
        r#""min_cli_version": "0.1.0""#,
        r#""min_cli_version": "999.0.0""#,
    );
    let catalog = parse_model_catalog(&catalog_json_with_backends(&backend), "fixture")
        .expect("future backend entry should remain visible to a capability-aware catalog reader");
    let backend = catalog
        .backends
        .iter()
        .find(|backend| backend.id == "hip-radeon")
        .expect("future backend remains in parsed catalog");
    assert!(matches!(
        backend.availability(),
        BackendAvailability::RequiresUpdate { .. }
    ));

    assert!(matches!(
        resolve_catalog_backend_pull(&catalog, "hip-radeon"),
        Err(BackendResolutionError::BackendRequiresNewerCli { .. })
    ));
    assert!(matches!(
        resolve_compatible_catalog_backend_pull(
            &catalog,
            CatalogBackendVendor::Hip,
            &backend.host_abi,
            Some("gfx1200"),
        ),
        Err(BackendResolutionError::BackendRequiresNewerCli { .. })
    ));
}

fn catalog_with_hip_execution_approval(decision: CatalogExecutionApprovalDecision) -> ModelCatalog {
    let mut catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_hip_backend_json()),
        "fixture",
    )
    .unwrap();
    let model = catalog
        .models
        .iter()
        .find(|model| model.id == "moonshine-tiny")
        .unwrap();
    let quant = model
        .quants
        .iter()
        .find(|quant| quant.quant == "q8_0")
        .unwrap();
    let backend = catalog
        .backends
        .iter()
        .find(|backend| backend.id == "hip-radeon")
        .unwrap();
    let plugin_sha256 = backend
        .files
        .iter()
        .find(|file| file.role == CatalogBackendFileRole::Plugin)
        .unwrap()
        .sha256
        .clone();
    catalog.execution_approvals = Some(CatalogExecutionApprovalSet {
        schema_version: CATALOG_EXECUTION_APPROVAL_SCHEMA_VERSION,
        release_subject: "openasr-v0.1.36-windows-x86_64.zip".to_string(),
        core_commit: "1234567890123456789012345678901234567890".to_string(),
        binary_sha256: BACKEND_SHA_B.to_string(),
        matrix_sha256: BACKEND_SHA_A.to_string(),
        capability_epoch: 9,
        cells: vec![CatalogExecutionApprovalCell {
            pack_content_sha256: quant.sha256.clone(),
            family: model.family.clone(),
            model_id: model.id.clone(),
            quant: quant.quant.clone(),
            topology: "moonshine-seq2seq-v1".to_string(),
            provider: CatalogExecutionProvider::Hip,
            device_target: "gfx1200".to_string(),
            approved_target_set_sha256: None,
            placement: CatalogExecutionPlacement::FullDevice,
            output_plan: CatalogExecutionOutputPlan::FullLogits,
            reuse_mode: CatalogExecutionReuseMode::FreshGraph,
            capture_mode: CatalogExecutionCaptureMode::Enabled,
            scheduler_mode: CatalogExecutionSchedulerMode::Disabled,
            evidence_revision: 1,
            activation_modes: vec![CatalogExecutionActivationMode::Explicit],
            plugin_sha256,
            tombstone_sha256: matches!(decision, CatalogExecutionApprovalDecision::Revoked)
                .then(|| BACKEND_SHA_B.to_string()),
            decision,
        }],
    });
    let serialized = serde_json::to_string(&catalog).unwrap();
    parse_model_catalog(&serialized, "fixture").unwrap()
}

#[test]
fn signed_catalog_execution_approval_projects_exact_runtime_snapshot() {
    let catalog =
        catalog_with_hip_execution_approval(CatalogExecutionApprovalDecision::Activatable);
    let backend = catalog
        .backends
        .iter()
        .find(|backend| backend.id == "hip-radeon")
        .unwrap();
    let plugin_sha256 = backend
        .files
        .iter()
        .find(|file| file.role == CatalogBackendFileRole::Plugin)
        .unwrap()
        .sha256
        .clone();
    let snapshot = catalog
        .capability_approval_snapshot_for_backend("hip-radeon")
        .unwrap()
        .expect("signed approval snapshot");
    let approvals = catalog.execution_approvals.as_ref().unwrap();
    let attested = snapshot
        .attest_runtime(&crate::RuntimeCapabilityArtifactIdentity {
            release_subject: approvals.release_subject.clone(),
            core_commit: approvals.core_commit.clone(),
            host_abi_fingerprint: backend.host_abi.fingerprint.clone(),
            binary_sha256: approvals.binary_sha256.clone(),
            plugin_sha256,
            matrix_sha256: approvals.matrix_sha256.clone(),
            capability_epoch: approvals.capability_epoch,
        })
        .unwrap();
    let candidate = crate::device::execution_policy::ExecutionCandidate {
        device: crate::device::execution_policy::ExecutionDeviceSnapshot {
            route: crate::ResolvedExecutionRoute {
                provider: crate::ExecutionProvider::Hip,
                stable_id: "ROCm0".to_string(),
                registry_ordinal: 0,
                kind: crate::RouteDeviceKind::Accelerated,
                addressability: crate::DeviceAddressability::ExactlyAddressable {
                    physical_key: crate::PhysicalResourceKey::new("0000:03:00.0").unwrap(),
                },
            },
            ggml_kind: crate::ggml_runtime::GgmlBackendKind::Gpu,
            memory: None,
            buffer_alignment: None,
        },
        placement: crate::device::execution_policy::ExecutionPlacement::FullDevice,
    };
    let cell = &approvals.cells[0];
    let approved = crate::CapabilityApprovalResolver::new(attested)
        .approve(
            candidate,
            crate::CapabilityCellContext {
                pack_content_sha256: cell.pack_content_sha256.clone(),
                family: cell.family.clone(),
                model_id: cell.model_id.clone(),
                quant: cell.quant.clone(),
                topology: cell.topology.clone(),
                device_target: cell.device_target.clone(),
                approved_target_set_sha256: None,
                output_plan: crate::ggml_runtime::GgmlDecodeOutputPlan::FullLogits,
                reuse_mode: crate::ggml_runtime::GgmlDecodeReuseMode::FreshGraph,
                capture_mode: crate::CapabilityCaptureMode::Enabled,
                scheduler_mode: crate::CapabilitySchedulerMode::Disabled,
                evidence_revision: 1,
                activation_mode: crate::CapabilityActivationMode::Explicit,
            },
        )
        .unwrap();
    assert_eq!(approved.approval().capability_epoch, 9);
}

#[test]
fn qualification_only_cannot_enter_ordinary_signed_catalog_approvals() {
    let mut catalog =
        catalog_with_hip_execution_approval(CatalogExecutionApprovalDecision::Activatable);
    catalog.execution_approvals.as_mut().unwrap().cells[0].decision =
        CatalogExecutionApprovalDecision::QualificationOnly;
    let serialized = serde_json::to_string(&catalog).unwrap();
    let error = parse_model_catalog(&serialized, "fixture").unwrap_err();
    assert!(error.to_string().contains("qualification-only"));
}

#[test]
fn signed_catalog_approval_rejects_pack_digest_drift() {
    let mut catalog =
        catalog_with_hip_execution_approval(CatalogExecutionApprovalDecision::Activatable);
    catalog.execution_approvals.as_mut().unwrap().cells[0].pack_content_sha256 =
        BACKEND_SHA_C.to_string();
    let serialized = serde_json::to_string(&catalog).unwrap();
    let error = parse_model_catalog(&serialized, "fixture").unwrap_err();
    assert!(error.to_string().contains("pack digest"));
}

#[test]
fn resolve_catalog_backend_pull_reports_available_on_unknown_id() {
    let catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_hip_backend_json()),
        "fixture",
    )
    .unwrap();
    let error = resolve_catalog_backend_pull(&catalog, "cuda").unwrap_err();
    match error {
        BackendResolutionError::UnknownBackend {
            reference,
            available,
        } => {
            assert_eq!(reference, "cuda");
            assert!(available.contains("hip-radeon"));
        }
        other => panic!("expected UnknownBackend, got {other:?}"),
    }
}

#[test]
fn resolve_catalog_backend_pull_errors_when_no_backends() {
    let catalog = parse_model_catalog(&catalog_json(), "fixture").unwrap();
    assert_eq!(
        resolve_catalog_backend_pull(&catalog, "hip-radeon").unwrap_err(),
        BackendResolutionError::NoBackends
    );
}

#[test]
fn compatible_backend_resolution_requires_exact_host_abi() {
    let catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_hip_backend_json()),
        "fixture",
    )
    .unwrap();
    let mut host = catalog.backends[0].host_abi.clone();
    host.ggml_revision = "d".repeat(40);
    let resolved = resolve_compatible_catalog_backend_pull(
        &catalog,
        CatalogBackendVendor::Hip,
        &host,
        Some("gfx1200"),
    )
    .unwrap();
    assert_eq!(resolved.backend_id, "hip-radeon");

    let mut incompatible = host;
    incompatible.fingerprint = BACKEND_SHA_B.to_string();
    assert!(matches!(
        resolve_compatible_catalog_backend_pull(
            &catalog,
            CatalogBackendVendor::Hip,
            &incompatible,
            Some("gfx1200"),
        ),
        Err(BackendResolutionError::NoCompatibleBackend { .. })
    ));
}

#[test]
fn compatible_backend_resolution_rejects_target_mismatch_and_ambiguity() {
    let mut catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_hip_backend_json()),
        "fixture",
    )
    .unwrap();
    let host = catalog.backends[0].host_abi.clone();
    catalog.backends[0].targets = vec!["gfx1100".to_string()];
    assert!(matches!(
        resolve_compatible_catalog_backend_pull(
            &catalog,
            CatalogBackendVendor::Hip,
            &host,
            Some("gfx1200"),
        ),
        Err(BackendResolutionError::NoCompatibleBackend { .. })
    ));

    let mut duplicate = catalog.backends[0].clone();
    duplicate.id = "hip-radeon-second".to_string();
    catalog.backends.push(duplicate);
    assert!(matches!(
        resolve_compatible_catalog_backend_pull(
            &catalog,
            CatalogBackendVendor::Hip,
            &host,
            Some("gfx1100"),
        ),
        Err(BackendResolutionError::AmbiguousCompatibleBackend { .. })
    ));
}

#[test]
fn compatible_gpu_backend_resolution_defends_against_targetless_in_memory_catalogs() {
    let mut catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_hip_backend_json()),
        "fixture",
    )
    .unwrap();
    let host = catalog.backends[0].host_abi.clone();
    // Public catalog parsing rejects this already. Keep the resolver defensive
    // for programmatic callers that construct a catalog in memory.
    catalog.backends[0].targets.clear();
    assert!(matches!(
        resolve_compatible_catalog_backend_pull_for_driver(
            &catalog,
            CatalogBackendVendor::Hip,
            &host,
            Some("gfx1200"),
            Some("6.0.0"),
        ),
        Err(BackendResolutionError::NoCompatibleBackend { .. })
    ));
}

fn valid_cuda_backend_json() -> String {
    valid_hip_backend_json()
        .replace("\"id\": \"hip-radeon\"", "\"id\": \"cuda-geforce\"")
        .replace("\"vendor\": \"hip\"", "\"vendor\": \"cuda\"")
        .replace("AMD ROCm (HIP)", "NVIDIA CUDA")
        .replace("gfx1200", "sm_89")
        .replace("ggml-hip.dll", "ggml-cuda.dll")
}

#[test]
fn compatible_cuda_backend_resolution_requires_a_parseable_driver_at_or_above_the_floor() {
    let mut catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_cuda_backend_json()),
        "fixture",
    )
    .unwrap();
    catalog.backends[0].min_driver_api = Some("12.8.0".to_string());
    let host = catalog.backends[0].host_abi.clone();

    for driver in [None, Some(""), Some("unknown"), Some("12.7.0")] {
        assert!(matches!(
            resolve_compatible_catalog_backend_pull_for_driver(
                &catalog,
                CatalogBackendVendor::Cuda,
                &host,
                Some("sm_89"),
                driver,
            ),
            Err(BackendResolutionError::NoCompatibleBackend { .. })
        ));
    }

    for driver in [Some("12.8.0"), Some("12.8.0.0"), Some("13.0")] {
        assert_eq!(
            resolve_compatible_catalog_backend_pull_for_driver(
                &catalog,
                CatalogBackendVendor::Cuda,
                &host,
                Some("sm_89"),
                driver,
            )
            .unwrap()
            .backend_id,
            "cuda-geforce"
        );
    }
}

#[test]
fn compatible_hip_backend_resolution_ignores_bundled_runtime_driver_floor() {
    let mut catalog = parse_model_catalog(
        &catalog_json_with_backends(&valid_hip_backend_json()),
        "fixture",
    )
    .unwrap();
    catalog.backends[0].min_driver_api = Some("7.2.0".to_string());
    let host = catalog.backends[0].host_abi.clone();

    for driver in [
        None,
        Some(""),
        Some("unknown"),
        Some("7.1.51"),
        Some("7.2.0"),
    ] {
        assert_eq!(
            resolve_compatible_catalog_backend_pull_for_driver(
                &catalog,
                CatalogBackendVendor::Hip,
                &host,
                Some("gfx1200"),
                driver,
            )
            .unwrap()
            .backend_id,
            "hip-radeon"
        );
    }
}

#[test]
fn local_file_catalog_identity_allows_file_backend_urls() {
    assert!(backend_file_url_is_allowed(
        "file:///tmp/catalog.json",
        "file:///tmp/ggml-hip.dll",
    ));
    assert!(backend_file_url_is_allowed(
        "https://catalog.openasr.org/v1/catalog.json",
        "https://dl.openasr.org/plugin.dll",
    ));
    assert!(!backend_file_url_is_allowed(
        "https://catalog.openasr.org/v1/catalog.json",
        "file:///tmp/ggml-hip.dll",
    ));
    assert!(
        !backend_file_url_is_allowed(r"E:\openasr\catalog.json", "file:///tmp/ggml-hip.dll"),
        "cached filesystem path is not the catalog identity; file:// backend URLs follow the signed source URL"
    );
}

#[test]
fn live_backend_driver_floor_drops_only_hip_catalog_minimum() {
    assert_eq!(
        live_backend_driver_floor(CatalogBackendVendor::Hip, Some("7.2.0")),
        None
    );
    assert_eq!(
        live_backend_driver_floor(CatalogBackendVendor::Cuda, Some("12.8.0")),
        Some("12.8.0")
    );
    assert_eq!(
        live_backend_driver_floor(CatalogBackendVendor::Vulkan, Some("1.3.0")),
        Some("1.3.0")
    );
}

#[test]
fn a_new_family_quant_is_discoverable_and_plannable_without_cli_hints() {
    let mut catalog = parse_model_catalog(&catalog_json(), "fixture").unwrap();
    let id = "moonshine-tiny";
    let new = "moonshine-tiny:q4";
    assert!(
        catalog
            .resolve_public_model(id)
            .unwrap()
            .quants
            .iter()
            .all(|q| q.pull != new)
    );
    let model = catalog.models.iter_mut().find(|m| m.id == id).unwrap();
    let mut quant = alias_contract_quant(id, "q4_k", "q4", &model.hf_revision);
    quant.size_bytes = 7;
    quant.perf.as_mut().unwrap().peak_rss_bytes = Some(400);
    model.quants.push(quant);
    let profile = CatalogQuantRecommendationProfile {
        memory_budget_bytes: Some(500),
    };
    let advice = catalog.installation_advice(profile);
    assert_eq!(advice.quant_pulls[id], new);
    let pull = resolve_contract_pull(&catalog, &advice.quant_pulls[id]);
    assert_eq!(pull.quant, "q4_k");
    assert_eq!(pull.size_bytes, 7);
    assert_eq!(pull.filename, "moonshine-tiny-q4_k.oasr");
}
