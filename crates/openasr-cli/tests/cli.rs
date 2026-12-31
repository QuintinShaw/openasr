use assert_cmd::Command;
use openasr_core::api::backend::transcribe_with_mock_backend;
use openasr_core::testing::{
    TinyGgufFixtureSpec, external_test_fixture_path, write_local_dev_signed_catalog,
    write_reserved_oasr_container, write_tiny_gguf_runtime_source,
};
use openasr_core::{ResponseFormat, TranscriptionRequest, render_transcription};
use predicates::prelude::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};
use tempfile::TempDir;

fn openasr() -> Command {
    let mut command = Command::cargo_bin("openasr").expect("openasr binary");
    command.env("OPENASR_HOME", isolated_openasr_home());
    clear_inherited_openasr_env(&mut command);
    command
}

fn openasr_with_home(home: &Path) -> Command {
    let mut command = Command::cargo_bin("openasr").expect("openasr binary");
    command.env("OPENASR_HOME", home);
    clear_inherited_openasr_env(&mut command);
    command
}

/// Keeps tests deterministic regardless of the developer's shell: the clap
/// `env` fallbacks (OPENASR_MODEL/OPENASR_ADDR) and consent env switches must
/// not bleed in from the parent process.
fn clear_inherited_openasr_env(command: &mut Command) {
    for key in [
        "OPENASR_MODEL",
        "OPENASR_ADDR",
        "OPENASR_ASSUME_YES",
        "OPENASR_OFFLINE",
        "OPENASR_CATALOG_URL",
        "OPENASR_CATALOG_FILE",
        "OPENASR_CATALOG_IDENTITY",
    ] {
        command.env_remove(key);
    }
}

fn isolated_openasr_home() -> PathBuf {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    let root = ROOT.get_or_init(|| {
        let path = std::env::temp_dir().join(format!("openasr-cli-tests-{}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create shared test root");
        path
    });
    let path = root.join(format!("case-{}", COUNTER.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create isolated OPENASR_HOME");
    path
}

fn temp_home() -> TempDir {
    tempfile::tempdir().expect("temporary OPENASR_HOME")
}

fn persist_v2_unset(home: &Path) {
    openasr_core::default_selection::persist_v2_record(
        home,
        openasr_core::default_selection::ActiveModelSelectionV2 {
            schema_version:
                openasr_core::default_selection::ACTIVE_MODEL_SELECTION_V2_SCHEMA_VERSION,
            selection_generation: 0,
            status: openasr_core::default_selection::ActiveModelSelectionStatus::Unset,
            pull: None,
            model_id: None,
            quant: None,
            architecture_id: None,
            expected_pack: None,
            quant_preference: openasr_core::QuantPreference::Auto,
            execution_intent: "auto".to_string(),
            checksum: String::new(),
        },
    )
    .expect("persist V2 unset selection");
}

fn persist_v2_not_installed(home: &Path, model_id: &str) {
    openasr_core::default_selection::persist_v2_record(
        home,
        openasr_core::default_selection::ActiveModelSelectionV2 {
            schema_version:
                openasr_core::default_selection::ACTIVE_MODEL_SELECTION_V2_SCHEMA_VERSION,
            selection_generation: 0,
            status: openasr_core::default_selection::ActiveModelSelectionStatus::NotInstalled,
            pull: Some(model_id.to_string()),
            model_id: Some(model_id.to_string()),
            quant: None,
            architecture_id: None,
            expected_pack: None,
            quant_preference: openasr_core::QuantPreference::Auto,
            execution_intent: "auto".to_string(),
            checksum: String::new(),
        },
    )
    .expect("persist V2 selected model");
}

fn temp_input_wav() -> tempfile::NamedTempFile {
    let file = tempfile::Builder::new()
        .prefix("openasr-test-")
        .suffix(".wav")
        .tempfile()
        .expect("temporary wav");
    std::fs::write(file.path(), b"not a real wav").expect("write sample");
    file
}

fn sample_wav_fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/jfk.wav")
        .canonicalize()
        .expect("sample wav fixture path must exist")
}

/// A genuinely decodable 16 kHz mono PCM16 wav (a copy of the `jfk.wav`
/// fixture) -- unlike `temp_input_wav` above (deliberately invalid bytes),
/// for tests where audio preparation must actually succeed so a *different*
/// validation further down the pipeline (model-id mismatch, here) is what
/// gets exercised, instead of an audio-decode error masking it.
fn valid_temp_input_wav() -> tempfile::NamedTempFile {
    let file = tempfile::Builder::new()
        .prefix("openasr-test-")
        .suffix(".wav")
        .tempfile()
        .expect("temporary wav");
    std::fs::copy(sample_wav_fixture_path(), file.path()).expect("copy sample wav fixture");
    file
}

fn expected_mock_rendered_transcription(
    model: &str,
    file_name: &str,
    format: ResponseFormat,
) -> String {
    let transcription = transcribe_with_mock_backend(
        TranscriptionRequest::new(PathBuf::from(file_name), model)
            .with_display_file_name(Some(file_name.to_string())),
    )
    .expect("mock transcription");
    render_transcription(&transcription, format).expect("render transcription")
}

fn write_gguf_package(path: &std::path::Path) {
    let spec = TinyGgufFixtureSpec::new(Default::default());
    write_tiny_gguf_runtime_source(path, &spec).expect("write mock gguf runtime source");
}

fn write_whisper_oasr_v1_fixture(path: &std::path::Path, model_id: &str) {
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_graph_ready_for_runtime_fail_closed(model_id);
    write_tiny_gguf_runtime_source(path, &spec).expect("write whisper gguf runtime source");
}

fn write_whisper_oasr_v1_fixture_missing_tokenizer(path: &std::path::Path, model_id: &str) {
    // Keep the graph and production-window metadata valid so the verifier's
    // intended failure is the missing tokenizer key, not an earlier shape or
    // package-contract rejection.
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_graph_ready_for_tokenizer_fail_closed(model_id);
    write_tiny_gguf_runtime_source(path, &spec).expect("write whisper gguf runtime source");
}

fn write_moonshine_oasr_v1_fixture(path: &std::path::Path, model_id: &str) {
    let spec = TinyGgufFixtureSpec::moonshine_oasr_v1_runtime_ready(model_id);
    write_tiny_gguf_runtime_source(path, &spec).expect("write moonshine gguf runtime source");
}

fn write_reserved_oasr_package(path: &std::path::Path) {
    write_reserved_oasr_container(path).expect("write reserved oasr package fixture");
}

fn catalog_model_fixture(
    id: &str,
    display_name: &str,
    family: &str,
    aliases: Vec<&str>,
    size: &str,
    license: &str,
    license_url: &str,
    license_class: &str,
    sha256: &str,
    size_bytes: u64,
) -> Value {
    const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
    let pull_alias = aliases.first().map(|value| (*value).to_string());
    let aliases = aliases.into_iter().map(str::to_string).collect::<Vec<_>>();
    json!({
      "id": id,
      "display_name": display_name,
      "family": family,
      "aliases": aliases,
      "pull_alias": pull_alias,
      "size": size,
      "languages": ["en"],
      "vendor": "Useful Sensors",
      "license": license,
      "license_url": license_url,
      "license_class": license_class,
      "hf_repo": format!("OpenASR/{id}"),
      "hf_revision": REVISION,
      "public": true,
      "min_cli_version": "0.1.0",
      "recommended_quant": "q8_0",
      "pull_recommended": format!("{id}:q8"),
      "quants": [
        {
          "quant": "q8_0",
          "suffix": "q8",
          "pull": format!("{id}:q8"),
          "filename": format!("{id}-q8_0.oasr"),
          "url": format!("https://huggingface.co/OpenASR/{id}/resolve/{REVISION}/{id}-q8_0.oasr"),
          "sha256": sha256,
          "size_bytes": size_bytes,
          "recommended": true
        }
      ]
    })
}

fn write_catalog_models_fixture(path: &std::path::Path, models: Vec<Value>) {
    let catalog = json!({
      "schema_version": 1,
      "generated_at": "2026-05-31T00:00:00Z",
      "catalog_url": "https://catalog.openasr.org/v1/catalog.json",
      "models": models
    });
    let json = serde_json::to_string_pretty(&catalog).expect("serialize catalog fixture");
    // A local `file://` catalog now requires the same signed sidecar a
    // production HTTPS catalog does; sign it with the public local-dev key so
    // `--catalog-url file://<path>` fixtures keep loading.
    write_local_dev_signed_catalog(path, &json, 1);
}

fn write_catalog_fixture(path: &std::path::Path, sha256: &str, size_bytes: u64) {
    write_catalog_models_fixture(
        path,
        vec![catalog_model_fixture(
            "moonshine-tiny",
            "Moonshine Tiny",
            "moonshine",
            vec!["moonshine"],
            "tiny",
            "MIT",
            "https://huggingface.co/UsefulSensors/moonshine-tiny",
            "permissive",
            sha256,
            size_bytes,
        )],
    );
}

fn write_unsupported_catalog_schema_fixture(path: &std::path::Path) {
    let catalog = json!({
      "schema_version": 99,
      "generated_at": "2026-05-31T00:00:00Z",
      "catalog_url": "https://catalog.openasr.org/v1/catalog.json",
      "models": []
    });
    let json = serde_json::to_string_pretty(&catalog).expect("serialize catalog fixture");
    write_local_dev_signed_catalog(path, &json, 1);
}

fn write_ambiguous_moonshine_catalog_fixture(
    path: &std::path::Path,
    tiny_sha256: &str,
    tiny_size_bytes: u64,
) {
    write_catalog_models_fixture(
        path,
        vec![
            catalog_model_fixture(
                "moonshine-tiny",
                "Moonshine Tiny",
                "moonshine",
                vec!["moonshine"],
                "tiny",
                "MIT",
                "https://huggingface.co/UsefulSensors/moonshine-tiny",
                "permissive",
                tiny_sha256,
                tiny_size_bytes,
            ),
            catalog_model_fixture(
                "moonshine-base",
                "Moonshine Base",
                "moonshine",
                vec!["moonshine"],
                "base",
                "MIT",
                "https://huggingface.co/UsefulSensors/moonshine-base",
                "permissive",
                "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
                1,
            ),
        ],
    );
}

fn write_gated_catalog_fixture(path: &std::path::Path) {
    write_catalog_models_fixture(
        path,
        vec![catalog_model_fixture(
            "restricted-model-fixture",
            "Restricted model fixture",
            "whisper",
            vec!["restricted-legacy"],
            "0.6b",
            "NVIDIA model license",
            "https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/fixture-model",
            "gated",
            "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
            1,
        )],
    );
}

#[test]
fn agent_skill_is_version_bound_and_needs_no_model_home() {
    let temp = tempfile::tempdir().unwrap();
    let unusable_home = temp.path().join("file");
    std::fs::write(&unusable_home, b"not a directory").unwrap();
    let version = env!("CARGO_PKG_VERSION");
    for (args, expected) in [
        (vec!["skill"], "openasr list --json"),
        (vec!["skill", "workflows"], "openasr align"),
        (vec!["skill", "http"], "/v1/audio/transcriptions"),
        (vec!["skill", "devices"], "openasr backend plan"),
    ] {
        let result = openasr_with_home(&unusable_home)
            .args(args)
            .assert()
            .success();
        let output = std::str::from_utf8(&result.get_output().stdout).unwrap();
        assert!(output.starts_with(&format!("[openasr:skill] CLI {version}\n")));
        assert!(output.contains(expected));
        assert!(
            output
                .trim_end()
                .ends_with(&format!("[openasr:skill] end {version}"))
        );
    }
}

#[test]
fn agent_offline_policy_extends_to_the_desktop_protocol() {
    let tmp = tempfile::tempdir().unwrap();
    for args in [
        ["install", "untrusted"],
        ["install-activate", "untrusted"],
        ["install-activate-provider", "cuda"],
        ["prepare-provider", "hip"],
    ] {
        openasr_with_home(tmp.path())
            .env("OPENASR_OFFLINE", "1")
            .env("OPENASR_ASSUME_YES", "1")
            .arg("__openasr-backend-plugin")
            .args(args)
            .assert()
            .failure()
            .stderr(predicate::str::contains(
                "Offline mode requires a confirmed cached provider plan",
            ));
    }
    assert!(!tmp.path().join("backends/active.json").exists());
}

#[test]
fn desktop_uninstall_accepts_all_gpu_providers_and_rejects_unknown_names() {
    let home = tempfile::tempdir().unwrap();
    let uninstall = |provider: &str| {
        openasr_with_home(home.path())
            .env("OPENASR_OFFLINE", "1")
            .args(["__openasr-backend-plugin", "uninstall", provider])
            .assert()
    };
    for provider in ["vulkan", "cuda", "hip"] {
        let result = uninstall(provider).success();
        let report: serde_json::Value =
            serde_json::from_slice(&result.get_output().stdout).unwrap();
        assert_eq!(report["schema_version"], 1);
        assert_eq!(report["event"], "uninstalled");
        assert_eq!(report["provider"], provider);
        assert_eq!(report["removed_pack_directories"], 0);
    }
    uninstall("unknown").code(2);
}

#[test]
fn agent_backend_status_is_local_and_install_requires_a_plan_even_with_assume_yes() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let source = format!("http://{}/catalog.json", listener.local_addr().unwrap());
    let output = openasr_with_home(home)
        .env("OPENASR_CATALOG_URL", &source)
        .args(["backend", "status", "--json"])
        .assert()
        .success();
    let status: serde_json::Value = serde_json::from_slice(&output.get_output().stdout).unwrap();
    assert_eq!(status["schema_version"], 1);
    assert!(matches!(
        status["host_mode"].as_str(),
        Some("legacy_static" | "neutral_dynamic")
    ));
    assert!(status["activated"].is_null());
    for args in [
        &["backend", "install", "cuda", "--enable"][..],
        &["backend", "install", "hip", "--json"],
        &["backend", "plan", "unknown"],
        &["backend", "prepare-qualification", "test"],
    ] {
        openasr_with_home(home)
            .env("OPENASR_CATALOG_URL", &source)
            .env("OPENASR_ASSUME_YES", "1")
            .args(args)
            .assert()
            .code(2);
    }
    for args in [
        &["backend", "plan", "hip", "--refresh", "--json"][..],
        &[
            "backend",
            "install",
            "cuda",
            "--plan-id",
            "stale",
            "--enable",
            "--json",
        ],
    ] {
        let output = openasr_with_home(home)
            .env("OPENASR_CATALOG_URL", &source)
            .env("OPENASR_OFFLINE", "1")
            .args(args)
            .assert()
            .failure();
        let record: serde_json::Value =
            serde_json::from_slice(&output.get_output().stdout).unwrap();
        assert_eq!(record["event"], "failed");
    }
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    assert!(!home.join("backends/active.json").exists());
}

#[test]
fn agent_list_json_leaves_pre_content_store_install_untouched() {
    let home = tempfile::tempdir().unwrap();
    let model = "whisper-runtime";
    let dir = home.path().join("models").join(model).join("q8_0");
    std::fs::create_dir_all(&dir).unwrap();
    let pack = dir.join("fixture.oasr");
    write_tiny_gguf_runtime_source(
        &pack,
        &TinyGgufFixtureSpec::whisper_oasr_v1_graph_ready_for_runtime_fail_closed(model),
    )
    .unwrap();
    let bytes = std::fs::read(&pack).unwrap();
    let legacy = json!({
        "model_id": model, "display_name": model, "quant": "q8_0", "suffix": "q8",
        "pull": "whisper-runtime:q8", "filename": "fixture.oasr", "path": pack,
        "url": "https://example.invalid/fixture.oasr", "hf_revision": "test",
        "sha256": hex::encode(Sha256::digest(&bytes)),
        "size_bytes": bytes.len(), "installed_at_unix_seconds": 1,
    });
    std::fs::write(
        dir.join("installed.json"),
        serde_json::to_vec(&legacy).unwrap(),
    )
    .unwrap();

    let result = openasr_with_home(home.path())
        .args(["list", "--json"])
        .assert()
        .success()
        .stderr(predicate::str::contains("legacy model installation"));
    let packs: Vec<openasr_core::InstalledPack> =
        serde_json::from_slice(&result.get_output().stdout).unwrap();
    assert!(packs.is_empty());
    assert_eq!(std::fs::read(pack).unwrap(), bytes);
    assert!(dir.join("installed.json").is_file());
    openasr_with_home(home.path())
        .args(["config", "list"])
        .assert()
        .success()
        .stderr(predicate::str::contains("legacy model installation").not());
    openasr_with_home(home.path())
        .arg("doctor")
        .assert()
        .success()
        .stderr(predicate::str::contains("legacy model installation"));
}

#[test]
fn agent_model_discovery_distinguishes_inventory_search_and_exact_lookup() {
    let home = tempfile::tempdir().unwrap();
    let query = |args: &[&str]| {
        let result = openasr_with_home(home.path()).args(args).assert().success();
        serde_json::from_slice::<Value>(&result.get_output().stdout).unwrap()
    };
    assert_eq!(query(&["list", "--json"]), json!([]));
    let card = query(&["show", "whisper-small", "--json"]);
    assert_eq!(card["id"], "whisper-small");
    assert_eq!(card["kind"], "asr-model");
    assert_eq!(card["requires_license_acceptance"], false);
    assert_eq!(card.get("update_required_to"), Some(&Value::Null));
    assert!(
        card["quants"]
            .as_array()
            .unwrap()
            .iter()
            .any(|q| q["recommended"] == true)
    );
    openasr_with_home(home.path())
        .args(["search", "whisper-small"])
        .assert()
        .success()
        .stdout(predicate::str::contains("whisper-small.en"));
    openasr_with_home(home.path())
        .args(["show", "whisper-small"])
        .assert()
        .success()
        .stdout(predicate::str::contains("whisper-small.en").not())
        .stdout(predicate::str::contains("Languages for whisper-small:"));
    for id in ["whisper-sma", "nonexistent-test-model"] {
        openasr_with_home(home.path())
            .args(["show", id, "--json"])
            .assert()
            .failure()
            .stdout(predicate::str::is_empty())
            .stderr(predicate::str::contains("Unknown model ID"));
    }
}

#[test]
fn offline_agent_discovery_and_file_transcription_do_not_contact_a_remote_catalog() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let source = format!("https://{}/catalog.json", listener.local_addr().unwrap());
    let home = tempfile::tempdir().unwrap();
    let run = |args: &[&str], offline_env: bool| {
        let mut command = openasr_with_home(home.path());
        command
            .env("OPENASR_CATALOG_URL", &source)
            .env("NO_PROXY", "*");
        if offline_env {
            command.env("OPENASR_OFFLINE", "1");
        }
        command
            .args(args)
            .timeout(std::time::Duration::from_secs(10))
            .assert()
    };
    // Search retains its documented fallback; exact lookup must never substitute
    // the official model card for an unavailable custom catalog.
    run(&["search", "whisper"], true).success();
    run(&["show", "whisper-small", "--json"], true)
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("offline"));
    run(
        &[
            "transcribe",
            sample_wav_fixture_path().to_str().unwrap(),
            "--model",
            "whisper-small",
            "--backend",
            "mock",
            "--offline",
        ],
        false,
    )
    .failure()
    .stderr(predicate::str::contains("offline"));
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn offline_pull_never_contacts_an_explicit_catalog_even_for_local_import() {
    let home = tempfile::tempdir().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let source = format!("https://{}/catalog.json", listener.local_addr().unwrap());
    for import in [true, false] {
        let mut cmd = openasr_with_home(home.path());
        cmd.env("OPENASR_OFFLINE", "1")
            .env("OPENASR_ASSUME_YES", "1")
            .env("NO_PROXY", "*")
            .args(["pull", "whisper-tiny:q8", "--catalog-url", &source]);
        if import {
            cmd.arg("--from").arg(home.path().join("local.oasr"));
        }
        let result = cmd.timeout(std::time::Duration::from_secs(3)).assert();
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock,
        );
        let error = result.failure().stderr(predicate::str::contains("offline"));
        if import {
            error.stderr(predicate::str::contains("catalog"));
        } else {
            error.code(4).stderr(predicate::str::contains("--from"));
        }
    }
}

#[test]
fn agent_empty_home_reports_one_complete_plan_without_downloading() {
    let home = tempfile::tempdir().unwrap();
    let input = valid_temp_input_wav();
    let result = openasr_with_home(home.path())
        .arg("transcribe")
        .arg(input.path())
        .args(["--offline", "--yes", "--diarize", "-f", "verbose_json"])
        .assert()
        .code(4)
        .stdout("");
    let stderr = std::str::from_utf8(&result.get_output().stderr).unwrap();
    let plans: Vec<_> = stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .collect();
    assert_eq!(plans.len(), 1, "{stderr}");
    let plan = &plans[0];
    assert_eq!(plan["status"], "missing_packs");
    assert_eq!(plan["offline"], true);
    let packs = plan["packs"].as_array().unwrap();
    assert_eq!(packs.len(), 4);
    assert_eq!(packs[0]["pull"], "qwen3-asr-0.6b:q4");
    for id in [
        "redimnet2-b6-cn",
        "pyannote-segmentation-3.0",
        "qwen3-forced-aligner-0.6b",
    ] {
        assert!(
            packs
                .iter()
                .any(|p| p["pull"].as_str().unwrap().starts_with(&format!("{id}:")))
        );
    }
    assert_eq!(
        plan["download_bytes"],
        packs
            .iter()
            .map(|p| p["size_bytes"].as_u64().unwrap())
            .sum::<u64>()
    );
    assert!(
        packs
            .iter()
            .all(|p| p["license_url"].is_string() && p["requires_license_acceptance"].is_boolean())
    );
    assert!(
        openasr_core::list_installed_packs(home.path())
            .unwrap()
            .is_empty()
    );
    assert!(
        openasr_core::default_selection::current_default_model(home.path())
            .unwrap()
            .is_none()
    );
}

#[test]
fn transcription_refuses_impossible_language_and_explicit_missing_embedder_before_download() {
    let home = temp_home();
    let input = valid_temp_input_wav();
    for args in [
        vec!["--language", "zz"],
        vec!["--language", "en", "-m", "qwen3-asr-0.6b"],
    ] {
        openasr_with_home(home.path())
            .arg("transcribe")
            .arg(input.path())
            .args(["--offline", "--yes", "--diarize"])
            .args(args)
            .assert()
            .code(3)
            .stderr(predicate::str::contains("--language"))
            .stderr(predicate::str::contains("openasr pull").not());
    }
    openasr_with_home(home.path())
        .env(
            "OPENASR_PYANNOTE_PACK",
            home.path().join("missing-segmenter.oasr"),
        )
        .arg("transcribe")
        .arg(input.path())
        .args(["--offline", "--yes", "--diarize"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("speaker segmenter is unavailable"))
        .stderr(predicate::str::contains("openasr pull").not());
    assert!(
        openasr_core::list_installed_packs(home.path())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn benchmark_never_plans_subtitle_alignment() {
    let home = temp_home();
    let input = valid_temp_input_wav();
    for format in ["srt", "vtt"] {
        openasr_with_home(home.path())
            .arg("transcribe")
            .arg(input.path())
            .args(["--offline", "--benchmark", "-f", format])
            .assert()
            .code(4)
            .stderr(predicate::str::contains("qwen3-asr"))
            .stderr(predicate::str::contains("forced-aligner").not());
    }
}

#[test]
fn offline_prevents_automatic_pull_across_flag_and_environment_sources() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let source = format!("https://{}/catalog.json", listener.local_addr().unwrap());
    for (offline_env, yes_env) in [(false, false), (true, false), (false, true), (true, true)] {
        let home = tempfile::tempdir().unwrap();
        let mut command = openasr_with_home(home.path());
        command
            .env("OPENASR_CATALOG_URL", &source)
            .env("NO_PROXY", "*")
            .arg("transcribe")
            .arg(sample_wav_fixture_path())
            .args(["--model", "whisper-small"]);
        if offline_env {
            command.env("OPENASR_OFFLINE", "1");
        } else {
            command.arg("--offline");
        }
        if yes_env {
            command.env("OPENASR_ASSUME_YES", "1");
        } else {
            command.arg("--yes");
        }
        command
            .timeout(std::time::Duration::from_secs(10))
            .assert()
            .code(4)
            .stderr(predicate::str::contains("offline"));
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
}

#[test]
fn agent_show_reports_pull_requirements_before_consent() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("catalog.json");
    let mut model = catalog_model_fixture(
        "moonshine-tiny",
        "Moonshine Tiny",
        "moonshine",
        vec![],
        "tiny",
        "CC BY-NC 4.0",
        "https://example.invalid/license",
        "noncommercial",
        &"0".repeat(64),
        1024,
    );
    model["min_core_version"] = json!("99.0.0");
    write_catalog_models_fixture(&path, vec![model]);
    let result = openasr_with_home(&temp.path().join("home"))
        .env("OPENASR_CATALOG_URL", format!("file://{}", path.display()))
        .args(["show", "moonshine-tiny", "--json"])
        .assert()
        .success();
    let card: Value = serde_json::from_slice(&result.get_output().stdout).unwrap();
    assert_eq!(card["update_required_to"], "99.0.0");
    assert_eq!(card["requires_license_acceptance"], true);
    assert_eq!(card["license_url"], "https://example.invalid/license");
}

#[test]
fn short_help_keeps_common_options_and_points_to_full_help() {
    let result = openasr().args(["transcribe", "-h"]).assert().success();
    let short = std::str::from_utf8(&result.get_output().stdout).unwrap();
    assert!(short.contains("--diarize"));
    assert!(short.contains("--help"));
    assert!(!short.contains("--benchmark"));
    openasr()
        .args(["transcribe", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--benchmark"));
}

#[test]
fn help_does_not_list_removed_legacy_backends() {
    // --backend is hidden from the default help now (native is the default; mock
    // is a testing-only affordance), so the help surfaces no backend names at all
    // -- least of all the removed legacy ones. The advanced longform/VAD knobs are
    // hidden too, keeping the default help newcomer-friendly.
    openasr()
        .args(["transcribe", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("sensevoice-onnx").not())
        .stdout(predicate::str::contains("whisper.cpp").not())
        .stdout(predicate::str::contains("vad-threshold-db").not());
}

#[test]
fn live_file_replay_stops_at_the_requested_capture_limit() {
    let input = sample_wav_fixture_path();
    let result = openasr()
        .args([
            "live",
            "--input-file",
            input.to_str().unwrap(),
            "--model",
            "whisper-small",
            "--backend",
            "mock",
            "--offline",
            "--format",
            "jsonl",
            "--max-seconds",
            "1",
        ])
        .assert()
        .success();
    let output = std::str::from_utf8(&result.get_output().stdout).unwrap();
    let events: Vec<Value> = output
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events.last().unwrap()["type"], "session.closed");
    let ends: Vec<u64> = events.iter().filter_map(|e| e["end_ms"].as_u64()).collect();
    assert!(!ends.is_empty());
    assert!(ends.iter().all(|end| *end <= 1000), "{ends:?}");
}

#[test]
fn live_input_file_help_documents_near_real_time_pacing() {
    openasr()
        .args(["live", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Near-real-time pacing"))
        .stdout(predicate::str::contains("one hour of audio takes roughly"))
        .stdout(predicate::str::contains("one hour of wall-clock time"));
}

#[test]
fn serve_help_documents_local_default_and_remote_security() {
    openasr()
        .args(["serve", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Defaults to local HTTP on 127.0.0.1",
        ))
        .stdout(predicate::str::contains("HTTPS/WSS"))
        .stdout(predicate::str::contains("--tls-self-signed"))
        .stdout(predicate::str::contains("--pairing-admin-token-env"))
        .stdout(predicate::str::contains("--pairing-admin-token-file"));
}

#[test]
fn model_pack_validate_accepts_oasr_file() {
    let temp = tempfile::tempdir().expect("tempdir");
    let package = temp.path().join("fixture-model.oasr");
    write_gguf_package(&package);

    openasr()
        .args(["verify", &package.display().to_string()])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Validated local ggml model package",
        ))
        .stdout(predicate::str::contains(
            "No downloads or inference were performed.",
        ));
}

#[test]
fn model_pack_validate_accepts_oasr_extension_when_magic_is_gguf() {
    let temp = tempfile::tempdir().expect("tempdir");
    let package = temp.path().join("fixture-model.oasr");
    write_gguf_package(&package);

    openasr()
        .args(["verify", &package.display().to_string()])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Validated local ggml model package",
        ));
}

#[test]
fn model_pack_inspect_prints_ggml_probe_summary() {
    let temp = tempfile::tempdir().expect("tempdir");
    let package = temp.path().join("fixture-model.oasr");
    write_gguf_package(&package);

    openasr()
        .args(["show", &package.display().to_string()])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Format: .oasr (OpenASR native pack)",
        ))
        .stdout(predicate::str::contains("Extension hint: .oasr"))
        .stdout(predicate::str::contains("Warnings: none"));
}

#[test]
fn model_pack_validate_rejects_reserved_oasr_magic() {
    let temp = tempfile::tempdir().expect("tempdir");
    let package = temp.path().join("fixture-model.oasr");
    write_reserved_oasr_package(&package);

    openasr()
        .args(["verify", &package.display().to_string()])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "reserved non-GGUF container magic",
        ));
}

#[test]
fn model_pack_validate_rejects_remote_looking_path() {
    openasr()
        .args(["verify", "https://example.invalid/model.gguf"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("remote URLs are not supported"));
}

#[test]
fn model_pack_validate_rejects_missing_path() {
    let missing =
        std::env::temp_dir().join(format!("missing-model-pack-{}.oasr", std::process::id()));
    let _ = std::fs::remove_dir_all(&missing);

    openasr()
        .args(["verify", &missing.display().to_string()])
        .assert()
        .failure()
        .stderr(predicate::str::contains("does not exist"));
}

#[test]
fn model_pack_validate_rejects_parent_alias_path() {
    let temp = tempfile::tempdir().expect("tempdir");
    let package = temp.path().join("fixture-model.oasr");
    write_gguf_package(&package);
    let parent_alias = format!("{}/..", package.display());

    openasr()
        .args(["verify", &parent_alias])
        .assert()
        .failure()
        .stderr(
            predicate::str::contains("Model package path").and(
                predicate::str::contains("does not exist")
                    .or(predicate::str::contains("must be a local .oasr file")),
            ),
        );
}

#[test]
fn model_pack_validate_rejects_directory_path() {
    let temp = tempfile::tempdir().expect("tempdir");
    let dir_path = temp.path().join("fixture-model.openasr");
    std::fs::create_dir_all(&dir_path).expect("create directory");

    openasr()
        .args(["verify", &dir_path.display().to_string()])
        .assert()
        .failure()
        .stderr(predicate::str::contains("must be a local .oasr file"));
}

#[test]
fn model_pack_validate_rejects_unknown_magic() {
    let temp = tempfile::tempdir().unwrap();
    let package = temp.path().join("fixture-model.oasr");
    std::fs::write(&package, b"ABCDfixture").expect("write unknown magic fixture");

    openasr()
        .args(["verify", &package.display().to_string()])
        .assert()
        .failure()
        .stderr(predicate::str::contains("unknown magic bytes"));
}

// --- New local-import subcommands (moonshine) ---
//
// These cover the CLI surface (parser wiring, required flags, quantization
// default) and the `.oasr`-only output contract at the CLI boundary, without
// needing a multi-GB HF source on disk: the suffix gate runs before any source
// read, so a non-.oasr output fails fast. The importer's heavy round-trip is
// covered by the (`#[ignore]`d) core round-trip tests + the bench suite.

#[test]
fn import_moonshine_local_help_lists_flags_and_quant_default() {
    openasr()
        .args(["model-pack", "import", "moonshine", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--package-id"))
        .stdout(predicate::str::contains("--quantization"))
        .stdout(predicate::str::contains("[default: fp16]"));
}

#[test]
fn import_whisper_local_rejects_non_oasr_output() {
    let temp = tempfile::tempdir().expect("tempdir");
    let source = temp.path().join("nonexistent-src");
    let output = temp.path().join("model.gguf");

    openasr()
        .args([
            "model-pack",
            "import",
            "whisper",
            &source.display().to_string(),
            &output.display().to_string(),
            "--package-id",
            "whisper-small",
            "--source-revision",
            "main",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("must end with .oasr"));
}

#[test]
fn import_qwen_local_rejects_non_oasr_output() {
    let temp = tempfile::tempdir().expect("tempdir");
    let source = temp.path().join("nonexistent-src");
    let output = temp.path().join("model.gguf");

    openasr()
        .args([
            "model-pack",
            "import",
            "qwen",
            &source.display().to_string(),
            &output.display().to_string(),
            "--package-id",
            "qwen3-asr-0.6b",
            "--source-revision",
            "main",
            "--license-source",
            "https://example.com/license",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("must end with .oasr"));
}

#[test]
fn import_cohere_local_rejects_non_oasr_output() {
    let temp = tempfile::tempdir().expect("tempdir");
    let source = temp.path().join("nonexistent-src");
    let output = temp.path().join("model.gguf");

    openasr()
        .args([
            "model-pack",
            "import",
            "cohere",
            &source.display().to_string(),
            &output.display().to_string(),
            "--package-id",
            "cohere-transcribe-03-2026",
            "--source-revision",
            "2026-03",
            "--license-source",
            "https://example.com/license",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("must end with .oasr"));
}

#[test]
fn import_moonshine_local_rejects_non_oasr_output() {
    let temp = tempfile::tempdir().expect("tempdir");
    let source = temp.path().join("nonexistent-src");
    let output = temp.path().join("model.gguf");

    openasr()
        .args([
            "model-pack",
            "import",
            "moonshine",
            &source.display().to_string(),
            &output.display().to_string(),
            "--package-id",
            "moonshine-tiny",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("must end with .oasr"));
}

#[test]
fn transcribe_mock_still_works() {
    let input = temp_input_wav();
    openasr()
        .args([
            "transcribe",
            &input.path().display().to_string(),
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
            "--format",
            "text",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("OpenASR mock transcription"));
}

#[test]
fn transcribe_mock_formats_match_core_renderers() {
    let input = sample_wav_fixture_path();
    for format in [
        ResponseFormat::Text,
        ResponseFormat::Json,
        ResponseFormat::VerboseJson,
        ResponseFormat::Srt,
        ResponseFormat::Vtt,
        ResponseFormat::Markdown,
    ] {
        let expected =
            expected_mock_rendered_transcription("whisper-large-v3-turbo", "jfk.wav", format);
        let assert = openasr()
            .args([
                "transcribe",
                &input.display().to_string(),
                "--backend",
                "mock",
                "--model",
                "whisper-large-v3-turbo",
                "--format",
                format.as_str(),
            ])
            .assert()
            .success();
        let output = String::from_utf8(assert.get_output().stdout.clone()).expect("utf8 stdout");
        assert_eq!(
            output,
            expected,
            "unexpected CLI output for {}",
            format.as_str()
        );
    }
}

// T5 (FireRedASR2-LLM real end-to-end + golden): the only golden case that
// needs the FULL longform/auto-VAD slicing orchestrator (input >40s, over
// this family's upstream single-utterance cap), so unlike the family's other
// golden_diff cases (`firered_llm::executor::tests`, which call the
// low-level `FireRedLlmGgmlExecutor` directly and can't exercise longform),
// this one drives the real `openasr` binary -- the actual user-facing path.
// `fixtures/longform_en_zh.wav` is 5 concatenated jfk.wav/zh_sample.wav clips
// (EN/ZH/EN/ZH/EN, ~69s) built purely from this repo's own already-committed
// fixtures (ffmpeg concat, no new audio content). Pinned against
// `OPENASR_GGML_BACKEND=cpu` (Metal currently OOMs this family's 7B decoder
// on a 16GB unified-memory Mac, see the T5 report); the auto energy-VAD
// slicer picked 3 chunks here. The extra "中" is a model token. The first-seam
// "我 我" is consumed by the shared assembler without an inserted CJK space.
// Bytes come from feeding the three origin slice
// texts through TranscriptAssembler (pending pack re-measure).
const FIRERED_LLM_GOLDEN_LONGFORM_EN_ZH_TEXT: &str = "and so my fellow americans ask not what your country can do for you ask what you can do for your country 今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我通常会读书或者看一部电影放松一下 and so my fellow americans ask not what your country can do for you ask what you can do for your country 今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗中周末的时候我通常会读书或者看一部电影放松一下 and so my fellow americans ask not what your country can do for you ask what you can do for your country";

#[test]
#[ignore = "requires the private ~8.9GB dev-only firered2-llm-q8_0.oasr pack; runs the real \
            longform-chunked CLI transcribe path on a ~69s fixture, OPENASR_GGML_BACKEND=cpu \
            (~30 minutes wall clock at this family's current CPU-decode RTF -- see the T5 report)"]
fn firered_llm_golden_diff_longform_cli_transcribe_matches_reference_decode() {
    let pack_path =
        external_test_fixture_path("OPENASR_FIRERED_LLM_PACK", "FireRed2 LLM .oasr pack")
            .expect("explicitly requested longform golden requires its exact model fixture");
    let input = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/longform_en_zh.wav")
        .canonicalize()
        .expect("longform_en_zh.wav fixture must exist");

    let assert = openasr()
        .env("OPENASR_GGML_BACKEND", "cpu")
        .args([
            "transcribe",
            &input.display().to_string(),
            "--model-pack",
            &pack_path.display().to_string(),
            "--format",
            "text",
        ])
        .assert()
        .success();
    let output = String::from_utf8(assert.get_output().stdout.clone()).expect("utf8 stdout");
    assert_eq!(
        output.trim_end(),
        FIRERED_LLM_GOLDEN_LONGFORM_EN_ZH_TEXT,
        "unexpected longform CLI transcript"
    );
}

// MiMo-V2.5-ASR P2.2: the only golden case that needs the FULL longform/
// auto-VAD slicing orchestrator (input >60s, over this family's upstream
// single-utterance cap), so unlike the family's other golden_diff cases
// (`mimo_asr::executor::tests`, which call the low-level
// `MimoAsrGgmlExecutor` directly and can't exercise longform), this one
// drives the real `openasr` binary -- the actual user-facing path. Mirrors
// firered-llm's identical `firered_llm_golden_diff_longform_cli_transcribe_
// matches_reference_decode` test (same `longform_en_zh.wav` fixture: 5
// concatenated jfk.wav/zh_sample.wav clips, EN/ZH/EN/ZH/EN, ~69s, built
// purely from this repo's own already-committed fixtures, no new audio
// content). Pinned against `OPENASR_GGML_BACKEND=cpu` (Metal memory fit for
// this family's ~8B combined weights on a 16GB unified-memory Mac is
// unverified, see this module's e2e report).
// The longform assembler joins retained texts at script-aware boundaries.
// Expected bytes are projected from the three origin slice texts; exact-pack
// re-measure remains required. The first-seam "我 我" is consumed without space.
// The same family's single-utterance EN->ZH golden
// (`mimo_asr::executor::tests::golden_diff_end_to_end_transcribe_en_zh_mixed_wav`)
// also asserts the EN->ZH space.
const GOLDEN_MIMO_LONGFORM_EN_ZH_TEXT: &str = concat!(
    "And so, my fellow Americans, ask not what your country can do for you. ",
    "Ask what you can do for your country. ",
    "今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭，",
    "听说那里的麻婆豆腐特别正宗。周末的时候，我通常会读书或者看一部电影放松一下。",
    "And so, my fellow Americans, ask not what your country can do for you, ",
    "ask what you can do for your country.",
    "今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭，",
    "听说那里的麻婆豆腐特别正宗。",
    "周末的时候，我通常会读书或者看一部电影放松一下。",
    "And so, my fellow Americans, ask not what your country can do for you. ",
    "Ask what you can do for your country.",
);

#[test]
#[ignore = "requires the private ~9.6GB dev-only mimo-v2.5-asr-q8_0.oasr pack; runs the real \
            longform-chunked CLI transcribe path on a ~69s fixture, OPENASR_GGML_BACKEND=cpu \
            (~38 minutes wall clock at this family's current CPU-decode RTF -- 3 chunk \
            decodes, see this test's doc comment)"]
fn mimo_asr_golden_diff_longform_cli_transcribe_matches_reference_decode() {
    let pack_path = external_test_fixture_path("OPENASR_MIMO_ASR_PACK", "MiMo ASR .oasr pack")
        .expect("explicitly requested longform golden requires its exact model fixture");
    let input = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/longform_en_zh.wav")
        .canonicalize()
        .expect("longform_en_zh.wav fixture must exist");

    let assert = openasr()
        .env("OPENASR_GGML_BACKEND", "cpu")
        .args([
            "transcribe",
            &input.display().to_string(),
            "--model-pack",
            &pack_path.display().to_string(),
            "--format",
            "text",
        ])
        .assert()
        .success();
    let output = String::from_utf8(assert.get_output().stdout.clone()).expect("utf8 stdout");
    eprintln!("mimo-asr longform CLI transcript: {output:?}");
    assert_eq!(
        output.trim_end(),
        GOLDEN_MIMO_LONGFORM_EN_ZH_TEXT,
        "unexpected longform CLI transcript"
    );
}

// firered-aed longform golden: firered-aed's other golden_diff cases
// (`firered_aed::executor::tests`) call the low-level `FireRedAedGgmlExecutor`
// directly on the single-utterance `jfk.wav`/`zh_sample.wav` fixtures and
// never exercise the longform/auto-VAD slicing orchestrator, so unlike those,
// this one drives the real `openasr` binary on `fixtures/longform_en_zh.wav`
// (same already-committed ~69s, 5-clip EN/ZH/EN/ZH/EN fixture the
// firered-llm and mimo-asr longform goldens use) to pin the actual
// user-facing multi-slice path. firered-aed's `GlobalQuadratic` encoder caps
// the longform chunk length to the shared 30s default (see
// `encoder_attention_span_caps_every_builtin_architecture_on_the_production_path`
// in `native_transcribe.rs`), so this 69s input forces the auto energy-VAD
// slicer to split -- confirmed 3 chunks via `--format verbose_json`'s
// `longform.chunk_count`. Pinned against `OPENASR_GGML_BACKEND=cpu`. The
// missing space between "COUNTRY" and "今天" / "ANDSO" is a tokenizer join.
// The first-seam "我 我" is consumed without an inserted CJK join space.
// Bytes come from feeding the
// three origin slice texts through TranscriptAssembler
// (pending pack re-measure).
fn firered_aed_dev_pack_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/firered-out/firered-aed-l-fp16.oasr")
}

const GOLDEN_FIRERED_AED_LONGFORM_EN_ZH_TEXT: &str = concat!(
    "AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO ",
    "FOR YOUR COUNTRY今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我通常会读书或者看一部电影放松一下 ",
    "AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO ",
    "FOR YOUR COUNTRY今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我通常会读书或者看一部电影放松一下 ",
    "ANDSO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO FOR ",
    "YOUR COUNTRY",
);

#[test]
#[ignore = "requires the private dev-only firered-aed-l-fp16.oasr pack; runs the real \
            longform-chunked CLI transcribe path on a ~69s fixture, OPENASR_GGML_BACKEND=cpu"]
fn firered_aed_golden_diff_longform_cli_transcribe_matches_reference_decode() {
    let pack_path = firered_aed_dev_pack_path();
    assert!(
        pack_path.is_file(),
        "explicitly requested longform golden requires {}",
        pack_path.display()
    );
    let input = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/longform_en_zh.wav")
        .canonicalize()
        .expect("longform_en_zh.wav fixture must exist");

    let assert = openasr()
        .env("OPENASR_GGML_BACKEND", "cpu")
        .args([
            "transcribe",
            &input.display().to_string(),
            "--model-pack",
            &pack_path.display().to_string(),
            "--format",
            "text",
        ])
        .assert()
        .success();
    let output = String::from_utf8(assert.get_output().stdout.clone()).expect("utf8 stdout");
    eprintln!("firered-aed longform CLI transcript: {output:?}");
    assert_eq!(
        output.trim_end(),
        GOLDEN_FIRERED_AED_LONGFORM_EN_ZH_TEXT,
        "unexpected longform CLI transcript"
    );
}

// moss-transcribe-diarize longform golden: this family's other golden_diff
// cases (`moss_transcribe_diarize::executor::tests`) call the low-level
// `MossTdGgmlExecutor` directly on single-utterance fixtures and never
// exercise the longform/auto-VAD slicing orchestrator, so unlike those, this
// one drives the real `openasr` binary on `fixtures/longform_en_zh.wav` (same
// already-committed ~69s, 5-clip EN/ZH/EN/ZH/EN fixture the firered-llm/
// mimo-asr/firered-aed longform goldens use) to pin the actual user-facing
// multi-slice path. moss-transcribe-diarize's `FixedWindow` encoder span
// (Whisper's own architecture-fixed 30s log-mel window) means the executor
// loops the encoder over independent windows and concatenates, same as
// `whisper` itself -- unlike the other three families' longform goldens, this
// fixture's assembled transcript shows no chunk-seam artifacts (no duplicated
// word, no missing inter-token space): each of the three encoder passes ends
// on a clean sentence boundary for this particular fixture.
//
// This run does not pass `--diarize`, so it pins the Voice-ID-off contract:
// the family's fixed decode prompt still makes the model write its
// `[start][Sxx]text[end]` markers, and the transcript that reaches the user
// carries none of them -- byte-for-byte what a family that cannot separate
// speakers would have produced (see
// `models::moss_transcribe_diarize::speaker_segments`). The decoded words
// themselves are the same tokens the tagged reference decode produced; only
// the markup is gone, and the per-turn split shows up as the ordinary
// inter-segment space the longform assembler joins segments with. Pinned
// against `OPENASR_GGML_BACKEND=cpu` to preserve the measured CPU reference.
// Metal is separately measured and supported by the family's
// `AutoGpuPolicy::AllBackends` contract.
const GOLDEN_MOSS_TRANSCRIBE_DIARIZE_LONGFORM_EN_ZH_TEXT: &str = concat!(
    "And so, my fellow Americans, ask not what your country can do for you, ask what you can ",
    "do for your country. ",
    "今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的",
    "川菜馆吃饭，听说那里的麻婆豆腐特别正宗。周末的时候，我通常会读书或者看一部电影放松一下。 ",
    "And so, my fellow Americans, ask not what your country can do for you, ask what you can ",
    "do for your country. ",
    "今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的",
    "川菜馆吃饭，听说那里的麻婆豆腐特别正宗。周末的时候，我通常会读书或者看一部电影放松一下。 ",
    "And so, my fellow Americans, ask not what your country can do for you, ask what you can ",
    "do for your country.",
);

#[test]
#[ignore = "requires an opt-in MOSS Transcribe Diarize fp16 .oasr pack; runs the real \
            longform-chunked CLI transcribe path on a ~69s fixture, OPENASR_GGML_BACKEND=cpu"]
fn moss_transcribe_diarize_golden_diff_longform_cli_transcribe_matches_reference_decode() {
    let pack_path = match external_test_fixture_path(
        "OPENASR_MOSS_TRANSCRIBE_DIARIZE_PACK",
        "MOSS Transcribe Diarize .oasr pack",
    ) {
        Ok(path) => path,
        Err(skip) => {
            eprintln!("skipping: {skip}");
            return;
        }
    };
    let input = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/longform_en_zh.wav")
        .canonicalize()
        .expect("longform_en_zh.wav fixture must exist");

    let assert = openasr()
        .env("OPENASR_GGML_BACKEND", "cpu")
        .args([
            "transcribe",
            &input.display().to_string(),
            "--model-pack",
            &pack_path.display().to_string(),
            "--format",
            "text",
        ])
        .assert()
        .success();
    let output = String::from_utf8(assert.get_output().stdout.clone()).expect("utf8 stdout");
    eprintln!("moss-transcribe-diarize longform CLI transcript: {output:?}");
    assert_eq!(
        output.trim_end(),
        GOLDEN_MOSS_TRANSCRIBE_DIARIZE_LONGFORM_EN_ZH_TEXT,
        "unexpected longform CLI transcript"
    );
}

// qwen3-asr-0.6b longform seam: the shared assembler used to keep the
// energy-slicer overlap re-read on wordless CJK segments (0.1.40 reproduced
// "周末的时候，我。" / "的时候，" at 25.5s). This pins the user-facing CLI
// path once a published qwen3 pack is available.
#[test]
#[ignore = "requires qwen3-asr-0.6b:q4 in OPENASR_QWEN3_HOME or OPENASR_QWEN3_ASR_PACK; \
            runs the real longform CLI path on fixtures/longform_en_zh.wav"]
fn qwen3_asr_longform_cli_seam_does_not_duplicate_overlap_text() {
    let input = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/longform_en_zh.wav")
        .canonicalize()
        .expect("longform_en_zh.wav fixture must exist");

    let mut command = if let Ok(home) = std::env::var("OPENASR_QWEN3_HOME") {
        let mut command = openasr_with_home(Path::new(&home));
        command.env("OPENASR_OFFLINE", "1").args([
            "transcribe",
            &input.display().to_string(),
            "-m",
            "qwen3-asr-0.6b:q4",
            "--offline",
            "--format",
            "text",
        ]);
        command
    } else {
        let pack_path =
            match external_test_fixture_path("OPENASR_QWEN3_ASR_PACK", "Qwen3-ASR 0.6B .oasr pack")
            {
                Ok(path) => path,
                Err(skip) => {
                    eprintln!("skipping: {skip}");
                    return;
                }
            };
        let mut command = openasr();
        command.env("OPENASR_OFFLINE", "1").args([
            "transcribe",
            &input.display().to_string(),
            "--model-pack",
            &pack_path.display().to_string(),
            "--offline",
            "--format",
            "text",
        ]);
        command
    };

    let assert = command.assert().success();
    let output = String::from_utf8(assert.get_output().stdout.clone()).expect("utf8 stdout");
    let text = output.trim_end();
    eprintln!("qwen3-asr longform CLI transcript: {text:?}");
    assert_eq!(
        text.matches("听说那里的麻婆豆腐特别正宗").count(),
        2,
        "each Chinese block keeps 听说…正宗 once, got {text:?}"
    );
    assert!(
        !text.split_whitespace().any(|cue| cue == "吃饭。")
            && !text.contains("\n吃饭。\n")
            && !text.contains("吃饭。吃饭"),
        "isolated 吃饭。 seam fragment must not survive, got {text:?}"
    );
    assert_eq!(
        text.matches("周末的时候").count(),
        2,
        "weekend sentence must appear once per Chinese block, got {text:?}"
    );
    assert!(
        text.contains("我通常会"),
        "stitched sentence must keep both halves, got {text:?}"
    );
}

#[test]
fn transcribe_native_requires_local_model_pack_path() {
    let input = temp_input_wav();
    openasr()
        .args([
            "transcribe",
            &input.path().display().to_string(),
            "--backend",
            "native",
            "--model",
            "whisper-large-v3-turbo",
            "--format",
            "text",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("is not installed"));
}

#[test]
fn transcribe_native_without_model_uses_runtime_auto_model_selection() {
    let input = sample_wav_fixture_path();
    let temp = tempfile::tempdir().unwrap();
    let pack_root = temp.path().join("whisper-runtime.oasr");
    write_whisper_oasr_v1_fixture(&pack_root, "whisper-runtime");

    openasr()
        .args([
            "transcribe",
            &input.display().to_string(),
            "--backend",
            "native",
            "--model-pack",
            &pack_root.display().to_string(),
            "--format",
            "text",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Native ASR Core"))
        .stderr(predicate::str::contains("fail-closed"))
        .stderr(predicate::str::contains("requires --model to match local source id").not());
}

#[test]
fn transcribe_rejects_model_pack_with_mock_backend() {
    let input = temp_input_wav();
    let temp = tempfile::tempdir().unwrap();
    let pack_root = temp.path().join("native-pack.oasr");
    write_gguf_package(&pack_root);

    // Native is the default now, so the "--model-pack needs native" rejection is
    // exercised by forcing the mock backend.
    openasr()
        .args([
            "transcribe",
            &input.path().display().to_string(),
            "--backend",
            "mock",
            "--model-pack",
            &pack_root.display().to_string(),
            "--format",
            "text",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "--model-pack is only supported with --backend native",
        ));
}

#[test]
fn transcribe_native_fails_closed_when_fixture_lacks_tokenizer_kv() {
    let input = sample_wav_fixture_path();
    let temp = tempfile::tempdir().unwrap();
    let pack_root = temp.path().join("whisper-runtime.oasr");
    write_whisper_oasr_v1_fixture_missing_tokenizer(&pack_root, "whisper-runtime");

    openasr()
        .args([
            "transcribe",
            &input.display().to_string(),
            "--backend",
            "native",
            "--model-pack",
            &pack_root.display().to_string(),
            "--model",
            "whisper-runtime",
            "--format",
            "text",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Native ASR Core"))
        .stderr(predicate::str::contains("fail-closed"))
        .stderr(predicate::str::contains(
            "Whisper GGUF tokenizer is missing required key 'tokenizer.ggml.model'",
        ))
        .stderr(predicate::str::contains("could not read gguf metadata").not())
        .stderr(predicate::str::contains("missing required OASR v1 key").not())
        .stderr(predicate::str::contains("missing required GGUF metadata key").not())
        .stderr(predicate::str::contains("missing required GGUF tensor").not())
        .stderr(predicate::str::contains("ggml-family-whisper-runtime-v1").not())
        .stderr(predicate::str::contains(".openasr").not())
        .stderr(predicate::str::contains("legacy pack").not());
}

#[test]
fn transcribe_native_rejects_model_id_mismatch_with_local_runtime_source() {
    // Model-id mismatch is checked after audio preparation succeeds, so this
    // needs audio that actually decodes, not the deliberately-invalid
    // `temp_input_wav` placeholder other tests use.
    let input = valid_temp_input_wav();
    let temp = tempfile::tempdir().unwrap();
    let pack_root = temp.path().join("whisper-runtime.oasr");
    write_whisper_oasr_v1_fixture(&pack_root, "whisper-runtime");

    openasr()
        .args([
            "transcribe",
            &input.path().display().to_string(),
            "--backend",
            "native",
            "--model-pack",
            &pack_root.display().to_string(),
            "--model",
            // A genuinely different base id (not a quant-pin of the pack id):
            // since 07bc0f728 a `name:quant` request matches a bare local id, so
            // `whisper-runtime:typo` is no longer a mismatch. Use a distinct base
            // so the test still exercises model-id-mismatch rejection.
            "not-whisper-runtime",
            "--format",
            "text",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "does not match local runtime source model id",
        ));
}

#[test]
fn serve_native_rejects_model_id_mismatch_with_local_runtime_source() {
    let temp = tempfile::tempdir().unwrap();
    let pack_root = temp.path().join("whisper-runtime.oasr");
    write_whisper_oasr_v1_fixture(&pack_root, "whisper-runtime");

    // A `name:quant` request matches a bare local id under the bare-id
    // contract (same tolerant matcher as transcribe/server), so mismatch
    // rejection needs a genuinely different family base.
    openasr()
        .args([
            "serve",
            "--backend",
            "native",
            "--model-pack",
            &pack_root.display().to_string(),
            "--model",
            "not-whisper-runtime",
            "--addr",
            "127.0.0.1:0",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "requires --model to match local source id",
        ));
}

#[test]
fn serve_native_accepts_quant_pinned_model_ref_for_bare_local_runtime_source() {
    // Regression guard for the serve startup gate: the catalog resolves a
    // requested id to a quant-pinned ref (e.g. `whisper-tiny` ->
    // `whisper-tiny:q8_0`) while the pack's runtime id stays bare, so the gate
    // must use the tolerant bare-id matcher, not string equality -- strict
    // equality rejected every catalog-installed pack it was about to serve.
    let temp = tempfile::tempdir().unwrap();
    let pack_root = install_whisper_runtime_pack_with_v2(temp.path());

    let reserved = std::net::TcpListener::bind("127.0.0.1:0").expect("reserve ephemeral port");
    let addr = reserved.local_addr().expect("reserved addr").to_string();
    drop(reserved);

    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_openasr"))
        .env("OPENASR_HOME", temp.path())
        .env_remove("OPENASR_MODEL")
        .env_remove("OPENASR_ADDR")
        .args([
            "serve",
            "--backend",
            "native",
            "--model-pack",
            &pack_root.display().to_string(),
            "--model",
            "whisper-runtime:q8_0",
            "--addr",
            &addr,
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn openasr serve");

    let stdout = child.stdout.take().expect("piped stdout");
    let mut reader = std::io::BufReader::new(stdout);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        use std::io::BufRead;
        let mut line = String::new();
        let bytes_read = reader.read_line(&mut line).expect("read stdout line");
        if bytes_read == 0 {
            let status = child.wait().expect("child exit status");
            let mut stderr = String::new();
            if let Some(mut handle) = child.stderr.take() {
                use std::io::Read;
                let _ = handle.read_to_string(&mut stderr);
            }
            panic!(
                "openasr serve rejected a quant-pinned ref for a bare local source id (status: {status:?}, stderr: {stderr})"
            );
        }
        if line
            .trim_end()
            .starts_with("OpenASR server listening on http://")
        {
            break;
        }
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("openasr serve did not report listening within 10s");
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn serve_model_pack_loose_file_does_not_listen() {
    let temp = tempfile::tempdir().unwrap();
    let pack_root = temp.path().join("whisper-runtime.oasr");
    write_whisper_oasr_v1_fixture(&pack_root, "whisper-runtime");

    openasr_with_home(temp.path())
        .args([
            "serve",
            "--backend",
            "native",
            "--model-pack",
            &pack_root.display().to_string(),
            "--model",
            "whisper-runtime",
            "--addr",
            "127.0.0.1:0",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "already installed content-addressed pack",
        ))
        .stderr(predicate::str::contains(
            "Loose .oasr files are not a second runtime",
        ));
}

#[test]
fn serve_model_pack_retains_durable_selection_and_listens() {
    let temp = tempfile::tempdir().unwrap();
    install_default_fixture_pack(
        temp.path(),
        "whisper-runtime",
        "q8_0",
        "q8",
        &TinyGgufFixtureSpec::whisper_oasr_v1_graph_ready_for_runtime_fail_closed(
            "whisper-runtime",
        ),
    );
    let pack = openasr_core::list_installed_packs(temp.path())
        .expect("list installed whisper fixture")
        .into_iter()
        .next()
        .expect("installed whisper fixture");
    let pack_path = pack.path.display().to_string();
    let (mut child, _addr) = spawn_serve_with_extra_args_and_wait_until_listening(
        temp.path(),
        &["--model-pack", &pack_path],
    );
    let record = openasr_core::default_selection::read_active_model_selection_v2(temp.path())
        .unwrap()
        .expect("durable V2 must survive startup");
    assert_eq!(
        record.status,
        openasr_core::default_selection::ActiveModelSelectionStatus::Installed
    );
    assert_eq!(
        record
            .expected_pack
            .as_ref()
            .map(|expected| expected.sha256.as_str()),
        Some(pack.sha256.as_str())
    );
    let _ = child.kill();
    let _ = child.wait();
}

/// Spawns the real `openasr serve` binary against `home` and blocks until it
/// prints its "listening on http://<addr>" line, returning the bound address.
/// Panics with the child's stderr if it exits before ever reporting ready --
/// the exact old failure mode where a fresh, model-less install's daemon
/// process died before the HTTP listener bound.
// The happy path intentionally returns the still-running child to the
// caller, which owns killing and waiting on it once its assertions are done
// (every call site does); clippy's zombie-process heuristic can't see across
// that boundary.
#[allow(clippy::zombie_processes)]
fn spawn_serve_and_wait_until_listening(home: &Path) -> (std::process::Child, String) {
    spawn_serve_with_extra_args_and_wait_until_listening(home, &[])
}

#[allow(clippy::zombie_processes)]
fn spawn_serve_with_extra_args_and_wait_until_listening(
    home: &Path,
    extra_args: &[&str],
) -> (std::process::Child, String) {
    spawn_serve_with_backend_and_wait_until_listening(home, "native", extra_args)
}

#[allow(clippy::zombie_processes)]
fn spawn_serve_with_backend_and_wait_until_listening(
    home: &Path,
    backend: &str,
    extra_args: &[&str],
) -> (std::process::Child, String) {
    // `--addr 127.0.0.1:0` asks the OS for an ephemeral port; `serve` reports
    // back the listener's actual bound address (not the `:0` it was given
    // verbatim), so the real port is parsed straight from that banner line
    // instead of pre-reserving one ourselves (which was also a race, in
    // principle, against the reserved port being reused before `serve` binds).
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_openasr"));
    command
        .env("OPENASR_HOME", home)
        .env_remove("OPENASR_MODEL")
        .env_remove("OPENASR_ADDR")
        .env_remove("OPENASR_ASSUME_YES")
        .env_remove("OPENASR_OFFLINE")
        .args(["serve", "--backend", backend, "--addr", "127.0.0.1:0"])
        .args(extra_args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = command.spawn().expect("spawn openasr serve");
    let stdout = child.stdout.take().expect("piped stdout");
    let mut reader = std::io::BufReader::new(stdout);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        use std::io::BufRead;
        let mut line = String::new();
        let bytes_read = reader.read_line(&mut line).expect("read stdout line");
        if bytes_read == 0 {
            let status = child.wait().expect("child exit status");
            let mut stderr = String::new();
            if let Some(mut handle) = child.stderr.take() {
                use std::io::Read;
                let _ = handle.read_to_string(&mut stderr);
            }
            panic!(
                "openasr serve exited before reporting it was listening (status: {status:?}, stderr: {stderr})"
            );
        }
        let trimmed = line.trim_end();
        if let Some(addr) = trimmed.strip_prefix("OpenASR server listening on http://") {
            assert_ne!(
                addr, "127.0.0.1:0",
                "serve must report the listener's real bound port, not the \
                 requested wildcard address, or every caller of this helper \
                 would try to connect to the unusable port 0"
            );
            return (child, addr.to_string());
        }
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("openasr serve did not report listening within 10s");
        }
    }
}

fn install_default_fixture_pack(
    home: &Path,
    model_id: &str,
    quant: &str,
    suffix: &str,
    spec: &TinyGgufFixtureSpec,
) {
    let source = home.join("fixture-source.oasr");
    write_tiny_gguf_runtime_source(&source, spec).expect("write installed-pack fixture");
    let bytes = std::fs::read(&source).expect("read installed-pack fixture");
    std::fs::remove_file(&source).expect("remove source after populating object store");
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let object = home
        .join("models/objects/sha256")
        .join(&sha256)
        .join("content");
    std::fs::create_dir_all(object.parent().expect("object parent")).expect("create object store");
    std::fs::write(&object, &bytes).expect("write installed-pack object");

    let reference = home.join(format!("models/refs/{model_id}/{quant}.json"));
    std::fs::create_dir_all(reference.parent().expect("reference parent"))
        .expect("create model reference directory");
    let pack = openasr_core::InstalledPack {
        model_id: model_id.to_string(),
        display_name: model_id.to_string(),
        quant: quant.to_string(),
        suffix: suffix.to_string(),
        pull: format!("{model_id}:{suffix}"),
        filename: format!("{model_id}-{quant}.oasr"),
        path: object,
        url: format!("https://example.invalid/{model_id}-{quant}.oasr"),
        hf_revision: "test".to_string(),
        sha256,
        size_bytes: bytes.len() as u64,
        installed_at_unix_seconds: 1,
        source: None,
    };
    std::fs::write(
        reference,
        serde_json::to_vec(&pack).expect("serialize installed pack"),
    )
    .expect("write model reference");
    openasr_core::default_selection::persist(
        home,
        &pack,
        openasr_core::QuantPreference::pinned(quant),
    )
    .unwrap();
}

fn install_whisper_runtime_pack_with_v2(home: &Path) -> PathBuf {
    install_default_fixture_pack(
        home,
        "whisper-runtime",
        "q8_0",
        "q8",
        &TinyGgufFixtureSpec::whisper_oasr_v1_graph_ready_for_runtime_fail_closed(
            "whisper-runtime",
        ),
    );
    let pack = openasr_core::list_installed_packs(home)
        .expect("list installed whisper fixture")
        .into_iter()
        .next()
        .expect("installed whisper fixture");
    let verified = openasr_core::PackVerifier
        .verify_candidate(openasr_core::PackCandidate::new(pack.path.clone()))
        .expect("whisper fixture must verify");
    openasr_core::default_selection::persist_activation_detailed(
        home,
        &pack,
        openasr_core::QuantPreference::pinned(&pack.quant),
        verified.model_architecture(),
        &openasr_core::device::execution_policy::ExecutionIntent::CpuOnly,
    )
    .expect("persist durable V2 for whisper fixture");
    pack.path
}

fn install_default_moonshine_pack(home: &Path) {
    install_default_fixture_pack(
        home,
        "moonshine-tiny",
        "q8_0",
        "q8",
        &TinyGgufFixtureSpec::moonshine_oasr_v1_runtime_ready("moonshine-tiny"),
    );
}

fn install_default_cohere_pack(home: &Path) {
    install_default_fixture_pack(
        home,
        "cohere-restart",
        "q4_0",
        "q4",
        &TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-restart"),
    );
}

#[derive(Debug)]
enum RawHttpError {
    BeforeRead(&'static str, std::io::Error),
    Read {
        received_bytes: usize,
        source: std::io::Error,
    },
}

impl std::fmt::Display for RawHttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BeforeRead(operation, source) => {
                write!(f, "{operation} (received 0 bytes): {source}")
            }
            Self::Read {
                received_bytes,
                source,
            } => {
                write!(
                    f,
                    "read response (received {received_bytes} bytes): {source}"
                )
            }
        }
    }
}

fn remaining_http_budget(deadline: std::time::Instant) -> std::io::Result<std::time::Duration> {
    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
    if remaining.is_zero() {
        return Err(std::io::ErrorKind::TimedOut.into());
    }
    Ok(remaining)
}

fn raw_http_request(addr: &str, request: &[u8]) -> String {
    try_raw_http_request(addr, request, None)
        .expect("read daemon response")
        .0
}

fn try_raw_http_request(
    addr: &str,
    request: &[u8],
    deadline: Option<std::time::Instant>,
) -> Result<(String, usize), RawHttpError> {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    let connect_error = |error| RawHttpError::BeforeRead("connect", error);
    let stream = if let Some(deadline) = deadline {
        let addr = addr.parse::<SocketAddr>().map_err(|error| {
            connect_error(std::io::Error::new(std::io::ErrorKind::InvalidInput, error))
        })?;
        TcpStream::connect_timeout(
            &addr,
            remaining_http_budget(deadline).map_err(connect_error)?,
        )
    } else {
        TcpStream::connect(addr)
    }
    .map_err(connect_error)?;
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .map_err(|error| RawHttpError::BeforeRead("set read timeout", error))?;
    if let Some(deadline) = deadline {
        let write_error = |error| RawHttpError::BeforeRead("set write timeout", error);
        stream
            .set_write_timeout(Some(remaining_http_budget(deadline).map_err(write_error)?))
            .map_err(write_error)?;
    }
    (&stream)
        .write_all(request)
        .map_err(|error| RawHttpError::BeforeRead("write request", error))?;
    let mut response = Vec::new();
    if let Some(deadline) = deadline {
        let mut buffer = [0; 4096];
        loop {
            let read_error = |source| RawHttpError::Read {
                received_bytes: response.len(),
                source,
            };
            stream
                .set_read_timeout(Some(remaining_http_budget(deadline).map_err(read_error)?))
                .map_err(read_error)?;
            match (&stream).read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => response.extend_from_slice(&buffer[..count]),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(read_error(error)),
            }
        }
    } else {
        (&stream)
            .read_to_end(&mut response)
            .map_err(|source| RawHttpError::Read {
                received_bytes: response.len(),
                source,
            })?;
    }
    Ok((
        String::from_utf8_lossy(&response).into_owned(),
        response.len(),
    ))
}

fn wait_for_reactivated_health(addr: &str) -> Result<String, String> {
    use std::time::{Duration, Instant};
    let deadline = Instant::now() + Duration::from_secs(15);
    let request = format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    poll_reactivated_health(deadline, |attempt_deadline| {
        try_raw_http_request(addr, request.as_bytes(), Some(attempt_deadline))
    })
}

fn poll_reactivated_health(
    deadline: std::time::Instant,
    mut request: impl FnMut(std::time::Instant) -> Result<(String, usize), RawHttpError>,
) -> Result<String, String> {
    use std::io::ErrorKind;
    use std::time::{Duration, Instant};

    let mut last = "health budget expired (received 0 bytes)".to_string();
    while Instant::now() < deadline {
        let attempt_deadline = deadline.min(Instant::now() + Duration::from_secs(5));
        last = match request(attempt_deadline) {
            Ok((response, _))
                if response.starts_with("HTTP/1.1 200")
                    && response.contains("\"model_installed\":true")
                    && response.contains("\"model_resident\":true")
                    && Instant::now() < deadline =>
            {
                return Ok(response);
            }
            Ok((response, bytes)) => {
                format!("received {bytes} bytes in last health response: {response}")
            }
            Err(error)
                if matches!(&error, RawHttpError::Read { source, .. }
                    if matches!(source.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)) =>
            {
                error.to_string()
            }
            Err(error) => return Err(error.to_string()),
        };
        std::thread::sleep(
            Duration::from_millis(50).min(deadline.saturating_duration_since(Instant::now())),
        );
    }
    Err(last)
}

#[test]
fn reactivation_health_retries_only_read_timeouts_within_the_fixed_budget() {
    use std::io::ErrorKind;
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + Duration::from_secs(2);
    let ready = "HTTP/1.1 200 OK\r\n\r\n{\"model_installed\":true,\"model_resident\":true}";
    let mut attempts = 0;
    let health = poll_reactivated_health(deadline, |attempt_deadline| {
        assert_eq!(attempt_deadline, deadline);
        attempts += 1;
        if attempts == 1 {
            return Err(RawHttpError::Read {
                received_bytes: 0,
                source: ErrorKind::WouldBlock.into(),
            });
        }
        Ok((ready.to_string(), ready.len()))
    })
    .unwrap();
    assert_eq!(health, ready);
    assert_eq!(attempts, 2);

    let mut attempts = 0;
    let error = poll_reactivated_health(deadline, |_| {
        attempts += 1;
        Err(RawHttpError::BeforeRead(
            "connect",
            ErrorKind::ConnectionRefused.into(),
        ))
    })
    .unwrap_err();
    assert!(error.starts_with("connect (received 0 bytes)"));
    assert_eq!(attempts, 1);
    assert!(
        poll_reactivated_health(Instant::now(), |_| panic!(
            "expired deadline must not retry"
        ))
        .is_err()
    );
}

#[test]
fn serve_native_without_installed_model_starts_and_answers_health() {
    // Root-cause regression, exercised through the real `openasr` binary: a
    // fresh install with zero pulled models must still start the daemon and
    // answer /health. Before the fix, `serve` bailed with "is not installed"
    // before the HTTP listener ever bound, so the daemon process exited
    // immediately -- and desktop's health poll just watched a process that
    // was already dead until its 30s timeout gave up.
    let temp = tempfile::tempdir().unwrap();
    let (mut child, addr) = spawn_serve_and_wait_until_listening(temp.path());

    let response = raw_http_request(
        &addr,
        format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    );
    assert!(
        response.starts_with("HTTP/1.1 200"),
        "expected a healthy 200 response, got: {response}"
    );
    assert!(
        response.contains("\"model_installed\":false"),
        "expected /health to honestly report no model installed, got: {response}"
    );

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn committed_v2_reactivates_across_real_daemon_process_restarts() {
    let temp = tempfile::tempdir().unwrap();
    install_default_cohere_pack(temp.path());
    let mut config = openasr_core::load_config_document(temp.path()).unwrap();
    config.preferences.execution_target = openasr_core::ExecutionTarget::Cpu;
    openasr_core::save_config_document(temp.path(), &config).unwrap();
    let pack = openasr_core::list_installed_packs(temp.path())
        .unwrap()
        .into_iter()
        .next()
        .expect("installed restart fixture");
    let verified = openasr_core::PackVerifier
        .verify_candidate(openasr_core::PackCandidate::new(pack.path.clone()))
        .expect("restart fixture must verify");
    openasr_core::default_selection::persist_activation_detailed(
        temp.path(),
        &pack,
        openasr_core::QuantPreference::pinned(&pack.quant),
        verified.model_architecture(),
        &openasr_core::device::execution_policy::ExecutionIntent::CpuOnly,
    )
    .expect("commit durable V2 fixture before process start");
    let durable_before =
        openasr_core::default_selection::read_active_model_selection_v2(temp.path()).unwrap();

    // A crash may leave a private atomic-write staging file. Startup must
    // ignore or safely clean it; it must never supersede the complete V2
    // record. This deliberately uses the exact private staging-name grammar.
    let orphan = temp.path().join(".openasr-a-b-c.tmp");
    std::fs::write(&orphan, b"incomplete selection").unwrap();

    for startup in 1..=2 {
        eprintln!("starting daemon {startup}/2 (received 0 health response bytes)");
        let (mut child, addr) = spawn_serve_and_wait_until_listening(temp.path());
        let health = match wait_for_reactivated_health(&addr) {
            Ok(health) => health,
            Err(last_health) => {
                let _ = child.kill();
                let _ = child.wait();
                let mut stderr = String::new();
                if let Some(mut handle) = child.stderr.take() {
                    use std::io::Read;
                    let _ = handle.read_to_string(&mut stderr);
                }
                panic!(
                    "durable V2 selection was not re-attested on startup {startup}/2; last health: {last_health}; stderr: {stderr}"
                );
            }
        };
        assert!(
            health.contains("\"model_resident\":true"),
            "startup {startup}/2 published the selection without retaining its attested runtime: {health}"
        );
        assert_eq!(
            openasr_core::default_selection::read_active_model_selection_v2(temp.path()).unwrap(),
            durable_before,
            "restart recovery must be read-only for the committed V2 record"
        );
        let _ = child.kill();
        let _ = child.wait();
    }

    assert_eq!(
        openasr_core::default_selection::read_active_model_selection_v2(temp.path()).unwrap(),
        durable_before,
        "an orphan staging file must not become durable authority"
    );
}

#[test]
fn serve_no_model_keeps_an_installed_default_unbound_in_health() {
    let temp = tempfile::tempdir().unwrap();
    install_default_moonshine_pack(temp.path());
    let installed = openasr_core::list_installed_packs(temp.path())
        .expect("the fixture must be recognized as installed before the daemon starts");
    assert_eq!(installed.len(), 1);
    assert_eq!(installed[0].pull, "moonshine-tiny:q8");
    assert_eq!(
        openasr_core::default_selection::current_default_model(temp.path())
            .unwrap()
            .as_deref(),
        Some("moonshine-tiny")
    );
    let (mut child, addr) =
        spawn_serve_with_extra_args_and_wait_until_listening(temp.path(), &["--no-model"]);

    let response = raw_http_request(
        &addr,
        format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    );
    assert!(
        response.starts_with("HTTP/1.1 200"),
        "expected a healthy 200 response, got: {response}"
    );
    assert!(
        response.contains("\"model_installed\":false"),
        "--no-model must hide even an installed default from the serving runtime: {response}"
    );
    assert!(
        response.contains("\"model_resident\":false"),
        "--no-model must not make an installed default resident: {response}"
    );

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn transcriptions_via_daemon_with_no_installed_model_return_clear_400() {
    // The other half of the same regression: once the daemon is up (see
    // `serve_native_without_installed_model_starts_and_answers_health`), an
    // actual transcription request with no model installed must fail closed
    // with a clear, structured client error naming the model id -- not a
    // connection error and not a 500.
    let temp = tempfile::tempdir().unwrap();
    let (mut child, addr) = spawn_serve_and_wait_until_listening(temp.path());

    let boundary = "openasr-nomodel-test-boundary";
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\nContent-Type: audio/wav\r\n\r\nnot a real wav\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen3-asr-0.6b\r\n--{boundary}--\r\n"
    )
    .into_bytes();
    let mut request = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )
    .into_bytes();
    request.append(&mut body);

    let response = raw_http_request(&addr, &request);
    assert!(
        response.starts_with("HTTP/1.1 400"),
        "expected a fail-closed 400 for an uninstalled model, got: {response}"
    );
    assert!(
        response.contains("qwen3-asr-0.6b") && response.contains("not installed"),
        "expected a clear 'model not installed' message naming the model id, got: {response}"
    );

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn future_history_does_not_block_serve_or_transcription() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    openasr_core::prepare_user_data(home).unwrap();
    let path = home.join("history/history.db");
    let mut future = std::fs::read(&path).unwrap();
    assert_eq!(&future[..16], b"SQLite format 3\0");
    // SQLite stores PRAGMA user_version at header offset 60, big endian.
    future[60..64].copy_from_slice(&71_u32.to_be_bytes());
    std::fs::write(&path, &future).unwrap();
    let voices = home.join("diarize/voice-id.db");
    std::fs::write(&voices, b"intentionally unreadable voice library").unwrap();

    openasr_with_home(home)
        .args(["list", "--json"])
        .assert()
        .success();
    let (mut child, addr) = spawn_serve_with_backend_and_wait_until_listening(home, "mock", &[]);
    let boundary = "openasr-future-history-boundary";
    let wav = valid_temp_input_wav();
    let mut body = format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\nContent-Type: audio/wav\r\n\r\n").into_bytes();
    body.extend(std::fs::read(wav.path()).unwrap());
    body.extend(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen3-asr-0.6b\r\n--{boundary}--\r\n").as_bytes());
    let mut request = format!("POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
    request.extend(body);
    let transcription = raw_http_request(&addr, &request);
    let history = raw_http_request(
        &addr,
        format!("GET /v1/history HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    );
    let _ = child.kill();
    let logs = child.wait_with_output().unwrap();
    assert!(transcription.starts_with("HTTP/1.1 200"), "{transcription}");
    assert!(transcription.contains("OpenASR mock transcription"));
    assert!(history.starts_with("HTTP/1.1 500"), "{history}");
    assert!(
        history.contains("Unsupported history SQLite schema 71"),
        "{history}"
    );
    assert!(
        String::from_utf8_lossy(&logs.stderr)
            .contains("could not record file transcription history (continuing)")
    );
    assert_eq!(std::fs::read(path).unwrap(), future);
    assert_eq!(
        std::fs::read(voices).unwrap(),
        b"intentionally unreadable voice library"
    );
}

#[test]
fn serve_rejects_model_pack_with_mock_backend() {
    // `--model-pack` is only meaningful for the native runtime. Native is the
    // default now, so the rejection is exercised by forcing `--backend mock`.
    let temp = tempfile::tempdir().unwrap();
    let pack_root = temp.path().join("native-pack.oasr");
    write_gguf_package(&pack_root);

    openasr()
        .args([
            "serve",
            "--backend",
            "mock",
            "--model-pack",
            &pack_root.display().to_string(),
            "--addr",
            "127.0.0.1:0",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "--model-pack is only supported with --backend native",
        ));
}

#[test]
fn transcribe_rejects_removed_whisper_cpp_backend_value() {
    let input = temp_input_wav();
    openasr()
        .args([
            "transcribe",
            &input.path().display().to_string(),
            "--backend",
            "whisper.cpp",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Unsupported backend 'whisper.cpp'",
        ));
}

#[test]
fn transcribe_rejects_removed_sensevoice_backend_value() {
    let input = temp_input_wav();
    openasr()
        .args([
            "transcribe",
            &input.path().display().to_string(),
            "--backend",
            "sensevoice-onnx",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Unsupported backend 'sensevoice-onnx'",
        ));
}

#[test]
fn transcribe_dir_rejects_removed_whisper_cpp_backend_value() {
    let input_dir = temp_home();
    let output_dir = temp_home();
    openasr()
        .args([
            "transcribe",
            &input_dir.path().display().to_string(),
            "--output",
            &output_dir.path().display().to_string(),
            "--backend",
            "whisper.cpp",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Unsupported backend 'whisper.cpp'",
        ));
}

#[test]
fn transcribe_dir_mock_formats_match_core_renderers() {
    let source = sample_wav_fixture_path();
    for format in [
        ResponseFormat::Text,
        ResponseFormat::Json,
        ResponseFormat::VerboseJson,
        ResponseFormat::Srt,
        ResponseFormat::Vtt,
        ResponseFormat::Markdown,
    ] {
        let input_dir = tempfile::tempdir().unwrap();
        let output_dir = tempfile::tempdir().unwrap();
        let input_file = input_dir.path().join("sample.wav");
        std::fs::copy(&source, &input_file).unwrap();

        let expected =
            expected_mock_rendered_transcription("whisper-large-v3-turbo", "sample.wav", format);
        openasr()
            .args([
                "transcribe",
                &input_dir.path().display().to_string(),
                "--output",
                &output_dir.path().display().to_string(),
                "--backend",
                "mock",
                "--model",
                "whisper-large-v3-turbo",
                "--format",
                format.as_str(),
            ])
            .assert()
            .success();

        let output_path = output_dir
            .path()
            .join(format!("sample.wav.{}", format.output_extension()));
        let rendered = std::fs::read_to_string(&output_path).unwrap();
        assert_eq!(
            rendered,
            expected,
            "unexpected batch output for {}",
            format.as_str()
        );
    }
}

#[test]
fn transcribe_dir_native_requires_local_model_pack_path() {
    let input_dir = tempfile::tempdir().unwrap();
    let output_dir = tempfile::tempdir().unwrap();
    std::fs::write(input_dir.path().join("sample.wav"), b"not a real wav").unwrap();
    openasr()
        .args([
            "transcribe",
            &input_dir.path().display().to_string(),
            "--output",
            &output_dir.path().display().to_string(),
            "--backend",
            "native",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("is not installed"));
}

#[test]
fn transcribe_benchmark_rejects_removed_sensevoice_backend_value() {
    let input = temp_input_wav();
    openasr()
        .args([
            "transcribe",
            &input.path().display().to_string(),
            "--benchmark",
            "--backend",
            "sensevoice-onnx",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Unsupported backend 'sensevoice-onnx'",
        ));
}

#[test]
fn transcribe_benchmark_native_requires_local_model_pack_path() {
    let input = temp_input_wav();
    openasr()
        .args([
            "transcribe",
            &input.path().display().to_string(),
            "--benchmark",
            "--backend",
            "native",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("is not installed"));
}

#[test]
fn transcribe_benchmark_renders_timing_on_mock() {
    let input = sample_wav_fixture_path();
    openasr()
        .args([
            "transcribe",
            &input.display().to_string(),
            "--benchmark",
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("OpenASR benchmark"))
        .stdout(predicate::str::contains("Real-time factor:"));
}

#[test]
fn transcribe_benchmark_rejects_multiple_inputs() {
    let input = sample_wav_fixture_path();
    openasr()
        .args([
            "transcribe",
            &input.display().to_string(),
            &input.display().to_string(),
            "--benchmark",
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("takes exactly one input file"));
}

#[test]
fn transcribe_benchmark_rejects_request_shaping_flags() {
    let input = sample_wav_fixture_path();
    openasr()
        .args([
            "transcribe",
            &input.display().to_string(),
            "--benchmark",
            "--diarize",
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "measures plain transcription timing",
        ));
}

#[test]
fn transcribe_batch_rejects_invalid_requests_before_missing_model() {
    let home = TempDir::new().unwrap();
    let root = TempDir::new().unwrap();
    let a = root.path().join("a.wav");
    let b = root.path().join("b.wav");
    let out = root.path().join("transcripts");
    for input in [&a, &b] {
        std::fs::copy(sample_wav_fixture_path(), input).unwrap();
    }
    for (input, dest, extra, message) in [
        (
            b.as_path(),
            &out,
            &["--word-timestamps=aligned"][..],
            "single input only",
        ),
        (&b, &out, &["--hotword", "Paris"][..], "single input only"),
        (Path::new("-"), &out, &[], "must be the only input"),
        (&b, &a, &[], "not a directory"),
    ] {
        openasr_with_home(home.path())
            .arg("transcribe")
            .arg(&a)
            .arg(input)
            .args(extra)
            .args(["--offline", "--model", "whisper-tiny", "-o"])
            .arg(dest)
            .assert()
            .code(3)
            .stderr(predicate::str::contains(message))
            .stderr(predicate::str::contains("openasr pull").not());
    }
    assert!(!out.exists());
    openasr_with_home(home.path())
        .arg("transcribe")
        .arg(&a)
        .arg(&b)
        .args(["--offline", "--model", "whisper-tiny", "-o"])
        .arg(&out)
        .assert()
        .failure()
        .stderr(predicate::str::contains("openasr pull"));
    assert!(
        !out.exists(),
        "a missing pack must not create a destination"
    );
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
}

#[test]
fn transcribe_batch_rejects_duplicate_destinations_before_model_install_or_writes() {
    let root = TempDir::new().unwrap();
    let (a, b, out) = (
        root.path().join("a"),
        root.path().join("b"),
        root.path().join("out"),
    );
    for dir in [&a, &b, &out] {
        std::fs::create_dir(dir).unwrap();
    }
    let early = a.join("a.wav");
    let first = a.join("会议.wav");
    let second = b.join("会议.wav");
    for path in [&early, &first, &second] {
        std::fs::copy(sample_wav_fixture_path(), path).unwrap();
    }
    let previous = out.join("会议.wav.json");
    std::fs::write(&previous, "keep me").unwrap();
    for backend in ["mock", "native"] {
        let home = TempDir::new().unwrap();
        openasr_with_home(home.path())
            .arg("transcribe")
            .arg(&a)
            .arg(&second)
            .args([
                "--backend",
                backend,
                "--model",
                "whisper-tiny",
                "--offline",
                "--jobs",
                "4",
                "--continue-on-error",
                "-f",
                "text",
                "-f",
                "json",
                "-o",
            ])
            .arg(&out)
            .assert()
            .code(3)
            .stderr(predicate::str::contains("Batch output collision"))
            .stderr(predicate::str::contains(first.display().to_string()))
            .stderr(predicate::str::contains(second.display().to_string()));
        assert_eq!(std::fs::read_to_string(&previous).unwrap(), "keep me");
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 1);
    }
}

#[cfg(unix)]
#[test]
fn transcribe_batch_cannot_redirect_an_output_to_a_recording_or_sibling() {
    use std::os::unix::fs::symlink;
    for case in ["shared", "input", "reverse"] {
        let root = TempDir::new().unwrap();
        let a = root.path().join("a.wav");
        let b = root.path().join("b.wav");
        let out = root.path().join("out");
        std::fs::create_dir(&out).unwrap();
        let first = out.join("a.wav.txt");
        let other = out.join("b.wav.txt");
        let existing = root.path().join("notes.txt");
        std::fs::write(&existing, "unchanged").unwrap();
        std::fs::copy(sample_wav_fixture_path(), &a).unwrap();
        std::fs::copy(&a, &b).unwrap();
        match case {
            "shared" => {
                symlink(&existing, &first).unwrap();
                symlink(&existing, &other).unwrap();
            }
            "input" => symlink(&b, &first).unwrap(),
            _ => {
                std::fs::rename(&b, &first).unwrap();
                symlink(&first, &b).unwrap();
            }
        }
        openasr()
            .arg("transcribe")
            .arg(&a)
            .arg(&b)
            .args([
                "--backend",
                "mock",
                "--model",
                "whisper-tiny",
                "--offline",
                "-o",
            ])
            .arg(&out)
            .assert()
            .code(3)
            .stderr(predicate::str::contains("Batch output"));
        assert_eq!(std::fs::read_to_string(existing).unwrap(), "unchanged");
        assert_eq!(std::fs::read(&b).unwrap(), std::fs::read(&a).unwrap());
        assert!(
            std::fs::symlink_metadata(&first)
                .unwrap()
                .file_type()
                .is_symlink()
                || case == "reverse"
        );
    }
}

#[test]
fn transcribe_batch_obeys_destination_filesystem_case_rules() {
    let src = TempDir::new().unwrap();
    let out = TempDir::new().unwrap();
    let probe = out.path().join("probe");
    std::fs::write(&probe, "previous").unwrap();
    let insensitive = out.path().join("PROBE").exists();
    let mut command = openasr();
    command.arg("transcribe");
    for (subdir, name) in [("a", "clip.wav"), ("b", "CLIP.wav")] {
        let dir = src.path().join(subdir);
        std::fs::create_dir_all(&dir).unwrap();
        let sample = dir.join(name);
        std::fs::copy(sample_wav_fixture_path(), &sample).unwrap();
        command.arg(sample);
    }
    let result = command
        .args([
            "--backend",
            "mock",
            "--model",
            "whisper-tiny",
            "--offline",
            "-o",
        ])
        .arg(out.path())
        .assert();
    if insensitive {
        result
            .code(3)
            .stderr(predicate::str::contains("Batch output collision"));
    } else {
        result.success();
    }
    assert_eq!(
        std::fs::read_dir(out.path()).unwrap().count(),
        if insensitive { 1 } else { 3 }
    );
}

#[test]
fn transcribe_multiple_files_write_per_file_outputs() {
    let source = sample_wav_fixture_path();
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.wav");
    let b = dir.path().join("b.wav");
    std::fs::copy(&source, &a).unwrap();
    std::fs::copy(&source, &b).unwrap();
    let out = tempfile::tempdir().unwrap();
    openasr()
        .args([
            "transcribe",
            &a.display().to_string(),
            &b.display().to_string(),
            "--output",
            &out.path().display().to_string(),
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .success();
    assert!(out.path().join("a.wav.txt").exists());
    assert!(out.path().join("b.wav.txt").exists());
}

#[test]
#[ignore = "requires the public cohere-transcribe-2.0-nano:q4_k pack and room for two lanes"]
fn native_file_window_preserves_completed_outputs_and_stops_after_write_failure() {
    let pack = external_test_fixture_path(
        "OPENASR_COHERE_V2_NANO_Q4_PACK",
        "Cohere Transcribe 2 Nano Q4_K .oasr pack",
    )
    .expect("set OPENASR_COHERE_V2_NANO_Q4_PACK to the public pack path");
    let inputs = TempDir::new().unwrap();
    let files: Vec<_> = (0..4)
        .map(|i| {
            let path = inputs.path().join(format!("item-{i}.wav"));
            std::fs::copy(sample_wav_fixture_path(), &path).unwrap();
            path
        })
        .collect();
    for proceed in [false, true] {
        let destination = TempDir::new().unwrap();
        let output = |index| destination.path().join(format!("item-{index}.wav.json"));
        std::fs::create_dir(output(1)).unwrap();
        let sentinel = output(1).join("keep");
        std::fs::write(&sentinel, b"existing").unwrap();
        let mut command = openasr();
        command
            .env("OPENASR_TIMING", "1")
            .arg("transcribe")
            .args(&files)
            .args(["--model", "cohere-transcribe-2.0-nano:q4_k", "--model-pack"])
            .arg(&pack)
            .args([
                "--offline",
                "--no-punctuate",
                "--jobs",
                "2",
                "-f",
                "json",
                "-o",
            ])
            .arg(destination.path());
        if proceed {
            command.arg("--continue-on-error");
        }
        let result = command.assert().failure();
        let log = String::from_utf8_lossy(&result.get_output().stderr);
        assert!(
            log.contains("stage=cohere_v2_decode_batch lanes=2"),
            "{log}"
        );
        assert_eq!(
            log.matches("stage=request_context source=cli_transcribe")
                .count(),
            if proceed { 4 } else { 2 },
            "{log}"
        );
        assert_eq!(std::fs::read(sentinel).unwrap(), b"existing");
        for i in [0, 2, 3] {
            let path = output(i);
            assert_eq!(path.exists(), i == 0 || proceed);
            if path.exists() {
                let value: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
                assert!(value["text"].as_str().is_some_and(|s| !s.trim().is_empty()));
            }
        }
    }
}

#[test]
fn offline_inventory_queries_keep_internal_diagnostics_off_stderr() {
    let home = TempDir::new().unwrap();
    for args in [
        &["list"][..],
        &["list", "--json"],
        &["search", "whisper"],
        &["show", "whisper-tiny"],
    ] {
        openasr_with_home(home.path())
            .env("OPENASR_OFFLINE", "1")
            // Keep backend diagnostics visible: an accidental Metal probe
            // on a query must fail this test even with a quiet CLI default.
            .env("OPENASR_LOG_GGML_BACKEND_INIT", "1")
            .args(args)
            .assert()
            .success()
            .stderr("");
    }
}

#[test]
fn recommend_checks_one_exact_pack_offline_without_installing_or_calibrating() {
    let home = TempDir::new().unwrap();
    let run = |args: &[&str]| {
        let mut cmd = openasr_with_home(home.path());
        cmd.env("OPENASR_OFFLINE", "1")
            .env_remove("OPENASR_GGML_BACKEND")
            .env_remove("OPENASR_LOG_GGML_BACKEND_INIT")
            .args(["recommend", "--json"])
            .args(args);
        cmd
    };
    let output = run(&[
        "--model",
        "cohere-transcribe-2.0-nano:q4",
        "--language",
        "zh",
    ])
    .assert()
    .success()
    .stderr("")
    .get_output()
    .stdout
    .clone();
    let report: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(report["schema_version"], 1);
    let rows = report["candidates"].as_array().unwrap();
    assert!(!rows.is_empty());
    for row in rows {
        assert_eq!(row["model_id"], "cohere-transcribe-2.0-nano");
        assert_eq!(row["quant"], "q4_k");
        assert_eq!(row["installed"], false);
        assert_eq!(row["jobs"], 1);
        assert_ne!(row["rtf_source"], "measured");
    }
    run(&["--model", "whisper-tiny.en", "--language", "zh"])
        .assert()
        .failure();
    run(&["--model", "whisper-tiny", "--calibrate"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("installed"));
    run(&["--probe-device", "0"]).assert().failure();
    assert!(!home.path().join("calibration").exists());
    assert!(
        openasr_core::list_installed_packs(home.path())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn transcribe_jobs_is_bounded_and_only_valid_for_batches() {
    let input = sample_wav_fixture_path();
    for jobs in ["0", "9"] {
        openasr()
            .arg("transcribe")
            .arg(&input)
            .arg(&input)
            .args(["--jobs", jobs, "--backend", "mock"])
            .assert()
            .failure()
            .stderr(predicate::str::contains("--jobs"));
    }
    openasr()
        .arg("transcribe")
        .arg(input)
        .args([
            "--jobs",
            "2",
            "--backend",
            "mock",
            "--model",
            "whisper-tiny",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--jobs requires multiple"));
}

#[test]
fn transcribe_jobs_keeps_ordered_error_and_existing_output_rules() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.wav");
    let missing = dir.path().join("missing.wav");
    let last = dir.path().join("last.wav");
    for path in [&first, &last] {
        std::fs::copy(sample_wav_fixture_path(), path).unwrap();
    }
    for keep_going in [false, true] {
        let out = tempfile::tempdir().unwrap();
        let previous = out.path().join("missing.wav.txt");
        std::fs::write(&previous, "existing output").unwrap();
        let mut command = openasr();
        command
            .arg("transcribe")
            .arg(&first)
            .arg(&missing)
            .arg(&last)
            .arg("--output")
            .arg(out.path())
            .args([
                "--jobs",
                "8",
                "--backend",
                "mock",
                "--model",
                "whisper-large-v3-turbo",
            ]);
        if keep_going {
            command.arg("--continue-on-error");
        }
        command.assert().failure();
        assert!(out.path().join("first.wav.txt").is_file());
        assert_eq!(
            std::fs::read_to_string(previous).unwrap(),
            "existing output"
        );
        assert_eq!(out.path().join("last.wav.txt").exists(), keep_going);
    }
}

#[test]
fn transcribe_multiple_inputs_require_output_dir() {
    let input = sample_wav_fixture_path();
    openasr()
        .args([
            "transcribe",
            &input.display().to_string(),
            &input.display().to_string(),
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("require --output"));
}

#[test]
fn transcribe_per_file_rejects_single_only_flags() {
    let source = sample_wav_fixture_path();
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.wav");
    let b = dir.path().join("b.wav");
    std::fs::copy(&source, &a).unwrap();
    std::fs::copy(&source, &b).unwrap();
    let out = tempfile::tempdir().unwrap();
    openasr()
        .args([
            "transcribe",
            &a.display().to_string(),
            &b.display().to_string(),
            "--output",
            &out.path().display().to_string(),
            "--word-timestamps",
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("single input only"));
}

#[test]
fn transcribe_continue_on_error_reports_failures() {
    let source = sample_wav_fixture_path();
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good.wav");
    std::fs::copy(&source, &good).unwrap();
    let missing = dir.path().join("missing.wav");
    let out = tempfile::tempdir().unwrap();
    openasr()
        .args([
            "transcribe",
            &good.display().to_string(),
            &missing.display().to_string(),
            "--output",
            &out.path().display().to_string(),
            "--continue-on-error",
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .failure()
        .stdout(predicate::str::contains("Files failed: 1"));
    assert!(out.path().join("good.wav.txt").exists());
}

#[test]
fn transcribe_multiple_formats_write_sidecars_next_to_input() {
    let source = sample_wav_fixture_path();
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("clip.wav");
    std::fs::copy(&source, &input).unwrap();
    openasr()
        .args([
            "transcribe",
            &input.display().to_string(),
            "-f",
            "srt",
            "-f",
            "vtt",
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .success();
    assert!(dir.path().join("clip.wav.srt").exists());
    assert!(dir.path().join("clip.wav.vtt").exists());
}

#[test]
fn transcribe_multiple_formats_write_into_output_dir() {
    let source = sample_wav_fixture_path();
    let input_dir = tempfile::tempdir().unwrap();
    let input = input_dir.path().join("clip.wav");
    std::fs::copy(&source, &input).unwrap();
    let out = tempfile::tempdir().unwrap();
    openasr()
        .args([
            "transcribe",
            &input.display().to_string(),
            "-f",
            "json",
            "-f",
            "srt",
            "-o",
            &out.path().display().to_string(),
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .assert()
        .success();
    assert!(out.path().join("clip.wav.json").exists());
    assert!(out.path().join("clip.wav.srt").exists());
}

#[test]
fn transcribe_reads_wav_from_stdin() {
    let bytes = std::fs::read(sample_wav_fixture_path()).unwrap();
    openasr()
        .args([
            "transcribe",
            "-",
            "--backend",
            "mock",
            "--model",
            "whisper-large-v3-turbo",
        ])
        .write_stdin(bytes)
        .assert()
        .success()
        .stdout(predicate::str::contains("OpenASR mock transcription"));
}

#[test]
fn live_rejects_removed_whisper_cpp_backend_value() {
    openasr()
        .args(["live", "--source", "mic", "--backend", "whisper.cpp"])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Unsupported backend 'whisper.cpp'",
        ));
}

fn copy_verified_home_catalog(home: &Path) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
    std::fs::create_dir_all(home).expect("create OPENASR_HOME");
    std::fs::copy(root.join("catalog.public.json"), home.join("catalog.json"))
        .expect("copy public catalog.json");
    std::fs::copy(
        root.join("catalog.public.signature.json"),
        home.join(openasr_core::CATALOG_SIGNATURE_FILE_NAME),
    )
    .expect("copy public catalog.signature.json");
}

#[test]
#[allow(clippy::zombie_processes)]
fn serve_model_pull_id_resolves_from_verified_home_catalog() {
    // Operators run `openasr serve --model <catalog pull id>` against an
    // installed home that already has a signed catalog.json and no
    // OPENASR_CATALOG_* override. Resolution must not require a checkout.
    let temp = tempfile::tempdir().unwrap();
    copy_verified_home_catalog(temp.path());

    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_openasr"));
    command
        .env("OPENASR_HOME", temp.path())
        .env_remove("OPENASR_MODEL")
        .env_remove("OPENASR_ADDR")
        .env_remove("OPENASR_ASSUME_YES")
        .env_remove("OPENASR_OFFLINE")
        .env_remove("OPENASR_CATALOG_URL")
        .env_remove("OPENASR_CATALOG_FILE")
        .env_remove("OPENASR_CATALOG_IDENTITY")
        .args([
            "serve",
            "--backend",
            "mock",
            "--model",
            "firered-aed-l-v2:q4",
            "--addr",
            "127.0.0.1:0",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = command.spawn().expect("spawn openasr serve");
    let stdout = child.stdout.take().expect("piped stdout");
    let mut reader = std::io::BufReader::new(stdout);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        use std::io::BufRead;
        let mut line = String::new();
        let bytes_read = reader.read_line(&mut line).expect("read stdout line");
        if bytes_read == 0 {
            let status = child.wait().expect("child exit status");
            let mut stderr = String::new();
            if let Some(mut handle) = child.stderr.take() {
                use std::io::Read;
                let _ = handle.read_to_string(&mut stderr);
            }
            panic!(
                "openasr serve --model firered-aed-l-v2:q4 failed to resolve from the verified home catalog (status: {status:?}, stderr: {stderr})"
            );
        }
        if line
            .trim_end()
            .starts_with("OpenASR server listening on http://")
        {
            break;
        }
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("openasr serve did not report listening within 10s");
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn serve_rejects_removed_sensevoice_backend_value() {
    openasr()
        .args(["serve", "--backend", "sensevoice-onnx"])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Unsupported backend 'sensevoice-onnx'",
        ));
}

#[test]
fn pull_subcommand_is_available_for_model_distribution() {
    openasr()
        .args(["pull", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Download a local OpenASR model pack",
        ))
        .stdout(predicate::str::contains("<id>:<quant>"))
        .stdout(predicate::str::contains("--catalog-url"));
}

#[test]
fn hidden_gguf_c_parser_probe_emits_metadata_and_tensor_index_json() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("probe.oasr");
    write_whisper_oasr_v1_fixture(&pack, "whisper-small");

    openasr()
        .args([
            openasr_core::GGUF_C_PARSER_SANDBOX_HELPER_ARG,
            pack.to_str().expect("pack path"),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains(r#""metadata""#))
        .stdout(predicate::str::contains(r#""tensor_index""#))
        .stdout(predicate::str::contains("whisper-small"));
}

#[test]
fn config_default_model_is_v2_first_and_rejects_legacy_mutation() {
    let home = temp_home();
    openasr_core::save_config(
        home.path(),
        &openasr_core::OpenAsrConfig {
            default_model: Some("stale-model".to_string()),
            ..Default::default()
        },
    )
    .expect("persist stale legacy default fixture");
    openasr_core::default_selection::persist_v2_record(
        home.path(),
        openasr_core::default_selection::ActiveModelSelectionV2 {
            schema_version:
                openasr_core::default_selection::ACTIVE_MODEL_SELECTION_V2_SCHEMA_VERSION,
            selection_generation: 0,
            status: openasr_core::default_selection::ActiveModelSelectionStatus::Unset,
            pull: None,
            model_id: None,
            quant: None,
            architecture_id: None,
            expected_pack: None,
            quant_preference: openasr_core::QuantPreference::Auto,
            execution_intent: "auto".to_string(),
            checksum: String::new(),
        },
    )
    .expect("persist V2 Unset fixture");

    openasr_with_home(home.path())
        .args(["config", "get", "default_model"])
        .assert()
        .success()
        .stdout("<unset>\n");

    openasr_with_home(home.path())
        .args(["config", "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("default_model=<unset>"))
        .stdout(predicate::str::contains("default_model=stale-model").not());

    openasr_with_home(home.path())
        .args(["config", "set", "default_model", "new-model"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("/v1/models/default"))
        .stderr(predicate::str::contains(
            "desktop default-model activation surface",
        ))
        .stderr(predicate::str::contains("pull").not());

    openasr_with_home(home.path())
        .args(["config", "unset", "default_model"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("/v1/models/default"))
        .stderr(predicate::str::contains(
            "desktop default-model activation surface",
        ))
        .stderr(predicate::str::contains("pull").not());
}

#[test]
fn native_segment_and_live_ignore_stale_legacy_default_when_v2_is_unset() {
    let home = temp_home();
    openasr_core::save_config(
        home.path(),
        &openasr_core::OpenAsrConfig {
            default_model: Some("stale-model".to_string()),
            ..Default::default()
        },
    )
    .expect("persist stale legacy default fixture");
    persist_v2_unset(home.path());

    let input = temp_input_wav();
    openasr_with_home(home.path())
        .args([
            "transcribe",
            "--backend",
            "mock",
            input.path().to_str().expect("input path"),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("using qwen3-asr-0.6b"))
        .stderr(predicate::str::contains("stale-model").not());

    openasr_with_home(home.path())
        .args([
            "live",
            "--backend",
            "mock",
            "--input-file",
            input.path().to_str().expect("input path"),
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("stale-model").not());
}

#[test]
fn transcribe_language_prevalidation_uses_v2_selected_model() {
    let home = temp_home();
    openasr_core::save_config(
        home.path(),
        &openasr_core::OpenAsrConfig {
            default_model: Some("whisper-large-v3".to_string()),
            ..Default::default()
        },
    )
    .expect("persist stale legacy default fixture");
    persist_v2_not_installed(home.path(), "moonshine-tiny");

    let input = valid_temp_input_wav();
    openasr_with_home(home.path())
        .args([
            "transcribe",
            "--backend",
            "mock",
            "--language",
            "fr",
            input.path().to_str().expect("input path"),
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("moonshine-tiny"))
        .stderr(predicate::str::contains("whisper-large-v3").not());
}

#[test]
fn doctor_and_config_report_v2_selected_model_over_legacy_projection() {
    let home = temp_home();
    openasr_core::save_config(
        home.path(),
        &openasr_core::OpenAsrConfig {
            default_model: Some("stale-model".to_string()),
            ..Default::default()
        },
    )
    .expect("persist stale legacy default fixture");
    persist_v2_not_installed(home.path(), "moonshine-tiny");

    openasr_with_home(home.path())
        .args(["config", "get", "default_model"])
        .assert()
        .success()
        .stdout("moonshine-tiny\n");
    openasr_with_home(home.path())
        .args(["config", "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("default_model=moonshine-tiny"))
        .stdout(predicate::str::contains("default_model=stale-model").not());
    openasr_with_home(home.path())
        .args(["doctor"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Default model: moonshine-tiny"))
        .stdout(predicate::str::contains("stale-model").not());
}

#[test]
fn pull_installs_local_pack_from_catalog_reference() {
    let home = temp_home();
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("moonshine-tiny-q8_0.oasr");
    write_moonshine_oasr_v1_fixture(&pack, "moonshine-tiny");
    let bytes = std::fs::read(&pack).expect("read pack fixture");
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let catalog = temp.path().join("catalog.json");
    write_catalog_fixture(&catalog, &sha256, bytes.len() as u64);
    let catalog_url = format!("file://{}", catalog.display());

    openasr_with_home(home.path())
        .args([
            "pull",
            "moonshine-tiny:q8",
            "--catalog-url",
            &catalog_url,
            "--from",
            pack.to_str().expect("pack path"),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("moonshine-tiny:q8"))
        .stdout(predicate::str::contains(&sha256));

    let config = openasr_core::load_config(home.path()).expect("load config after pull");
    assert_eq!(
        config.default_model, None,
        "pull must not choose an ASR default"
    );
    assert!(
        !home.path().join("default.json").exists(),
        "pull must not create the default-pack pointer"
    );
    openasr_with_home(home.path())
        .args(["list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("moonshine-tiny:q8"));
}

#[test]
fn offline_transcription_resolves_an_installed_signed_catalog_alias() {
    let home = temp_home();
    let temp = tempfile::tempdir().unwrap();
    let pack = temp.path().join("moonshine-tiny-q8_0.oasr");
    write_moonshine_oasr_v1_fixture(&pack, "moonshine-tiny");
    let bytes = std::fs::read(&pack).unwrap();
    let sha = hex::encode(Sha256::digest(&bytes));
    let catalog = temp.path().join("catalog.json");
    write_catalog_models_fixture(
        &catalog,
        vec![catalog_model_fixture(
            "moonshine-tiny",
            "Moonshine Tiny",
            "moonshine",
            vec!["signed-test-alias"],
            "tiny",
            "MIT",
            "https://huggingface.co/UsefulSensors/moonshine-tiny",
            "permissive",
            &sha,
            bytes.len() as u64,
        )],
    );
    let url = format!("file://{}", catalog.display());
    openasr_with_home(home.path())
        .env("OPENASR_CATALOG_URL", &url)
        .args([
            "pull",
            "moonshine-tiny:q8",
            "--from",
            pack.to_str().unwrap(),
        ])
        .assert()
        .success();
    let run = |model: &str| {
        openasr_with_home(home.path())
            .env("OPENASR_CATALOG_URL", &url)
            .env("OPENASR_GGML_BACKEND", "cpu")
            .args([
                "transcribe",
                sample_wav_fixture_path().to_str().unwrap(),
                "--offline",
                "--model",
                model,
            ])
            .assert()
    };
    // This metadata fixture exercises installation and dispatch; its tensors
    // are synthetic. Pin the canonical identity actually sent to the executor.
    for model in ["moonshine-tiny:q8", "signed-test-alias:q8"] {
        run(model).stderr(predicate::str::contains(
            "source=cli_transcribe model=moonshine-tiny:q8_0 ",
        ));
    }
    run("signed-test-alias:q4").code(4);
}

#[test]
fn pull_without_catalog_url_flag_honors_openasr_catalog_url() {
    let home = temp_home();
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("moonshine-tiny-q8_0.oasr");
    write_moonshine_oasr_v1_fixture(&pack, "moonshine-tiny");
    let bytes = std::fs::read(&pack).expect("read pack fixture");
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let catalog = temp.path().join("catalog.json");
    write_catalog_fixture(&catalog, &sha256, bytes.len() as u64);
    let catalog_url = format!("file://{}", catalog.display());

    openasr_with_home(home.path())
        .env("OPENASR_CATALOG_URL", &catalog_url)
        .env("OPENASR_OFFLINE", "1")
        .args([
            "pull",
            "moonshine-tiny:q8",
            "--from",
            pack.to_str().expect("pack path"),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("moonshine-tiny:q8"))
        .stdout(predicate::str::contains(&sha256));
}

#[test]
fn pull_preserves_existing_default_selection() {
    let home = temp_home();
    let temp = tempfile::tempdir().expect("pull fixture tempdir");
    let pack = temp.path().join("moonshine-tiny-q8_0.oasr");
    write_moonshine_oasr_v1_fixture(&pack, "moonshine-tiny");
    let bytes = std::fs::read(&pack).expect("read pack fixture");
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let catalog = temp.path().join("catalog.json");
    write_catalog_fixture(&catalog, &sha256, bytes.len() as u64);
    let catalog_url = format!("file://{}", catalog.display());
    let args = [
        "pull",
        "moonshine-tiny:q8",
        "--catalog-url",
        catalog_url.as_str(),
        "--from",
        pack.to_str().expect("pack path"),
    ];

    openasr_core::save_config(home.path(), &openasr_core::OpenAsrConfig::default()).unwrap();
    install_whisper_runtime_pack_with_v2(home.path());
    let selection = || {
        openasr_core::default_selection::read_active_model_selection_v2(home.path())
            .unwrap()
            .unwrap()
    };
    let before = selection();
    assert_eq!(before.model_id.as_deref(), Some("whisper-runtime"));

    let config_before = std::fs::read(home.path().join("config.json"))
        .expect("read configured default before pull");
    let pointer_before = std::fs::read(home.path().join("default-selection.json"))
        .expect("read default pointer before pull");

    openasr_with_home(home.path()).args(args).assert().success();
    assert!(
        openasr_core::list_installed_packs(home.path())
            .unwrap()
            .iter()
            .any(|pack| pack.model_id == "moonshine-tiny")
    );
    assert_eq!(selection(), before, "pull must preserve the active default");

    assert_eq!(
        std::fs::read(home.path().join("config.json")).expect("read configured default after pull"),
        config_before,
        "ordinary pull must not rewrite config default selection"
    );
    assert_eq!(
        std::fs::read(home.path().join("default-selection.json"))
            .expect("read default pointer after pull"),
        pointer_before,
        "ordinary pull must not rewrite default pointer"
    );
}

#[test]
fn pull_gated_catalog_entry_requires_explicit_license_acceptance() {
    let home = temp_home();
    let temp = tempfile::tempdir().expect("tempdir");
    let catalog = temp.path().join("catalog.json");
    write_gated_catalog_fixture(&catalog);
    let catalog_url = format!("file://{}", catalog.display());

    openasr_with_home(home.path())
        .args([
            "pull",
            "restricted-model-fixture:q8",
            "--catalog-url",
            &catalog_url,
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "requires vendor license acceptance before installation",
        ))
        .stderr(predicate::str::contains("Open vendor site:"))
        .stderr(predicate::str::contains(
            "Then rerun with --accept-license.",
        ));

    openasr_with_home(home.path())
        .args(["list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("No models installed"));
}

#[test]
fn pull_alias_with_size_and_quant_option_installs_resolved_catalog_pull() {
    let home = temp_home();
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("moonshine-tiny-q8_0.oasr");
    write_moonshine_oasr_v1_fixture(&pack, "moonshine-tiny");
    let bytes = std::fs::read(&pack).expect("read pack fixture");
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let catalog = temp.path().join("catalog.json");
    write_ambiguous_moonshine_catalog_fixture(&catalog, &sha256, bytes.len() as u64);
    let catalog_url = format!("file://{}", catalog.display());

    openasr_with_home(home.path())
        .args([
            "pull",
            "moonshine",
            "--size",
            "tiny",
            "--quant",
            "q8",
            "--catalog-url",
            &catalog_url,
            "--from",
            pack.to_str().expect("pack path"),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("moonshine-tiny:q8"))
        .stdout(predicate::str::contains(&sha256));

    openasr_with_home(home.path())
        .args(["list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("moonshine-tiny:q8"))
        .stdout(predicate::str::contains("moonshine-base:q8").not());
}

#[test]
fn pull_from_local_pack_fails_closed_on_sha_mismatch() {
    let home = temp_home();
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("moonshine-tiny-q8_0.oasr");
    write_moonshine_oasr_v1_fixture(&pack, "moonshine-tiny");
    let bytes = std::fs::read(&pack).expect("read pack fixture");
    let catalog = temp.path().join("catalog.json");
    write_catalog_fixture(
        &catalog,
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        bytes.len() as u64,
    );
    let catalog_url = format!("file://{}", catalog.display());

    openasr_with_home(home.path())
        .args([
            "pull",
            "moonshine-tiny:q8",
            "--catalog-url",
            &catalog_url,
            "--from",
            pack.to_str().expect("pack path"),
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("sha256 mismatch"))
        .stderr(predicate::str::contains(
            "expected eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        ));

    openasr_with_home(home.path())
        .args(["list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("No models installed"));
}

#[test]
fn pull_rejects_unsupported_catalog_schema_before_download() {
    let home = temp_home();
    let temp = tempfile::tempdir().expect("tempdir");
    let catalog = temp.path().join("catalog.json");
    write_unsupported_catalog_schema_fixture(&catalog);
    let catalog_url = format!("file://{}", catalog.display());

    openasr_with_home(home.path())
        .args(["pull", "moonshine-tiny:q8", "--catalog-url", &catalog_url])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Unsupported model catalog schema_version 99; update OpenASR to read this catalog.",
        ));

    openasr_with_home(home.path())
        .args(["list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("No models installed"));
}

#[test]
fn models_rm_removes_installed_pack_by_model_id() {
    let home = temp_home();
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("moonshine-tiny-q8_0.oasr");
    write_moonshine_oasr_v1_fixture(&pack, "moonshine-tiny");
    let bytes = std::fs::read(&pack).expect("read pack fixture");
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let catalog = temp.path().join("catalog.json");
    write_catalog_fixture(&catalog, &sha256, bytes.len() as u64);
    let catalog_url = format!("file://{}", catalog.display());

    openasr_with_home(home.path())
        .args([
            "pull",
            "moonshine-tiny:q8",
            "--catalog-url",
            &catalog_url,
            "--from",
            pack.to_str().expect("pack path"),
        ])
        .assert()
        .success();

    openasr_with_home(home.path())
        .args(["rm", "moonshine-tiny"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Removed moonshine-tiny:q8"));

    openasr_with_home(home.path())
        .args(["list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("No models installed"));
}

#[test]
fn models_rm_reports_missing_install() {
    let home = temp_home();

    openasr_with_home(home.path())
        .args(["rm", "moonshine-tiny:q8"])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Model pack is not installed: moonshine-tiny:q8",
        ));
}

#[test]
fn remove_subcommand_is_removed() {
    openasr()
        .args(["remove", "whisper-large-v3-turbo"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("unrecognized subcommand 'remove'"));
}

#[test]
fn live_diarize_compatibility_flag_is_removed() {
    openasr()
        .args(["live", "--diarize"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("unexpected argument '--diarize'"));
}

#[test]
fn transcribe_rejects_the_removed_adapter_option_during_argument_parsing() {
    openasr()
        .args(["transcribe", "input.wav", "--adapter", "adapter.oadp"])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("unexpected argument '--adapter'"));
}

#[test]
fn transcribe_rejects_unknown_saved_default_model_value() {
    let home = temp_home();
    openasr_core::testing::write_uninstalled_selection_fixture(home.path(), "not-a-model");
    std::fs::write(
        home.path().join("config.json"),
        r#"{
  "default_model": "not-a-model",
  "default_backend": "mock",
  "media": {}
}
"#,
    )
    .expect("write config");

    let input = temp_input_wav();
    openasr()
        .env("OPENASR_HOME", home.path())
        .args(["transcribe", &input.path().display().to_string()])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Unknown model: not-a-model"));
}

#[test]
fn transcribe_rejects_saved_default_model_when_unknown_family_ref_is_present() {
    let home = temp_home();
    openasr_core::testing::write_uninstalled_selection_fixture(home.path(), "no-such-model-xyz");
    std::fs::write(
        home.path().join("config.json"),
        r#"{
  "default_model": "no-such-model-xyz",
  "default_backend": "mock",
  "media": {}
}
"#,
    )
    .expect("write config");

    let input = temp_input_wav();
    openasr()
        .env("OPENASR_HOME", home.path())
        .args(["transcribe", &input.path().display().to_string()])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Unknown model: no-such-model-xyz"));
}

#[test]
fn doctor_reports_native_backend_line() {
    openasr()
        .env_remove("OPENASR_LOG_GGML_BACKEND_INIT")
        .arg("doctor")
        .assert()
        .success()
        .stderr(predicate::str::contains("ggml_").not())
        .stdout(predicate::str::contains("- mock: ok"))
        .stdout(predicate::str::contains("native").or(predicate::str::contains("Backends")));
}

#[test]
fn doctor_marks_legacy_saved_default_backend_as_legacy() {
    let home = temp_home();
    std::fs::write(
        home.path().join("config.json"),
        r#"{
  "default_model": "whisper-large-v3-turbo",
  "default_backend": "whisper.cpp",
  "media": {}
}
"#,
    )
    .expect("write legacy backend config");

    openasr()
        .env("OPENASR_HOME", home.path())
        .arg("doctor")
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Default backend: whisper.cpp (legacy)",
        ));
}

#[test]
fn catalog_fingerprint_prints_json_line_matching_embedded_signature() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
    let public_contents =
        std::fs::read_to_string(root.join("catalog.public.json")).expect("read public catalog");
    let manifest_contents = std::fs::read_to_string(root.join("catalog.public.signature.json"))
        .expect("read public catalog signature manifest");
    let manifest: Value = serde_json::from_str(&manifest_contents).expect("parse manifest");
    let expected_epoch = manifest["catalog_epoch"].as_u64().expect("catalog_epoch");
    let expected_sha256 = {
        let mut hasher = Sha256::new();
        hasher.update(public_contents.as_bytes());
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };

    let output = openasr()
        .arg("catalog-fingerprint")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let stdout = String::from_utf8(output).expect("utf8 stdout");
    let parsed: Value =
        serde_json::from_str(stdout.trim()).expect("catalog-fingerprint prints a single JSON line");

    assert_eq!(
        parsed["catalog_sha256"].as_str().unwrap(),
        expected_sha256,
        "fingerprint sha256 must be byte-identical to sha256(catalog.public.json)"
    );
    assert_eq!(
        parsed["catalog_epoch"]
            .as_str()
            .unwrap()
            .parse::<u64>()
            .unwrap(),
        expected_epoch,
        "fingerprint epoch must match the embedded signature manifest's epoch"
    );
}

#[test]
fn doctor_marks_sensevoice_cpp_saved_default_backend_as_legacy() {
    let home = temp_home();
    std::fs::write(
        home.path().join("config.json"),
        r#"{
  "default_model": "whisper-large-v3-turbo",
  "default_backend": "sensevoice.cpp",
  "media": {}
}
"#,
    )
    .expect("write legacy backend config");

    openasr()
        .env("OPENASR_HOME", home.path())
        .arg("doctor")
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Default backend: sensevoice.cpp (legacy)",
        ));
}

#[test]
fn doctor_marks_unknown_saved_default_model_as_unknown() {
    let home = temp_home();
    openasr_core::testing::write_uninstalled_selection_fixture(home.path(), "no-such-model-xyz");
    std::fs::write(
        home.path().join("config.json"),
        r#"{
  "default_model": "no-such-model-xyz",
  "default_backend": "mock",
  "media": {}
}
"#,
    )
    .expect("write unknown model config");

    openasr()
        .env("OPENASR_HOME", home.path())
        .arg("doctor")
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Default model: no-such-model-xyz (unknown)",
        ));
}

#[test]
fn doctor_marks_unknown_saved_default_backend_as_unknown() {
    let home = temp_home();
    std::fs::write(
        home.path().join("config.json"),
        r#"{
  "default_model": "whisper-large-v3-turbo",
  "default_backend": "mokk",
  "media": {}
}
"#,
    )
    .expect("write unknown backend config");

    openasr()
        .env("OPENASR_HOME", home.path())
        .arg("doctor")
        .assert()
        .success()
        .stdout(predicate::str::contains("Default backend: mokk (unknown)"));
}

fn write_probe_file(dir: &Path, name: &str, contents: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, contents).expect("write probe fixture file");
    path
}

#[test]
fn verify_qualification_manifest_rejects_a_missing_signature_before_runtime_init() {
    let home = temp_home();
    let manifest = write_probe_file(
        home.path(),
        "qualification-manifest.json",
        r#"{"schema_version":1}"#,
    );

    openasr()
        .arg("__openasr-verify-qualification-manifest")
        .arg(&manifest)
        .arg("--signature")
        .arg(home.path().join("qualification-manifest.signature.json"))
        .arg("--manifest-url")
        .arg("https://dl.openasr.org/core/v0.1.37/openasr-0.1.37-qualification-cuda-sm_89.json")
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Could not read qualification-manifest signature",
        ));
}

#[test]
fn sign_qualification_manifest_rejects_activation_policy_before_writing() {
    let home = temp_home();
    let manifest = write_probe_file(
        home.path(),
        "qualification-manifest.json",
        r#"{"schema_version":1,"activation_modes":["explicit"]}"#,
    );
    let output = home.path().join("qualification-manifest.signature.json");

    openasr()
        .env(
            "OPENASR_CATALOG_SIGNING_KEY_SEED_HEX",
            "0101010101010101010101010101010101010101010101010101010101010101",
        )
        .arg("__openasr-sign-qualification-manifest")
        .arg(&manifest)
        .arg("--out")
        .arg(&output)
        .arg("--manifest-url")
        .arg("https://dl.openasr.org/core/v0.1.37/openasr-0.1.37-qualification-cuda-sm_89.json")
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Could not render qualification-manifest signature",
        ));
    assert!(
        !output.exists(),
        "unsafe manifest must not receive a signature"
    );
}

#[test]
fn qualification_runner_surface_has_no_plugin_or_activation_bypass() {
    openasr()
        .args(["__openasr-qualify-backend", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--manifest <MANIFEST>"))
        .stdout(predicate::str::contains("--signature <SIGNATURE>"))
        .stdout(predicate::str::contains(
            "--qualification-home <QUALIFICATION_HOME>",
        ))
        .stdout(predicate::str::contains("--plugin-path").not())
        .stdout(predicate::str::contains("--backend-id").not())
        .stdout(predicate::str::contains("--activation-mode").not());
}

#[test]
fn qualification_parent_rejects_missing_signature_before_artifact_or_runtime_work() {
    let home = temp_home();
    let manifest = write_probe_file(
        home.path(),
        "qualification-manifest.json",
        r#"{"schema_version":1}"#,
    );
    let qualification_home = home.path().join("qualification-home");

    openasr()
        .arg("__openasr-qualify-backend")
        .arg("--manifest")
        .arg(&manifest)
        .arg("--signature")
        .arg(home.path().join("missing.signature.json"))
        .arg("--manifest-url")
        .arg("https://dl.openasr.org/core/v0.1.37/openasr-0.1.37-qualification-cuda-sm_89.json")
        .arg("--qualification-home")
        .arg(&qualification_home)
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "could not read qualification signature",
        ));
    assert!(!qualification_home.exists());
}

#[test]
fn nemotron_streaming_import_lists_all_local_weight_recipes() {
    openasr()
        .args(["model-pack", "import", "nemotron-streaming", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--package-id"))
        .stdout(predicate::str::contains("fp16"))
        .stdout(predicate::str::contains("q8-0"))
        .stdout(predicate::str::contains("q4-k"));
}

// --- model-pack audit-quant (quantization-strategy self-check) -------------

#[test]
fn model_pack_requant_help_exposes_only_q4_k() {
    openasr()
        .args(["model-pack", "requant", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--quant <QUANT>"))
        .stdout(predicate::str::contains("q4-k"))
        .stdout(predicate::str::contains("q8-0").not())
        .stdout(predicate::str::contains("q3-k").not());
}

#[test]
fn model_pack_requant_rejects_non_q4_k_targets_at_the_parser() {
    openasr()
        .args([
            "model-pack",
            "requant",
            "source.oasr",
            "output.oasr",
            "--quant",
            "q8-0",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("possible values: q4-k"));
}

fn gguf_put_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

/// Hand-assembled GGUF v3 pack: one `general.architecture` KV plus the given
/// rank-1 tensors (name, raw ggml type id, data bytes). The audit surface is
/// header-only, so the data section only needs to exist and be aligned.
fn write_audit_quant_pack(
    path: &std::path::Path,
    architecture: &str,
    tensors: &[(&str, u32, Vec<u8>)],
) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes()); // kv_count

    gguf_put_string(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8_u32.to_le_bytes()); // string value type
    gguf_put_string(&mut bytes, architecture);

    let mut data_offset = 0_u64;
    for (name, ggml_type, data) in tensors {
        gguf_put_string(&mut bytes, name);
        bytes.extend_from_slice(&1_u32.to_le_bytes()); // rank
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes()); // dim[0]
        bytes.extend_from_slice(&ggml_type.to_le_bytes());
        bytes.extend_from_slice(&data_offset.to_le_bytes());
        data_offset += data.len() as u64;
    }
    while bytes.len() % 32 != 0 {
        bytes.push(0);
    }
    for (_, _, data) in tensors {
        bytes.extend_from_slice(data);
    }
    std::fs::write(path, bytes).expect("write audit pack fixture");
}

#[test]
fn audit_quant_accepts_a_clean_pack() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("probe-clean.oasr");
    // qwen3-asr encoder tensor at f32: no block quant anywhere, floor holds
    // vacuously, and the fp16 ceiling allows float storage.
    write_audit_quant_pack(
        &pack,
        "qwen3-asr-encoder-decoder",
        &[("audio.blk.0.attn_q.weight", 0, vec![0u8; 128])],
    );

    openasr()
        .args([
            "model-pack",
            "audit-quant",
            &pack.display().to_string(),
            "--quant",
            "fp16",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Quantization-strategy audit"))
        .stdout(predicate::str::contains(
            "architecture=qwen3-asr-encoder-decoder",
        ));
}

#[test]
fn audit_quant_fails_closed_on_sub_q8_encoder() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("probe-bad-encoder.oasr");
    // A Q4_0 (ggml type 2) audio-encoder tensor: below the Q8_0 floor.
    write_audit_quant_pack(
        &pack,
        "qwen3-asr-encoder-decoder",
        &[(
            "audio.blk.0.attn_q.weight",
            2,
            vec![0u8; 18], // one q4_0 block: 2-byte scale + 16 nibble bytes
        )],
    );

    openasr()
        .args(["model-pack", "audit-quant", &pack.display().to_string()])
        .assert()
        .failure()
        .stderr(predicate::str::contains("audit FAILED"))
        .stdout(predicate::str::contains(
            "precision-sensitive tensor below the Q8_0 floor",
        ));
}

#[test]
fn audit_quant_fails_closed_on_declared_tier_ceiling() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("probe-bad-tier.oasr");
    // Decoder-side Q4_0 under a claimed q8_0 tier: the encoder floor does not
    // fire (blk.* is decoder), but the ceiling must.
    write_audit_quant_pack(
        &pack,
        "qwen3-asr-encoder-decoder",
        &[("blk.0.ffn_gate.weight", 2, vec![0u8; 18])],
    );

    openasr()
        .args([
            "model-pack",
            "audit-quant",
            &pack.display().to_string(),
            "--quant",
            "q8-0",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("audit FAILED"))
        .stdout(predicate::str::contains("exceeds the declared tier"));
}

#[test]
fn verify_runs_the_quant_audit_and_fails_closed() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pack = temp.path().join("probe-verify-q4_k.oasr");
    // Filename claims q4_k; encoder tensor is Q4_0 -- `verify` must not pass.
    write_audit_quant_pack(
        &pack,
        "qwen3-asr-encoder-decoder",
        &[("audio.blk.0.attn_q.weight", 2, vec![0u8; 18])],
    );

    openasr()
        .args(["verify", &pack.display().to_string()])
        .assert()
        .failure()
        .stderr(predicate::str::contains("audit FAILED"));
}

#[test]
#[ignore = "requires staged FP16 OPENASR_NEMOTRON_PACK, OPENASR_TEST_WHISPER, OPENASR_FORCED_ALIGNER_PACK and OPENASR_TEST_WAV"]
fn nemotron_staged_pack_lifecycle() {
    let home = temp_home();
    persist_v2_unset(home.path());
    let selection = || {
        std::fs::read(openasr_core::default_selection::default_selection_v2_path(
            home.path(),
        ))
        .unwrap()
    };
    let before = selection();
    let temp = tempfile::tempdir().unwrap();
    let pack = PathBuf::from(std::env::var_os("OPENASR_NEMOTRON_PACK").unwrap());
    let whisper = std::env::var("OPENASR_TEST_WHISPER").unwrap();
    let audio = std::env::var("OPENASR_TEST_WAV").unwrap();
    let id = "nemotron-3-diarization";
    let pull = format!("{id}:fp16");
    let mut bytes = std::fs::read(&pack).unwrap();
    let digest = hex::encode(Sha256::digest(&bytes));
    let mut row = catalog_model_fixture(
        id,
        "NVIDIA Nemotron 3 Diarization",
        "nemotron-diarization",
        vec![],
        "100m",
        "OpenMDW-1.1",
        "https://openmdw.ai/license/1-1/",
        "permissive",
        &digest,
        bytes.len() as u64,
    );
    row["kind"] = json!("capability-pack");
    row["vendor"] = json!("NVIDIA");
    row["capability"] = json!({"feature":"speaker-diarization","role":"speaker-segmenter"});
    row["recommended_quant"] = json!("fp16");
    row["pull_recommended"] = json!(pull);
    let variant = &mut row["quants"][0];
    variant["quant"] = json!("fp16");
    variant["suffix"] = json!("fp16");
    variant["pull"] = json!(pull);
    variant["filename"] = json!(format!("{id}-fp16.oasr"));
    variant["url"] = json!(variant["url"].as_str().unwrap().replace("-q8_0.", "-fp16."));
    let catalog = temp.path().join("catalog.json");
    write_catalog_models_fixture(&catalog, vec![row]);
    let cli = || {
        let mut command = openasr_with_home(home.path());
        command.env_remove("OPENASR_NEMOTRON_PACK").env(
            "OPENASR_CATALOG_URL",
            format!("file://{}", catalog.display()),
        );
        command
    };
    let install = |path: &Path| cli().args(["pull", &pull, "--from"]).arg(path).assert();
    let transcribe = || {
        cli()
            .args([
                "transcribe",
                &audio,
                "--model-pack",
                &whisper,
                "--anonymous-diarize",
                "--speaker-segmenter",
                id,
                "--offline",
                "--no-punctuate",
                "-f",
                "json",
            ])
            .assert()
    };
    let absent = || {
        cli()
            .arg("list")
            .assert()
            .success()
            .stdout(predicate::str::contains(&pull).not());
    };
    // A valid pack must not make an edited catalog trustworthy.
    let signed = std::fs::read(&catalog).unwrap();
    let altered = std::str::from_utf8(&signed)
        .unwrap()
        .replacen("NVIDIA", "Nvidia", 1);
    std::fs::write(&catalog, altered).unwrap();
    install(&pack)
        .failure()
        .stderr(predicate::str::contains("Catalog sha256 mismatch"));
    std::fs::write(&catalog, signed).unwrap();
    absent();
    let corrupt = temp.path().join(format!("{id}-fp16.oasr"));
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&corrupt, bytes).unwrap();
    install(&corrupt)
        .failure()
        .stderr(predicate::str::contains("sha256 mismatch"));
    absent();
    install(&pack)
        .success()
        .stdout(predicate::str::contains(&digest));
    cli()
        .arg("list")
        .assert()
        .success()
        .stdout(predicate::str::contains(&pull));
    assert_eq!(selection(), before);
    let output = transcribe().success();
    let result: Value = serde_json::from_slice(&output.get_output().stdout).unwrap();
    let speakers = result["segments"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["speaker"].as_str())
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(speakers.len(), 2);
    cli().args(["rm", &pull]).assert().success();
    absent();
    assert_eq!(selection(), before);
    transcribe()
        .failure()
        .stderr(predicate::str::contains("OpenASR is offline").and(predicate::str::contains(id)));
    absent();
}
