use std::{
    env,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use openasr_core::{
    ModelCatalog, OPENASR_CATALOG_FILE_ENV_VAR, default_catalog_cache_path, default_catalog_url,
    load_local_catalog_file_with_identity, load_model_catalog, load_verified_home_catalog,
    preview_local_catalog_file_with_identity, resolve_local_catalog_env_override,
};

const OPENASR_CATALOG_URL: &str = "OPENASR_CATALOG_URL";

pub(super) fn load_cli_model_catalog(openasr_home: &Path) -> Result<Option<ModelCatalog>> {
    load_cli_model_catalog_for_run(openasr_home, false)
}

pub(super) fn load_cli_model_catalog_for_run(
    openasr_home: &Path,
    offline: bool,
) -> Result<Option<ModelCatalog>> {
    let offline = crate::consent::PullConsent::resolve(false, offline).offline;
    load_cli_model_catalog_from_candidates(openasr_home, &local_catalog_candidates()?, offline)
}

/// Local by default, including the first run on a new machine. Refresh is an
/// explicit metadata fetch and always respects the user's configured origin.
pub(super) fn backend_catalog(home: &Path, refresh: bool) -> Result<ModelCatalog> {
    if refresh && resolve_local_catalog_env_override().0.is_none() {
        let source = env::var(OPENASR_CATALOG_URL)
            .ok()
            .filter(|url| !url.trim().is_empty());
        return load_catalog(source.as_deref(), home);
    }
    let local = load_cli_model_catalog_for_run(home, true)?;
    crate::native_segment_cli::native_catalog_or_embedded(local, home)
}

fn load_cli_model_catalog_from_candidates(
    openasr_home: &Path,
    checkout_candidates: &[PathBuf],
    offline: bool,
) -> Result<Option<ModelCatalog>> {
    // `OPENASR_CATALOG_FILE`/`OPENASR_CATALOG_IDENTITY` (bytes from a local
    // file, verification identity declared explicitly) take precedence over
    // `OPENASR_CATALOG_URL`: this is what lets `openasr serve` load a
    // desktop-bundled, production-signed catalog file under its real
    // `https://` identity instead of the incidental `file://<install path>` a
    // bare `OPENASR_CATALOG_URL` override would assert (and fail signature
    // verification against). See `resolve_local_catalog_env_override`'s doc
    // comment. A half-configured pair (one var set, not the other) warns to
    // stderr and falls through to `OPENASR_CATALOG_URL` handling below, same
    // as if neither were set.
    let (local_override, warning) = resolve_local_catalog_env_override();
    if let Some(warning) = warning {
        eprintln!(
            "warning: {warning} Falling back to {OPENASR_CATALOG_URL} / the default catalog."
        );
    }
    if let Some(local_override) = local_override {
        return load_local_catalog_file_with_identity(
            &local_override.path,
            &local_override.identity,
            openasr_home,
        )
        .map(Some)
        .with_context(|| {
            format!("Could not load model catalog from {OPENASR_CATALOG_FILE_ENV_VAR}")
        });
    }

    if let Some(catalog_url) = env::var(OPENASR_CATALOG_URL)
        .ok()
        .filter(|value| !value.trim().is_empty())
    {
        if offline {
            return openasr_core::load_model_catalog_offline(&catalog_url, openasr_home)
                .map(Some)
                .with_context(|| format!("Could not load {OPENASR_CATALOG_URL} offline"));
        }
        return load_catalog(Some(catalog_url.as_str()), openasr_home)
            .map(Some)
            .with_context(|| format!("Could not load model catalog from {OPENASR_CATALOG_URL}"));
    }

    for path in checkout_candidates {
        if path.is_file() {
            // `model-registry/catalog.json` discovered relative to the repo
            // checkout is the pre-deployment source of truth for the
            // canonical catalog identity (mirroring the binary's embedded
            // snapshot), so it is verified against that identity -- not the
            // incidental local path. Because that identity is the production
            // `https://` `DEFAULT_CATALOG_URL`, ONLY the production signature
            // verifies here (the committed `catalog.signature.json` as-is);
            // the public local-dev key is not accepted for this call, so a
            // malicious CWD cannot substitute a dev-signed catalog for the
            // canonical one just by being `cd`-ed into. To preview staged,
            // uncommitted catalog edits with the dev key instead, use an
            // explicit `OPENASR_CATALOG_URL=file://<path>` override (which
            // goes through `load_model_catalog`, verified against that
            // literal `file://` identity, not this one).
            //
            // Uses `preview_local_catalog_file_with_identity`, NOT
            // `load_local_catalog_file_with_identity`: this repo file
            // intentionally carries staged (unreleased) entries for local
            // preview, and must never be cached into `$OPENASR_HOME`'s shared
            // `catalog.json` -- that would contaminate the same cache a REAL
            // installed OpenASR binary reads as its offline fallback with
            // unreleased-model data (see `docs/RELEASING.md#catalog-compatibility`).
            return preview_local_catalog_file_with_identity(
                path,
                default_catalog_url(),
                openasr_home,
            )
            .map(Some)
            .with_context(|| format!("Could not load local model catalog '{}'", path.display()));
        }
    }

    // Installed homes already have a signed `$OPENASR_HOME/catalog.json`
    // (the same cache an installed binary uses as its offline fallback).
    // After env/url/checkout discovery miss, load that file through the
    // verified-cache path. Missing is absence; a present but unverifiable
    // file fails closed and must not be skipped or fetched over the network.
    load_verified_home_catalog(openasr_home).with_context(|| {
        format!(
            "Could not load the signed model catalog at '{}'",
            default_catalog_cache_path(openasr_home).display()
        )
    })
}

fn load_catalog(catalog_url: Option<&str>, openasr_home: &Path) -> Result<ModelCatalog> {
    // Explicit --catalog-url and a missing checkout also reach this path.
    // Importing a local pack must not refresh metadata while offline.
    if crate::consent::PullConsent::resolve(false, false).offline {
        return openasr_core::load_model_catalog_offline(
            catalog_url.unwrap_or(default_catalog_url()),
            openasr_home,
        )
        .context("Could not load the requested model catalog offline");
    }
    Ok(load_model_catalog(catalog_url, openasr_home)?)
}

/// Operator catalog authority shared by `serve` and `pull`.
///
/// `--catalog-url` wins when the caller passed one. Otherwise this is the same
/// resolver `openasr serve` uses (`OPENASR_CATALOG_FILE`/`_IDENTITY`, then
/// `OPENASR_CATALOG_URL`, then a checkout catalog, then the signed
/// `$OPENASR_HOME/catalog.json` cache). Only when none of those exist does it
/// fall through to the signed production default. Passing `None` must not mean
/// "ignore the process catalog env and fetch production".
pub(crate) fn load_operator_model_catalog(
    catalog_url: Option<&str>,
    openasr_home: &Path,
) -> Result<ModelCatalog> {
    if let Some(url) = catalog_url.map(str::trim).filter(|url| !url.is_empty()) {
        return load_catalog(Some(url), openasr_home);
    }
    match load_cli_model_catalog(openasr_home)? {
        Some(catalog) => Ok(catalog),
        None => load_catalog(None, openasr_home),
    }
}

fn local_catalog_candidates() -> Result<Vec<PathBuf>> {
    let mut candidates = Vec::new();
    candidates.push(
        env::current_dir()
            .context("Could not resolve current directory for local catalog discovery")?
            .join("model-registry/catalog.json"),
    );
    candidates
        .push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry/catalog.json"));
    candidates.sort();
    candidates.dedup();
    Ok(candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use openasr_core::OPENASR_CATALOG_IDENTITY_ENV_VAR;

    /// The env vars this module reads are process-global, and `cargo test`
    /// runs unit tests within one binary on multiple threads by default, so
    /// tests mutating them must serialize against each other (see the
    /// matching lock in `openasr-server`'s `tests.rs`). `cargo nextest`, this
    /// repo's canonical runner, isolates each test in its own process and
    /// would not need this, but a plain `cargo test` run could still race.
    fn catalog_env_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    struct CatalogEnvGuard {
        url: Option<String>,
        file: Option<String>,
        identity: Option<String>,
    }

    impl CatalogEnvGuard {
        fn capture() -> Self {
            Self {
                url: env::var(OPENASR_CATALOG_URL).ok(),
                file: env::var(openasr_core::OPENASR_CATALOG_FILE_ENV_VAR).ok(),
                identity: env::var(OPENASR_CATALOG_IDENTITY_ENV_VAR).ok(),
            }
        }

        /// The OLD desktop wiring this PR replaces: a bare
        /// `OPENASR_CATALOG_URL=file://<path>` override.
        fn set_url_override(url: &str) -> Self {
            let guard = Self::capture();
            unsafe {
                env::set_var(OPENASR_CATALOG_URL, url);
                env::remove_var(openasr_core::OPENASR_CATALOG_FILE_ENV_VAR);
                env::remove_var(OPENASR_CATALOG_IDENTITY_ENV_VAR);
            }
            guard
        }

        fn clear() -> Self {
            let guard = Self::capture();
            unsafe {
                env::remove_var(OPENASR_CATALOG_URL);
                env::remove_var(openasr_core::OPENASR_CATALOG_FILE_ENV_VAR);
                env::remove_var(OPENASR_CATALOG_IDENTITY_ENV_VAR);
            }
            guard
        }

        /// The NEW mechanism: bytes from `path`, verified against the
        /// separately-declared `identity`.
        fn set_local_file_override(path: &Path, identity: &str) -> Self {
            let guard = Self::capture();
            unsafe {
                env::set_var(openasr_core::OPENASR_CATALOG_FILE_ENV_VAR, path);
                env::set_var(OPENASR_CATALOG_IDENTITY_ENV_VAR, identity);
                env::remove_var(OPENASR_CATALOG_URL);
            }
            guard
        }
    }

    impl Drop for CatalogEnvGuard {
        fn drop(&mut self) {
            unsafe {
                match self.url.take() {
                    Some(value) => env::set_var(OPENASR_CATALOG_URL, value),
                    None => env::remove_var(OPENASR_CATALOG_URL),
                }
                match self.file.take() {
                    Some(value) => env::set_var(openasr_core::OPENASR_CATALOG_FILE_ENV_VAR, value),
                    None => env::remove_var(openasr_core::OPENASR_CATALOG_FILE_ENV_VAR),
                }
                match self.identity.take() {
                    Some(value) => env::set_var(OPENASR_CATALOG_IDENTITY_ENV_VAR, value),
                    None => env::remove_var(OPENASR_CATALOG_IDENTITY_ENV_VAR),
                }
            }
        }
    }

    /// Copies the real, committed, PRODUCTION-signed
    /// `model-registry/catalog.json` and its `catalog.signature.json` pair --
    /// byte-for-byte what desktop bundles into `Contents/Resources` -- into
    /// `dir`, returning the copied catalog path.
    fn copy_bundled_production_catalog_to(dir: &Path) -> PathBuf {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
        let catalog_path = dir.join("catalog.json");
        std::fs::copy(root.join("catalog.json"), &catalog_path).expect("copy bundled catalog.json");
        std::fs::copy(
            root.join(openasr_core::CATALOG_SIGNATURE_FILE_NAME),
            catalog_path.with_file_name(openasr_core::CATALOG_SIGNATURE_FILE_NAME),
        )
        .expect("copy bundled catalog.signature.json");
        catalog_path
    }

    /// Copies the production-signed public catalog (the artifact an installed
    /// home caches as `$OPENASR_HOME/catalog.json`) into `home`.
    fn copy_verified_home_catalog_to(home: &Path) -> PathBuf {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry");
        std::fs::create_dir_all(home).expect("create OPENASR_HOME");
        let catalog_path = home.join("catalog.json");
        std::fs::copy(root.join("catalog.public.json"), &catalog_path)
            .expect("copy public catalog.json");
        std::fs::copy(
            root.join("catalog.public.signature.json"),
            home.join(openasr_core::CATALOG_SIGNATURE_FILE_NAME),
        )
        .expect("copy public catalog.signature.json");
        catalog_path
    }

    #[test]
    fn serve_startup_rejects_bundled_catalog_via_bare_file_url_override() {
        let _lock = catalog_env_lock();
        // Reproduces the 0.1.13 desktop packaging regression at the ACTUAL
        // path `openasr serve` hits at startup (`resolve_serve_model_source`
        // -> `resolve_model_source_for_backend` -> this function): the old
        // `sidecar.rs::resolve_catalog_url` set
        // `OPENASR_CATALOG_URL=file:///Applications/.../catalog.json`, using
        // the install path as both fetch source and verification identity
        // for the exact production-signed catalog desktop bundles. This must
        // fail -- manually reproduced end-to-end via a real `openasr serve`
        // process crashing with "Could not load model catalog from
        // OPENASR_CATALOG_URL" before this PR's fix.
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let catalog_path = copy_bundled_production_catalog_to(temp.path());
        let file_url = format!("file://{}", catalog_path.display());

        let _guard = CatalogEnvGuard::set_url_override(&file_url);
        let error = load_cli_model_catalog(&home).unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "Could not load model catalog from {OPENASR_CATALOG_URL}"
            )),
            "{error}"
        );
    }

    #[test]
    fn serve_startup_accepts_bundled_catalog_via_file_and_identity_override() {
        let _lock = catalog_env_lock();
        // The fix: the SAME bundled bytes, but `OPENASR_CATALOG_FILE` (bytes)
        // + `OPENASR_CATALOG_IDENTITY` (the real production identity the
        // signature is bound to) instead of folding both into a single
        // `file://` URL. `load_cli_model_catalog` must prefer this over
        // `OPENASR_CATALOG_URL`, and the load must succeed -- this is what
        // `openasr serve` (and `search`/`show`) will see once the desktop
        // sidecar is updated to set these two vars for the bundled catalog.
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let catalog_path = copy_bundled_production_catalog_to(temp.path());
        let identity = default_catalog_url();

        let _guard = CatalogEnvGuard::set_local_file_override(&catalog_path, identity);
        let catalog = load_cli_model_catalog(&home)
            .expect("bundled catalog + declared identity must verify")
            .expect("a matching override must produce Some(catalog)");
        assert!(!catalog.models.is_empty());
    }

    #[test]
    fn catalog_local_override_takes_precedence_over_catalog_url() {
        let _lock = catalog_env_lock();
        // If both `OPENASR_CATALOG_URL` and `OPENASR_CATALOG_FILE`/`_IDENTITY`
        // are set, the explicit local-file override wins -- silently
        // preferring the legacy `catalog_url` here would resurrect the exact
        // regression this PR fixes for any caller that (redundantly) sets
        // both.
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let catalog_path = copy_bundled_production_catalog_to(temp.path());
        let identity = default_catalog_url();
        let bogus_file_url = format!("file://{}", catalog_path.display());

        let _url_guard = CatalogEnvGuard::set_url_override(&bogus_file_url);
        unsafe {
            env::set_var(openasr_core::OPENASR_CATALOG_FILE_ENV_VAR, &catalog_path);
            env::set_var(OPENASR_CATALOG_IDENTITY_ENV_VAR, identity);
        }
        let catalog = load_cli_model_catalog(&home)
            .expect("local override must win and verify")
            .expect("a matching override must produce Some(catalog)");
        assert!(!catalog.models.is_empty());
    }

    #[test]
    fn operator_catalog_without_flag_uses_openasr_catalog_url() {
        let _lock = catalog_env_lock();
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        std::fs::create_dir_all(&home).unwrap();
        let catalog_path = temp.path().join("catalog.json");
        let contents = r#"{
  "schema_version": 1,
  "generated_at": "2026-05-31T00:00:00Z",
  "catalog_url": "https://catalog.openasr.org/v1/catalog.json",
  "models": [{
    "id": "env-catalog-probe",
    "display_name": "Env Catalog Probe",
    "family": "env-catalog-probe",
    "aliases": ["env-catalog-probe"],
    "pull_alias": "env-catalog-probe",
    "size": "tiny",
    "languages": ["en"],
    "vendor": "OpenASR",
    "license": "MIT",
    "license_url": "https://example.invalid/license",
    "license_class": "permissive",
    "hf_repo": "OpenASR/env-catalog-probe",
    "hf_revision": "0123456789abcdef0123456789abcdef01234567",
    "public": true,
    "min_cli_version": "0.1.0",
    "recommended_quant": "q8_0",
    "pull_recommended": "env-catalog-probe:q8",
    "quants": [{
      "quant": "q8_0",
      "suffix": "q8",
      "pull": "env-catalog-probe:q8",
      "filename": "env-catalog-probe-q8_0.oasr",
      "url": "https://huggingface.co/OpenASR/env-catalog-probe/resolve/0123456789abcdef0123456789abcdef01234567/env-catalog-probe-q8_0.oasr",
      "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "size_bytes": 16,
      "recommended": true
    }]
  }]
}"#;
        openasr_core::testing::write_local_dev_signed_catalog(&catalog_path, contents, 1);
        let file_url = format!("file://{}", catalog_path.display());
        let _guard = CatalogEnvGuard::set_url_override(&file_url);
        let catalog = load_operator_model_catalog(None, &home).expect(
            "OPENASR_CATALOG_URL must be the operator catalog when --catalog-url is omitted",
        );
        assert!(
            catalog
                .models
                .iter()
                .any(|model| model.id == "env-catalog-probe"),
            "operator catalog must load the env-signed local catalog, not the production default"
        );
    }

    #[test]
    fn load_cli_model_catalog_uses_verified_home_catalog_when_env_and_checkout_miss() {
        let _lock = catalog_env_lock();
        let _guard = CatalogEnvGuard::clear();
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        copy_verified_home_catalog_to(&home);

        let catalog = load_cli_model_catalog_from_candidates(&home, &[], false)
            .expect("verified home catalog must load")
            .expect("present signed home catalog must produce Some(catalog)");
        assert!(
            catalog
                .models
                .iter()
                .any(|model| model.id == "firered-aed-l-v2"),
            "home catalog must expose public pull ids"
        );

        let cards = openasr_core::runtime_registry(Some(&catalog)).expect("derive registry");
        let resolved =
            openasr_core::resolve_runtime_model_ref(&cards, Some(&catalog), "firered-aed-l-v2:q4")
                .expect("pull id q4 must resolve from the verified home catalog");
        assert_eq!(resolved.model_id, "firered-aed-l-v2");
        assert_eq!(
            resolved
                .quant
                .as_deref()
                .map(openasr_core::canonical_quant_tag),
            Some("q4_k")
        );
    }

    #[test]
    fn load_cli_model_catalog_missing_home_catalog_is_none() {
        let _lock = catalog_env_lock();
        let _guard = CatalogEnvGuard::clear();
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        std::fs::create_dir_all(&home).unwrap();

        let catalog = load_cli_model_catalog_from_candidates(&home, &[], false)
            .expect("missing home catalog is absence, not an error");
        assert!(catalog.is_none());
    }

    #[test]
    fn load_cli_model_catalog_tampered_home_catalog_fails_closed() {
        let _lock = catalog_env_lock();
        let _guard = CatalogEnvGuard::clear();
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let catalog_path = copy_verified_home_catalog_to(&home);
        let mut bytes = std::fs::read(&catalog_path).expect("read home catalog");
        bytes.push(b'\n');
        std::fs::write(&catalog_path, bytes).expect("tamper home catalog");

        let error = load_cli_model_catalog_from_candidates(&home, &[], false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Could not load the signed model catalog"),
            "{error}"
        );
    }
}
