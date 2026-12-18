//! Generic resolution of an installed optional capability-pack file (a
//! `.oasr`/`.safetensors` support model that augments a family's own decode
//! path, e.g. the ReDimNet2-B6 speaker-embedder, the pyannote segmenter, the
//! Qwen3-ForcedAligner word-timestamp refiner, or FireRedPunc) from the resolved
//! model-pack storage root (see `config::models_dir` -- honors an
//! `OPENASR_MODELS_DIR`/`config.models_dir` override, defaulting to
//! `openasr_home()/models/`). Extracted from `diarize::pack` so each
//! capability-pack family does not duplicate the same lookup -- infrastructure
//! that decides where an installed pack lives stays model-agnostic; only the env
//! var name and the model-id hint are per-feature.
//!
//! # Which layout is authoritative
//!
//! Installed packs live as `refs/<model_id>/<quant>.json` naming an object under
//! `objects/sha256/`. That is the only layout an install writes, so it is what
//! this module consults first, through the same `InstalledModelStore` reader the
//! rest of the codebase uses -- there is deliberately no second scanner here.
//!
//! The pre-content-store layout (`<models>/<model_id>/<quant>/<pack>.oasr`) stays
//! recognized as a *fallback*, because capability-pack discovery must not die
//! before `pull::migrate_legacy_model_store` has actually converted a given home.
//! That migration runs at CLI startup, but a server or an embedding host can
//! resolve capability packs without ever having gone through it, and a capability
//! that silently turns itself off is far worse than one extra directory scan:
//! this exact gap is what made Voice ID a no-op on every content-addressed
//! install while reporting no error at all.

use std::path::{Path, PathBuf};

/// Catalog-owned preference for one optional capability pack.
///
/// `model_id_hint` preserves discovery of an older compatible family revision,
/// while `model_id` and `preferred_quant` make the current production choice
/// deterministic when several revisions or quantizations remain installed.
/// Explicit environment overrides still win because they are an intentional
/// operator choice and are verified by the capability's runtime ingress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CapabilityPackPreference {
    pub(crate) model_id: &'static str,
    pub(crate) model_id_hint: &'static str,
    pub(crate) preferred_quant: &'static str,
}

impl CapabilityPackPreference {
    pub(crate) const fn new(
        model_id: &'static str,
        model_id_hint: &'static str,
        preferred_quant: &'static str,
    ) -> Self {
        Self {
            model_id,
            model_id_hint,
            preferred_quant,
        }
    }
}

/// Resolve a capability-pack path.
///
/// In priority order: a non-empty `env_var` override, the content-addressed
/// object selected by `preference`, then the legacy per-quant directory layout.
/// The explicit path is returned even when it is missing or not a regular file
/// so the capability's verified runtime ingress fails closed instead of
/// silently substituting a different installed pack.
pub(crate) fn resolve_installed_capability_pack(
    env_var: &str,
    preference: CapabilityPackPreference,
) -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os(env_var).filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(explicit));
    }
    let home = crate::openasr_home().ok()?;
    resolve_installed_capability_pack_in(&home, preference)
}

/// The layout half of [`resolve_installed_capability_pack`], against an explicit
/// home so it is testable without touching process environment.
///
/// Content-addressed refs first (what every install writes), legacy per-quant
/// directories second (what an unconverted home still has).
pub(crate) fn resolve_installed_capability_pack_in(
    home: &Path,
    preference: CapabilityPackPreference,
) -> Option<PathBuf> {
    if let Some(path) = installed_capability_pack(home, preference) {
        return Some(path);
    }
    let config = crate::config::load_config(home).unwrap_or_default();
    find_pack(&crate::config::models_dir(home, &config), preference)
}

/// The object of an installed pack whose model id matches `model_id_hint`.
///
/// The hint stays a substring test, but of the **model id recorded in a
/// validated ref** rather than of an arbitrary directory name, and the bytes
/// returned are that ref's own object. Identity and content are therefore bound
/// together by the ref the store already validated (digest well-formed, object
/// present, size matching, no symlink in the path) instead of being "some pack
/// file found inside some directory whose name looked right".
///
/// The family hint remains a substring so an older compatible revision can be
/// used when the current catalog model is absent. Within those matches, the
/// current model id wins, then its catalog-recommended quant, then stable
/// `(model id, quant)` order. This prevents a stale alternate-quant ref from
/// silently beating the production pack merely because its tag sorts first.
fn installed_capability_pack(home: &Path, preference: CapabilityPackPreference) -> Option<PathBuf> {
    let store = crate::InstalledModelStore::read(home).ok()?;
    let mut matches: Vec<&crate::InstalledPack> = store
        .packs()
        .iter()
        .filter(|pack| {
            pack.model_id
                .to_ascii_lowercase()
                .contains(preference.model_id_hint)
        })
        .collect();
    matches.sort_by(|left, right| {
        capability_pack_rank(left, preference).cmp(&capability_pack_rank(right, preference))
    });
    matches.first().map(|pack| pack.path.clone())
}

fn capability_pack_rank(
    pack: &crate::InstalledPack,
    preference: CapabilityPackPreference,
) -> (bool, bool, &str, &str) {
    (
        pack.model_id != preference.model_id,
        crate::canonical_quant_tag(&pack.quant)
            != crate::canonical_quant_tag(preference.preferred_quant),
        pack.model_id.as_str(),
        pack.quant.as_str(),
    )
}

/// Test-only format discriminator retained for converter parity fixtures.
/// Production capability runtime ingress accepts verified `.oasr` packs only.
#[cfg(test)]
pub(crate) fn is_gguf_capability_pack(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok()
        && &magic == b"GGUF"
}

/// Legacy fallback: the first pack under a `models/*` directory whose *name*
/// contains the hint. Superseded by [`installed_capability_pack`] and kept only
/// until a home has been through `migrate_legacy_model_store`.
///
/// Retirement condition (not yet met, so do not delete this on a timer alone):
/// safe to remove once every process that resolves a capability pack -- not
/// just the CLI's `migrate_model_store_once` -- unconditionally runs
/// `migrate_legacy_model_store` before the first resolution, so no home can
/// reach here with an unconverted legacy layout. Today only the CLI does
/// that; `openasr serve` and an embedding host do not. Deleting this before
/// that gap closes would silently reintroduce the exact Voice-ID-goes-quiet
/// failure mode this module's header doc describes, for those callers.
fn find_pack(root: &Path, preference: CapabilityPackPreference) -> Option<PathBuf> {
    let mut model_dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .map(|name| name.to_ascii_lowercase().contains(preference.model_id_hint))
                    .unwrap_or(false)
        })
        .collect();
    model_dirs.sort_by_key(|path| {
        (
            path.file_name().and_then(|name| name.to_str()) != Some(preference.model_id),
            path.clone(),
        )
    });
    model_dirs
        .iter()
        .find_map(|dir| preferred_pack_file(dir, preference.preferred_quant))
}

/// Resolve the preferred quant below a legacy model directory before any
/// unqualified/direct or alternate-quant development copy.
fn preferred_pack_file(dir: &Path, preferred_quant: &str) -> Option<PathBuf> {
    let mut subdirs: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    subdirs.sort_by_key(|path| {
        (
            path.file_name()
                .and_then(|name| name.to_str())
                .is_none_or(|name| {
                    crate::canonical_quant_tag(name) != crate::canonical_quant_tag(preferred_quant)
                }),
            path.clone(),
        )
    });

    if let Some(path) = subdirs.iter().find_map(|sub| best_pack_in_dir(sub)) {
        return Some(path);
    }
    best_pack_in_dir(dir)
}

/// Find a pack file directly in `dir` or one quant subdirectory, preferring the
/// `.oasr` catalog/pull format over a raw `.safetensors` (the dev fast path) when
/// both are present -- so a pulled pack wins over a leftover dev safetensors.
#[cfg(test)]
fn first_pack_file(dir: &Path) -> Option<PathBuf> {
    if let Some(path) = best_pack_in_dir(dir) {
        return Some(path);
    }
    let mut subdirs: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    subdirs.sort();
    subdirs.iter().find_map(|sub| best_pack_in_dir(sub))
}

/// The highest-priority pack file directly in `dir`: `.oasr` (priority 0) beats
/// `.safetensors` (priority 1); ties broken by name for determinism.
fn best_pack_in_dir(dir: &Path) -> Option<PathBuf> {
    let priority = |path: &Path| match path.extension().and_then(|ext| ext.to_str()) {
        Some("oasr") => Some(0u8),
        Some("safetensors") => Some(1u8),
        _ => None,
    };
    let mut best: Option<(u8, PathBuf)> = None;
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(rank) = priority(&path) else {
            continue;
        };
        let better = match &best {
            None => true,
            Some((best_rank, best_path)) => {
                rank < *best_rank || (rank == *best_rank && path < *best_path)
            }
        };
        if better {
            best = Some((rank, path));
        }
    }
    best.map(|(_, path)| path)
}

#[cfg(test)]
mod tests {
    use super::{
        CapabilityPackPreference, best_pack_in_dir, first_pack_file, is_gguf_capability_pack,
        resolve_installed_capability_pack, resolve_installed_capability_pack_in,
    };
    use crate::InstalledPack;
    use sha2::Digest;
    use std::fs;
    use std::path::{Path, PathBuf};

    /// Install a capability pack the way a real pull does: an object under
    /// `objects/sha256/<digest>/content` plus the ref that names it.
    fn install_content_addressed(
        home: &Path,
        model_id: &str,
        quant: &str,
        bytes: &[u8],
    ) -> PathBuf {
        let models = home.join("models");
        let digest = hex::encode(sha2::Sha256::digest(bytes));
        let object = models.join("objects/sha256").join(&digest).join("content");
        fs::create_dir_all(object.parent().unwrap()).unwrap();
        fs::write(&object, bytes).unwrap();
        let pack = InstalledPack {
            model_id: model_id.to_string(),
            display_name: model_id.to_string(),
            quant: quant.to_string(),
            suffix: quant.to_string(),
            pull: format!("{model_id}:{quant}"),
            filename: format!("{model_id}-{quant}.oasr"),
            path: object.clone(),
            url: "https://example.invalid/pack.oasr".to_string(),
            hf_revision: "test".to_string(),
            sha256: digest,
            size_bytes: bytes.len() as u64,
            installed_at_unix_seconds: 1,
            source: None,
        };
        let ref_path = models
            .join("refs")
            .join(model_id)
            .join(format!("{quant}.json"));
        fs::create_dir_all(ref_path.parent().unwrap()).unwrap();
        fs::write(&ref_path, serde_json::to_string(&pack).unwrap()).unwrap();
        object
    }

    /// Install a capability pack in the pre-content-store layout.
    fn install_legacy(home: &Path, model_id: &str, quant: &str, bytes: &[u8]) -> PathBuf {
        let dir = home.join("models").join(model_id).join(quant);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{model_id}-{quant}.oasr"));
        fs::write(&path, bytes).unwrap();
        path
    }

    /// Every capability pack supported by this resolver, including staged packs,
    /// with the hint its feature passes.
    /// A new capability pack must be added here: the whole class regressed at
    /// once when discovery only understood the legacy layout, so the coverage
    /// has to be per-feature rather than "redimnet works".
    const SUPPORTED_CAPABILITY_PACKS: &[CapabilityPackPreference] = &[
        crate::diarize::nemotron::pack::NEMOTRON_PACK_PREFERENCE,
        crate::diarize::embed::REDIMNET_PACK_PREFERENCE,
        crate::diarize::segment::PYANNOTE_PACK_PREFERENCE,
        crate::diarize::segment::DIARIZEN_PACK_PREFERENCE,
        crate::models::qwen::forced_aligner_pack::FORCED_ALIGNER_PACK_PREFERENCE,
        crate::models::firered_punc::pack::FIRERED_PUNC_PACK_PREFERENCE,
    ];

    #[test]
    fn every_capability_pack_resolves_from_the_content_addressed_layout() {
        // The regression: a content-addressed install produces no
        // `models/<name>/` directory at all, so a directory-name scan found
        // nothing and the feature silently turned itself off.
        for preference in SUPPORTED_CAPABILITY_PACKS {
            let home = tempfile::tempdir().unwrap();
            let bytes = format!("GGUF{}", preference.model_id).into_bytes();
            let object = install_content_addressed(
                home.path(),
                preference.model_id,
                preference.preferred_quant,
                &bytes,
            );

            assert!(
                !home
                    .path()
                    .join("models")
                    .join(preference.model_id)
                    .exists(),
                "a content-addressed install must not create a per-model directory"
            );
            assert_eq!(
                resolve_installed_capability_pack_in(home.path(), *preference).as_deref(),
                Some(object.as_path()),
                "capability pack '{}' (hint '{}') must resolve",
                preference.model_id,
                preference.model_id_hint,
            );
        }
    }

    #[test]
    fn every_capability_pack_still_resolves_from_the_legacy_layout() {
        // Discovery must not die before `migrate_legacy_model_store` has run:
        // a server or embedding host can resolve capability packs without ever
        // having gone through CLI startup.
        for preference in SUPPORTED_CAPABILITY_PACKS {
            let home = tempfile::tempdir().unwrap();
            let legacy = install_legacy(
                home.path(),
                preference.model_id,
                preference.preferred_quant,
                b"GGUFlegacy",
            );
            assert_eq!(
                resolve_installed_capability_pack_in(home.path(), *preference).as_deref(),
                Some(legacy.as_path()),
                "legacy capability pack '{}' must stay discoverable",
                preference.model_id,
            );
        }
    }

    #[test]
    fn supported_preferences_match_the_catalog_authoring_source() {
        let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tooling/publish-model/models-core.toml");
        let manifest: toml::Value =
            toml::from_str(&fs::read_to_string(manifest_path).unwrap()).unwrap();

        for preference in SUPPORTED_CAPABILITY_PACKS {
            let entry = manifest
                .get(preference.model_id)
                .and_then(toml::Value::as_table)
                .unwrap_or_else(|| panic!("missing capability pack '{}'", preference.model_id));
            assert_eq!(
                entry.get("recommended_quant").and_then(toml::Value::as_str),
                Some(preference.preferred_quant),
                "runtime preference for '{}' drifted from models-core.toml",
                preference.model_id,
            );
            assert!(
                entry
                    .get("quants")
                    .and_then(toml::Value::as_array)
                    .is_some_and(|quants| {
                        quants.iter().any(|quant| {
                            quant.as_str().is_some_and(|quant| {
                                crate::canonical_quant_tag(quant)
                                    == crate::canonical_quant_tag(preference.preferred_quant)
                            })
                        })
                    }),
                "preferred quant '{}' is not shipped for '{}'",
                preference.preferred_quant,
                preference.model_id,
            );
        }
    }

    #[test]
    fn unpublished_wespeaker_pack_still_resolves_from_installed_layouts() {
        let preference = crate::diarize::embed::WESPEAKER_PACK_PREFERENCE;
        let home = tempfile::tempdir().unwrap();
        let object = install_content_addressed(
            home.path(),
            preference.model_id,
            preference.preferred_quant,
            b"GGUFwespeaker-cas",
        );
        assert_eq!(
            resolve_installed_capability_pack_in(home.path(), preference).as_deref(),
            Some(object.as_path()),
        );

        let legacy_home = tempfile::tempdir().unwrap();
        let legacy = install_legacy(
            legacy_home.path(),
            preference.model_id,
            preference.preferred_quant,
            b"GGUFwespeaker-legacy",
        );
        assert_eq!(
            resolve_installed_capability_pack_in(legacy_home.path(), preference).as_deref(),
            Some(legacy.as_path()),
        );
    }

    #[test]
    fn content_store_prefers_the_catalog_model_and_quant() {
        let home = tempfile::tempdir().unwrap();
        let stale_fp16 = install_content_addressed(
            home.path(),
            "qwen3-forced-aligner-0.6b",
            "fp16",
            b"GGUFstale-fp16",
        );
        let production_q4 = install_content_addressed(
            home.path(),
            "qwen3-forced-aligner-0.6b",
            "q4_k",
            b"GGUFproduction-q4",
        );
        let older_family_q4 = install_content_addressed(
            home.path(),
            "qwen3-forced-aligner-0.5b",
            "q4_k",
            b"GGUFolder-family-q4",
        );
        let preference =
            CapabilityPackPreference::new("qwen3-forced-aligner-0.6b", "forced-aligner", "q4_k");

        let resolved = resolve_installed_capability_pack_in(home.path(), preference).unwrap();
        assert_eq!(resolved, production_q4);
        assert_ne!(resolved, stale_fp16);
        assert_ne!(resolved, older_family_q4);
    }

    #[test]
    fn content_store_canonicalizes_the_pull_suffix_quant() {
        let home = tempfile::tempdir().unwrap();
        let stale_fp16 = install_content_addressed(
            home.path(),
            "qwen3-forced-aligner-0.6b",
            "fp16",
            b"GGUFstale-fp16",
        );
        let production_q4 = install_content_addressed(
            home.path(),
            "qwen3-forced-aligner-0.6b",
            "q4",
            b"GGUFproduction-q4-suffix",
        );
        let preference =
            CapabilityPackPreference::new("qwen3-forced-aligner-0.6b", "forced-aligner", "q4_k");

        let resolved = resolve_installed_capability_pack_in(home.path(), preference).unwrap();
        assert_eq!(resolved, production_q4);
        assert_ne!(resolved, stale_fp16);
    }

    #[test]
    fn compatible_older_revision_still_prefers_the_catalog_quant() {
        let home = tempfile::tempdir().unwrap();
        let stale_fp16 = install_content_addressed(
            home.path(),
            "qwen3-forced-aligner-0.5b",
            "fp16",
            b"GGUFolder-stale-fp16",
        );
        let compatible_q4 = install_content_addressed(
            home.path(),
            "qwen3-forced-aligner-0.5b",
            "q4_k",
            b"GGUFolder-compatible-q4",
        );
        let preference =
            CapabilityPackPreference::new("qwen3-forced-aligner-0.6b", "forced-aligner", "q4_k");

        let resolved = resolve_installed_capability_pack_in(home.path(), preference).unwrap();
        assert_eq!(resolved, compatible_q4);
        assert_ne!(resolved, stale_fp16);
    }

    #[test]
    fn legacy_store_prefers_the_catalog_quant() {
        let home = tempfile::tempdir().unwrap();
        let stale_fp16 = install_legacy(
            home.path(),
            "qwen3-forced-aligner-0.6b",
            "fp16",
            b"GGUFstale-fp16",
        );
        let production_q4 = install_legacy(
            home.path(),
            "qwen3-forced-aligner-0.6b",
            "q4_k",
            b"GGUFproduction-q4",
        );
        let preference =
            CapabilityPackPreference::new("qwen3-forced-aligner-0.6b", "forced-aligner", "q4_k");

        let resolved = resolve_installed_capability_pack_in(home.path(), preference).unwrap();
        assert_eq!(resolved, production_q4);
        assert_ne!(resolved, stale_fp16);
    }

    #[test]
    fn content_addressed_pack_wins_over_a_leftover_legacy_copy() {
        let home = tempfile::tempdir().unwrap();
        let object = install_content_addressed(
            home.path(),
            "redimnet2-b6-cn",
            "fp16",
            b"GGUFcontent-addressed",
        );
        let legacy = install_legacy(home.path(), "redimnet2-b6-cn", "fp16", b"GGUFstale-legacy");

        let preference = CapabilityPackPreference::new("redimnet2-b6-cn", "redimnet", "fp16");
        let resolved = resolve_installed_capability_pack_in(home.path(), preference).unwrap();
        assert_eq!(resolved, object);
        assert_ne!(resolved, legacy);
        assert_eq!(fs::read(&resolved).unwrap(), b"GGUFcontent-addressed");
    }

    #[test]
    fn capability_pack_resolution_follows_a_custom_models_dir() {
        let home = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        fs::write(
            home.path().join("config.json"),
            serde_json::json!({ "models_dir": elsewhere.path().join("models") }).to_string(),
        )
        .unwrap();
        let object =
            install_content_addressed(elsewhere.path(), "redimnet2-b6-cn", "fp16", b"GGUFx");

        assert_eq!(
            resolve_installed_capability_pack_in(
                home.path(),
                CapabilityPackPreference::new("redimnet2-b6-cn", "redimnet", "fp16"),
            )
            .as_deref(),
            Some(object.as_path())
        );
    }

    #[test]
    fn missing_capability_pack_resolves_to_none() {
        let home = tempfile::tempdir().unwrap();
        install_content_addressed(home.path(), "whisper-small", "q8_0", b"GGUFasr");
        assert_eq!(
            resolve_installed_capability_pack_in(
                home.path(),
                CapabilityPackPreference::new("redimnet2-b6-cn", "redimnet", "fp16"),
            ),
            None,
            "an unrelated installed ASR model must not satisfy a capability probe"
        );
    }

    /// Direct A/B of the two resolution strategies against one real-layout home.
    ///
    /// `find_pack` is the legacy-layout-only strategy, so running both over the
    /// same fixture demonstrates why a content-addressed install was invisible.
    #[test]
    fn before_after_content_addressed_capability_pack_discovery() {
        let home = tempfile::tempdir().unwrap();
        let object =
            install_content_addressed(home.path(), "redimnet2-b6-cn", "fp16", b"GGUFredimnet");
        let models = home.path().join("models");

        let preference = CapabilityPackPreference::new("redimnet2-b6-cn", "redimnet", "fp16");
        let legacy_only = super::find_pack(&models, preference);
        let fixed = resolve_installed_capability_pack_in(home.path(), preference);

        println!("layout on disk:");
        println!(
            "  models/*redimnet* dirs : {}",
            fs::read_dir(&models)
                .unwrap()
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().contains("redimnet"))
                .count()
        );
        println!(
            "  models/refs/ entries   : {:?}",
            fs::read_dir(models.join("refs"))
                .unwrap()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
        );
        println!("BEFORE (directory-name scan): {legacy_only:?}");
        println!("AFTER  (installed-ref lookup): {fixed:?}");
        println!(
            "embedder_pack_installed() would be: before={} after={}",
            legacy_only.is_some(),
            fixed.is_some()
        );

        assert_eq!(
            legacy_only, None,
            "pre-fix behaviour: a content-addressed install is invisible to a \
             directory-name scan, which is why Voice ID silently no-opped"
        );
        assert_eq!(fixed.as_deref(), Some(object.as_path()));
    }

    #[test]
    fn env_override_wins_over_an_installed_pack() {
        // A distinct env var name per test keeps this parallel-safe: the
        // override path returns before any home lookup, so no OPENASR_HOME
        // manipulation is needed. The value itself is still restored through
        // the shared RAII guard (rather than a manual set/remove pair) so a
        // panic mid-test cannot leak the override into a sibling test.
        const ENV: &str = "OPENASR_TEST_CAPABILITY_PACK_OVERRIDE";
        let dir = tempfile::tempdir().unwrap();
        let explicit = dir.path().join("explicit.oasr");
        fs::write(&explicit, b"GGUFexplicit").unwrap();

        let resolved = crate::test_process_env::with_test_process_env(
            [(ENV, Some(explicit.clone().into_os_string()))],
            || {
                resolve_installed_capability_pack(
                    ENV,
                    CapabilityPackPreference::new("redimnet2-b6-cn", "redimnet", "fp16"),
                )
            },
        );

        assert_eq!(resolved.as_deref(), Some(explicit.as_path()));
    }

    #[test]
    fn invalid_explicit_override_does_not_silently_fall_back() {
        const ENV: &str = "OPENASR_TEST_INVALID_CAPABILITY_PACK_OVERRIDE";
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.oasr");

        let resolved = crate::test_process_env::with_test_process_env(
            [(ENV, Some(missing.clone().into_os_string()))],
            || {
                resolve_installed_capability_pack(
                    ENV,
                    CapabilityPackPreference::new("redimnet2-b6-cn", "redimnet", "fp16"),
                )
            },
        );

        assert_eq!(resolved.as_deref(), Some(missing.as_path()));
        assert!(!missing.exists(), "fixture must exercise a broken override");
    }

    #[test]
    fn is_gguf_sniffs_magic_not_extension() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("pack.oasr");
        fs::write(&gguf, b"GGUF\x00\x00\x00\x00rest").unwrap();
        assert!(is_gguf_capability_pack(&gguf));

        let safetensors = dir.path().join("pack.safetensors");
        fs::write(&safetensors, b"\x10\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
        assert!(!is_gguf_capability_pack(&safetensors));

        assert!(!is_gguf_capability_pack(&dir.path().join("missing")));
    }

    #[test]
    fn first_pack_file_prefers_oasr_over_safetensors() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("model.safetensors"), b"st").unwrap();
        fs::write(dir.path().join("model.oasr"), b"GGUF").unwrap();
        let found = first_pack_file(dir.path()).unwrap();
        assert_eq!(found.extension().unwrap(), "oasr");
    }

    #[test]
    fn first_pack_file_falls_back_to_safetensors_and_subdirs() {
        let only_st = tempfile::tempdir().unwrap();
        fs::write(only_st.path().join("model.safetensors"), b"st").unwrap();
        assert_eq!(
            first_pack_file(only_st.path())
                .unwrap()
                .extension()
                .unwrap(),
            "safetensors"
        );

        let nested = tempfile::tempdir().unwrap();
        let quant = nested.path().join("q8_0");
        fs::create_dir(&quant).unwrap();
        fs::write(quant.join("model.oasr"), b"GGUF").unwrap();
        assert_eq!(
            first_pack_file(nested.path()).unwrap().extension().unwrap(),
            "oasr"
        );
    }

    #[test]
    fn best_pack_in_dir_ignores_non_pack_files() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("readme.txt"), b"x").unwrap();
        fs::write(dir.path().join("config.json"), b"{}").unwrap();
        assert!(best_pack_in_dir(dir.path()).is_none());
    }
}
