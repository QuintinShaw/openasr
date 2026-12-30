use std::{
    fs, io,
    path::{Path, PathBuf},
};

use crate::atomic_file;

use super::{
    InstalledPack, PullError, PullLock, file_size_and_sha256,
    model_install::{admit_model_content_into_root, write_installed_record},
    model_store::list_installed_packs_without_gc,
    reject_symlink,
    storage::{
        PullTarget, ensure_safe_directory_under_root, ensure_storage_dir_within_root, pull_paths,
    },
};

/// Bring the model store up to date once per process start.
///
/// Callers own reporting: this returns the report rather than logging, so the
/// CLI, the server, and the desktop sidecar each surface migration failures in
/// their own voice. A failed record keeps its legacy bytes on disk untouched, so
/// the worst case is a pack that is temporarily not listed and loudly reported
/// -- never a pack that is gone.
pub fn migrate_model_store_at_startup(
    home: impl AsRef<Path>,
) -> Result<LegacyMigrationReport, PullError> {
    migrate_legacy_model_store(home.as_ref())
}

/// One legacy record that could not be converted. The bytes behind it are
/// always left untouched, so a failure costs visibility, never data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyMigrationFailure {
    pub path: PathBuf,
    pub reason: String,
}

/// Outcome of one [`migrate_legacy_model_store`] pass.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LegacyMigrationReport {
    /// `<id>:<quant>` references now served from the content store.
    pub migrated: Vec<String>,
    /// Bytes released by dropping legacy copies whose content is already an
    /// object. This is the duplicate-copy leak the old converter left behind.
    pub reclaimed_bytes: u64,
    pub failures: Vec<LegacyMigrationFailure>,
}

impl LegacyMigrationReport {
    pub fn is_empty(&self) -> bool {
        self.migrated.is_empty() && self.reclaimed_bytes == 0 && self.failures.is_empty()
    }
}

/// Convert every `<models>/<model>/<quant>/installed.json` record into the
/// content-addressed layout, in place, and drop the legacy copy afterwards.
///
/// Runs once per process start ([`crate::migrate_model_store_at_startup`]) and
/// is idempotent: on a converted store it is a directory scan that finds
/// nothing. Three properties make it safe to run unattended:
///
/// * **In place.** Every path derives from [`super::storage::models_root`], so a user who
///   redirected storage with `OPENASR_MODELS_DIR` or `config.models_dir` gets
///   the conversion inside *their* directory. Nothing is ever relocated.
/// * **Content before ref.** Bytes become a durable object before any ref names
///   them, and the legacy record is revoked only after the ref is durable. A
///   crash at any point leaves at worst an unreferenced object (collectable)
///   and never a ref pointing at nothing.
/// * **Verified cleanup.** Admission copies and verifies the source before
///   publication. A pre-existing ref alone is never proof of duplication.
pub fn migrate_legacy_model_store(home: &Path) -> Result<LegacyMigrationReport, PullError> {
    // Unlike a lookup, a writer must not guess the default root when a
    // configured override cannot be read.
    let root = crate::config::models_dir(home, &crate::config::load_config(home)?);
    let mut report = LegacyMigrationReport::default();
    reject_symlink(&root)?;
    let model_dirs = match fs::read_dir(&root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(report),
        Err(source) => return Err(PullError::Io { path: root, source }),
    };
    for model_dir in model_dirs {
        let Some(model_dir) = legacy_directory(&root, model_dir, &mut report) else {
            continue;
        };
        if matches!(
            model_dir.file_name().and_then(|name| name.to_str()),
            Some("objects" | "refs" | "staging" | "locks")
        ) {
            continue;
        }
        let quant_dirs = match fs::read_dir(&model_dir) {
            Ok(entries) => entries,
            Err(error) => {
                report.failures.push(LegacyMigrationFailure {
                    path: model_dir,
                    reason: error.to_string(),
                });
                continue;
            }
        };
        for quant_dir in quant_dirs {
            let Some(quant_path) = legacy_directory(&model_dir, quant_dir, &mut report) else {
                continue;
            };
            let metadata_path = quant_path.join("installed.json");
            let legacy = match read_legacy_record(&metadata_path) {
                Ok(Some(pack)) => pack,
                Ok(None) => continue,
                Err(reason) => {
                    report.failures.push(LegacyMigrationFailure {
                        path: metadata_path,
                        reason,
                    });
                    continue;
                }
            };
            if let Err(reason) =
                crate::installed_model_store::validate_legacy_record(&legacy, &quant_path)
            {
                report.failures.push(LegacyMigrationFailure {
                    path: metadata_path,
                    reason,
                });
                continue;
            }
            match migrate_one_legacy_record(home, &root, &legacy, &quant_path) {
                Ok(outcome) => {
                    report.reclaimed_bytes += outcome.reclaimed_bytes;
                    if outcome.published_ref {
                        report.migrated.push(legacy.pull.clone());
                    }
                }
                Err(error) => report.failures.push(LegacyMigrationFailure {
                    path: metadata_path,
                    reason: error.to_string(),
                }),
            }
        }
    }
    report.migrated.sort();
    Ok(report)
}

fn legacy_directory(
    parent: &Path,
    entry: io::Result<fs::DirEntry>,
    report: &mut LegacyMigrationReport,
) -> Option<PathBuf> {
    match entry.and_then(|entry| Ok((entry.file_type()?, entry.path()))) {
        Ok((kind, path)) if kind.is_dir() => Some(path),
        Ok(_) => None,
        Err(error) => {
            report.failures.push(LegacyMigrationFailure {
                path: parent.to_path_buf(),
                reason: error.to_string(),
            });
            None
        }
    }
}

pub(super) fn read_legacy_record(path: &Path) -> Result<Option<InstalledPack>, String> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.to_string()),
        Ok(meta) if !meta.is_file() => return Err("not a regular legacy record".into()),
        Ok(_) => {}
    }
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| error.to_string())
}

struct LegacyRecordOutcome {
    published_ref: bool,
    reclaimed_bytes: u64,
}

fn migrate_one_legacy_record(
    home: &Path,
    root: &Path,
    legacy: &InstalledPack,
    quant_path: &Path,
) -> Result<LegacyRecordOutcome, PullError> {
    let ref_path = root
        .join("refs")
        .join(&legacy.model_id)
        .join(format!("{}.json", legacy.quant));
    // Serialize both crash recovery and first publication with installs/removals.
    let staging = root.join("staging");
    ensure_safe_directory_under_root(root, &staging)?;
    let lock_path = staging.join(format!("{}-{}.lock", legacy.model_id, legacy.quant));
    let _lock = PullLock::acquire(&lock_path)?;
    // A peer may have finished while this process was validating the pack.
    let record_path = quant_path.join("installed.json");
    match read_legacy_record(&record_path) {
        Ok(None) => {
            return Ok(LegacyRecordOutcome {
                published_ref: false,
                reclaimed_bytes: 0,
            });
        }
        Ok(Some(current)) if &current == legacy => {}
        _ => return Err(PullError::UnsafeStoragePath { path: record_path }),
    }
    reject_symlink(&ref_path)?;
    if ref_path.try_exists().map_err(|source| PullError::Io {
        path: ref_path.clone(),
        source,
    })? {
        // A corrupt ref or a newer install may name different bytes. Keep both
        // unless the authoritative object and the legacy file really match.
        let conflict = || PullError::RuntimeValidation {
            path: ref_path.clone(),
            reason: "existing ref does not prove a duplicate legacy pack".into(),
        };
        let current = list_installed_packs_without_gc(home)?
            .into_iter()
            .find(|pack| pack.model_id == legacy.model_id && pack.quant == legacy.quant)
            .ok_or_else(conflict)?;
        let actual = file_size_and_sha256(&current.path)?;
        if actual.1 != current.sha256 || actual != file_size_and_sha256(&legacy.path)? {
            return Err(conflict());
        }
        return Ok(LegacyRecordOutcome {
            published_ref: false,
            reclaimed_bytes: discard_legacy_copy(root, quant_path, legacy)?,
        });
    }

    // Legacy migration uses the same lease-based admission seam as every new
    // install. The old zero-copy branch preflighted one path generation, then
    // hashed and renamed that pathname later; a replacement in between could
    // therefore put runtime-invalid bytes under a trusted digest. Admission
    // copies, hashes and verifies one held descriptor generation before any
    // object becomes visible. Migration is a one-time cold operation, so that
    // correctness boundary is worth the copy and removes the special writer.
    let admitted = admit_model_content_into_root(&legacy.path, root, None)?;
    let size_bytes = admitted.size_bytes();
    let digest = admitted.digest().to_string();

    let target = PullTarget {
        model_id: legacy.model_id.clone(),
        expected_catalog_family_id: None,
        display_name: legacy.display_name.clone(),
        quant: legacy.quant.clone(),
        suffix: legacy.suffix.clone(),
        pull: legacy.pull.clone(),
        filename: legacy.filename.clone(),
        url: legacy.url.clone(),
        hf_revision: legacy.hf_revision.clone(),
        sha256: digest.clone(),
        size_bytes,
        source: legacy.source.clone(),
    };
    let paths = pull_paths(home, &target)?;
    if paths.lock_path != lock_path {
        return Err(PullError::UnsafeStoragePath { path: paths.dir });
    }
    ensure_storage_dir_within_root(home, &paths)?;

    // Preserve the old bytes until the new ref is durable.
    write_installed_record(&target, &paths)?;
    // Keep the exact verified admission lease alive until the durable logical
    // reference is visible. No later path-based validation is substituted.
    let (_validated_lease, _verified_pack, _, _, _) = admitted.into_parts();
    let reclaimed_bytes = discard_legacy_copy(root, quant_path, legacy)?;
    Ok(LegacyRecordOutcome {
        published_ref: true,
        reclaimed_bytes,
    })
}

fn remove_file_reporting_size(path: &Path) -> Result<u64, PullError> {
    let size = fs::symlink_metadata(path)
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    match fs::remove_file(path) {
        Ok(()) => {
            atomic_file::sync_parent_dir_best_effort(path);
            Ok(size)
        }
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(source) => Err(PullError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// Only the pack and its record are superseded, never other user files.
fn discard_legacy_copy(
    root: &Path,
    quant_path: &Path,
    legacy: &InstalledPack,
) -> Result<u64, PullError> {
    ensure_safe_directory_under_root(root, quant_path)?;
    let mut reclaimed = remove_file_reporting_size(&legacy.path)?;
    reclaimed += remove_file_reporting_size(&quant_path.join("installed.json"))?;
    let _ = fs::remove_dir(quant_path);
    if let Some(model_dir) = quant_path.parent() {
        // Only ever removes an already-empty directory, so a sibling quant that
        // has not migrated yet is never touched.
        let _ = fs::remove_dir(model_dir);
    }
    Ok(reclaimed)
}
