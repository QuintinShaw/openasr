use std::{
    fs, io,
    path::{Path, PathBuf},
};

#[cfg(windows)]
use std::os::windows::fs::MetadataExt as _;
#[cfg(windows)]
use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;

use serde::{Deserialize, Serialize};

use crate::{
    CatalogPullRequest, ModelCatalog, atomic_file, canonical_quant_tag,
    catalog_series::family_aliases_match, content_store, parse_model_ref, resolve_catalog_pull,
    safety::validate_safe_relative_path,
};

use super::{
    InstalledPack, PullError, PullLock,
    model_install::evict_resident_runtime_caches_for_content_id,
    reject_symlink,
    storage::{ensure_safe_directory_under_root, models_root, unix_seconds_now},
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefaultPackPointer {
    pub model_id: String,
    pub quant: String,
    pub suffix: String,
    pub pull: String,
    pub path: PathBuf,
    pub sha256: String,
    pub size_bytes: u64,
    pub updated_at_unix_seconds: u64,
}

impl DefaultPackPointer {
    pub fn from_pack(pack: &InstalledPack) -> Self {
        Self {
            model_id: pack.model_id.clone(),
            quant: pack.quant.clone(),
            suffix: pack.suffix.clone(),
            pull: pack.pull.clone(),
            path: pack.path.clone(),
            sha256: pack.sha256.clone(),
            size_bytes: pack.size_bytes,
            updated_at_unix_seconds: unix_seconds_now(),
        }
    }
}

pub fn list_installed_packs(home: impl AsRef<Path>) -> Result<Vec<InstalledPack>, PullError> {
    // `InstalledModelStore` reads exactly one layout and never writes. Converting
    // a legacy store is the separate, explicit `migrate_legacy_model_store`
    // operation, which startup runs once -- a read path must not move gigabytes
    // as a side effect, and an I/O failure there must not be able to empty a
    // listing that would otherwise have succeeded.
    crate::InstalledModelStore::read(home.as_ref()).map(crate::InstalledModelStore::into_packs)
}

pub fn default_pack_pointer_path(home: impl AsRef<Path>) -> PathBuf {
    home.as_ref().join("default.json")
}

fn content_addressed_ref_path(home: &Path, pack: &InstalledPack) -> Option<PathBuf> {
    let root = models_root(home);
    let object_path = root
        .join("objects")
        .join("sha256")
        .join(&pack.sha256)
        .join("content");
    if pack.path != object_path {
        return None;
    }
    let ref_path = root
        .join("refs")
        .join(&pack.model_id)
        .join(format!("{}.json", pack.quant));
    ref_path.is_file().then_some(ref_path)
}

pub fn read_default_pack_pointer(
    home: impl AsRef<Path>,
) -> Result<Option<DefaultPackPointer>, PullError> {
    let path = default_pack_pointer_path(home);
    match fs::read_to_string(&path) {
        Ok(contents) => serde_json::from_str(&contents)
            .map(Some)
            .map_err(|source| PullError::ParseMeta { path, source }),
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(PullError::Io { path, source }),
    }
}

pub fn persist_default_pack_pointer(
    home: impl AsRef<Path>,
    pack: &InstalledPack,
) -> Result<(), PullError> {
    let home = home.as_ref();
    fs::create_dir_all(home).map_err(|source| PullError::CreateDir {
        path: home.to_path_buf(),
        source,
    })?;
    let path = default_pack_pointer_path(home);
    let pointer = DefaultPackPointer::from_pack(pack);
    let contents =
        serde_json::to_string_pretty(&pointer).map_err(|source| PullError::SerializeMeta {
            path: path.clone(),
            source,
        })?;
    atomic_file::write_file_atomically(&path, format!("{contents}\n").as_bytes())
        .map_err(|source| PullError::Io { path, source })
}

pub fn remove_model_pack(
    home: impl AsRef<Path>,
    reference: &str,
) -> Result<Option<InstalledPack>, PullError> {
    remove_model_pack_with_execution_services(home, reference, None)
}

/// Removes a pack and reclaims its resident runtime from the explicitly
/// supplied execution-service root.
pub fn remove_model_pack_with_execution_services(
    home: impl AsRef<Path>,
    reference: &str,
    execution_services: Option<&crate::NativeExecutionServices>,
) -> Result<Option<InstalledPack>, PullError> {
    let home = home.as_ref();
    let Some(pack) = find_installed_pack(home, reference)? else {
        return Ok(None);
    };
    let _lock = lock_installed_pack(home, &pack)?;
    remove_locked(home, pack, execution_services, || Ok(()))
}

/// Use the installer's per-quant lock. A ref resolved before acquisition
/// may already have been replaced by another process.
pub(crate) fn lock_installed_pack(
    home: &Path,
    pack: &InstalledPack,
) -> Result<PullLock, PullError> {
    for value in [&pack.model_id, &pack.quant] {
        validate_safe_relative_path("installed identity", value).map_err(|reason| {
            PullError::InvalidTarget {
                field: "installed identity",
                reason,
            }
        })?;
        if Path::new(value).file_name() != Some(value.as_ref()) {
            return Err(PullError::UnsafeStoragePath {
                path: PathBuf::from(value),
            });
        }
    }
    let root = models_root(home);
    let dir = root.join("staging");
    ensure_safe_directory_under_root(&root, &dir)?;
    let lock = PullLock::acquire(&dir.join(format!("{}-{}.lock", pack.model_id, pack.quant)))?;
    if !list_installed_packs_without_gc(home)?
        .iter()
        .any(|current| {
            current.model_id == pack.model_id
                && current.quant == pack.quant
                && current.sha256 == pack.sha256
                && current.size_bytes == pack.size_bytes
                && current.path == pack.path
        })
    {
        return Err(PullError::InvalidTarget {
            field: "installed identity",
            reason: "the installed pack changed during selection or removal".into(),
        });
    }
    Ok(lock)
}

/// A conflicting legacy pack survives migration. Retire its discovery record
/// before unlinking the ref, or a later startup could undo the uninstall.
/// The variant lock also excludes concurrent migration during rollback.
fn retire_legacy_record(
    root: &Path,
    pack: &InstalledPack,
) -> Result<Option<(PathBuf, PathBuf)>, PullError> {
    let model = root.join(&pack.model_id);
    let quant = model.join(&pack.quant);
    let record = quant.join("installed.json");
    // Ignore entries the startup scan cannot adopt, without following links.
    // An I/O failure, unlike malformed JSON, cannot rule out a live record.
    for path in [&model, &quant, &record] {
        let meta = match fs::symlink_metadata(path) {
            Ok(meta) => meta,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(source) => {
                return Err(PullError::Io {
                    path: path.clone(),
                    source,
                });
            }
        };
        #[cfg(windows)]
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Ok(None);
        }
        let expected_kind = if path == &record {
            meta.is_file()
        } else {
            meta.is_dir()
        };
        if !expected_kind {
            return Ok(None);
        }
    }
    let io = |source| PullError::Io {
        path: record.clone(),
        source,
    };
    let Ok(legacy) = serde_json::from_slice::<InstalledPack>(&fs::read(&record).map_err(io)?)
    else {
        return Ok(None);
    };
    if legacy.model_id != pack.model_id
        || legacy.quant != pack.quant
        || legacy.path != quant.join(&legacy.filename)
    {
        return Ok(None);
    }
    // Use a fresh directory so even repeated installs cannot overwrite a
    // previous backup. Never let a TempDir destructor delete the record.
    let backup = tempfile::Builder::new()
        .prefix(".uninstalled-")
        .tempdir_in(&quant)
        .map_err(io)?
        .keep()
        .join("installed.json");
    fs::rename(&record, &backup).map_err(io)?;
    atomic_file::sync_parent_dir_best_effort(&backup);
    atomic_file::sync_parent_dir_best_effort(&record);
    Ok(Some((record, backup)))
}

pub(crate) fn remove_locked<E: From<PullError>>(
    home: &Path,
    pack: InstalledPack,
    execution_services: Option<&crate::NativeExecutionServices>,
    commit_selection: impl FnOnce() -> Result<(), E>,
) -> Result<Option<InstalledPack>, E> {
    // InstalledModelStore reads only refs. Losing a ref is never permission
    // to recursively remove the directory of a shared object.
    let ref_path =
        content_addressed_ref_path(home, &pack).ok_or_else(|| PullError::UnsafeStoragePath {
            path: pack.path.clone(),
        })?;
    let root = models_root(home);
    let ref_parent = ref_path.parent().expect("ref has parent");
    ensure_safe_directory_under_root(&root, ref_parent)?;
    reject_symlink(&ref_path)?;
    let io_error = |source| PullError::Io {
        path: ref_path.clone(),
        source,
    };
    let original = fs::read(&ref_path).map_err(io_error)?;
    let retired = retire_legacy_record(&root, &pack)?;
    let remove = || -> Result<(), E> {
        fs::remove_file(&ref_path).map_err(io_error)?;
        // Keep the object until the authoritative default has committed.
        if let Err(error) = commit_selection() {
            atomic_file::write_file_atomically(&ref_path, &original).map_err(io_error)?;
            return Err(error);
        }
        Ok(())
    };
    if let Err(error) = remove() {
        if let Some((record, backup)) = retired {
            fs::rename(&backup, &record).map_err(|source| PullError::Io {
                path: backup.clone(),
                source,
            })?;
            atomic_file::sync_parent_dir_best_effort(&record);
            if let Some(dir) = backup.parent() {
                let _ = fs::remove_dir(dir);
            }
        }
        return Err(error);
    }
    atomic_file::sync_parent_dir_best_effort(&ref_path);
    let _ = fs::remove_dir(ref_parent);
    // Installs still create the legacy `<models>/<model>/<quant>/` skeleton;
    // prune it here while it is empty so uninstall leaves nothing behind.
    let legacy_model = root.join(&pack.model_id);
    let legacy_quant = legacy_model.join(&pack.quant);
    if reject_symlink(&legacy_model).is_ok() && reject_symlink(&legacy_quant).is_ok() {
        let _ = fs::remove_dir(&legacy_quant);
        let _ = fs::remove_dir(&legacy_model);
    }
    // The logical removal has committed. A busy or uncertain object must
    // remain for model-store GC without suppressing live runtime eviction.
    if collect_after_uninstall(home, &root, &pack).is_err() {
        eprintln!("openasr: model removed; deferred object cleanup to model-store GC");
    }
    evict_resident_runtime_caches_for_content_id(
        execution_services,
        &crate::models::runtime_cache_coordinator::content_id_from_sha256_hex(&pack.sha256),
    );
    Ok(Some(pack))
}

// The per-quant locks cannot serialize two different refs for one digest.
// Share a short commit lock with writers, never held during a download.
pub(super) fn object_commit_lock(staging: &Path, digest: &str) -> Result<PullLock, PullError> {
    PullLock::acquire(&staging.join(format!("ref.{digest}.lock")))
}

fn collect_after_uninstall(
    home: &Path,
    root: &Path,
    pack: &InstalledPack,
) -> Result<(), PullError> {
    let staging = root.join("staging");
    reject_symlink(&staging)?;
    let commit = object_commit_lock(&staging, &pack.sha256)?;
    let own = staging.join(format!("{}-{}.lock", pack.model_id, pack.quant));
    let io = |source| PullError::Io {
        path: staging.clone(),
        source,
    };
    for entry in fs::read_dir(&staging).map_err(io)? {
        let path = entry.map_err(io)?.path();
        if path.extension().is_some_and(|ext| ext == "lock") && path != own && path != commit.path {
            return Ok(());
        }
    }
    let store = crate::InstalledModelStore::read(home)?;
    if !store.diagnostics().is_empty() {
        return Ok(());
    }
    let shared = store
        .packs()
        .iter()
        .any(|candidate| candidate.sha256 == pack.sha256);
    content_store::remove_object_if_unreferenced(root, &pack.sha256, shared)?;
    Ok(())
}

/// Packs still visible on disk, read without the legacy migration that
/// `list_installed_packs` performs. Object collection must never re-admit bytes
/// as a side effect of counting the refs that survive a removal.
pub(super) fn list_installed_packs_without_gc(
    home: &Path,
) -> Result<Vec<InstalledPack>, PullError> {
    crate::InstalledModelStore::read(home).map(crate::InstalledModelStore::into_packs)
}

/// Open an installed pack for use.
///
/// This is the hot path -- every model load and every desktop model switch comes
/// through here -- so it does not re-hash the object. The digest was established
/// when the pack was admitted and the object has been read-only since; see
/// `content_store`'s integrity chain. Use `verify_model_store` to re-check
/// digests on demand.
pub fn open_installed_content_lease(
    home: impl AsRef<Path>,
    reference: &str,
) -> Result<Option<crate::ContentLease>, PullError> {
    let home = home.as_ref();
    let Some(pack) = find_installed_pack(home, reference)? else {
        return Ok(None);
    };
    Ok(Some(content_store::open_declared_lease(
        &models_root(home),
        &pack.sha256,
        pack.size_bytes,
    )?))
}

pub fn resolve_installed_pack_path(
    home: impl AsRef<Path>,
    reference: &str,
) -> Result<Option<PathBuf>, PullError> {
    Ok(find_installed_pack(home.as_ref(), reference)?.map(|pack| pack.path))
}

pub fn resolve_installed_pack_reference(
    packs: &[InstalledPack],
    reference: &str,
) -> Result<Option<InstalledPack>, PullError> {
    let reference = reference.trim();
    if reference.is_empty() {
        return Ok(None);
    }
    let reference_ref = parse_model_ref(reference).map_err(|error| PullError::InvalidTarget {
        field: "reference",
        reason: error.to_string(),
    })?;
    let quant = reference_ref.tag.as_deref().map(canonical_quant_tag);
    let matches = packs
        .iter()
        .filter(|pack| {
            pack.pull == reference
                || (family_aliases_match(&pack.model_id, &reference_ref.family)
                    && quant.is_none_or(|quant| {
                        canonical_quant_tag(&pack.quant) == quant
                            || canonical_quant_tag(&pack.suffix) == quant
                    }))
        })
        .cloned()
        .collect::<Vec<_>>();
    if matches.len() > 1 {
        return Err(PullError::InvalidTarget {
            field: "reference",
            reason: format!("'{reference}' matches multiple installed quants; use <id>:<quant>"),
        });
    }
    Ok(matches.into_iter().next())
}

pub fn resolve_installed_pack_reference_with_catalog(
    packs: &[InstalledPack],
    catalog: &ModelCatalog,
    reference: &str,
) -> Result<Option<InstalledPack>, PullError> {
    if let Some(pack) = resolve_installed_pack_reference(packs, reference)? {
        return Ok(Some(pack));
    }
    let Ok(resolved) = resolve_catalog_pull(
        catalog,
        &CatalogPullRequest {
            reference: reference.trim().to_string(),
            quant: None,
            size: None,
        },
    ) else {
        return Ok(None);
    };
    resolve_installed_pack_reference(packs, &resolved.pull)
}

pub(super) fn find_installed_pack(
    home: &Path,
    reference: &str,
) -> Result<Option<InstalledPack>, PullError> {
    let packs = list_installed_packs(home)?;
    resolve_installed_pack_reference(&packs, reference)
}
