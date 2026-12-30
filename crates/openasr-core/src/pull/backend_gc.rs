use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::{CatalogBackendFileRole, CatalogBackendVendor, ResolvedCatalogBackendPull};

use super::{
    BackendStoreMutationLock, INSTALLED_BACKEND_SCHEMA_VERSION, InstalledBackend, PullError,
    backend_objects::backend_content_object_dir, backend_pack_install_dir, backend_vendor_dirname,
    storage::unix_seconds_now,
};

const BACKEND_STORE_SCHEMA_VERSION: u32 = 1;

const DEFAULT_BACKEND_GC_MIN_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendStoreGcReport {
    pub schema_version: u32,
    pub retained_backend_ids: Vec<String>,
    pub removed_pack_directories: u64,
    pub removed_staging_directories: u64,
    pub removed_content_objects: u64,
    pub reclaimed_bytes: u64,
    pub deferred_paths: Vec<PathBuf>,
}

/// Conservative logical bytes that must remain reachable while `resolved` is
/// installed.  The count is owned by open-core because only the content store
/// knows which shared runtime objects back a pack.  Directory entries are
/// walked fail-closed and symlinks are rejected by `safe_tree_stats`; hard-link
/// aliases are deliberately counted at each protected path so a product shell
/// never under-budgets a filesystem that had to fall back to copies.
pub fn installed_backend_protected_bytes(
    resolved: &ResolvedCatalogBackendPull,
    home: impl AsRef<Path>,
) -> Result<u64, PullError> {
    let home = home.as_ref();
    let mut roots = BTreeSet::new();
    roots.insert(backend_pack_install_dir(home, resolved)?);
    for file in &resolved.files {
        if matches!(
            file.role,
            CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive
        ) {
            roots.insert(backend_content_object_dir(home, file));
        }
    }

    protected_backend_roots_bytes(roots)
}

pub(super) fn protected_backend_roots_bytes(
    roots: impl IntoIterator<Item = PathBuf>,
) -> Result<u64, PullError> {
    roots.into_iter().try_fold(0_u64, |total, root| {
        let bytes = safe_tree_stats(&root)
            .ok_or_else(|| PullError::RuntimeValidation {
                path: root,
                reason: "backend protected-byte tree is missing, unreadable, or contains a symlink"
                    .to_string(),
            })?
            .bytes;
        total.checked_add(bytes).ok_or(PullError::InvalidTarget {
            field: "backend protected bytes",
            reason: "logical byte count overflow".to_string(),
        })
    })
}

/// Reclaims *replaced generations* of backend packs and unreferenced shared
/// objects. Every currently installed pack remains a library member until the
/// user explicitly uninstalls it: being unselected / deactivated is not a
/// deletion. `keep_backend_ids` is extra protection (for example a future-core
/// pending candidate). Young artifacts are retained for a bounded
/// rollback/resume window; corrupt metadata never broadens a deletion target
/// and causes shared objects to be retained conservatively.
pub fn gc_backend_store(
    home: impl AsRef<Path>,
    keep_backend_ids: impl IntoIterator<Item = String>,
    min_age: Option<Duration>,
) -> Result<BackendStoreGcReport, PullError> {
    let home = home.as_ref();
    let _store_lock = BackendStoreMutationLock::acquire(home)?;
    gc_backend_store_locked(
        home,
        keep_backend_ids.into_iter().collect(),
        min_age.unwrap_or(DEFAULT_BACKEND_GC_MIN_AGE),
        unix_seconds_now(),
    )
}

/// Installed optional GPU packs currently on disk. Library membership is
/// independent of which pack `active.json` names.
pub fn list_installed_backend_packs(
    home: impl AsRef<Path>,
) -> Result<Vec<InstalledBackend>, PullError> {
    let home = home.as_ref();
    let mut deferred = Vec::new();
    let packs = discover_installed_backend_packs(home, &mut deferred)?;
    Ok(packs
        .into_iter()
        .map(|discovered| discovered.installed)
        .collect())
}

/// Explicit user delete of one vendor's library packs (CUDA or HIP). Fails if
/// that vendor is the currently activated kernel. Reclaims the vendor's pack
/// directories and then runs GC so unreferenced shared objects can go.
pub fn uninstall_backend_packs_for_vendor(
    home: impl AsRef<Path>,
    vendor: CatalogBackendVendor,
) -> Result<BackendStoreGcReport, PullError> {
    let home = home.as_ref();
    let vendor_name = backend_vendor_dirname(vendor)?.to_string();
    let _store_lock = BackendStoreMutationLock::acquire(home)?;
    let active = crate::backend_distribution::read_activated_backend(home).map_err(|error| {
        PullError::InvalidTarget {
            field: "backends/active.json",
            reason: error.to_string(),
        }
    })?;
    if selected_backends(&active).any(|pack| pack.vendor == vendor) {
        return Err(PullError::BackendPackInUse {
            vendor: vendor_name,
        });
    }
    let mut deferred = Vec::new();
    let mut report = BackendStoreGcReport {
        schema_version: BACKEND_STORE_SCHEMA_VERSION,
        retained_backend_ids: Vec::new(),
        removed_pack_directories: 0,
        removed_staging_directories: 0,
        removed_content_objects: 0,
        reclaimed_bytes: 0,
        deferred_paths: Vec::new(),
    };
    for discovered in discover_installed_backend_packs(home, &mut deferred)? {
        if discovered.installed.vendor == vendor_name
            && let Some(bytes) = remove_backend_gc_directory(&discovered.path, &mut report)
        {
            report.removed_pack_directories = report.removed_pack_directories.saturating_add(1);
            report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
        }
    }
    let leftover_keep = discover_installed_backend_packs(home, &mut Vec::new())?
        .into_iter()
        .map(|discovered| discovered.installed.backend_id)
        .collect();
    let leftover = gc_backend_store_locked(
        home,
        leftover_keep,
        DEFAULT_BACKEND_GC_MIN_AGE,
        unix_seconds_now(),
    )?;
    report.removed_staging_directories = leftover.removed_staging_directories;
    report.removed_content_objects = leftover.removed_content_objects;
    report.reclaimed_bytes = report
        .reclaimed_bytes
        .saturating_add(leftover.reclaimed_bytes);
    report.retained_backend_ids = leftover.retained_backend_ids;
    report.deferred_paths.extend(deferred);
    report.deferred_paths.extend(leftover.deferred_paths);
    report.deferred_paths.sort();
    report.deferred_paths.dedup();
    Ok(report)
}

struct DiscoveredBackendPack {
    installed: InstalledBackend,
    path: PathBuf,
}

fn discover_installed_backend_packs(
    home: &Path,
    deferred: &mut Vec<PathBuf>,
) -> Result<Vec<DiscoveredBackendPack>, PullError> {
    let backends_root = home.join("backends");
    if !backends_root.is_dir() {
        return Ok(Vec::new());
    }
    let mut packs = Vec::new();
    for vendor in ["cpu", "vulkan", "cuda", "hip"] {
        let vendor_dir = backends_root.join(vendor);
        for version_dir in safe_child_directories(&vendor_dir, deferred)? {
            for pack_dir in safe_child_directories(&version_dir, deferred)? {
                let marker_path = pack_dir.join("backend.json");
                let Some(mut installed) = fs::read_to_string(&marker_path)
                    .ok()
                    .and_then(|text| serde_json::from_str::<InstalledBackend>(&text).ok())
                    .filter(|installed| {
                        installed.schema_version == INSTALLED_BACKEND_SCHEMA_VERSION
                            && installed.vendor == vendor
                            && installed.version
                                == version_dir
                                    .file_name()
                                    .and_then(|name| name.to_str())
                                    .unwrap_or_default()
                            && installed.artifact_fingerprint
                                == pack_dir
                                    .file_name()
                                    .and_then(|name| name.to_str())
                                    .unwrap_or_default()
                    })
                else {
                    continue;
                };
                installed.dir = pack_dir.clone();
                packs.push(DiscoveredBackendPack {
                    installed,
                    path: pack_dir,
                });
            }
        }
    }
    Ok(packs)
}

fn newest_generation_fingerprints(
    packs: &[DiscoveredBackendPack],
) -> BTreeMap<String, (u64, BTreeSet<String>)> {
    let mut newest = BTreeMap::new();
    for pack in packs {
        let stamp = pack.installed.installed_at_unix_seconds;
        let fingerprint = pack.installed.artifact_fingerprint.clone();
        newest
            .entry(pack.installed.backend_id.clone())
            .and_modify(
                |(installed_at, fingerprints): &mut (u64, BTreeSet<String>)| {
                    if stamp > *installed_at {
                        *installed_at = stamp;
                        fingerprints.clear();
                        fingerprints.insert(fingerprint.clone());
                    } else if stamp == *installed_at {
                        fingerprints.insert(fingerprint.clone());
                    }
                },
            )
            .or_insert_with(|| (stamp, BTreeSet::from([fingerprint])));
    }
    newest
}

fn selected_backends(
    active: &Option<crate::backend_distribution::ActivatedBackendPack>,
) -> impl Iterator<Item = &crate::backend_distribution::ActivatedBackendPack> {
    active
        .iter()
        .flat_map(|pack| std::iter::once(pack).chain(pack.vulkan_fallback.as_deref()))
}

fn gc_backend_store_locked(
    home: &Path,
    mut keep_backend_ids: BTreeSet<String>,
    min_age: Duration,
    now: u64,
) -> Result<BackendStoreGcReport, PullError> {
    let backends_root = home.join("backends");
    fs::create_dir_all(&backends_root).map_err(|source| PullError::Io {
        path: backends_root.clone(),
        source,
    })?;
    let active = crate::backend_distribution::read_activated_backend(home).map_err(|error| {
        PullError::InvalidTarget {
            field: "backends/active.json",
            reason: error.to_string(),
        }
    })?;
    for active in selected_backends(&active) {
        keep_backend_ids.insert(active.backend_id.clone());
    }
    let cutoff = now.saturating_sub(min_age.as_secs());
    let discovered = discover_installed_backend_packs(home, &mut Vec::new())?;
    let newest = newest_generation_fingerprints(&discovered);
    let mut retained_ids = keep_backend_ids.clone();
    for backend_id in newest.keys() {
        retained_ids.insert(backend_id.clone());
    }
    let mut report = BackendStoreGcReport {
        schema_version: BACKEND_STORE_SCHEMA_VERSION,
        retained_backend_ids: retained_ids.into_iter().collect(),
        removed_pack_directories: 0,
        removed_staging_directories: 0,
        removed_content_objects: 0,
        reclaimed_bytes: 0,
        deferred_paths: Vec::new(),
    };
    let mut referenced_objects = BTreeSet::new();
    let mut retain_all_objects = false;

    for vendor in ["cpu", "vulkan", "cuda", "hip"] {
        let vendor_dir = backends_root.join(vendor);
        for version_dir in safe_child_directories(&vendor_dir, &mut report.deferred_paths)? {
            for pack_dir in safe_child_directories(&version_dir, &mut report.deferred_paths)? {
                let marker_path = pack_dir.join("backend.json");
                let marker = match fs::read_to_string(&marker_path) {
                    Ok(text) => text,
                    Err(_) => {
                        report.deferred_paths.push(pack_dir);
                        retain_all_objects = true;
                        continue;
                    }
                };
                let installed = serde_json::from_str::<InstalledBackend>(&marker)
                    .ok()
                    .filter(|installed| {
                        installed.schema_version == INSTALLED_BACKEND_SCHEMA_VERSION
                            && installed.vendor == vendor
                            && installed.version
                                == version_dir
                                    .file_name()
                                    .and_then(|name| name.to_str())
                                    .unwrap_or_default()
                            && installed.artifact_fingerprint
                                == pack_dir
                                    .file_name()
                                    .and_then(|name| name.to_str())
                                    .unwrap_or_default()
                    });
                let active_match = installed.as_ref().is_some_and(|installed| {
                    selected_backends(&active).any(|active| {
                        active.backend_id == installed.backend_id
                            && active.artifact_fingerprint == installed.artifact_fingerprint
                    })
                });
                let caller_kept = installed
                    .as_ref()
                    .is_some_and(|installed| keep_backend_ids.contains(&installed.backend_id));
                let library_current = installed.as_ref().is_some_and(|installed| {
                    newest
                        .get(&installed.backend_id)
                        .is_some_and(|(_, fingerprints)| {
                            fingerprints.contains(&installed.artifact_fingerprint)
                        })
                });
                let modified = safe_tree_stats(&pack_dir)
                    .map(|stats| stats.newest_modified_unix_seconds)
                    .unwrap_or(now);
                let young = installed
                    .as_ref()
                    .map(|installed| installed.installed_at_unix_seconds.max(modified))
                    .unwrap_or(modified)
                    > cutoff;
                if active_match || caller_kept || young || library_current {
                    if let Some(installed) = installed {
                        for file in installed.files {
                            if matches!(
                                file.role,
                                CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive
                            ) {
                                referenced_objects.insert(file.sha256.to_ascii_lowercase());
                            }
                        }
                    } else {
                        // A young/caller-visible but malformed pack is not
                        // loadable, yet deleting a potentially shared object
                        // based on metadata we cannot prove would be unsafe.
                        retain_all_objects = true;
                    }
                    continue;
                }
                if let Some(bytes) = remove_backend_gc_directory(&pack_dir, &mut report) {
                    report.removed_pack_directories =
                        report.removed_pack_directories.saturating_add(1);
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
                }
            }
            remove_empty_directory(&version_dir);
        }
        remove_empty_directory(&vendor_dir);
    }

    let staging_root = backends_root.join(".staging");
    for candidate in safe_gc_leaf_directories(&staging_root, &mut report.deferred_paths)? {
        let modified = safe_tree_stats(&candidate)
            .map(|stats| stats.newest_modified_unix_seconds)
            .unwrap_or(now);
        if modified <= cutoff
            && let Some(bytes) = remove_backend_gc_directory(&candidate, &mut report)
        {
            report.removed_staging_directories =
                report.removed_staging_directories.saturating_add(1);
            report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
        }
    }
    prune_empty_directories(&staging_root);

    if !retain_all_objects {
        let objects_root = backends_root.join("_objects");
        let object_staging_root = objects_root.join(".staging");
        for candidate in safe_gc_leaf_directories(&object_staging_root, &mut report.deferred_paths)?
        {
            let modified = safe_tree_stats(&candidate)
                .map(|stats| stats.newest_modified_unix_seconds)
                .unwrap_or(now);
            if modified <= cutoff
                && let Some(bytes) = remove_backend_gc_directory(&candidate, &mut report)
            {
                report.removed_staging_directories =
                    report.removed_staging_directories.saturating_add(1);
                report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
            }
        }
        prune_empty_directories(&object_staging_root);
        for object_dir in safe_child_directories(&objects_root, &mut report.deferred_paths)? {
            let Some(name) = object_dir.file_name().and_then(|name| name.to_str()) else {
                report.deferred_paths.push(object_dir);
                continue;
            };
            if name == ".staging" || referenced_objects.contains(&name.to_ascii_lowercase()) {
                continue;
            }
            let modified = safe_tree_stats(&object_dir)
                .map(|stats| stats.newest_modified_unix_seconds)
                .unwrap_or(now);
            if modified <= cutoff
                && let Some(bytes) = remove_backend_gc_directory(&object_dir, &mut report)
            {
                report.removed_content_objects = report.removed_content_objects.saturating_add(1);
                report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
            }
        }
    }

    report.deferred_paths.sort();
    report.deferred_paths.dedup();
    Ok(report)
}

#[derive(Clone, Copy)]
struct BackendTreeStats {
    bytes: u64,
    newest_modified_unix_seconds: u64,
}

fn safe_tree_stats(root: &Path) -> Option<BackendTreeStats> {
    let mut pending = vec![root.to_path_buf()];
    let mut bytes = 0_u64;
    let mut newest = 0_u64;
    while let Some(path) = pending.pop() {
        let metadata = fs::symlink_metadata(&path).ok()?;
        if metadata.file_type().is_symlink() {
            return None;
        }
        newest = newest.max(
            metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map(|duration| duration.as_secs())
                .unwrap_or(0),
        );
        if metadata.is_file() {
            bytes = bytes.checked_add(metadata.len())?;
        } else if metadata.is_dir() {
            for entry in fs::read_dir(&path).ok()? {
                pending.push(entry.ok()?.path());
            }
        } else {
            return None;
        }
    }
    Some(BackendTreeStats {
        bytes,
        newest_modified_unix_seconds: newest,
    })
}

fn safe_child_directories(
    root: &Path,
    deferred: &mut Vec<PathBuf>,
) -> Result<Vec<PathBuf>, PullError> {
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(PullError::Io {
                path: root.to_path_buf(),
                source,
            });
        }
    };
    let mut directories = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| PullError::Io {
            path: root.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|source| PullError::Io {
            path: path.clone(),
            source,
        })?;
        if metadata.is_dir() && !metadata.file_type().is_symlink() {
            directories.push(path);
        } else {
            deferred.push(path);
        }
    }
    directories.sort();
    Ok(directories)
}

fn safe_gc_leaf_directories(
    root: &Path,
    deferred: &mut Vec<PathBuf>,
) -> Result<Vec<PathBuf>, PullError> {
    let mut leaves = Vec::new();
    let mut pending = safe_child_directories(root, deferred)?;
    while let Some(path) = pending.pop() {
        let mut children = Vec::new();
        let entries = fs::read_dir(&path).map_err(|source| PullError::Io {
            path: path.clone(),
            source,
        })?;
        for entry in entries {
            let entry = entry.map_err(|source| PullError::Io {
                path: path.clone(),
                source,
            })?;
            let child = entry.path();
            let metadata = fs::symlink_metadata(&child).map_err(|source| PullError::Io {
                path: child.clone(),
                source,
            })?;
            if metadata.file_type().is_symlink() || (!metadata.is_dir() && !metadata.is_file()) {
                deferred.push(child);
            } else if metadata.is_dir() {
                children.push(child);
            }
        }
        if children.is_empty() {
            leaves.push(path);
        } else {
            pending.extend(children);
        }
    }
    leaves.sort();
    Ok(leaves)
}

fn remove_backend_gc_directory(path: &Path, report: &mut BackendStoreGcReport) -> Option<u64> {
    let Some(stats) = safe_tree_stats(path) else {
        report.deferred_paths.push(path.to_path_buf());
        return None;
    };
    match fs::remove_dir_all(path) {
        Ok(()) => Some(stats.bytes),
        Err(_) => {
            report.deferred_paths.push(path.to_path_buf());
            None
        }
    }
}

fn remove_empty_directory(path: &Path) {
    let _ = fs::remove_dir(path);
}

fn prune_empty_directories(root: &Path) {
    let mut directories = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(path) = pending.pop() {
        directories.push(path.clone());
        if let Ok(entries) = fs::read_dir(&path) {
            pending.extend(entries.flatten().filter_map(|entry| {
                let path = entry.path();
                fs::symlink_metadata(&path)
                    .ok()
                    .filter(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
                    .map(|_| path)
            }));
        }
    }
    directories.sort_by_key(|path| std::cmp::Reverse(path.components().count()));
    for directory in directories {
        remove_empty_directory(&directory);
    }
}
