use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    CatalogBackendFile, CatalogBackendFileRole, CatalogBackendVendor, ResolvedCatalogBackendPull,
    safety::validate_safe_relative_path,
};

use super::{
    PullError,
    backend_download::{backend_file_format, check_backend_head, hashed_backend_image},
    backend_objects::backend_content_object_dir,
    file_size_and_sha256, preflight_backend_file,
};

pub const INSTALLED_BACKEND_SCHEMA_VERSION: u32 = 3;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledBackendMaterializedFile {
    pub relative_path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledBackendFile {
    pub filename: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub role: CatalogBackendFileRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract_subdir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extracted_tree_sha256: Option<String>,
    pub materialized_files: Vec<InstalledBackendMaterializedFile>,
}

/// Tamper-evident record of an installed backend plugin pack. The record is
/// useful only together with the signed catalog entry it mirrors: load-time
/// verification compares the full identity and rehashes every declared file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledBackend {
    pub schema_version: u32,
    pub backend_id: String,
    pub vendor: String,
    pub version: String,
    pub host_abi: crate::backend_distribution::BackendHostAbi,
    pub artifact_fingerprint: String,
    #[serde(skip, default)]
    pub dir: PathBuf,
    pub plugin_filename: String,
    pub files: Vec<InstalledBackendFile>,
    pub installed_at_unix_seconds: u64,
}

/// Fail-closed, not a panic: `filter_forward_compatible_catalog` already drops
/// a backend pack whose `vendor` this build does not recognize before it can
/// reach pull resolution, but this is trust-boundary code parsing signed-yet-
/// external data, so an `Unknown` reaching here (a filtering bug, or a caller
/// that built a `ResolvedCatalogBackendPull` some other way) must return a
/// typed error rather than panic or silently guess a directory.
pub(crate) fn backend_vendor_dirname(
    vendor: CatalogBackendVendor,
) -> Result<&'static str, PullError> {
    Ok(match vendor {
        CatalogBackendVendor::Cpu => "cpu",
        CatalogBackendVendor::Vulkan => "vulkan",
        CatalogBackendVendor::Hip => "hip",
        CatalogBackendVendor::Cuda => "cuda",
        CatalogBackendVendor::Unknown => {
            return Err(PullError::InvalidTarget {
                field: "backend.vendor",
                reason: "backend pack vendor is not recognized by this build".to_string(),
            });
        }
    })
}

pub fn backend_artifact_fingerprint(resolved: &ResolvedCatalogBackendPull) -> String {
    let mut hasher = Sha256::new();
    for value in [
        resolved.backend_id.as_str(),
        backend_vendor_name(resolved.vendor),
        resolved.version.as_str(),
        resolved.host_abi.fingerprint.as_str(),
        resolved.min_driver_api.as_deref().unwrap_or(""),
    ] {
        hasher.update((value.len() as u64).to_le_bytes());
        hasher.update(value.as_bytes());
    }
    for target in &resolved.targets {
        hasher.update((target.len() as u64).to_le_bytes());
        hasher.update(target.as_bytes());
    }
    for file in &resolved.files {
        for value in [
            file.filename.as_str(),
            file.sha256.as_str(),
            file.extract_subdir.as_deref().unwrap_or(""),
            file.extracted_tree_sha256.as_deref().unwrap_or(""),
        ] {
            hasher.update((value.len() as u64).to_le_bytes());
            hasher.update(value.as_bytes());
        }
        hasher.update(file.size_bytes.to_le_bytes());
        hasher.update([backend_file_role_tag(file.role)]);
    }
    hex::encode(hasher.finalize())
}

pub(crate) fn backend_pack_install_dir(
    home: &Path,
    resolved: &ResolvedCatalogBackendPull,
) -> Result<PathBuf, PullError> {
    validate_backend_pack_version(&resolved.version)?;
    let vendor = backend_vendor_dirname(resolved.vendor)?;
    Ok(home
        .join("backends")
        .join(vendor)
        .join(&resolved.version)
        .join(backend_artifact_fingerprint(resolved)))
}

pub(super) fn validate_backend_pack_version(version: &str) -> Result<(), PullError> {
    if version.is_empty()
        || version
            .split(['/', '\\'])
            .any(|component| component.is_empty() || component == "..")
        || version.contains(':')
    {
        return Err(PullError::InvalidTarget {
            field: "backend.version",
            reason: format!("'{version}' is not a safe path segment"),
        });
    }
    Ok(())
}

fn backend_vendor_name(vendor: CatalogBackendVendor) -> &'static str {
    match vendor {
        CatalogBackendVendor::Cpu => "cpu",
        CatalogBackendVendor::Vulkan => "vulkan",
        CatalogBackendVendor::Hip => "hip",
        CatalogBackendVendor::Cuda => "cuda",
        CatalogBackendVendor::Unknown => "unknown",
    }
}

fn backend_file_role_tag(role: CatalogBackendFileRole) -> u8 {
    match role {
        CatalogBackendFileRole::Runtime => 0,
        CatalogBackendFileRole::Plugin => 1,
        CatalogBackendFileRole::Archive => 2,
        CatalogBackendFileRole::Unknown => u8::MAX,
    }
}

pub(super) fn installed_backend_file(
    file: &CatalogBackendFile,
    materialized_files: Vec<InstalledBackendMaterializedFile>,
) -> InstalledBackendFile {
    InstalledBackendFile {
        filename: file.filename.clone(),
        sha256: file.sha256.to_ascii_lowercase(),
        size_bytes: file.size_bytes,
        role: file.role,
        extract_subdir: file.extract_subdir.clone(),
        extracted_tree_sha256: file.extracted_tree_sha256.clone(),
        materialized_files,
    }
}

fn installed_backend_file_identity_matches(
    installed: &InstalledBackendFile,
    expected: &CatalogBackendFile,
) -> bool {
    installed.filename == expected.filename
        && installed.sha256.eq_ignore_ascii_case(&expected.sha256)
        && installed.size_bytes == expected.size_bytes
        && installed.role == expected.role
        && installed.extract_subdir == expected.extract_subdir
        && installed.extracted_tree_sha256 == expected.extracted_tree_sha256
}

pub(super) fn materialized_tree_sha256(files: &[InstalledBackendMaterializedFile]) -> String {
    let mut sorted = files.to_vec();
    sorted.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    let mut hasher = Sha256::new();
    hasher.update(b"openasr-backend-tree-v1\0");
    for file in sorted {
        hasher.update((file.relative_path.len() as u64).to_le_bytes());
        hasher.update(file.relative_path.as_bytes());
        hasher.update(file.size_bytes.to_le_bytes());
        hasher.update(file.sha256.as_bytes());
    }
    hex::encode(hasher.finalize())
}

pub(crate) fn installed_backend_relative_path(
    root: &Path,
    path: &Path,
) -> Result<String, PullError> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| PullError::BackendFilePreflight {
            path: path.to_path_buf(),
            reason: "payload path escaped its content object".to_string(),
        })?;
    let relative_path = relative
        .components()
        .map(|component| component.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| PullError::BackendFilePreflight {
            path: path.to_path_buf(),
            reason: "payload path is not UTF-8".to_string(),
        })?
        .join("/");
    validate_safe_relative_path("backend payload path", &relative_path).map_err(|reason| {
        PullError::BackendFilePreflight {
            path: path.to_path_buf(),
            reason,
        }
    })?;
    Ok(relative_path)
}

fn walk_installed_backend_files(
    root: &Path,
    mut on_file: impl FnMut(&Path, &str) -> Result<(), PullError>,
) -> Result<(), PullError> {
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let entries = fs::read_dir(&dir).map_err(|source| PullError::Io {
            path: dir.clone(),
            source,
        })?;
        for entry in entries {
            let entry = entry.map_err(|source| PullError::Io {
                path: dir.clone(),
                source,
            })?;
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path).map_err(|source| PullError::Io {
                path: path.clone(),
                source,
            })?;
            if metadata.file_type().is_symlink() {
                return Err(PullError::BackendFilePreflight {
                    path,
                    reason: "content-addressed backend payload may not contain symlinks"
                        .to_string(),
                });
            }
            if metadata.is_dir() {
                pending.push(path);
                continue;
            }
            if !metadata.is_file() {
                return Err(PullError::BackendFilePreflight {
                    path,
                    reason: "content-addressed backend payload contains a non-file entry"
                        .to_string(),
                });
            }
            let relative_path = installed_backend_relative_path(root, &path)?;
            on_file(&path, &relative_path)?;
        }
    }
    Ok(())
}

pub(super) fn collect_materialized_files(
    root: &Path,
) -> Result<Vec<InstalledBackendMaterializedFile>, PullError> {
    let mut files = Vec::new();
    walk_installed_backend_files(root, |path, relative_path| {
        let (size_bytes, sha256) = file_size_and_sha256(path)?;
        files.push(InstalledBackendMaterializedFile {
            relative_path: relative_path.to_string(),
            sha256,
            size_bytes,
        });
        Ok(())
    })?;
    files.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    Ok(files)
}

fn is_backend_load_image_relative_path(relative_path: &str) -> bool {
    Path::new(relative_path)
        .extension()
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("dll")
                || extension.eq_ignore_ascii_case("so")
                || extension.eq_ignore_ascii_case("dylib")
        })
}

/// How thoroughly an installed backend pack is checked before use.
///
/// `Full` is the fail-closed install/repair gate: every materialized file is
/// size/hash verified and the install tree is a closed set.
///
/// `LoadImages` is the activation hot path. HIP vendor trees contain thousands
/// of Tensile/hsaco objects that DllMain never maps; hashing them twice at
/// process start dominated `ggml_backend` on hosts without SHA-NI. Activation
/// still authenticates `backend.json`, still checks the signed archive tree
/// digest from recorded materialized hashes, still hashes the plugin and every
/// native library image, and still rejects extra sibling libraries the loader
/// would map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstalledBackendVerifyScope {
    Full,
    LoadImages,
}

fn should_hash_installed_backend_file(
    relative_path: &str,
    plugin_filename: &str,
    scope: InstalledBackendVerifyScope,
) -> bool {
    match scope {
        InstalledBackendVerifyScope::Full => true,
        InstalledBackendVerifyScope::LoadImages => {
            relative_path == plugin_filename || is_backend_load_image_relative_path(relative_path)
        }
    }
}

/// Only for a display hint. No path from a local marker is used.
pub(crate) fn backend_install_hint_present(home: &Path, pack: &ResolvedCatalogBackendPull) -> bool {
    let Ok(dir) = backend_pack_install_dir(home, pack) else {
        return false;
    };
    dir.join("backend.json").is_file()
        && pack.files.iter().all(|file| {
            let path = match file.role {
                CatalogBackendFileRole::Plugin => dir.join(&file.filename),
                CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive => {
                    let object = backend_content_object_dir(home, file);
                    if !object.join("object.json").is_file() || !object.join("payload").is_dir() {
                        return false;
                    }
                    object.join("source").join(&file.filename)
                }
                CatalogBackendFileRole::Unknown => return false,
            };
            fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && m.len() == file.size_bytes)
        })
}

/// Verify an installed backend against the exact signed-catalog resolution.
/// Marker paths are never trusted: `dir` is supplied by the caller and every
/// declared artifact is size/hash/preflight checked before native code loads.
///
/// This is the install/repair gate ([`InstalledBackendVerifyScope::Full`]).
/// Runtime plugin activation must use
/// [`read_and_verify_installed_backend_for_activation`] so Tensile/hsaco
/// payloads are not re-hashed on the load path.
pub fn verify_installed_backend(
    dir: &Path,
    installed: &InstalledBackend,
    resolved: &ResolvedCatalogBackendPull,
) -> Result<(), PullError> {
    verify_installed_backend_with_scope(dir, installed, resolved, InstalledBackendVerifyScope::Full)
}

fn verify_materialized_backend_file(
    dir: &Path,
    materialized: &InstalledBackendMaterializedFile,
    role: CatalogBackendFileRole,
) -> Result<(), PullError> {
    let mut image_head = None;
    let path = dir.join(&materialized.relative_path);
    let (actual_size, actual_sha256) = if matches!(
        role,
        CatalogBackendFileRole::Plugin | CatalogBackendFileRole::Runtime
    ) {
        let (size, digest, head) = hashed_backend_image(&path)?;
        image_head = Some(head);
        (size, digest)
    } else {
        file_size_and_sha256(&path)?
    };
    if actual_size != materialized.size_bytes {
        return Err(PullError::SizeMismatch {
            path,
            expected: materialized.size_bytes,
            actual: actual_size,
        });
    }
    if !actual_sha256.eq_ignore_ascii_case(&materialized.sha256) {
        return Err(PullError::ShaMismatch {
            path,
            expected: materialized.sha256.clone(),
            actual: actual_sha256,
        });
    }
    if let Some(head) = image_head {
        check_backend_head(&path, backend_file_format(role)?, &head)?;
    }
    Ok(())
}

// HIP ships several large, independent DLLs. Keep this pool local and bounded:
// activation can run before inference thread configuration. Never reuse hashes
// across the image lock. Finish every worker before returning the first error
// in manifest order or allowing the subsequent directory walk and load.
fn verify_hip_load_images(
    dir: &Path,
    images: &[(&InstalledBackendMaterializedFile, CatalogBackendFileRole)],
) -> Result<(), PullError> {
    use rayon::prelude::*;
    let verify = |&(file, role): &(&InstalledBackendMaterializedFile, CatalogBackendFileRole)| {
        verify_materialized_backend_file(dir, file, role)
    };
    let workers = images
        .len()
        .min(4)
        .min(std::thread::available_parallelism().map_or(1, usize::from));
    // A caller already on Rayon could execute unrelated tasks while waiting
    // for another pool, re-entering the backend initialization OnceLock.
    if workers > 1
        && rayon::current_thread_index().is_none()
        && let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(workers).build()
    {
        let results = pool.install(|| images.par_iter().map(verify).collect::<Vec<_>>());
        return results.into_iter().collect();
    }
    images.iter().try_for_each(verify)
}

pub fn verify_installed_backend_with_scope(
    dir: &Path,
    installed: &InstalledBackend,
    resolved: &ResolvedCatalogBackendPull,
    scope: InstalledBackendVerifyScope,
) -> Result<(), PullError> {
    let expected_vendor = backend_vendor_dirname(resolved.vendor)?;
    if installed.schema_version != INSTALLED_BACKEND_SCHEMA_VERSION
        || installed.backend_id != resolved.backend_id
        || installed.vendor != expected_vendor
        || installed.version != resolved.version
        || !installed
            .host_abi
            .matches_build_metadata(&resolved.host_abi)
        || installed.artifact_fingerprint != backend_artifact_fingerprint(resolved)
        || installed.files.len() != resolved.files.len()
        || !installed
            .files
            .iter()
            .zip(&resolved.files)
            .all(|(actual, expected)| installed_backend_file_identity_matches(actual, expected))
    {
        return Err(PullError::InvalidTarget {
            field: "backend.json",
            reason: "installed backend identity does not match the signed catalog entry"
                .to_string(),
        });
    }
    let expected_plugin = resolved
        .files
        .iter()
        .find(|file| file.role == CatalogBackendFileRole::Plugin)
        .ok_or(PullError::InvalidTarget {
            field: "backend.files",
            reason: "pack declares no plugin file".to_string(),
        })?;
    if installed.plugin_filename != expected_plugin.filename {
        return Err(PullError::InvalidTarget {
            field: "backend.json.plugin_filename",
            reason: "installed plugin does not match the signed catalog entry".to_string(),
        });
    }
    let parallel_images = scope == InstalledBackendVerifyScope::LoadImages
        && resolved.vendor == CatalogBackendVendor::Hip;
    let mut images = Vec::new();
    let mut allowed_relative_paths = BTreeSet::from(["backend.json".to_string()]);
    for (installed_file, catalog_file) in installed.files.iter().zip(&resolved.files) {
        if installed_file.materialized_files.is_empty() {
            return Err(PullError::InvalidTarget {
                field: "backend.json.materialized_files",
                reason: format!("'{}' materialized no files", catalog_file.filename),
            });
        }
        let mut seen = std::collections::BTreeSet::new();
        for materialized in &installed_file.materialized_files {
            validate_safe_relative_path(
                "backend.json.materialized_files.relative_path",
                &materialized.relative_path,
            )
            .map_err(|reason| PullError::InvalidTarget {
                field: "backend.json.materialized_files.relative_path",
                reason,
            })?;
            if !seen.insert(materialized.relative_path.as_str()) {
                return Err(PullError::InvalidTarget {
                    field: "backend.json.materialized_files",
                    reason: format!("duplicate path '{}'", materialized.relative_path),
                });
            }
            allowed_relative_paths.insert(materialized.relative_path.clone());
            if !should_hash_installed_backend_file(
                &materialized.relative_path,
                &installed.plugin_filename,
                scope,
            ) {
                continue;
            }
            if parallel_images {
                images.push((materialized, catalog_file.role));
            } else {
                verify_materialized_backend_file(dir, materialized, catalog_file.role)?;
            }
        }
        match catalog_file.role {
            CatalogBackendFileRole::Plugin | CatalogBackendFileRole::Runtime => {
                if installed_file.materialized_files.len() != 1
                    || installed_file.materialized_files[0].relative_path != catalog_file.filename
                    || installed_file.materialized_files[0].size_bytes != catalog_file.size_bytes
                    || !installed_file.materialized_files[0]
                        .sha256
                        .eq_ignore_ascii_case(&catalog_file.sha256)
                {
                    return Err(PullError::InvalidTarget {
                        field: "backend.json.materialized_files",
                        reason: format!(
                            "'{}' does not match its signed file identity",
                            catalog_file.filename
                        ),
                    });
                }
                if !should_hash_installed_backend_file(
                    &catalog_file.filename,
                    &installed.plugin_filename,
                    scope,
                ) {
                    preflight_backend_file(
                        &dir.join(&catalog_file.filename),
                        backend_file_format(catalog_file.role)?,
                    )?;
                }
            }
            CatalogBackendFileRole::Archive => {
                let expected_tree = catalog_file.extracted_tree_sha256.as_deref().ok_or(
                    PullError::InvalidTarget {
                        field: "backend.files.extracted_tree_sha256",
                        reason: format!(
                            "archive '{}' has no signed extracted tree digest",
                            catalog_file.filename
                        ),
                    },
                )?;
                let actual_tree = materialized_tree_sha256(&installed_file.materialized_files);
                if !actual_tree.eq_ignore_ascii_case(expected_tree) {
                    return Err(PullError::ShaMismatch {
                        path: dir.join(catalog_file.extract_subdir.as_deref().unwrap_or("")),
                        expected: expected_tree.to_string(),
                        actual: actual_tree,
                    });
                }
            }
            CatalogBackendFileRole::Unknown => {
                return Err(PullError::InvalidTarget {
                    field: "backend.files.role",
                    reason: "unknown backend file role".to_string(),
                });
            }
        }
    }
    if parallel_images {
        verify_hip_load_images(dir, &images)?;
    }
    // Declared files were hashed above. Check the directory for extra files
    // without hashing the same bytes again. Activation guards load images only.
    walk_installed_backend_files(dir, |path, relative_path| {
        if (matches!(scope, InstalledBackendVerifyScope::Full)
            || is_backend_load_image_relative_path(relative_path))
            && !allowed_relative_paths.contains(relative_path)
        {
            return Err(PullError::UnexpectedInstalledBackendFile {
                path: path.to_path_buf(),
            });
        }
        Ok(())
    })
}

fn read_and_verify_installed_backend_with_scope(
    dir: &Path,
    resolved: &ResolvedCatalogBackendPull,
    scope: InstalledBackendVerifyScope,
) -> Result<InstalledBackend, PullError> {
    let marker_path = dir.join("backend.json");
    let text = fs::read_to_string(&marker_path).map_err(|source| PullError::Io {
        path: marker_path.clone(),
        source,
    })?;
    let mut installed =
        serde_json::from_str::<InstalledBackend>(&text).map_err(|source| PullError::ParseMeta {
            path: marker_path,
            source,
        })?;
    verify_installed_backend_with_scope(dir, &installed, resolved, scope)?;
    installed.dir = dir.to_path_buf();
    Ok(installed)
}

pub fn read_and_verify_installed_backend(
    dir: &Path,
    resolved: &ResolvedCatalogBackendPull,
) -> Result<InstalledBackend, PullError> {
    read_and_verify_installed_backend_with_scope(dir, resolved, InstalledBackendVerifyScope::Full)
}

/// Activation-path verification: identity + mapped images only.
///
/// Install and other callers must keep using [`read_and_verify_installed_backend`],
/// which remains [`InstalledBackendVerifyScope::Full`].
pub fn read_and_verify_installed_backend_for_activation(
    dir: &Path,
    resolved: &ResolvedCatalogBackendPull,
) -> Result<InstalledBackend, PullError> {
    read_and_verify_installed_backend_with_scope(
        dir,
        resolved,
        InstalledBackendVerifyScope::LoadImages,
    )
}
