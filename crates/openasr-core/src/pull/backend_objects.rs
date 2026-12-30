use std::{
    collections::BTreeSet,
    fs, io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{CatalogBackendFile, CatalogBackendFileRole, ResolvedCatalogBackendPull};

use super::{
    InstalledBackendMaterializedFile, PullError, PullProgress,
    backend_download::{
        backend_file_format, download_backend_file, download_backend_file_from_signed_urls,
        extract_backend_archive_with_expected_size, verified_backend_partial_len,
    },
    backend_install::{backend_pack_staging_dir, promote_backend_directory},
    backend_pack_install_dir,
    backend_verify::{collect_materialized_files, materialized_tree_sha256},
    download_policy::PullOptions,
    file_size_and_sha256,
    http_download::DownloadClient,
    locks::BackendInstallLock,
    parallel_download::ParallelDownloadConfig,
    preflight_backend_file, read_and_verify_installed_backend, reject_qualification_file_links,
    reject_symlink,
    storage::write_json_atomic,
};

const BACKEND_CONTENT_OBJECT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct BackendContentObject {
    schema_version: u32,
    source_filename: String,
    source_sha256: String,
    source_size_bytes: u64,
    role: CatalogBackendFileRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extract_subdir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extracted_tree_sha256: Option<String>,
    pub(super) files: Vec<InstalledBackendMaterializedFile>,
}

/// Exact transfer accounting for one signed backend pack in the current
/// content-addressed store. `required_*` subtracts verified installed bytes,
/// shared runtime/archive objects, and resumable partials; callers can present
/// an honest maintenance prompt without duplicating store semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendPackDownloadPlan {
    pub total_bytes: u64,
    pub plugin_bytes: u64,
    pub vendor_bytes: u64,
    pub required_download_bytes: u64,
    pub required_plugin_bytes: u64,
    pub required_vendor_bytes: u64,
}

pub(super) fn backend_content_object_dir(home: &Path, file: &CatalogBackendFile) -> PathBuf {
    backend_content_object_dir_in(&home.join("backends").join("_objects"), file)
}

pub(super) fn backend_content_object_dir_in(
    objects_root: &Path,
    file: &CatalogBackendFile,
) -> PathBuf {
    objects_root.join(file.sha256.to_ascii_lowercase())
}

fn backend_object_staging_source(home: &Path, file: &CatalogBackendFile) -> PathBuf {
    backend_object_staging_source_in(&home.join("backends").join("_objects"), file)
}

fn backend_object_staging_source_in(objects_root: &Path, file: &CatalogBackendFile) -> PathBuf {
    objects_root
        .join(".staging")
        .join(file.sha256.to_ascii_lowercase())
        .join("source")
        .join(&file.filename)
}

pub(super) fn backend_file_matches(path: &Path, file: &CatalogBackendFile) -> bool {
    file_size_and_sha256(path).is_ok_and(|(size, sha256)| {
        size == file.size_bytes && sha256.eq_ignore_ascii_case(&file.sha256)
    })
}

/// A signed plugin may be reusable after a repair or from another target.
/// Reuse only its signed bytes, never a marker or activation.
pub(super) fn matching_installed_plugin(
    install_dir: &Path,
    file: &CatalogBackendFile,
) -> Option<PathBuf> {
    let root = install_dir.parent()?;
    if Path::new(&file.filename).file_name()? != file.filename.as_str() {
        return None;
    }
    for directory in root.ancestors().take(3) {
        reject_symlink(directory).ok()?;
    }
    let checked = |dir: &Path| {
        reject_symlink(dir).ok()?;
        let source = dir.join(&file.filename);
        reject_qualification_file_links(&source).ok()?;
        backend_file_matches(&source, file).then_some(source)
    };
    // Check this target first even when the bounded sibling scan would miss it.
    checked(install_dir).or_else(|| {
        fs::read_dir(root)
            .ok()?
            .take(64)
            .flatten()
            .find_map(|entry| {
                let dir = entry.path();
                let id = dir.file_name()?.to_str()?;
                if dir == install_dir
                    || id.len() != 64
                    || !id.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return None;
                }
                checked(&dir)
            })
    })
}

fn checked_backend_byte_sum(left: u64, right: u64) -> Result<u64, PullError> {
    left.checked_add(right)
        .ok_or_else(|| PullError::InvalidTarget {
            field: "backend.files.size_bytes",
            reason: "backend pack byte total overflowed u64".to_string(),
        })
}

/// Computes the exact remaining network bytes for a resolved, signed backend
/// pack without mutating installation or activation state.
pub fn backend_pack_download_plan(
    home: impl AsRef<Path>,
    resolved: &ResolvedCatalogBackendPull,
) -> Result<BackendPackDownloadPlan, PullError> {
    backend_download_plan(home.as_ref(), resolved, None, None)
}

/// Display a whole-object bound for a partial. An HTTP server can decline a
/// range request, and the next signed mirror can have a different ETag.
pub(crate) fn backend_download_plan(
    home: &Path,
    resolved: &ResolvedCatalogBackendPull,
    mut consent: Option<&mut BTreeSet<String>>,
    shared_runtime_bytes: Option<u64>,
) -> Result<BackendPackDownloadPlan, PullError> {
    let mut plan = BackendPackDownloadPlan {
        total_bytes: 0,
        plugin_bytes: 0,
        vendor_bytes: 0,
        required_download_bytes: 0,
        required_plugin_bytes: 0,
        required_vendor_bytes: 0,
    };
    for file in &resolved.files {
        plan.total_bytes = checked_backend_byte_sum(plan.total_bytes, file.size_bytes)?;
        match file.role {
            CatalogBackendFileRole::Plugin => {
                plan.plugin_bytes = checked_backend_byte_sum(plan.plugin_bytes, file.size_bytes)?;
            }
            CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive => {
                plan.vendor_bytes = checked_backend_byte_sum(plan.vendor_bytes, file.size_bytes)?;
            }
            CatalogBackendFileRole::Unknown => {
                return Err(PullError::InvalidTarget {
                    field: "backend.files.role",
                    reason: "unknown backend file role".to_string(),
                });
            }
        }
    }

    let install_dir = backend_pack_install_dir(home, resolved)?;
    // If discovery already checked the common runtime, count only missing
    // plugin bytes. This is a transfer estimate, never an installation receipt.
    if let Some(required) = shared_runtime_bytes {
        plan.required_vendor_bytes = required;
        plan.required_download_bytes = required;
    } else if read_and_verify_installed_backend(&install_dir, resolved).is_ok() {
        return Ok(plan);
    }
    let pack_staging = backend_pack_staging_dir(home, resolved)?;
    for file in &resolved.files {
        let dest = match file.role {
            CatalogBackendFileRole::Plugin => {
                // A linked DLL may belong to a valid installation even when
                // it cannot be used as a copy source for a repair.
                if matching_installed_plugin(&install_dir, file).is_some()
                    || (shared_runtime_bytes.is_some()
                        && install_dir.join("backend.json").is_file()
                        && read_and_verify_installed_backend(&install_dir, resolved).is_ok())
                {
                    continue;
                }
                pack_staging.join(&file.filename)
            }
            CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive => {
                if shared_runtime_bytes.is_some()
                    || verify_backend_content_object(&backend_content_object_dir(home, file), file)
                        .is_ok()
                {
                    continue;
                }
                backend_object_staging_source(home, file)
            }
            CatalogBackendFileRole::Unknown => unreachable!(),
        };
        let required = if backend_file_matches(&dest, file) {
            0
        } else if let Some(allowed) = consent.as_deref_mut() {
            allowed.insert(file.sha256.clone());
            file.size_bytes
        } else {
            file.size_bytes
                .saturating_sub(verified_backend_partial_len(file, &dest))
        };
        plan.required_download_bytes =
            checked_backend_byte_sum(plan.required_download_bytes, required)?;
        match file.role {
            CatalogBackendFileRole::Plugin => {
                plan.required_plugin_bytes =
                    checked_backend_byte_sum(plan.required_plugin_bytes, required)?;
            }
            CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive => {
                plan.required_vendor_bytes =
                    checked_backend_byte_sum(plan.required_vendor_bytes, required)?;
            }
            CatalogBackendFileRole::Unknown => unreachable!(),
        }
    }
    Ok(plan)
}

pub(super) fn verify_backend_content_object(
    object_dir: &Path,
    file: &CatalogBackendFile,
) -> Result<BackendContentObject, PullError> {
    let marker_path = object_dir.join("object.json");
    let text = fs::read_to_string(&marker_path).map_err(|source| PullError::Io {
        path: marker_path.clone(),
        source,
    })?;
    let object = serde_json::from_str::<BackendContentObject>(&text).map_err(|source| {
        PullError::ParseMeta {
            path: marker_path,
            source,
        }
    })?;
    if object.schema_version != BACKEND_CONTENT_OBJECT_SCHEMA_VERSION
        || object.source_filename != file.filename
        || !object.source_sha256.eq_ignore_ascii_case(&file.sha256)
        || object.source_size_bytes != file.size_bytes
        || object.role != file.role
        || object.extract_subdir != file.extract_subdir
        || object.extracted_tree_sha256 != file.extracted_tree_sha256
    {
        return Err(PullError::InvalidTarget {
            field: "backend content object",
            reason: "object identity does not match the signed catalog file".to_string(),
        });
    }
    let source_path = object_dir.join("source").join(&file.filename);
    if !backend_file_matches(&source_path, file) {
        return Err(PullError::InvalidTarget {
            field: "backend content object source",
            reason: "content object no longer contains the signed source bytes".to_string(),
        });
    }
    preflight_backend_file(&source_path, backend_file_format(file.role)?)?;
    let actual_files = collect_materialized_files(&object_dir.join("payload"))?;
    if actual_files != object.files {
        return Err(PullError::InvalidTarget {
            field: "backend content object files",
            reason: "object payload differs from its marker".to_string(),
        });
    }
    match file.role {
        CatalogBackendFileRole::Runtime => {
            if object.files.len() != 1
                || object.files[0].relative_path != file.filename
                || object.files[0].size_bytes != file.size_bytes
                || !object.files[0].sha256.eq_ignore_ascii_case(&file.sha256)
            {
                return Err(PullError::InvalidTarget {
                    field: "backend content object files",
                    reason: "runtime object does not match the signed file".to_string(),
                });
            }
        }
        CatalogBackendFileRole::Archive => {
            let expected =
                file.extracted_tree_sha256
                    .as_deref()
                    .ok_or(PullError::InvalidTarget {
                        field: "backend.files.extracted_tree_sha256",
                        reason: "archive has no signed extracted tree digest".to_string(),
                    })?;
            let actual = materialized_tree_sha256(&object.files);
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(PullError::ShaMismatch {
                    path: object_dir.join("payload"),
                    expected: expected.to_string(),
                    actual,
                });
            }
        }
        CatalogBackendFileRole::Plugin | CatalogBackendFileRole::Unknown => {
            return Err(PullError::InvalidTarget {
                field: "backend content object role",
                reason: "only runtime and archive files use shared content objects".to_string(),
            });
        }
    }
    Ok(object)
}

fn link_or_copy_backend_payload(source: &Path, dest: &Path) -> Result<(), PullError> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|source| PullError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    match fs::remove_file(dest) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(PullError::Io {
                path: dest.to_path_buf(),
                source,
            });
        }
    }
    if fs::hard_link(source, dest).is_err() {
        fs::copy(source, dest).map_err(|source| PullError::Io {
            path: dest.to_path_buf(),
            source,
        })?;
    }
    Ok(())
}

pub(super) fn ensure_backend_content_object<C: DownloadClient>(
    client: &mut C,
    file: &CatalogBackendFile,
    home: &Path,
    progress: &mut impl FnMut(PullProgress),
    parallel: Option<&ParallelDownloadConfig>,
    options: &PullOptions,
) -> Result<BackendContentObject, PullError> {
    let objects_root = home.join("backends").join("_objects");
    ensure_backend_content_object_in(
        client,
        file,
        &objects_root,
        None,
        None,
        progress,
        parallel,
        options,
    )
}

pub(super) fn ensure_backend_content_object_in<C: DownloadClient>(
    client: &mut C,
    file: &CatalogBackendFile,
    objects_root: &Path,
    signed_urls: Option<&[String]>,
    expected_unpacked_size_bytes: Option<u64>,
    progress: &mut impl FnMut(PullProgress),
    parallel: Option<&ParallelDownloadConfig>,
    options: &PullOptions,
) -> Result<BackendContentObject, PullError> {
    fs::create_dir_all(objects_root).map_err(|source| PullError::Io {
        path: objects_root.to_path_buf(),
        source,
    })?;
    let object_dir = backend_content_object_dir_in(objects_root, file);
    let lock_path = objects_root.join(format!("{}.lock", file.sha256.to_ascii_lowercase()));
    let _lock = BackendInstallLock::acquire(&lock_path)?;
    if let Ok(object) = verify_backend_content_object(&object_dir, file) {
        return Ok(object);
    }

    let work_dir = objects_root
        .join(".staging")
        .join(file.sha256.to_ascii_lowercase());
    fs::create_dir_all(work_dir.join("source")).map_err(|source| PullError::Io {
        path: work_dir.clone(),
        source,
    })?;
    let source_path = work_dir.join("source").join(&file.filename);
    let source_valid = file_size_and_sha256(&source_path)
        .is_ok_and(|(size, sha)| size == file.size_bytes && sha.eq_ignore_ascii_case(&file.sha256));
    if !source_valid {
        if let Some(urls) = signed_urls {
            download_backend_file_from_signed_urls(
                client,
                file,
                urls,
                &source_path,
                progress,
                parallel,
                options,
            )?;
        } else {
            download_backend_file(client, file, &source_path, progress, parallel, options)?;
        }
    }
    preflight_backend_file(&source_path, backend_file_format(file.role)?)?;

    let payload = work_dir.join("payload");
    match fs::remove_dir_all(&payload) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(PullError::Io {
                path: payload,
                source,
            });
        }
    }
    fs::create_dir_all(&payload).map_err(|source| PullError::Io {
        path: payload.clone(),
        source,
    })?;
    match file.role {
        CatalogBackendFileRole::Runtime => {
            link_or_copy_backend_payload(&source_path, &payload.join(&file.filename))?;
        }
        CatalogBackendFileRole::Archive => {
            extract_backend_archive_with_expected_size(
                &source_path,
                &payload,
                file.extract_subdir.as_deref().unwrap_or(""),
                expected_unpacked_size_bytes,
            )?;
        }
        CatalogBackendFileRole::Plugin | CatalogBackendFileRole::Unknown => {
            return Err(PullError::InvalidTarget {
                field: "backend.files.role",
                reason: "plugin/unknown files cannot use a shared content object".to_string(),
            });
        }
    }
    let files = collect_materialized_files(&payload)?;
    let object = BackendContentObject {
        schema_version: BACKEND_CONTENT_OBJECT_SCHEMA_VERSION,
        source_filename: file.filename.clone(),
        source_sha256: file.sha256.to_ascii_lowercase(),
        source_size_bytes: file.size_bytes,
        role: file.role,
        extract_subdir: file.extract_subdir.clone(),
        extracted_tree_sha256: file.extracted_tree_sha256.clone(),
        files,
    };
    match file.role {
        CatalogBackendFileRole::Runtime => {
            if object.files.len() != 1 || !object.files[0].sha256.eq_ignore_ascii_case(&file.sha256)
            {
                return Err(PullError::ShaMismatch {
                    path: payload,
                    expected: file.sha256.clone(),
                    actual: object
                        .files
                        .first()
                        .map(|entry| entry.sha256.clone())
                        .unwrap_or_default(),
                });
            }
        }
        CatalogBackendFileRole::Archive => {
            let expected =
                file.extracted_tree_sha256
                    .as_deref()
                    .ok_or(PullError::InvalidTarget {
                        field: "backend.files.extracted_tree_sha256",
                        reason: "archive has no signed extracted tree digest".to_string(),
                    })?;
            let actual = materialized_tree_sha256(&object.files);
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(PullError::ShaMismatch {
                    path: payload,
                    expected: expected.to_string(),
                    actual,
                });
            }
        }
        CatalogBackendFileRole::Plugin | CatalogBackendFileRole::Unknown => unreachable!(),
    }
    let marker_path = work_dir.join("object.json");
    let json =
        serde_json::to_string_pretty(&object).map_err(|source| PullError::SerializeMeta {
            path: marker_path.clone(),
            source,
        })?;
    write_json_atomic(&marker_path, &format!("{json}\n"))?;
    verify_backend_content_object(&work_dir, file)?;
    promote_backend_directory(&work_dir, &object_dir, &file.sha256.to_ascii_lowercase())?;
    verify_backend_content_object(&object_dir, file)
}

pub(super) fn materialize_backend_content_object(
    home: &Path,
    pack_dir: &Path,
    file: &CatalogBackendFile,
    object: &BackendContentObject,
) -> Result<Vec<InstalledBackendMaterializedFile>, PullError> {
    let payload = backend_content_object_dir(home, file).join("payload");
    for materialized in &object.files {
        link_or_copy_backend_payload(
            &payload.join(Path::new(&materialized.relative_path)),
            &pack_dir.join(Path::new(&materialized.relative_path)),
        )?;
    }
    Ok(object.files.clone())
}
