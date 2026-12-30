use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use crate::{
    CatalogBackendFile, CatalogBackendFileRole, QualificationArtifact, QualificationArtifactFormat,
    ResolvedCatalogBackendPull, VerifiedQualificationManifest,
};

use super::{
    BackendFileFormat, InstalledBackendMaterializedFile, PullError, PullProgress,
    backend_download::download_backend_file_from_signed_urls,
    backend_install::{
        ConfirmedDownloads, LocalFileClient, collect_local_backend_import_files,
        index_local_backend_import_urls,
    },
    backend_objects::{
        BackendContentObject, backend_content_object_dir, backend_content_object_dir_in,
        ensure_backend_content_object, ensure_backend_content_object_in,
        verify_backend_content_object,
    },
    download_policy::PullOptions,
    file_size_and_sha256,
    http_download::{DownloadClient, HttpDownloadClient},
    locks::BackendInstallLock,
    parallel_download::{BoxedDownloadClient, ParallelDownloadConfig, pull_connections_from_env},
    preflight_backend_file, reject_qualification_file_links,
    storage::ensure_safe_directory_under_root,
};

/// Downloads and verifies only the provider runtime/archive objects shared by
/// every target-scoped pack, while the caller holds the global backend-store
/// mutation lock. This is the HIP discovery bootstrap: no target-specific
/// plugin is downloaded or made loadable until the trusted runtime reports an
/// exact `gfx` target. The returned directories are immutable content-object
/// payload roots suitable for restricted dynamic-library lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedBackendRuntimeFile {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PreparedBackendRuntimeObjects {
    pub dependency_dirs: Vec<PathBuf>,
    pub files: Vec<PreparedBackendRuntimeFile>,
}

/// Downloaded qualification artifact whose bytes were selected exclusively by
/// a production-signature-verified qualification manifest. Paths stay
/// crate-private so no caller can turn this into an arbitrary plugin-path API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedQualificationFile {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub sha256: String,
}

/// Verified archive release subject and its separately namespaced extracted
/// payload. `materialized_files` is the same canonical tree representation the
/// ordinary backend store uses; qualification adds the signed total-byte
/// bound before extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedQualificationArchive {
    pub source: PreparedQualificationFile,
    pub payload_root: PathBuf,
    pub materialized_files: Vec<InstalledBackendMaterializedFile>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedQualificationArtifacts {
    pub artifact_root: PathBuf,
    pub binary_bundle: PreparedQualificationArchive,
    pub plugin: Option<PreparedQualificationFile>,
    pub vendor: Vec<PreparedQualificationArchive>,
    pub attestation_bundle: PreparedQualificationFile,
}

/// Fetch and materialize the inert release subjects named by one verified
/// qualification manifest. This deliberately does not install a backend pack,
/// touch the ordinary backend store, or create an activation pointer.
pub(crate) fn prepare_qualification_release_artifacts(
    verified: &VerifiedQualificationManifest,
    qualification_store_root: &Path,
    mut progress: impl FnMut(PullProgress),
) -> Result<PreparedQualificationArtifacts, PullError> {
    let artifact_root = qualification_store_root.join(verified.manifest_sha256());
    let downloads_root = artifact_root.join("downloads");
    let objects_root = artifact_root.join("objects");
    let locks_root = artifact_root.join("locks");
    for path in [
        qualification_store_root,
        artifact_root.as_path(),
        downloads_root.as_path(),
        objects_root.as_path(),
        locks_root.as_path(),
    ] {
        ensure_safe_directory_under_root(qualification_store_root, path)?;
    }

    let manifest = verified.manifest();
    let mut client = HttpDownloadClient::new()?;
    let options = PullOptions::default();
    let binary_bundle = prepare_qualification_archive(
        &mut client,
        &manifest.artifacts.binary.bundle,
        &objects_root,
        &mut progress,
        &options,
    )?;
    let plugin = manifest
        .artifacts
        .plugin
        .as_ref()
        .map(|artifact| {
            prepare_qualification_direct_file(
                &mut client,
                artifact,
                &downloads_root,
                &locks_root,
                Some(BackendFileFormat::NativeLibrary),
                &mut progress,
                &options,
            )
        })
        .transpose()?;
    let vendor = manifest
        .artifacts
        .vendor
        .iter()
        .map(|artifact| {
            prepare_qualification_archive(
                &mut client,
                artifact,
                &objects_root,
                &mut progress,
                &options,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let attestation_bundle = prepare_qualification_direct_file(
        &mut client,
        &manifest.attestation.bundle,
        &downloads_root,
        &locks_root,
        None,
        &mut progress,
        &options,
    )?;
    Ok(PreparedQualificationArtifacts {
        artifact_root,
        binary_bundle,
        plugin,
        vendor,
        attestation_bundle,
    })
}

fn qualification_catalog_file(
    artifact: &QualificationArtifact,
    role: CatalogBackendFileRole,
    expected_format: QualificationArtifactFormat,
) -> Result<CatalogBackendFile, PullError> {
    if role == CatalogBackendFileRole::Unknown || artifact.format != expected_format {
        return Err(PullError::InvalidTarget {
            field: "qualification artifact format",
            reason: format!(
                "signed {:?} artifact cannot be materialized as {role:?}",
                artifact.format
            ),
        });
    }
    Ok(CatalogBackendFile {
        filename: artifact.file_name.clone(),
        url: artifact
            .urls
            .first()
            .cloned()
            .ok_or(PullError::InvalidTarget {
                field: "qualification artifact URLs",
                reason: "at least one signed URL is required".to_string(),
            })?,
        mirrors: Vec::new(),
        sha256: artifact.sha256.clone(),
        size_bytes: artifact.size_bytes,
        role,
        extract_subdir: (role == CatalogBackendFileRole::Archive).then(String::new),
        extracted_tree_sha256: artifact.unpacked_tree_sha256.clone(),
    })
}

fn prepare_qualification_direct_file<C: DownloadClient>(
    client: &mut C,
    artifact: &QualificationArtifact,
    downloads_root: &Path,
    locks_root: &Path,
    preflight: Option<BackendFileFormat>,
    progress: &mut impl FnMut(PullProgress),
    options: &PullOptions,
) -> Result<PreparedQualificationFile, PullError> {
    let format_role = match artifact.format {
        QualificationArtifactFormat::NativeLibrary => CatalogBackendFileRole::Plugin,
        QualificationArtifactFormat::AttestationBundle => CatalogBackendFileRole::Runtime,
        QualificationArtifactFormat::ZipArchive | QualificationArtifactFormat::Unknown => {
            return Err(PullError::InvalidTarget {
                field: "qualification direct artifact format",
                reason: "only native libraries and attestation bundles are direct files"
                    .to_string(),
            });
        }
    };
    let file = qualification_catalog_file(artifact, format_role, artifact.format)?;
    let digest_dir = downloads_root.join(&artifact.sha256);
    ensure_safe_directory_under_root(downloads_root, &digest_dir)?;
    let lock_path = locks_root.join(format!("{}.lock", artifact.sha256));
    let _lock = BackendInstallLock::acquire(&lock_path)?;
    let path = digest_dir.join(&artifact.file_name);
    download_backend_file_from_signed_urls(
        client,
        &file,
        &artifact.urls,
        &path,
        progress,
        None,
        options,
    )?;
    reject_qualification_file_links(&path)?;
    if let Some(format) = preflight {
        preflight_backend_file(&path, format)?;
    }
    Ok(PreparedQualificationFile {
        path,
        size_bytes: artifact.size_bytes,
        sha256: artifact.sha256.clone(),
    })
}

pub(super) fn prepare_qualification_archive<C: DownloadClient>(
    client: &mut C,
    artifact: &QualificationArtifact,
    objects_root: &Path,
    progress: &mut impl FnMut(PullProgress),
    options: &PullOptions,
) -> Result<PreparedQualificationArchive, PullError> {
    let file = qualification_catalog_file(
        artifact,
        CatalogBackendFileRole::Archive,
        QualificationArtifactFormat::ZipArchive,
    )?;
    let expected_unpacked_size_bytes =
        artifact
            .unpacked_size_bytes
            .ok_or(PullError::InvalidTarget {
                field: "qualification archive unpacked_size_bytes",
                reason: "signed unpacked size is required".to_string(),
            })?;
    let object = ensure_backend_content_object_in(
        client,
        &file,
        objects_root,
        Some(&artifact.urls),
        Some(expected_unpacked_size_bytes),
        progress,
        None,
        options,
    )?;
    let object_dir = backend_content_object_dir_in(objects_root, &file);
    let source_path = object_dir.join("source").join(&artifact.file_name);
    reject_qualification_file_links(&source_path)?;
    let (source_size, source_sha256) = file_size_and_sha256(&source_path)?;
    if source_size != artifact.size_bytes {
        return Err(PullError::SizeMismatch {
            path: source_path,
            expected: artifact.size_bytes,
            actual: source_size,
        });
    }
    if source_sha256 != artifact.sha256 {
        return Err(PullError::ShaMismatch {
            path: source_path,
            expected: artifact.sha256.clone(),
            actual: source_sha256,
        });
    }
    let actual_unpacked_size_bytes = object.files.iter().try_fold(0_u64, |total, file| {
        total
            .checked_add(file.size_bytes)
            .ok_or(PullError::InvalidTarget {
                field: "qualification archive unpacked_size_bytes",
                reason: "materialized file total overflowed u64".to_string(),
            })
    })?;
    if actual_unpacked_size_bytes != expected_unpacked_size_bytes {
        return Err(PullError::SizeMismatch {
            path: object_dir.join("payload"),
            expected: expected_unpacked_size_bytes,
            actual: actual_unpacked_size_bytes,
        });
    }
    Ok(PreparedQualificationArchive {
        source: PreparedQualificationFile {
            path: object_dir.join("source").join(&artifact.file_name),
            size_bytes: artifact.size_bytes,
            sha256: artifact.sha256.clone(),
        },
        payload_root: object_dir.join("payload"),
        materialized_files: object.files,
    })
}

pub(crate) fn prepare_backend_runtime_objects_locked(
    resolved: &ResolvedCatalogBackendPull,
    home: &Path,
    allowed: &BTreeSet<String>,
    mut progress: impl FnMut(PullProgress),
) -> Result<PreparedBackendRuntimeObjects, PullError> {
    let client = HttpDownloadClient::new()?;
    let worker = client.clone();
    let factory =
        move || -> Result<BoxedDownloadClient, PullError> { Ok(Box::new(worker.clone())) };
    let parallel = ParallelDownloadConfig {
        connections: pull_connections_from_env(),
        factory: &factory,
    };
    prepare_backend_runtime_objects_with_client(
        resolved,
        home,
        &mut ConfirmedDownloads { client, allowed },
        &mut progress,
        Some(&parallel),
    )
}

pub(crate) fn prepare_backend_runtime_objects_from_local_path(
    resolved: &ResolvedCatalogBackendPull,
    source: impl AsRef<Path>,
    home: impl AsRef<Path>,
    mut progress: impl FnMut(PullProgress),
) -> Result<PreparedBackendRuntimeObjects, PullError> {
    let home = home.as_ref();
    let local_files = collect_local_backend_import_files(source.as_ref())?;
    let mut files_by_url = BTreeMap::new();
    for file in &resolved.files {
        if matches!(
            file.role,
            CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive
        ) {
            if let Some(path) = local_files.get(&file.sha256.to_ascii_lowercase()) {
                index_local_backend_import_urls(&mut files_by_url, file, path.clone());
            } else if verify_backend_content_object(&backend_content_object_dir(home, file), file)
                .is_err()
            {
                return Err(PullError::BackendImportRejected {
                    reason: "the official pack is incomplete".to_string(),
                });
            }
        }
    }
    let mut client = LocalFileClient { files_by_url };
    prepare_backend_runtime_objects_with_client(resolved, home, &mut client, &mut progress, None)
}

pub(super) fn prepare_backend_runtime_objects_with_client<C: DownloadClient>(
    resolved: &ResolvedCatalogBackendPull,
    home: &Path,
    client: &mut C,
    progress: &mut impl FnMut(PullProgress),
    parallel: Option<&ParallelDownloadConfig>,
) -> Result<PreparedBackendRuntimeObjects, PullError> {
    backend_runtime_objects(resolved, home, |file| {
        ensure_backend_content_object(
            client,
            file,
            home,
            progress,
            parallel,
            &PullOptions::default(),
        )
    })
}

/// Provider descriptions may inspect an existing runtime but must not
/// materialize staging files or fetch a dependency to identify a device.
pub(crate) fn cached_backend_runtime_objects(
    resolved: &ResolvedCatalogBackendPull,
    home: &Path,
) -> Result<PreparedBackendRuntimeObjects, PullError> {
    backend_runtime_objects(resolved, home, |file| {
        verify_backend_content_object(&backend_content_object_dir(home, file), file)
    })
}

fn backend_runtime_objects(
    resolved: &ResolvedCatalogBackendPull,
    home: &Path,
    mut object_for: impl FnMut(&CatalogBackendFile) -> Result<BackendContentObject, PullError>,
) -> Result<PreparedBackendRuntimeObjects, PullError> {
    let mut dependency_dirs = BTreeSet::new();
    let mut verified_files = Vec::new();
    let mut saw_runtime = false;
    for file in &resolved.files {
        match file.role {
            CatalogBackendFileRole::Runtime | CatalogBackendFileRole::Archive => {
                saw_runtime = true;
                let object = object_for(file)?;
                let payload = backend_content_object_dir(home, file).join("payload");
                for materialized in &object.files {
                    let relative = Path::new(&materialized.relative_path);
                    let parent = relative.parent().unwrap_or_else(|| Path::new(""));
                    dependency_dirs.insert(payload.join(parent));
                    verified_files.push(PreparedBackendRuntimeFile {
                        path: payload.join(relative),
                        size_bytes: materialized.size_bytes,
                        sha256: materialized.sha256.clone(),
                    });
                }
            }
            CatalogBackendFileRole::Plugin => {}
            CatalogBackendFileRole::Unknown => {
                return Err(PullError::InvalidTarget {
                    field: "backend.files.role",
                    reason: "unknown backend file role".to_string(),
                });
            }
        }
    }
    if !saw_runtime {
        return Err(PullError::InvalidTarget {
            field: "backend.files",
            reason: "provider discovery requires a signed shared runtime".to_string(),
        });
    }
    verified_files.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(PreparedBackendRuntimeObjects {
        dependency_dirs: dependency_dirs.into_iter().collect(),
        files: verified_files,
    })
}
