use std::{fs, path::Path};

use serde::{Deserialize, Serialize};

use crate::{
    CatalogModel, CatalogQuant, ModelCatalog, OPENASR_RUNTIME_PACK_EXTENSION, ResolvedCatalogPull,
    content_store, has_openasr_runtime_pack_extension,
    models::pack_verifier::{
        AdmittedPack, PackCandidate, PackRoute, PackVerificationError, PackVerifier,
    },
};

use super::{
    InstalledPack, PullError, PullLock, PullProgress, file_size_and_sha256,
    model_download::{DownloadedPartial, cleanup_partial},
    model_store::object_commit_lock,
    reject_symlink,
    storage::{
        PullPaths, PullTarget, ensure_safe_directory_under_root, ensure_storage_dir_within_root,
        models_root, models_root_for_paths, pull_paths, unix_seconds_now, write_json_atomic,
    },
};

pub fn install_model_pack_from_path(
    resolved: &ResolvedCatalogPull,
    source_path: impl AsRef<Path>,
    home: impl AsRef<Path>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    install_model_pack_from_path_with_execution_services(
        resolved,
        source_path,
        home,
        None,
        progress,
    )
}

/// Installs a local pack and reclaims any superseded resident runtime from the
/// explicitly supplied execution-service root.
pub fn install_model_pack_from_path_with_execution_services(
    resolved: &ResolvedCatalogPull,
    source_path: impl AsRef<Path>,
    home: impl AsRef<Path>,
    execution_services: Option<&crate::NativeExecutionServices>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    let target = PullTarget::from_resolved(resolved)?.with_source("local");
    install_model_pack_from_path_with_target(
        &target,
        source_path,
        home,
        execution_services,
        progress,
    )
}

pub fn install_catalog_model_pack_from_path(
    catalog: &ModelCatalog,
    source_path: impl AsRef<Path>,
    home: impl AsRef<Path>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    install_catalog_model_pack_from_path_with_execution_services(
        catalog,
        source_path,
        home,
        None,
        progress,
    )
}

/// Catalog-verified local install with explicit resident-runtime reclamation.
pub fn install_catalog_model_pack_from_path_with_execution_services(
    catalog: &ModelCatalog,
    source_path: impl AsRef<Path>,
    home: impl AsRef<Path>,
    execution_services: Option<&crate::NativeExecutionServices>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    let source_path = source_path.as_ref();
    let resolved = resolve_catalog_model_pack_from_path(catalog, source_path)?;
    install_model_pack_from_path_with_execution_services(
        &resolved,
        source_path,
        home,
        execution_services,
        progress,
    )
}

/// Resolve a local `.oasr` pack to the immutable signed-catalog entry whose
/// size and digest it matches, without installing it.
///
/// Installation frontends use this preflight to obtain the catalog-owned
/// license metadata before asking the shared install-license policy for an
/// admission decision. [`install_model_pack_from_path`] verifies the bytes
/// again while admitting them to the content store, so replacing the source
/// path between this preflight and installation cannot install different
/// content under the admitted identity.
pub fn resolve_catalog_model_pack_from_path(
    catalog: &ModelCatalog,
    source_path: impl AsRef<Path>,
) -> Result<ResolvedCatalogPull, PullError> {
    let source_path = source_path.as_ref();
    if !has_openasr_runtime_pack_extension(source_path) {
        return Err(PullError::InvalidTarget {
            field: "path",
            reason: format!("local imports must use .{OPENASR_RUNTIME_PACK_EXTENSION} model packs"),
        });
    }
    // Fail-closed admission control: a local pack is only installable when its
    // sha256/size matches exactly one quant of the signed public catalog. The
    // digest computed here is not trusted as the final authority -- the content
    // store re-hashes the bytes it actually copies and
    // `install_admitted_model_pack` rejects any drift against this target.
    let (size_bytes, sha256) = file_size_and_sha256(source_path)?;
    resolve_catalog_pull_by_file_digest(catalog, size_bytes, &sha256)
}

fn admit_model_content(
    source_path: &Path,
    home: &Path,
    expected_catalog_family_id: Option<&str>,
) -> Result<AdmittedPack, PullError> {
    admit_model_content_into_root(source_path, &models_root(home), expected_catalog_family_id)
}

pub(super) fn admit_model_content_into_root(
    source_path: &Path,
    root: &Path,
    expected_catalog_family_id: Option<&str>,
) -> Result<AdmittedPack, PullError> {
    ensure_safe_directory_under_root(root, root)?;
    ensure_safe_directory_under_root(root, &root.join("staging"))?;
    ensure_safe_directory_under_root(root, &content_store::objects_root(root))?;
    let content = content_store::admit_file(source_path, root, |lease| {
        let verified = PackVerifier
            .verify_admission_lease(lease)
            .map_err(pack_verification_to_pull_error)?;
        ensure_catalog_family_matches(
            expected_catalog_family_id,
            verified.catalog_family_id(),
            lease.path(),
        )?;
        Ok(verified)
    })
    .map_err(|error| match error {
        content_store::ContentStoreError::Preflight(error) => *error,
        other => PullError::ContentStore(other),
    })?;
    AdmittedPack::from_content(content).map_err(|reason| PullError::RuntimeValidation {
        path: source_path.to_path_buf(),
        reason,
    })
}

fn install_model_pack_from_path_with_target(
    target: &PullTarget,
    source_path: impl AsRef<Path>,
    home: impl AsRef<Path>,
    execution_services: Option<&crate::NativeExecutionServices>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    // Reject an unusable target before copying potentially gigabytes of pack.
    let paths = pull_paths(home.as_ref(), target)?;
    ensure_storage_dir_within_root(home.as_ref(), &paths)?;
    let source_path = source_path.as_ref();
    if !has_openasr_runtime_pack_extension(source_path) {
        return Err(PullError::InvalidTarget {
            field: "from",
            reason: format!("local imports must use .{OPENASR_RUNTIME_PACK_EXTENSION} model packs"),
        });
    }

    // Admission needs no exclusion: the staging name is process-unique and an
    // object is keyed by its own digest. The pull lock is taken once, by
    // `install_admitted_model_pack`, around publishing the ref.
    let admitted = admit_model_content(
        source_path,
        home.as_ref(),
        target.expected_catalog_family_id.as_deref(),
    )?;
    install_admitted_model_pack(
        target,
        home.as_ref(),
        admitted,
        execution_services,
        progress,
    )
}

fn install_admitted_model_pack(
    target: &PullTarget,
    home: &Path,
    admitted: AdmittedPack,
    execution_services: Option<&crate::NativeExecutionServices>,
    mut progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    if admitted.size_bytes() != target.size_bytes {
        return Err(PullError::SizeMismatch {
            path: admitted.object_path().to_path_buf(),
            expected: target.size_bytes,
            actual: admitted.size_bytes(),
        });
    }
    if admitted.digest() != target.sha256 {
        return Err(PullError::ShaMismatch {
            path: admitted.object_path().to_path_buf(),
            expected: target.sha256.clone(),
            actual: admitted.digest().to_string(),
        });
    }
    ensure_catalog_family_matches_target(
        target,
        admitted.catalog_family_id(),
        admitted.object_path(),
    )?;
    let paths = pull_paths(home, target)?;
    ensure_storage_dir_within_root(home, &paths)?;
    let _lock = PullLock::acquire(&paths.lock_path)?;
    // The ref about to be rewritten may still name an older object whose
    // runtime state is resident. Resolve that identity before the new ref is
    // visible, and evict it after -- a memory-reclaim step only: the new
    // object's content id misses every content-addressed cache on its own.
    let previous_pack_content_id = existing_pack_content_id_for_eviction(&paths);
    // Keep the descriptor that was hashed and preflighted alive until its
    // durable logical reference is visible; do not switch validation authority
    // back to a display path during commit.
    let (_validated_lease, _verified_pack, _, _, _) = admitted.into_parts();
    let pack = write_installed_record(target, &paths)?;
    if let Some(old_content_id) = previous_pack_content_id {
        evict_resident_runtime_caches_for_content_id(execution_services, &old_content_id);
    }
    progress(PullProgress::Installed {
        path: pack.path.clone(),
    });
    Ok(pack)
}

pub(super) fn resolve_catalog_pull_by_file_digest(
    catalog: &ModelCatalog,
    size_bytes: u64,
    sha256: &str,
) -> Result<ResolvedCatalogPull, PullError> {
    let matches = catalog
        .models
        .iter()
        .filter(|model| model.public)
        .flat_map(|model| {
            model
                .quants
                .iter()
                .filter(move |quant| quant.size_bytes == size_bytes && quant.sha256 == sha256)
                .map(move |quant| resolved_catalog_pull_from_quant(model, quant))
        })
        .collect::<Vec<_>>();

    match matches.as_slice() {
        [resolved] => Ok(resolved.clone()),
        [] => Err(PullError::InvalidTarget {
            field: "sha256",
            reason: "local OASR pack sha256/size is not present in the signed model catalog"
                .to_string(),
        }),
        _ => Err(PullError::InvalidTarget {
            field: "sha256",
            reason: "local OASR pack sha256/size matches multiple catalog entries".to_string(),
        }),
    }
}

fn resolved_catalog_pull_from_quant(
    model: &CatalogModel,
    quant: &CatalogQuant,
) -> ResolvedCatalogPull {
    ResolvedCatalogPull::from_model_and_quant(model, quant, quant.pull.clone())
}

pub(super) fn verify_partial_and_install(
    target: &PullTarget,
    paths: &PullPaths,
    downloaded: Option<DownloadedPartial>,
    execution_services: Option<&crate::NativeExecutionServices>,
    should_cancel: &impl Fn() -> bool,
    mut progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    cancel_before_commit(target, paths, should_cancel)?;
    progress(PullProgress::Verifying {
        bytes_done: target.size_bytes,
    });
    let (actual_size, actual_sha) = match downloaded {
        Some(downloaded) => (downloaded.bytes_done, downloaded.sha256),
        None => file_size_and_sha256(&paths.partial_path)?,
    };
    cancel_before_commit(target, paths, should_cancel)?;
    if actual_size != target.size_bytes {
        cleanup_partial(paths);
        return Err(PullError::SizeMismatch {
            path: paths.partial_path.clone(),
            expected: target.size_bytes,
            actual: actual_size,
        });
    }
    if actual_sha != target.sha256 {
        cleanup_partial(paths);
        return Err(PullError::ShaMismatch {
            path: paths.partial_path.clone(),
            expected: target.sha256.clone(),
            actual: actual_sha,
        });
    }
    cancel_before_commit(target, paths, should_cancel)?;
    // Resolve the pack this install supersedes (if any) *before* the reference
    // moves, so its content id is still hashable from the old bytes. The new
    // bytes land in a different immutable object and so resolve to a different
    // content id, missing every content-addressed runtime cache on their own --
    // no invalidation needed for that. This id is purely so the *old*, now
    // unreferenced identity's resident state can be evicted promptly after
    // install to release memory, rather than waiting for the next idle unload.
    let previous_pack_content_id = existing_pack_content_id_for_eviction(paths);
    // The verified staging file is copied into an immutable content-addressed
    // object before the logical reference becomes visible. Existing objects are
    // never replaced, which removes the Windows same-path mmap failure mode.
    let admitted = match admit_model_content_into_root(
        &paths.partial_path,
        &models_root_for_paths(paths),
        target.expected_catalog_family_id.as_deref(),
    ) {
        Ok(admitted) => admitted,
        Err(error) => {
            cleanup_partial(paths);
            return Err(error);
        }
    };
    if admitted.digest() != target.sha256 || admitted.size_bytes() != target.size_bytes {
        return Err(PullError::ShaMismatch {
            path: admitted.object_path().to_path_buf(),
            expected: target.sha256.clone(),
            actual: admitted.digest().to_string(),
        });
    }
    ensure_catalog_family_matches_target(
        target,
        admitted.catalog_family_id(),
        admitted.object_path(),
    )?;
    let _ = fs::remove_file(&paths.partial_path);
    let _ = fs::remove_file(&paths.partial_meta_path);
    // A resume can switch from the chunked/parallel path (which persists
    // `partial_segments_meta_path`) to this single-stream success path once
    // the remaining bytes drop below the parallel-eligibility threshold; clean
    // it up here too so it cannot outlive the `.partial` file it describes.
    let _ = fs::remove_file(&paths.partial_segments_meta_path);
    let pack = write_installed_record(target, paths)?;
    if let Some(old_content_id) = previous_pack_content_id {
        evict_resident_runtime_caches_for_content_id(execution_services, &old_content_id);
    }
    progress(PullProgress::Installed {
        path: pack.path.clone(),
    });
    Ok(pack)
}

/// Resolves the content id of whatever pack currently sits at `paths.final_path`,
/// if any -- called before it is overwritten by an install/replace. Returns
/// `None` when there is nothing there yet (first install) or no identity can
/// be resolved (nothing meaningful to evict either way). `final_path` is
/// always a content-addressed object path *under this pull's own models
/// root*, so a sealed existing object answers from the digest in its path and
/// a re-install of an already installed pack pays no read of its bytes.
fn existing_pack_content_id_for_eviction(paths: &PullPaths) -> Option<String> {
    if !paths.final_path.exists() {
        return None;
    }
    let content_id =
        crate::models::runtime_cache_coordinator::pack_content_id_for_path_before_replace(
            &paths.final_path,
            &models_root_for_paths(paths),
        );
    crate::models::runtime_cache_coordinator::is_cacheable_pack_content_id(&content_id)
        .then_some(content_id)
}

/// Evicts `pack_content_id`'s resident state from the explicitly supplied
/// execution-service root.
///
/// This is a memory-reclaim step, not a correctness requirement: every one of
/// these caches is already content-addressed, so a request against the newly
/// installed bytes at this path naturally misses (a different content id) and
/// rebuilds on its own even if this eviction never ran. Called unconditionally
/// across every builtin family -- a `HashMap` removal for a content id that
/// family never cached is just a no-op lookup miss, so this does not need to
/// know which architecture the replaced pack belonged to.
pub(super) fn evict_resident_runtime_caches_for_content_id(
    execution_services: Option<&crate::NativeExecutionServices>,
    pack_content_id: &str,
) {
    if let Some(execution_services) = execution_services {
        execution_services.evict_prepared_runtime_content_id(pack_content_id);
    }
}

fn cancel_before_commit(
    target: &PullTarget,
    paths: &PullPaths,
    should_cancel: &impl Fn() -> bool,
) -> Result<(), PullError> {
    if should_cancel() {
        cleanup_partial(paths);
        return Err(PullError::Canceled {
            reference: target.pull.clone(),
        });
    }
    Ok(())
}

/// Whether the object this target would download is already in the store,
/// and is exactly the bytes the catalog names.
///
/// `final_path` is built from `target.sha256` under this pull's own models
/// root, so a *sealed* object found there has its digest pinned by the path,
/// its immutability pinned by the seal, and its provenance pinned by the
/// anchor (see `content_store`'s integrity chain and
/// `trusted_object_digest`'s `models_root` parameter): the match is a stat
/// for the size plus the seal-gated, anchor-gated path digest, with no read
/// of the bytes. Re-pulling an installed gigabyte pack must not cost a
/// gigabyte of hash. Anything the gate declines -- a lost seal, a layout the
/// parser does not recognise -- falls back to hashing the whole file, the
/// only way to prove identity for bytes nothing has pinned.
///
/// Either way the exact install-time verifier still runs before the object
/// stands in for a download: skipping the download on the strength of a
/// digest must not skip route selection or the family runtime contract. This
/// also upgrades objects admitted by older clients instead of reporting an
/// unusable legacy object as successfully installed.
pub(super) fn installed_matches(target: &PullTarget, paths: &PullPaths) -> Result<bool, PullError> {
    let Ok(metadata) = fs::metadata(&paths.final_path) else {
        return Ok(false);
    };
    if metadata.len() != target.size_bytes {
        return Ok(false);
    }
    let matched = match content_store::trusted_object_digest(
        &paths.final_path,
        metadata.permissions().readonly(),
        &models_root_for_paths(paths),
    ) {
        Some(digest) => digest == target.sha256,
        None => {
            let (size, sha) = file_size_and_sha256(&paths.final_path)?;
            size == target.size_bytes && sha == target.sha256
        }
    };
    if !matched {
        return Ok(false);
    }
    let verified = PackVerifier
        .verify_candidate(PackCandidate::new(&paths.final_path))
        .map_err(pack_verification_to_pull_error)?;
    ensure_catalog_family_matches_target(target, verified.catalog_family_id(), &paths.final_path)?;
    Ok(true)
}

fn ensure_catalog_family_matches_target(
    target: &PullTarget,
    actual_catalog_family_id: Option<&str>,
    path: &Path,
) -> Result<(), PullError> {
    ensure_catalog_family_matches(
        target.expected_catalog_family_id.as_deref(),
        actual_catalog_family_id,
        path,
    )
}

pub(super) fn ensure_catalog_family_matches(
    expected_catalog_family_id: Option<&str>,
    actual_catalog_family_id: Option<&str>,
    path: &Path,
) -> Result<(), PullError> {
    let Some(expected) = expected_catalog_family_id else {
        return Ok(());
    };
    match actual_catalog_family_id {
        Some(actual) if actual == expected => Ok(()),
        Some(actual) => Err(PullError::RuntimeValidation {
            path: path.to_path_buf(),
            reason: format!(
                "verified pack catalog family '{actual}' does not match signed catalog target family '{expected}'"
            ),
        }),
        None => Err(PullError::RuntimeValidation {
            path: path.to_path_buf(),
            reason: format!(
                "verified pack route has no canonical catalog family; expected '{expected}'"
            ),
        }),
    }
}

pub(super) fn write_installed_record(
    target: &PullTarget,
    paths: &PullPaths,
) -> Result<InstalledPack, PullError> {
    // Admission can precede the per-quant lock for local imports. If GC
    // won that race, never publish a ref to a missing object.
    let _commit = object_commit_lock(&paths.dir, &target.sha256)?;
    reject_symlink(&paths.final_path)?;
    let metadata = fs::symlink_metadata(&paths.final_path).map_err(|source| PullError::Io {
        path: paths.final_path.clone(),
        source,
    })?;
    if !metadata.is_file() || metadata.len() != target.size_bytes {
        return Err(PullError::UnsafeStoragePath {
            path: paths.final_path.clone(),
        });
    }
    let pack = InstalledPack {
        model_id: target.model_id.clone(),
        display_name: target.display_name.clone(),
        quant: target.quant.clone(),
        suffix: target.suffix.clone(),
        pull: target.pull.clone(),
        filename: target.filename.clone(),
        path: paths.final_path.clone(),
        url: target.url.clone(),
        hf_revision: target.hf_revision.clone(),
        sha256: target.sha256.clone(),
        size_bytes: target.size_bytes,
        installed_at_unix_seconds: unix_seconds_now(),
        source: target.source.clone(),
    };
    let json = serde_json::to_string_pretty(&pack).map_err(|source| PullError::SerializeMeta {
        path: paths.installed_meta_path.clone(),
        source,
    })?;
    write_json_atomic(&paths.installed_meta_path, &format!("{json}\n"))?;
    Ok(pack)
}

/// Full pre-install validation every model pack must pass after download (or
/// local import) and before it is committed into the local model store.
/// [`PackVerifier`] owns the single fail-closed gate: it checks the `.oasr` v1
/// package contract, validates the runtime source path, and then applies the
/// registry-owned runtime contract for the selected ASR or auxiliary family.
/// The individual checks remain exposed for callers that need one structural
/// or backend-specific preflight, but installation always uses this unified
/// verifier path.
///
/// Importer tests reuse this exact function so a pack a family importer can
/// build but `openasr pull` would reject can never ship.
pub fn preflight_model_pack_for_install(path: &Path) -> Result<(), PullError> {
    PackVerifier
        .verify_candidate(PackCandidate::new(path))
        .map(|_| ())
        .map_err(pack_verification_to_pull_error)
}

/// Stable, machine-readable evidence emitted by the exact install-time pack
/// verifier. Tooling may persist this receipt, but it is not itself an
/// execution capability: only the in-process `VerifiedPack` can authorize
/// install/runtime use.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPackPreflightReceipt {
    pub schema: String,
    pub content_id: String,
    pub size_bytes: u64,
    pub route: String,
    pub catalog_family_id: String,
    pub model_family: Option<String>,
    pub model_architecture: String,
    pub build_commit: Option<String>,
}

/// Run the client verifier once and project its proof into a data-only receipt
/// for release tooling. The digest and size come from the exact open mapping
/// that passed the package and runtime contracts, never from a later path
/// reopen.
pub fn preflight_model_pack_with_receipt(
    path: &Path,
) -> Result<ModelPackPreflightReceipt, PullError> {
    let verified = PackVerifier
        .verify_candidate(PackCandidate::new(path))
        .map_err(pack_verification_to_pull_error)?;
    let (route, catalog_family_id, model_family, model_architecture) = match verified.route() {
        PackRoute::Asr {
            model_family,
            model_architecture,
        } => {
            let catalog_family_id = crate::arch::OpenAsrArchitectureRegistry::with_builtins()
                .find_by_model_architecture(model_architecture)
                .map(|descriptor| descriptor.identity.catalog_family_id)
                .ok_or_else(|| PullError::RuntimeValidation {
                    path: path.to_path_buf(),
                    reason: format!(
                        "verified ASR architecture '{model_architecture}' has no canonical inventory row"
                    ),
                })?;
            (
                "asr".to_string(),
                catalog_family_id.to_string(),
                Some((*model_family).to_string()),
                (*model_architecture).to_string(),
            )
        }
        PackRoute::Aux {
            model_architecture, ..
        } => {
            let catalog_family_id =
                crate::models::aux_pack_registry::auxiliary_catalog_family_id(model_architecture)
                    .ok_or_else(|| PullError::RuntimeValidation {
                        path: path.to_path_buf(),
                        reason: format!(
                            "verified auxiliary architecture '{model_architecture}' has no canonical catalog family"
                        ),
                    })?;
            (
                "aux".to_string(),
                catalog_family_id.to_string(),
                None,
                model_architecture.clone(),
            )
        }
    };
    Ok(ModelPackPreflightReceipt {
        schema: "openasr.model-pack-preflight.v1".to_string(),
        content_id: verified.content_id().to_string(),
        size_bytes: verified.preflight().runtime_source().byte_len(),
        route,
        catalog_family_id,
        model_family,
        model_architecture,
        build_commit: verified
            .preflight()
            .metadata()
            .get_string(crate::ggml_runtime::OASR_METADATA_KEY_BUILD_COMMIT)
            .map(str::to_string),
    })
}

fn pack_verification_to_pull_error(error: PackVerificationError) -> PullError {
    let path = match &error {
        PackVerificationError::RuntimeSource { path, .. } => path.clone(),
        PackVerificationError::PackageContract { path, .. }
        | PackVerificationError::RuntimePreflight { path, .. }
        | PackVerificationError::RuntimeContract { path, .. } => path.clone(),
    };
    match error {
        PackVerificationError::PackageContract { reason, .. } => {
            PullError::GgufPreflight { path, reason }
        }
        PackVerificationError::RuntimeSource {
            source: crate::GgmlRuntimeSourcePathError::Probe(source),
            ..
        } => PullError::GgufPreflight {
            path,
            reason: source.to_string(),
        },
        other => PullError::RuntimeValidation {
            path,
            reason: other.to_string(),
        },
    }
}
