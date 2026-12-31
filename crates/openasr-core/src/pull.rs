use std::path::PathBuf;

use serde::{Deserialize, Serialize};

mod backend_download;
mod backend_gc;
mod backend_install;
mod backend_objects;
mod backend_preparation;
mod backend_verify;
mod download;
mod download_policy;
mod error;
mod http_download;
mod locks;
mod model_download;
mod model_install;
mod model_migration;
mod model_store;
mod parallel_download;
mod segment_worker;
mod storage;

pub use backend_download::{BackendFileFormat, preflight_backend_file};
pub use backend_gc::{
    BackendStoreGcReport, gc_backend_store, installed_backend_protected_bytes,
    list_installed_backend_packs, uninstall_backend_packs_for_vendor,
};
pub use backend_install::{install_backend_pack, install_backend_pack_from_local_path};
pub(crate) use backend_install::{install_backend_pack_locked, install_with_consent_locked};
pub(crate) use backend_objects::backend_download_plan;
pub use backend_objects::{BackendPackDownloadPlan, backend_pack_download_plan};
pub(crate) use backend_preparation::{
    PreparedBackendRuntimeObjects, PreparedQualificationArchive, PreparedQualificationArtifacts,
    PreparedQualificationFile, cached_backend_runtime_objects,
    prepare_backend_runtime_objects_from_local_path, prepare_backend_runtime_objects_locked,
    prepare_qualification_release_artifacts,
};
pub use backend_verify::{
    INSTALLED_BACKEND_SCHEMA_VERSION, InstalledBackend, InstalledBackendMaterializedFile,
    backend_artifact_fingerprint, read_and_verify_installed_backend,
    read_and_verify_installed_backend_for_activation, verify_installed_backend,
};
pub(crate) use backend_verify::{
    backend_install_hint_present, backend_pack_install_dir, backend_vendor_dirname,
    installed_backend_relative_path,
};
pub use error::PullError;
pub(crate) use locks::{BackendStoreMutationLock, PullLock, process_is_gone};
pub use model_download::{PullModelPackRequest, pull_model_pack};
pub use model_install::{
    ModelPackPreflightReceipt, install_catalog_model_pack_from_path,
    install_catalog_model_pack_from_path_with_execution_services, install_model_pack_from_path,
    install_model_pack_from_path_with_execution_services, preflight_model_pack_for_install,
    preflight_model_pack_with_receipt, resolve_catalog_model_pack_from_path,
};
pub use model_migration::{
    LegacyMigrationFailure, LegacyMigrationReport, migrate_legacy_model_store,
    migrate_model_store_at_startup,
};
pub use model_store::{
    DefaultPackPointer, default_pack_pointer_path, list_installed_packs,
    open_installed_content_lease, persist_default_pack_pointer, read_default_pack_pointer,
    remove_model_pack, remove_model_pack_with_execution_services, resolve_installed_pack_path,
    resolve_installed_pack_reference, resolve_installed_pack_reference_with_catalog,
};
pub(crate) use model_store::{lock_installed_pack, remove_locked};
pub use storage::available_disk_space_bytes;
pub(crate) use storage::{file_size_and_sha256, reject_qualification_file_links, reject_symlink};

// Preserve the existing facade paths even where callers use a more specific entry point.
#[allow(unused_imports)]
pub(crate) use backend_preparation::PreparedBackendRuntimeFile;
#[allow(unused_imports)]
pub use backend_verify::{
    InstalledBackendFile, InstalledBackendVerifyScope, verify_installed_backend_with_scope,
};

// Retain the private paths used by intra-doc links elsewhere in the crate.
#[cfg(doc)]
#[allow(unused_imports)]
use http_download::mirror_endpoint_for_current_url;
#[cfg(doc)]
#[allow(unused_imports)]
use model_install::resolve_catalog_pull_by_file_digest;

#[cfg(test)]
use crate::{
    CatalogPullRequest, QualificationArtifact, QualificationArtifactFormat,
    download_source::DownloadSource, http, resolve_catalog_pull,
};
#[cfg(test)]
use sha2::{Digest, Sha256};
#[cfg(test)]
use std::collections::BTreeSet;

#[cfg(test)]
use backend_download::{
    check_backend_head, download_backend_file, extract_backend_archive_with_expected_size,
    hashed_backend_image, pull_paths_for_backend_dest,
};
#[cfg(test)]
use backend_gc::protected_backend_roots_bytes;
#[cfg(test)]
use backend_install::{
    ConfirmedDownloads, backend_pack_staging_dir, install_backend_pack_with_client,
    retry_transient_io,
};
#[cfg(all(test, windows))]
use backend_install::{fs_remove_dir_all, promote_backend_directory_with};
#[cfg(test)]
use backend_objects::{backend_content_object_dir, ensure_backend_content_object_in};
#[cfg(test)]
use backend_preparation::{
    prepare_backend_runtime_objects_with_client, prepare_qualification_archive,
};
#[cfg(test)]
use backend_verify::materialized_tree_sha256;
#[cfg(test)]
use download::{
    DownloadedPartial, PartialMeta, ResumeState, download_response, prepare_partial_for_resume,
    write_partial_meta,
};
#[cfg(test)]
use download_policy::{
    DOWNLOAD_MAX_RETRIES, ImmediateClock, LowSpeedWindow, PullOptions, RecordingClock,
    SEGMENT_LOW_SPEED_ABSOLUTE_FLOOR_BYTES, SegmentLowSpeedWindow, SegmentThroughputReference,
    VirtualClock, is_retryable_download_error, is_source_fallback_error, retry_backoff,
    sleep_backoff,
};
#[cfg(test)]
use http_download::{
    ByteRange, DownloadClient, DownloadResponse, HTTP_CONNECT_TIMEOUT, RedirectCookie,
    capture_redirect_cookies, cookies_for_host, hf_token_allowed_for_host,
    modelscope_token_allowed, normalize_download_token, resolve_redirect_location,
};
#[cfg(all(test, unix))]
use locks::LOCK_STALE_AFTER;
#[cfg(test)]
use locks::{BackendInstallLock, lock_is_stale, lock_owner_is_gone};
#[cfg(test)]
use model_download::{
    pull_model_pack_with_client, pull_model_pack_with_client_and_cancel,
    pull_model_pack_with_client_parallel, pull_model_pack_with_client_sources_and_cancel,
    source_targets,
};
#[cfg(test)]
use model_install::{
    ensure_catalog_family_matches, installed_matches, verify_partial_and_install,
    write_installed_record,
};
#[cfg(test)]
use model_migration::read_legacy_record;
#[cfg(test)]
use model_store::find_installed_pack;
#[cfg(test)]
use parallel_download::{
    BoxedDownloadClient, PARALLEL_META_FORMAT, ParallelAttemptOutcome, ParallelDownloadConfig,
    SegmentedPartialMeta, download_parallel_attempt, parallel_download_eligible, segment_count,
    segment_range, write_partial_segments_meta,
};
#[cfg(test)]
use segment_worker::{SEGMENT_MAX_RETRIES, fetch_segment_with_retries};
#[cfg(all(test, windows))]
use storage::available_space_bytes;
#[cfg(test)]
use storage::{PullPaths, PullTarget, ensure_storage_dir_within_root, pull_paths};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "ts-export"), derive(ts_rs::TS))]
#[cfg_attr(
    any(test, feature = "ts-export"),
    ts(export_to = "generated/http-wire/")
)]
pub struct InstalledPack {
    pub model_id: String,
    pub display_name: String,
    pub quant: String,
    pub suffix: String,
    pub pull: String,
    pub filename: String,
    pub path: PathBuf,
    pub url: String,
    pub hf_revision: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub installed_at_unix_seconds: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PullProgress {
    UsingInstalled { path: PathBuf },
    DownloadStarted { bytes_total: u64, resume_from: u64 },
    Downloading { bytes_done: u64, bytes_total: u64 },
    Verifying { bytes_done: u64 },
    Installed { path: PathBuf },
}

#[cfg(test)]
#[path = "pull_tests.rs"]
mod tests;
