use std::{io, path::PathBuf};

use thiserror::Error;

use crate::content_store;

#[derive(Debug, Error)]
pub enum PullError {
    #[error("the verified backend download plan changed")]
    BackendPlanChanged,
    #[error("Model pack URL must use https://: {url}")]
    NonHttpsUrl { url: String },
    #[error("Invalid catalog pull target '{field}': {reason}")]
    InvalidTarget { field: &'static str, reason: String },
    #[error(
        "Backend '{backend_id}' requires OpenASR >= {min_cli_version} (this build is {current_cli_version}). Update OpenASR to install it."
    )]
    BackendRequiresNewerCli {
        backend_id: String,
        min_cli_version: String,
        current_cli_version: String,
    },
    #[error("Could not create OpenASR model directory '{path}': {source}")]
    CreateDir {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("Another pull is already writing '{path}'.")]
    LockHeld { path: PathBuf },
    #[error("Could not acquire pull lock '{path}': {source}")]
    LockIo {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error(
        "Insufficient free disk space under '{path}': need {needed_bytes} bytes, available {available_bytes} bytes"
    )]
    InsufficientSpace {
        path: PathBuf,
        needed_bytes: u64,
        available_bytes: u64,
    },
    #[error("Could not read or write model pack file '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error(
        "Model pack '{path}' is in use and cannot be replaced. Close OpenASR (and any app using this model), then try again."
    )]
    ModelInUse {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("Unsafe OpenASR model storage path rejected: {path}")]
    UnsafeStoragePath { path: PathBuf },
    #[error("Could not serialize pull metadata for '{path}': {source}")]
    SerializeMeta {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("Could not parse pull metadata '{path}': {source}")]
    ParseMeta {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("HTTP request failed for '{url}': {message}")]
    Http { url: String, message: String },
    #[error("HTTP response for '{url}' returned status {status}; expected 200 or 206")]
    UnexpectedStatus { url: String, status: u16 },
    #[error(
        "HTTP resume for '{url}' could not safely append, so the partial download was restarted"
    )]
    RestartedPartial { url: String },
    #[error(
        "Downloaded pack size mismatch for '{path}': expected {expected} bytes, got {actual} bytes"
    )]
    SizeMismatch {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },
    #[error("Downloaded pack sha256 mismatch for '{path}': expected {expected}, got {actual}")]
    ShaMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error(
        "Concurrent chunk fetch for '{url}' returned a different ETag than the first segment; the download was restarted"
    )]
    EtagChanged { url: String },
    #[error(
        "Downloaded segment [{start}-{end}] size mismatch for '{path}': expected {expected} bytes, got {actual}"
    )]
    SegmentSizeMismatch {
        path: PathBuf,
        start: u64,
        end: u64,
        expected: u64,
        actual: u64,
    },
    #[error(
        "Concurrent chunk fetch for '{url}' returned a Content-Range starting at a different offset than requested"
    )]
    SegmentRangeMismatch { url: String },
    #[error("Downloaded pack failed Rust-only GGUF preflight for '{path}': {reason}")]
    GgufPreflight { path: PathBuf, reason: String },
    #[error("Downloaded backend file failed binary preflight for '{path}': {reason}")]
    BackendFilePreflight { path: PathBuf, reason: String },
    #[error("Unexpected file in installed backend pack '{path}'")]
    UnexpectedInstalledBackendFile { path: PathBuf },
    #[error("Downloaded pack failed runtime path validation for '{path}': {reason}")]
    RuntimeValidation { path: PathBuf, reason: String },
    #[error("Installed model pack not found: {reference}")]
    NotInstalled { reference: String },
    #[error("Cannot delete the in-use '{vendor}' GPU acceleration pack; switch away first")]
    BackendPackInUse { vendor: String },
    #[error("Local GPU acceleration pack import rejected: {reason}")]
    BackendImportRejected { reason: String },
    #[error("Model pack pull was canceled: {reference}")]
    Canceled { reference: String },
    #[error("Model pack pull was paused: {reference}")]
    Paused { reference: String },
    #[error(transparent)]
    ContentStore(#[from] content_store::ContentStoreError),
    #[error(transparent)]
    Config(#[from] crate::config::ConfigError),
}
