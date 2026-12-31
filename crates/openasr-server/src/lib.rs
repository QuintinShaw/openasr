mod idle_activity;
mod model_admission;
mod realtime;
mod realtime_execution;
mod remote_runtime_policy;
mod routes;

pub(crate) use idle_activity::{
    IdleUnloadController, NativeActivityGuard, spawn_idle_unload_reaper,
};
pub use model_admission::NativeExecutionSupervisor;
pub(crate) use model_admission::{
    ModelSessionAdmissionError, ModelSessionPermit, NativeAdmissionKind,
};
pub(crate) use remote_runtime_policy::{
    CapabilityIntent, FileAdmit, OperatorRunRecord, PENDING_IDLE_SWITCH_MESSAGE, RemoteAdmitError,
    RemoteRuntimePolicy, SERVER_BUSY_MESSAGE, recommended_catalog_id_for_feature,
};
pub(crate) use routes::config::*;
pub(crate) use routes::history::*;
pub(crate) use routes::models_api::*;
pub(crate) use routes::pairing::*;
pub(crate) use routes::pull_jobs::*;
pub(crate) use routes::runtime_receipts::*;
pub(crate) use routes::transcription::*;
pub(crate) use routes::voice_id::*;

use std::{
    collections::{HashMap, HashSet},
    convert::Infallible,
    env,
    ffi::OsStr,
    fs,
    io::Write,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Extension, Json, Router,
    extract::Request,
    extract::{
        DefaultBodyLimit, Multipart, Path as AxumPath, Query, State,
        multipart::{Field, MultipartRejection},
    },
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{any, delete, get, patch, post, put},
    serve::Listener,
};
use futures_util::stream;
use openasr_core::api::backend::TranscriptionBackendCapabilities;
pub use openasr_core::pairing_safety_code_for_certificate_fingerprint;
use openasr_core::realtime::history::{DaemonHistoryEntry, DaemonHistoryStoreError};
use openasr_core::{
    AudioPreparationError, BackendKind, CatalogError, CatalogMirror, CatalogPullRequest,
    InstalledPack, LaunchPackRequest, LicenseClass, ModelCatalog, ModelInstallLicenseDecision,
    NativeExecutionServices, OpenAsrHomeError, PullError, PullModelPackRequest, PullProgress,
    QuantPreference, RealtimeBackendCapabilities, ResolvedCatalogPull,
    certificate_fingerprint_sha256, host_quant_recommendation_profile,
    install_catalog_model_pack_from_path_with_execution_services,
    install_model_pack_from_path_with_execution_services, list_installed_packs,
    load_local_catalog_file_with_identity, load_model_catalog, model_install_license_decision,
    native_runtime_realtime_capabilities_for_path,
    native_runtime_transcription_capabilities_for_path, openasr_home,
    resolve_catalog_model_pack_from_path, resolve_catalog_pull, resolve_installed_pack_reference,
    resolve_installed_pack_reference_with_catalog, resolve_launch_pack, resolve_runtime_catalog,
    runtime_registry,
};
use rcgen::{CertificateParams, KeyPair};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{Semaphore, watch},
    task,
};
use tokio_rustls::{TlsAcceptor, server::TlsStream};

// The `file` field of `/v1/audio/transcriptions` (and `/v1/audio/translations`)
// streams straight to a temp file in fixed-size chunks (see
// `write_upload_temp_file_streaming` in routes/transcription.rs), so memory use
// is O(chunk), not O(file); this ceiling is now just a finite abuse cap for a
// single request, not a memory guard. 2 GiB comfortably covers multi-hour
// uncompressed meeting recordings.
const MAX_TRANSCRIPTION_UPLOAD_BYTES: usize = 2 * 1024 * 1024 * 1024;
// Minimum free space the upload's temp volume must retain while an upload is
// streaming to disk. Checked periodically (see `DISK_SPACE_CHECK_INTERVAL_BYTES`)
// so a huge upload fails closed with a clear 507 instead of filling the disk;
// mirrors the headroom check `pull.rs` already does before downloading a model
// pack, via the shared `available_disk_space_bytes` probe.
const MIN_FREE_DISK_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;
// How often (in bytes written) to re-check free disk space while streaming an
// upload to its temp file: frequent enough to catch a disk filling up
// mid-upload, infrequent enough that the statvfs probe doesn't dominate I/O.
const DISK_SPACE_CHECK_INTERVAL_BYTES: u64 = 8 * 1024 * 1024;
use openasr_core::backend_distribution::SERVER_INSTANCE_TOKEN_ENV;
const MAX_CONCURRENT_PULL_JOBS_PER_HOME: usize = 1;
const PULL_JOB_PROGRESS_PERSIST_INTERVAL_BYTES: u64 = 8 * 1024 * 1024;
const PULL_JOB_PROGRESS_PERSIST_INTERVAL: Duration = Duration::from_secs(1);
#[cfg(test)]
pub(crate) const REMOTE_COMPUTE_HEADER: &str = "x-openasr-remote-compute";
#[cfg(test)]
pub(crate) const REMOTE_COMPUTE_CLIENT_VALUE: &str = "client";

static ATOMIC_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn app() -> Router {
    app_with_runtime(ServerRuntime::default())
}

pub fn app_with_runtime(runtime: ServerRuntime) -> Router {
    app_with_runtime_and_distribution(runtime, DistributionRuntime::default())
}

pub fn app_with_runtime_and_distribution(
    runtime: ServerRuntime,
    distribution_runtime: DistributionRuntime,
) -> Router {
    app_with_runtime_and_distribution_and_launch_options(
        runtime,
        distribution_runtime,
        ServerLaunchOptions::default(),
    )
}

pub fn app_with_runtime_and_distribution_and_launch_options(
    runtime: ServerRuntime,
    distribution_runtime: DistributionRuntime,
    launch_options: ServerLaunchOptions,
) -> Router {
    // Embedded routers have no serve() startup phase. An invalid binding may
    // still build a router, but must not be advertised as installed.
    let _ = runtime.validate();
    let idle_policy = launch_options.idle_unload_after;
    app_with_runtime_and_distribution_and_launch_options_and_idle_controller(
        runtime,
        distribution_runtime,
        launch_options,
        IdleUnloadController::new(idle_policy),
    )
}

fn app_with_runtime_and_distribution_and_launch_options_and_idle_controller(
    runtime: ServerRuntime,
    distribution_runtime: DistributionRuntime,
    launch_options: ServerLaunchOptions,
    idle_controller: IdleUnloadController,
) -> Router {
    let distribution = DistributionContext::with_execution_services(
        distribution_runtime,
        Arc::clone(runtime.native_execution.execution_services()),
    );
    distribution.log_restart_pending_pull_jobs();
    let auth = launch_options.auth.clone();
    let health_identity = ServerHealthIdentity::from_launch_options(launch_options);
    let start_identity = ServerStartIdentity::new();
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/catalog", get(catalog))
        .route("/v1/config", get(get_config).put(put_config))
        .route("/v1/capabilities", get(capabilities))
        .route("/v1/devices", get(devices))
        .route("/v1/runtime/receipts", get(runtime_receipts))
        .route("/v1/history", get(history_list))
        .route("/v1/history/{id}", get(history_get).delete(history_delete))
        .route(
            "/v1/history/{id}/speaker-assignments",
            put(history_assign_speakers),
        )
        .route(
            "/v1/history/{id}/transcript",
            post(history_replace_transcript),
        )
        .route(
            "/v1/voice-id/persons",
            get(list_persons).post(enroll_person),
        )
        .route(
            "/v1/voice-id/persons/{person_id}",
            get(get_person).patch(patch_person).delete(delete_person),
        )
        .route(
            "/v1/voice-id/persons/from-audio",
            post(enroll_person_from_source_audio),
        )
        .route(
            "/v1/voice-id/persons/{person_id}/samples/from-audio",
            post(add_sample_from_source_audio),
        )
        .route("/v1/voice-id/persons/{person_id}/samples", post(add_sample))
        .route(
            "/v1/voice-id/persons/{person_id}/consent/revoke",
            post(revoke_consent),
        )
        .route(
            "/v1/voice-id/samples/{sample_id}",
            patch(patch_sample).delete(delete_sample),
        )
        .route("/v1/voice-id/export", post(export_metadata))
        .route("/v1/models/local", get(local_models))
        .route("/v1/models/local/import", post(import_local_model))
        .route(
            "/v1/models/default",
            get(default_model)
                .post(set_default_model)
                .put(set_default_model),
        )
        .route(
            "/v1/models/default/idle-switch/cancel",
            post(cancel_idle_switch),
        )
        .route(
            "/v1/runtime/runs",
            get(list_operator_runs).delete(clear_operator_runs),
        )
        .route(
            "/v1/capabilities/requests",
            get(list_capability_requests).post(submit_capability_request),
        )
        .route(
            "/v1/capabilities/requests/approve",
            post(approve_capability_request),
        )
        .route("/v1/models/{id}", delete(delete_model))
        .route("/v1/models/{id}/pull", post(start_pull_job))
        .route("/v1/models/pulls", get(list_pull_jobs))
        .route("/v1/models/pull/{job_id}", get(pull_job))
        .route("/v1/models/pull/{job_id}/events", get(pull_job_events))
        .route("/v1/models/pull/{job_id}/cancel", post(cancel_pull_job))
        .route("/v1/models/pull/{job_id}/pause", post(pause_pull_job))
        .route("/v1/models/pull/{job_id}/resume", post(resume_pull_job))
        .route(
            "/v1/pairing/requests",
            post(create_pairing_request).get(list_pairing_requests),
        )
        .route(
            "/v1/pairing/requests/{request_id}/approve",
            post(approve_pairing_request),
        )
        .route(
            "/v1/pairing/requests/{request_id}",
            delete(reject_pairing_request),
        )
        .route(
            "/v1/pairing/requests/{request_id}/credential",
            get(get_pairing_credential),
        )
        .route("/v1/pairing/credentials", get(list_pairing_credentials))
        .route(
            "/v1/pairing/credentials/{device_id}",
            delete(revoke_pairing_credential),
        )
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/audio/precise-timeline", post(precise_timeline))
        .route(
            "/v1/audio/transcriptions/{id}/progress",
            get(transcription_progress_by_id),
        )
        .route(
            "/v1/audio/transcriptions/{id}/cancel",
            post(cancel_transcription_job),
        )
        .route(
            "/v1/audio/transcriptions/{id}/pause",
            post(pause_transcription_job),
        )
        .route(
            "/v1/audio/transcriptions/{id}/resume",
            post(resume_transcription_job),
        )
        .route("/v1/audio/translations", post(translations))
        .route("/v1/audio/realtime", any(realtime::websocket))
        .layer(middleware::from_fn_with_state(
            auth.clone(),
            require_server_auth,
        ))
        .layer(Extension(auth))
        .layer(Extension(health_identity))
        .layer(Extension(start_identity))
        .layer(Extension(distribution))
        .layer(Extension(idle_controller))
        .layer(DefaultBodyLimit::max(MAX_TRANSCRIPTION_UPLOAD_BYTES))
        .with_state(runtime)
}

pub async fn serve(addr: SocketAddr, runtime: ServerRuntime) -> anyhow::Result<()> {
    serve_with_launch_options(addr, runtime, ServerLaunchOptions::default()).await
}

pub async fn serve_with_launch_options(
    addr: SocketAddr,
    runtime: ServerRuntime,
    launch_options: ServerLaunchOptions,
) -> anyhow::Result<()> {
    serve_inner(addr, runtime, launch_options, None).await
}

/// Hosts that resolve a pack before calling the server must prepare storage
/// first. Consume the preparation at launch so the same boot never scans twice.
pub struct ServerStartup {
    home: PathBuf,
}

impl ServerStartup {
    pub fn prepare() -> anyhow::Result<Self> {
        Ok(Self::prepare_at(openasr_home()?))
    }

    fn prepare_at(home: PathBuf) -> Self {
        match openasr_core::migrate_model_store_at_startup(&home) {
            Ok(report) => {
                for failure in report.failures {
                    eprintln!(
                        "openasr-server: model store migration deferred for '{}': {}",
                        failure.path.display(),
                        failure.reason
                    );
                }
            }
            Err(error) => eprintln!("openasr-server: model store migration deferred: {error}"),
        }
        Self { home }
    }

    pub fn home(&self) -> &Path {
        &self.home
    }

    pub async fn serve(
        self,
        addr: SocketAddr,
        runtime: ServerRuntime,
        launch_options: ServerLaunchOptions,
    ) -> anyhow::Result<()> {
        serve_inner(addr, runtime, launch_options, Some(self)).await
    }
}

async fn serve_inner(
    addr: SocketAddr,
    runtime: ServerRuntime,
    launch_options: ServerLaunchOptions,
    startup: Option<ServerStartup>,
) -> anyhow::Result<()> {
    // Boot stage timing: each phase logged as its own timestamped line so a
    // slow daemon start (validate/bind/router-build) can be attributed to a
    // specific phase from `daemon.log` alone, instead of guessing from
    // wall-clock reads of surrounding, untimed events. Additive only -- the
    // existing "OpenASR server listening on ..." banners below are left
    // byte-for-byte unchanged, since `crates/openasr-cli/tests/cli.rs` waits
    // on that exact prefix and the desktop sidecar's readiness probe must keep
    // working unmodified.
    //
    // Listen and `/health` must succeed before optional GPU plugin load
    // (`ggml_runtime_info` / `ensure_backends_loaded`). CUDA and HIP are the
    // same signed-plugin path; a missing model pack is a normal start, and
    // plugin init is process-lifetime work, not model-bind work.
    let boot_started = Instant::now();
    // Host system facts (OS/CPU/RAM) -- diagnostics only, no user data -- so a
    // bug report's `daemon.log` + the desktop's `desktop.log` are enough to
    // triage without asking the reporter for their OS/CPU/RAM by hand. Cheap
    // and independent of optional GPU plugins, so it stays on the listen path.
    let stage_started = Instant::now();
    openasr_core::stage_timing::log_event(
        "server_boot",
        format_args!(
            "stage=host_system {}",
            openasr_core::host_system_boot_summary()
        ),
    );
    openasr_core::stage_timing::log_stage("server_boot", "host_system", stage_started.elapsed());
    let stage_started = Instant::now();
    validate_listen_security(addr, &launch_options)?;
    openasr_core::stage_timing::log_stage(
        "server_boot",
        "validate_listen_security",
        stage_started.elapsed(),
    );
    let stage_started = Instant::now();
    runtime.validate()?;
    openasr_core::stage_timing::log_stage(
        "server_boot",
        "runtime_validate",
        stage_started.elapsed(),
    );
    let stage_started = Instant::now();
    let home = match startup {
        Some(prepared) => prepared.home,
        None => ServerStartup::prepare()?.home,
    };
    let migration = openasr_core::default_selection::migrate_legacy_to_v2(&home)?;
    let projection = openasr_core::default_selection::repair_compat_projection(&home)?;
    if let openasr_core::default_selection::DefaultSelectionCommitOutcome::V2CommittedProjectionFailed {
        reason,
    } = &projection
    {
        eprintln!(
            "openasr-server: default V2 is valid but compatibility projection repair is pending: {reason}"
        );
    }
    openasr_core::stage_timing::log_event(
        "server_boot",
        format_args!(
            "stage=default_selection_migration migrated={}",
            migration.is_some()
        ),
    );
    openasr_core::stage_timing::log_stage(
        "server_boot",
        "default_selection_migration",
        stage_started.elapsed(),
    );
    let stage_started = Instant::now();
    let listener = TcpListener::bind(addr).await?;
    // Shadow the requested `addr` (which may be an OS-assigned wildcard like
    // `:0`) with the listener's actual bound address so everything below --
    // the "listening on" banners and the stage-timing "ready" event -- reports
    // the real, connectable port instead of echoing the CLI's `--addr` input
    // back verbatim.
    let addr = listener.local_addr()?;
    openasr_core::stage_timing::log_stage(
        "server_boot",
        "tcp_listener_bind",
        stage_started.elapsed(),
    );
    // Warm the daemon's default bound native model pack in the background,
    // right after bind succeeds -- deliberately after this line and before
    // anything below that could block, so it never gates bind/serve/health.
    // See `spawn_boot_native_warmup`'s doc comment for the dedup story with a
    // concurrent real WS attach.
    // The blocking activation task outlives a cancelled serve future. Closing
    // its receiver interrupts the wait for a native Warm reply, even when the
    // Tokio runtime is already shutting down. Other runtime clones are unbound.
    let (boot_lifetime, _serve_guard) = watch::channel(());
    let mut boot_runtime = runtime.clone();
    boot_runtime.native_execution.boot_lifetime = Some(boot_lifetime);
    drop(realtime::spawn_boot_native_warmup(
        boot_runtime,
        home.clone(),
    ));
    // `serve` owns this task; public router builders deliberately do not spawn
    // background work. A `never` policy waits for a later validated update.
    let idle_controller = IdleUnloadController::new(launch_options.idle_unload_after);
    let _idle_reaper = spawn_idle_unload_reaper(
        idle_controller.clone(),
        Arc::clone(runtime.native_execution.execution_services()),
    );
    match &launch_options.tls.clone() {
        ServerTlsConfig::Disabled => {
            let stage_started = Instant::now();
            let app = app_with_runtime_and_distribution_and_launch_options_and_idle_controller(
                runtime,
                DistributionRuntime::default(),
                launch_options,
                idle_controller.clone(),
            );
            openasr_core::stage_timing::log_stage(
                "server_boot",
                "router_build",
                stage_started.elapsed(),
            );
            openasr_core::stage_timing::log_event(
                "server_boot",
                format_args!(
                    "stage=ready total_ms={:.3} addr=http://{addr}",
                    boot_started.elapsed().as_secs_f64() * 1000.0
                ),
            );
            println!("OpenASR server listening on http://{addr}");
            drop(spawn_ggml_backend_boot_log(ggml_backend_boot_probe));
            axum::serve(listener, app).await?;
        }
        ServerTlsConfig::SelfSigned { subject_alt_names } => {
            let stage_started = Instant::now();
            let identity = load_or_generate_self_signed_tls_identity(
                subject_alt_names,
                launch_options.tls_identity_store.as_deref(),
            )?;
            openasr_core::stage_timing::log_stage(
                "server_boot",
                "tls_self_signed_identity",
                stage_started.elapsed(),
            );
            let mut launch_options = launch_options;
            launch_options.auth = launch_options.auth.with_pairing_safety_code(Some(
                pairing_safety_code_for_certificate_fingerprint(&identity.certificate_sha256),
            ));
            let stage_started = Instant::now();
            let app = app_with_runtime_and_distribution_and_launch_options_and_idle_controller(
                runtime,
                DistributionRuntime::default(),
                launch_options,
                idle_controller.clone(),
            );
            openasr_core::stage_timing::log_stage(
                "server_boot",
                "router_build",
                stage_started.elapsed(),
            );
            openasr_core::stage_timing::log_event(
                "server_boot",
                format_args!(
                    "stage=ready total_ms={:.3} addr=https://{addr}",
                    boot_started.elapsed().as_secs_f64() * 1000.0
                ),
            );
            println!(
                "OpenASR server listening on https://{addr} (certificate sha256:{}, pairing code {})",
                identity.certificate_sha256, identity.pairing_safety_code
            );
            drop(spawn_ggml_backend_boot_log(ggml_backend_boot_probe));
            axum::serve(TlsListener::new(listener, identity.acceptor), app).await?;
        }
    }
    Ok(())
}

/// Loads optional signed GPU plugins (CUDA/HIP/Vulkan via the same
/// `ggml_runtime_info` path) after the process is already listening.
/// CUDA and HIP are not special-cased: both are process-lifetime plugins
/// selected by the current `active.json`, independent of which model pack
/// is bound. Blocking the listen path on `ggml_cuda_init` / `LoadLibrary`
/// made `--no-model` start pay GPU init; the banner and `/health` must not
/// wait for that.
fn ggml_backend_boot_log_message(summary: &str) -> String {
    format!("stage=ggml_backend {summary}")
}

fn ggml_backend_boot_probe() -> String {
    let info = openasr_core::ggml_runtime_info();
    openasr_core::ggml_runtime_boot_summary(&info)
}

fn spawn_ggml_backend_boot_log(
    probe: impl FnOnce() -> String + Send + 'static,
) -> tokio::task::JoinHandle<String> {
    tokio::task::spawn_blocking(move || {
        let stage_started = Instant::now();
        let summary = probe();
        openasr_core::stage_timing::log_stage(
            "server_boot",
            "ggml_backend",
            stage_started.elapsed(),
        );
        let message = ggml_backend_boot_log_message(&summary);
        openasr_core::stage_timing::log_event("server_boot", format_args!("{message}"));
        message
    })
}

/// Validity window for a freshly generated self-signed TLS identity: long
/// enough that "expired, regenerate" is a rare, load-bearing rotation rather
/// than something routine daemon restarts would ever hit, short enough to
/// still be a believable server certificate lifetime (this mirrors the
/// ~397-day cap modern browsers/CAs enforce for publicly-trusted TLS server
/// certs -- nothing here is publicly trusted, but there is no reason to mint
/// something longer-lived).
const TLS_IDENTITY_VALIDITY_DAYS: i64 = 397;
/// Backdate `not_before` by this much so a client whose clock runs slightly
/// behind the server's still sees an already-valid certificate.
const TLS_IDENTITY_CLOCK_SKEW_BACKDATE_HOURS: i64 = 24;

#[derive(Clone)]
struct TlsIdentity {
    acceptor: TlsAcceptor,
    certificate_sha256: String,
    pairing_safety_code: String,
    #[cfg(test)]
    certificate_der: CertificateDer<'static>,
}

/// On-disk shape of a persisted self-signed TLS identity: the private key +
/// certificate DER, plus the metadata needed to decide whether it is still
/// usable without re-parsing X.509 fields. Stored as plain JSON like
/// `pairing-registry.json`; the private key field is the sensitive one,
/// which is why `persist_tls_identity` writes the file with owner-only
/// (0600) permissions from the moment it is created -- on unix, via
/// `openasr_core::write_owner_only_file_atomically`, there is no
/// group/other-readable window at any point, matching the pairing store and
/// API key store's convention for secret-bearing files under OPENASR_HOME.
/// Windows has no equivalent owner-only chmod here; the file relies on the
/// user profile directory's default ACL (see `write_owner_only_file_atomically`'s
/// unix-only permission step) -- tracked as a gap, not fixed by this PR.
#[derive(Debug, Serialize, Deserialize)]
struct PersistedTlsIdentity {
    subject_alt_names: Vec<String>,
    certificate_der: Vec<u8>,
    private_key_der: Vec<u8>,
    not_before_unix_secs: u64,
    not_after_unix_secs: u64,
}

/// Generates a brand new self-signed identity for `subject_alt_names` with no
/// persistence -- every call mints a fresh keypair+certificate. Used directly
/// by tests that want an ephemeral identity, and as the fallback inside
/// `load_or_generate_self_signed_tls_identity` when no store path is given.
fn self_signed_tls_identity(subject_alt_names: &[String]) -> anyhow::Result<TlsIdentity> {
    let (certificate_der, private_key_der, ..) =
        generate_self_signed_tls_material(subject_alt_names)?;
    tls_identity_from_der(certificate_der, private_key_der)
}

/// Generates a new self-signed keypair + certificate for `subject_alt_names`.
/// Returns the raw DER encodings (so callers can persist them) alongside the
/// validity window's Unix-epoch bounds (so callers can record expiry without
/// re-parsing the certificate's X.509 fields later).
fn generate_self_signed_tls_material(
    subject_alt_names: &[String],
) -> anyhow::Result<(Vec<u8>, Vec<u8>, u64, u64)> {
    let mut params = CertificateParams::new(subject_alt_names.to_vec())?;
    let now = OffsetDateTime::now_utc();
    let not_before = now - time::Duration::hours(TLS_IDENTITY_CLOCK_SKEW_BACKDATE_HOURS);
    let not_after = now + time::Duration::days(TLS_IDENTITY_VALIDITY_DAYS);
    params.not_before = not_before;
    params.not_after = not_after;
    let key = KeyPair::generate()?;
    let certificate_der = params.self_signed(&key)?.der().to_vec();
    let private_key_der = key.serialize_der();
    Ok((
        certificate_der,
        private_key_der,
        not_before.unix_timestamp() as u64,
        not_after.unix_timestamp() as u64,
    ))
}

/// Builds a `TlsIdentity` (fingerprint, pairing safety code, rustls acceptor)
/// from raw DER bytes, whether they were just generated or loaded back from
/// `persist_tls_identity`'s store file. The single place that turns key
/// material into a live rustls `ServerConfig`, so a persisted identity and a
/// freshly generated one are wired up identically.
fn tls_identity_from_der(
    certificate_der: Vec<u8>,
    private_key_der: Vec<u8>,
) -> anyhow::Result<TlsIdentity> {
    let certificate_der = CertificateDer::from(certificate_der);
    let private_key_der = PrivateKeyDer::from(PrivatePkcs8KeyDer::from(private_key_der));
    let certificate_sha256 = certificate_fingerprint_sha256(certificate_der.as_ref());
    let config = rustls::ServerConfig::builder_with_provider(openasr_core::tls_provider().into())
        .with_safe_default_protocol_versions()?
        .with_no_client_auth()
        .with_single_cert(vec![certificate_der.clone()], private_key_der)?;
    Ok(TlsIdentity {
        acceptor: TlsAcceptor::from(Arc::new(config)),
        pairing_safety_code: pairing_safety_code_for_certificate_fingerprint(&certificate_sha256),
        certificate_sha256,
        #[cfg(test)]
        certificate_der,
    })
}

/// Loads a persisted self-signed TLS identity from `store_path` (if given)
/// and reuses it when it is readable, was issued for the same
/// `subject_alt_names`, and has not expired -- otherwise generates a fresh
/// identity and persists it to `store_path` for next time. `store_path: None`
/// keeps the previous always-generate-in-memory behavior (used by tests and
/// any caller with no durable home to persist under).
///
/// This is what keeps a paired remote client's TOFU-pinned certificate
/// fingerprint (and the human-readable pairing safety code derived from it,
/// see `pairing_safety_code_for_certificate_fingerprint`) stable across the
/// daemon restarts the desktop app performs on every model switch: before
/// this, `serve_with_launch_options` minted a brand new keypair+certificate
/// on *every* start, so every restart rotated the identity out from under
/// already-paired clients and forced them to re-pair.
///
/// Fail-closed on a damaged store: a present-but-corrupt or
/// permission-denied file is never silently treated as "no identity yet" --
/// only a genuinely missing file is. Any other read/parse error, *and* a
/// present-and-well-formed-JSON-but-unusable DER payload (truncated/bit-flipped
/// key or certificate bytes that parse as JSON but fail to build into a
/// rustls `ServerConfig` -- see the `tls_identity_from_der` call below), falls
/// through to generating (and re-persisting) a fresh identity, logging why,
/// rather than risking a hard startup failure over a damaged on-disk keypair.
/// A missing file, or an expired/SAN-mismatched identity, are ordinary
/// rotation and are not logged as errors.
fn load_or_generate_self_signed_tls_identity(
    subject_alt_names: &[String],
    store_path: Option<&Path>,
) -> anyhow::Result<TlsIdentity> {
    let Some(store_path) = store_path else {
        return self_signed_tls_identity(subject_alt_names);
    };
    harden_tls_identity_store_dir_permissions(store_path);
    match load_persisted_tls_identity(store_path, subject_alt_names) {
        Ok(Some((certificate_der, private_key_der))) => {
            match tls_identity_from_der(certificate_der, private_key_der) {
                Ok(identity) => return Ok(identity),
                Err(error) => {
                    // Legitimate JSON envelope, but the DER payload inside it
                    // does not parse/build into a usable rustls keypair
                    // (truncated write, bit flip, hand-edited file). Treat
                    // exactly like corrupt JSON: log and regenerate below,
                    // rather than let the `?`-propagated error here fail
                    // serve's startup outright and require manual deletion of
                    // the store file to recover.
                    eprintln!(
                        "openasr-server: persisted TLS identity at {} did not load as a valid keypair/certificate ({error}); treating as corrupt and regenerating (paired remote clients will need to re-confirm the new fingerprint)",
                        store_path.display()
                    );
                }
            }
        }
        Ok(None) => {
            // Missing, expired, or issued for different subject alt names:
            // ordinary rotation, already logged (if interesting) by
            // load_persisted_tls_identity. Fall through to regenerate.
        }
        Err(error) => {
            eprintln!(
                "openasr-server: could not load persisted TLS identity from {} ({error}); regenerating a new identity (paired remote clients will need to re-confirm the new fingerprint)",
                store_path.display()
            );
        }
    }
    let (certificate_der, private_key_der, not_before_unix_secs, not_after_unix_secs) =
        generate_self_signed_tls_material(subject_alt_names)?;
    persist_tls_identity(
        store_path,
        subject_alt_names,
        &certificate_der,
        &private_key_der,
        not_before_unix_secs,
        not_after_unix_secs,
    );
    tls_identity_from_der(certificate_der, private_key_der)
}

/// Best-effort owner-only (0700) hardening of the directory that will hold
/// `store_path` (in practice `OPENASR_HOME`), applied unconditionally on
/// every load/generate call -- not just the first time the directory is
/// created -- so a directory that predates this PR (or was widened by some
/// other tool) gets tightened back up on the next daemon start rather than
/// staying at whatever mode `create_dir_all` + the process umask produced.
/// Creates the directory if it does not exist yet (the TLS identity store,
/// unlike the pairing/API-key stores, has no other writer upstream in the
/// boot sequence that is guaranteed to have created `OPENASR_HOME` first).
/// Never fails serve over this: a create or chmod failure is logged and
/// swallowed, matching every other persistence step in this module.
// On non-unix targets the `#[cfg(unix)]` chmod block below does not exist, so
// this early `return` becomes the function's last statement and clippy (on
// those targets only) reads it as needless; it stays required on unix to skip
// that block after a failed `create_dir_all`.
#[cfg_attr(not(unix), allow(clippy::needless_return))]
fn harden_tls_identity_store_dir_permissions(store_path: &Path) {
    let Some(parent) = store_path.parent() else {
        return;
    };
    if let Err(error) = fs::create_dir_all(parent) {
        eprintln!(
            "openasr-server: could not create {} to hold the TLS identity store ({error}); continuing (persistence may fail)",
            parent.display()
        );
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(error) = fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700)) {
            eprintln!(
                "openasr-server: could not tighten {} to owner-only (0700) permissions ({error}); continuing",
                parent.display()
            );
        }
    }
}

/// Returns `Ok(Some(..))` when `store_path` holds a still-usable identity for
/// `subject_alt_names`, `Ok(None)` when it is absent/expired/for different
/// names (normal, not-logged-as-error rotation), and `Err` when the file is
/// present but unreadable as a well-formed identity (corrupt JSON, empty key
/// material) -- the caller treats `Err` as a louder "this should not happen"
/// event distinct from routine rotation.
fn load_persisted_tls_identity(
    store_path: &Path,
    subject_alt_names: &[String],
) -> anyhow::Result<Option<(Vec<u8>, Vec<u8>)>> {
    let bytes = match fs::read(store_path) {
        Ok(bytes) => bytes,
        // Absent file = legitimately no persisted identity yet (fresh
        // install, or first ever --tls-self-signed run).
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        // Anything else (permission denied, I/O error) is NOT "no identity":
        // returning Err keeps the caller from treating a locked-out file as
        // license to silently mint (and overwrite) a new one without saying
        // why.
        Err(error) => return Err(error.into()),
    };
    let persisted: PersistedTlsIdentity = serde_json::from_slice(&bytes)?;
    if persisted.certificate_der.is_empty() || persisted.private_key_der.is_empty() {
        anyhow::bail!("persisted TLS identity has empty certificate or private key material");
    }
    if persisted.subject_alt_names != subject_alt_names {
        eprintln!(
            "openasr-server: persisted TLS identity at {} was issued for different subject alt names ({:?}, now requesting {:?}); rotating",
            store_path.display(),
            persisted.subject_alt_names,
            subject_alt_names
        );
        return Ok(None);
    }
    if unix_now_secs() >= persisted.not_after_unix_secs {
        eprintln!(
            "openasr-server: persisted TLS identity at {} expired (not_after unix {}); rotating",
            store_path.display(),
            persisted.not_after_unix_secs
        );
        return Ok(None);
    }
    Ok(Some((persisted.certificate_der, persisted.private_key_der)))
}

/// Persists `certificate_der`/`private_key_der` (plus the metadata needed to
/// validate reuse later) to `store_path`, atomically and with owner-only
/// (0600) permissions applied from the moment the temporary file is
/// created (on unix; see `openasr_core::write_owner_only_file_atomically`) --
/// this is the only place a self-signed TLS private key touches disk. Unlike
/// a plain atomic write followed by a post-rename `chmod`, there is no
/// window where the renamed file (or its temp-file predecessor) is
/// group/other readable: the raw PKCS8 key never sits on disk at a
/// permissive mode, even transiently. Best-effort: a write failure is logged
/// and otherwise swallowed (the freshly generated in-memory identity still
/// serves this boot; it simply will not survive the next restart), matching
/// `persist_pairing_credentials_locked`'s "never fail serve over a
/// persistence hiccup" posture.
fn persist_tls_identity(
    store_path: &Path,
    subject_alt_names: &[String],
    certificate_der: &[u8],
    private_key_der: &[u8],
    not_before_unix_secs: u64,
    not_after_unix_secs: u64,
) {
    let persisted = PersistedTlsIdentity {
        subject_alt_names: subject_alt_names.to_vec(),
        certificate_der: certificate_der.to_vec(),
        private_key_der: private_key_der.to_vec(),
        not_before_unix_secs,
        not_after_unix_secs,
    };
    match serde_json::to_vec_pretty(&persisted) {
        Ok(bytes) => {
            if let Err(error) = openasr_core::write_owner_only_file_atomically(store_path, &bytes) {
                eprintln!(
                    "openasr-server: could not persist TLS identity to {} (continuing without persistence; this identity will not survive a restart): {error}",
                    store_path.display()
                );
            }
        }
        Err(error) => {
            eprintln!(
                "openasr-server: could not serialize TLS identity (continuing without persistence): {error}"
            );
        }
    }
}

struct TlsListener {
    listener: TcpListener,
    acceptor: TlsAcceptor,
}

impl TlsListener {
    fn new(listener: TcpListener, acceptor: TlsAcceptor) -> Self {
        Self { listener, acceptor }
    }
}

impl Listener for TlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.listener.accept().await {
                Ok((stream, addr)) => match self.acceptor.accept(stream).await {
                    Ok(tls_stream) => return (tls_stream, addr),
                    Err(error) => {
                        eprintln!("OpenASR TLS handshake failed from {addr}: {error}");
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                },
                Err(error) => {
                    eprintln!("OpenASR TLS accept failed: {error}");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.listener.local_addr()
    }
}

/// Fail-closed bind policy for `serve`: loopback is unrestricted, non-loopback
/// requires device authentication, then TLS (unless the caller has explicitly
/// set `OPENASR_ALLOW_INSECURE_NON_LOOPBACK`). The TLS escape never waives
/// pairing.
fn validate_listen_security(
    addr: SocketAddr,
    launch_options: &ServerLaunchOptions,
) -> anyhow::Result<()> {
    validate_listen_security_with_escape(addr, launch_options, insecure_non_loopback_bind_allowed())
}

fn validate_listen_security_with_escape(
    addr: SocketAddr,
    launch_options: &ServerLaunchOptions,
    allow_insecure_non_loopback: bool,
) -> anyhow::Result<()> {
    if addr.ip().is_loopback() {
        return Ok(());
    }
    if !launch_options.auth.is_enabled() {
        anyhow::bail!(
            "OpenASR remote serve requires device authentication before binding a non-loopback address such as {addr}"
        );
    }
    if !launch_options.tls.is_enabled() {
        // Opt-in escape hatch for container / trusted-network deployments where an
        // OUTER boundary controls exposure (a Docker port-publish, a reverse proxy
        // terminating TLS, etc.). The default stays fail-closed; the desktop
        // pairing flow never sets this and always serves TLS. This escape hatch
        // only waives TLS; device authentication remains mandatory above.
        if allow_insecure_non_loopback {
            eprintln!(
                "openasr-server: WARNING — binding non-loopback {addr} WITHOUT TLS because OPENASR_ALLOW_INSECURE_NON_LOOPBACK is set. Traffic is UNENCRYPTED; only do this behind a trusted boundary (container / reverse proxy)."
            );
            return Ok(());
        }
        anyhow::bail!(
            "OpenASR HTTP serve is local-only until TLS/WSS remote serving is enabled; bind a loopback address such as 127.0.0.1 instead of {addr} (or, only for a trusted/container deployment, set OPENASR_ALLOW_INSECURE_NON_LOOPBACK=1)"
        );
    }
    Ok(())
}

fn insecure_non_loopback_bind_allowed() -> bool {
    std::env::var("OPENASR_ALLOW_INSECURE_NON_LOOPBACK")
        .map(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

#[derive(Debug, Clone, Default)]
pub struct ServerLaunchOptions {
    pub instance_token: Option<String>,
    pub auth: ServerAuth,
    pub tls: ServerTlsConfig,
    /// Resolved `idle_unload` threshold (see
    /// `openasr_core::config::IdleUnloadPolicy::idle_threshold`). `None` is
    /// the default and represents `never`; `serve` starts a dormant reaper so
    /// a validated config update can enable it, while router builders do not.
    pub idle_unload_after: Option<Duration>,
    /// Where to persist (and load back) the self-signed TLS private key +
    /// certificate across restarts -- see
    /// `load_or_generate_self_signed_tls_identity`. `None` keeps the
    /// pre-persistence behavior of generating a brand new identity on every
    /// `serve_with_launch_options` call; only a caller that sets this (the
    /// CLI, to `OPENASR_HOME/tls-identity.json`, alongside
    /// `pairing-registry.json`) gets an identity that survives a restart.
    /// No-op when `tls` is `ServerTlsConfig::Disabled`.
    pub tls_identity_store: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ServerTlsConfig {
    #[default]
    Disabled,
    SelfSigned {
        subject_alt_names: Vec<String>,
    },
}

impl ServerTlsConfig {
    pub fn self_signed(subject_alt_names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let subject_alt_names = subject_alt_names
            .into_iter()
            .map(Into::into)
            .map(|name| name.trim().to_string())
            .filter(|name| !name.is_empty())
            .collect::<Vec<_>>();
        Self::SelfSigned {
            subject_alt_names: if subject_alt_names.is_empty() {
                vec!["localhost".to_string()]
            } else {
                subject_alt_names
            },
        }
    }

    fn is_enabled(&self) -> bool {
        matches!(self, Self::SelfSigned { .. })
    }
}

#[derive(Debug, Clone)]
pub struct ServerAuth {
    mode: ServerAuthMode,
    pairing: Arc<Mutex<PairingRegistry>>,
    pairing_safety_code: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ServerAuthMode {
    Disabled,
    StaticBearer { token_hashes: HashSet<String> },
    Pairing { admin_token_hash: String },
}

impl Default for ServerAuth {
    fn default() -> Self {
        Self::disabled()
    }
}

impl ServerAuth {
    pub fn disabled() -> Self {
        Self {
            mode: ServerAuthMode::Disabled,
            pairing: Arc::new(Mutex::new(PairingRegistry::default())),
            pairing_safety_code: None,
        }
    }

    pub fn bearer(token: impl Into<String>) -> Self {
        let token = token.into().trim().to_string();
        if token.is_empty() {
            return Self::disabled();
        }
        Self::from_token_hashes([bearer_token_hash(&token)])
    }

    /// Enforces one of a set of pre-hashed bearer tokens (SHA-256 hex, matching
    /// `bearer_token_hash`). Used to wire the CLI's persisted API-key store
    /// (`openasr apikey create/list/revoke`, see `openasr_core::apikeys`) --
    /// only hashes ever cross the store/serve boundary, never plaintext keys.
    /// An empty set of hashes disables auth (loopback stays key-free by
    /// default until at least one key exists).
    pub fn from_token_hashes(token_hashes: impl IntoIterator<Item = String>) -> Self {
        let token_hashes: HashSet<String> = token_hashes
            .into_iter()
            .map(|hash| hash.trim().to_ascii_lowercase())
            .filter(|hash| !hash.is_empty())
            .collect();
        if token_hashes.is_empty() {
            return Self::disabled();
        }
        Self {
            mode: ServerAuthMode::StaticBearer { token_hashes },
            pairing: Arc::new(Mutex::new(PairingRegistry::default())),
            pairing_safety_code: None,
        }
    }

    pub fn pairing(admin_token: impl Into<String>) -> Self {
        Self::pairing_with_safety_code(admin_token, None::<String>)
    }

    pub fn pairing_with_safety_code(
        admin_token: impl Into<String>,
        safety_code: Option<impl Into<String>>,
    ) -> Self {
        let admin_token = admin_token.into().trim().to_string();
        if admin_token.is_empty() {
            return Self::disabled();
        }
        Self {
            mode: ServerAuthMode::Pairing {
                admin_token_hash: bearer_token_hash(&admin_token),
            },
            pairing: Arc::new(Mutex::new(PairingRegistry::default())),
            pairing_safety_code: safety_code
                .map(Into::into)
                .map(|code| code.trim().to_string())
                .filter(|code| !code.is_empty()),
        }
    }

    fn with_pairing_safety_code(mut self, safety_code: Option<String>) -> Self {
        if self.is_pairing_enabled() {
            self.pairing_safety_code = safety_code
                .map(|code| code.trim().to_string())
                .filter(|code| !code.is_empty());
        }
        self
    }

    /// Bind the pairing registry to a persistent JSON store at `path`. Existing
    /// device credentials + revocation state are loaded immediately, and later
    /// approve/revoke mutations are persisted, so paired devices and revocations
    /// survive the remote-server restarts the desktop performs on every daemon
    /// start. Only the credentials map (token *hashes*, never plaintext) is
    /// persisted; pending requests and one-time claims stay in memory. No-op
    /// unless pairing is enabled.
    pub fn with_pairing_store(self, path: PathBuf) -> Self {
        if self.is_pairing_enabled() {
            match load_pairing_credentials(&path) {
                Ok(credentials) => {
                    let mut pairing = self.lock_pairing();
                    for credential in credentials {
                        pairing
                            .credentials
                            .insert(credential.device_id.clone(), credential);
                    }
                    // Enable persistence only after a CLEAN load, so a later
                    // approve/revoke can never overwrite an unreadable file.
                    pairing.store_path = Some(path);
                }
                Err(error) => {
                    // Do NOT silently wipe a corrupt/tampered registry: keep the
                    // file for recovery and refuse to persist over it (store_path
                    // stays None) — degrade to "no paired devices this run" rather
                    // than permanent data loss.
                    eprintln!(
                        "openasr-server: refusing to load/persist pairing registry at {} (continuing with no paired devices): {error}",
                        path.display()
                    );
                }
            }
        }
        self
    }

    /// Lock the pairing registry, recovering from a poisoned mutex instead of
    /// crashing. A poisoned lock means some prior holder panicked while holding
    /// it; the registry is a plain device/request map whose mutations
    /// (insert/remove/get_mut/retain) cannot leave it memory-unsafe, so a single
    /// panicked operation must not permanently take down (DoS) every future
    /// pairing request — the server-wide blast radius `expect` previously had.
    fn lock_pairing(&self) -> std::sync::MutexGuard<'_, PairingRegistry> {
        self.pairing
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn is_enabled(&self) -> bool {
        !matches!(self.mode, ServerAuthMode::Disabled)
    }

    fn is_pairing_enabled(&self) -> bool {
        matches!(self.mode, ServerAuthMode::Pairing { .. })
    }

    fn allows_unauthenticated_pair_request(&self, method: &axum::http::Method, path: &str) -> bool {
        if !self.is_pairing_enabled() {
            return false;
        }
        (*method == axum::http::Method::POST && path == "/v1/pairing/requests")
            || (*method == axum::http::Method::GET
                && path.starts_with("/v1/pairing/requests/")
                && path.ends_with("/credential"))
    }

    fn authorizes(&self, headers: &axum::http::HeaderMap) -> bool {
        match &self.mode {
            ServerAuthMode::Disabled => true,
            ServerAuthMode::StaticBearer { token_hashes } => header_bearer_token(headers)
                .is_some_and(|token| token_hashes.contains(&bearer_token_hash(token))),
            ServerAuthMode::Pairing { admin_token_hash } => header_bearer_token(headers)
                .is_some_and(|token| {
                    let token_hash = bearer_token_hash(token);
                    token_hash == *admin_token_hash
                        || self.pairing_authorizes_token_hash(&token_hash)
                }),
        }
    }

    fn authorizes_pairing_admin(&self, headers: &axum::http::HeaderMap) -> bool {
        let ServerAuthMode::Pairing { admin_token_hash } = &self.mode else {
            return false;
        };
        header_bearer_token(headers)
            .is_some_and(|token| bearer_token_hash(token) == *admin_token_hash)
    }

    fn authorizes_remote_compute_client(&self, headers: &axum::http::HeaderMap) -> bool {
        if !self.is_pairing_enabled() {
            return false;
        }
        header_bearer_token(headers)
            .is_some_and(|token| self.pairing_authorizes_token_hash(&bearer_token_hash(token)))
    }

    fn create_pairing_request(
        &self,
        device_name: impl Into<String>,
    ) -> Result<PairingRequestView, PairingError> {
        if !self.is_pairing_enabled() {
            return Err(PairingError::Disabled);
        }
        let device_name = normalized_device_name(device_name.into())?;
        let record = PairingRequestRecord {
            request_id: random_hex(16).map_err(|_| PairingError::Random)?,
            device_name,
            created_at_unix_secs: unix_now_secs(),
            safety_code: self.pairing_safety_code.clone(),
        };
        let view = PairingRequestView::from(&record);
        self.lock_pairing()
            .pending
            .insert(record.request_id.clone(), record);
        Ok(view)
    }

    fn pending_pairing_requests(&self) -> Result<Vec<PairingRequestView>, PairingError> {
        if !self.is_pairing_enabled() {
            return Err(PairingError::Disabled);
        }
        let mut requests: Vec<_> = self
            .lock_pairing()
            .pending
            .values()
            .map(PairingRequestView::from)
            .collect();
        requests.sort_by_key(|request| request.created_at_unix_secs);
        Ok(requests)
    }

    fn approve_pairing_request(
        &self,
        request_id: &str,
    ) -> Result<PairingApprovalView, PairingError> {
        if !self.is_pairing_enabled() {
            return Err(PairingError::Disabled);
        }
        let request_id = normalize_pairing_request_id(request_id)?;
        let mut pairing = self.lock_pairing();
        let request = pairing
            .pending
            .remove(&request_id)
            .ok_or(PairingError::NotFound)?;
        let bearer_token = format!("oasr_{}", random_hex(32).map_err(|_| PairingError::Random)?);
        let credential = DeviceCredentialRecord {
            device_id: random_hex(12).map_err(|_| PairingError::Random)?,
            device_name: request.device_name,
            token_hash: bearer_token_hash(&bearer_token),
            issued_at_unix_secs: unix_now_secs(),
            last_seen_unix_secs: None,
            revoked: false,
        };
        let claim = PairingCredentialView::from_record(&credential, bearer_token);
        let view = PairingApprovalView::from_record(&credential);
        pairing.credential_claims.insert(request_id, claim);
        pairing
            .credentials
            .insert(credential.device_id.clone(), credential);
        persist_pairing_credentials_locked(&pairing);
        Ok(view)
    }

    fn reject_pairing_request(&self, request_id: &str) -> Result<bool, PairingError> {
        if !self.is_pairing_enabled() {
            return Err(PairingError::Disabled);
        }
        let request_id = normalize_pairing_request_id(request_id)?;
        let mut pairing = self.lock_pairing();
        Ok(pairing.pending.remove(&request_id).is_some())
    }

    fn paired_devices(&self) -> Result<Vec<PairingDeviceView>, PairingError> {
        if !self.is_pairing_enabled() {
            return Err(PairingError::Disabled);
        }
        let mut devices: Vec<_> = self
            .lock_pairing()
            .credentials
            .values()
            .filter(|credential| !credential.revoked)
            .map(PairingDeviceView::from)
            .collect();
        devices.sort_by_key(|device| device.issued_at_unix_secs);
        Ok(devices)
    }

    fn pairing_credential(&self, request_id: &str) -> Result<PairingCredentialState, PairingError> {
        if !self.is_pairing_enabled() {
            return Err(PairingError::Disabled);
        }
        let request_id = normalize_pairing_request_id(request_id)?;
        let mut pairing = self.lock_pairing();
        if pairing.pending.contains_key(&request_id) {
            return Ok(PairingCredentialState::Pending);
        }
        // One-time: consume the plaintext claim on first successful fetch so the
        // bearer token cannot be re-fetched/replayed and does not linger in
        // server memory after delivery.
        if let Some(claim) = pairing.credential_claims.remove(&request_id) {
            return Ok(PairingCredentialState::Ready(claim));
        }
        Err(PairingError::NotFound)
    }

    fn revoke_pairing_credential(&self, device_id: &str) -> Result<bool, PairingError> {
        if !self.is_pairing_enabled() {
            return Err(PairingError::Disabled);
        }
        let device_id = normalize_pairing_device_id(device_id)?;
        let mut pairing = self.lock_pairing();
        let Some(credential) = pairing.credentials.get_mut(&device_id) else {
            return Ok(false);
        };
        credential.revoked = true;
        pairing
            .credential_claims
            .retain(|_, claim| claim.device_id != device_id);
        persist_pairing_credentials_locked(&pairing);
        Ok(true)
    }

    fn pairing_authorizes_token_hash(&self, token_hash: &str) -> bool {
        let mut pairing = self.lock_pairing();
        let Some(credential) = pairing
            .credentials
            .values_mut()
            .find(|credential| !credential.revoked && credential.token_hash == token_hash)
        else {
            return false;
        };
        credential.last_seen_unix_secs = Some(unix_now_secs());
        true
    }

    fn pairing_device_id_for_headers(&self, headers: &axum::http::HeaderMap) -> Option<String> {
        if !self.is_pairing_enabled() || self.authorizes_pairing_admin(headers) {
            return None;
        }
        let token = header_bearer_token(headers)?;
        let token_hash = bearer_token_hash(token);
        let pairing = self.lock_pairing();
        pairing
            .credentials
            .values()
            .find(|credential| !credential.revoked && credential.token_hash == token_hash)
            .map(|credential| credential.device_id.clone())
    }
}

fn header_bearer_token(headers: &axum::http::HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
}

fn bearer_token_hash(token: &str) -> String {
    let digest = Sha256::digest(token.as_bytes());
    hex_encode(&digest)
}

fn random_hex(byte_count: usize) -> Result<String, getrandom::Error> {
    let mut bytes = vec![0; byte_count];
    getrandom::fill(&mut bytes)?;
    Ok(hex_encode(&bytes))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ServerHealthIdentity {
    server_version: &'static str,
    pid: u32,
    instance_token: Option<String>,
}

impl ServerHealthIdentity {
    fn from_launch_options(launch_options: ServerLaunchOptions) -> Self {
        Self {
            server_version: env!("CARGO_PKG_VERSION"),
            pid: std::process::id(),
            instance_token: resolve_instance_token(launch_options.instance_token),
        }
    }
}

/// Non-secret identity for one router/daemon start. This is intentionally
/// separate from the legacy supervised-daemon instance token: the token is a
/// readiness-control secret and must never be copied into diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ServerStartIdentity {
    pub(crate) pid: u32,
    pub(crate) nonce: Option<String>,
    pub(crate) started_at_unix_secs: Option<u64>,
}

impl ServerStartIdentity {
    fn new() -> Self {
        Self {
            pid: std::process::id(),
            nonce: random_hex(16).ok(),
            started_at_unix_secs: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .map(|duration| duration.as_secs()),
        }
    }
}

fn resolve_instance_token(launch_option: Option<String>) -> Option<String> {
    env::var(SERVER_INSTANCE_TOKEN_ENV)
        .ok()
        .filter(|value| !value.is_empty())
        .or_else(|| launch_option.filter(|value| !value.is_empty()))
}

/// Process-wide active-runtime publication slot shared by every
/// [`ServerRuntime`] clone.
///
/// The requested path and the active binding are deliberately distinct. A
/// fresh process may discover a durable V2 request, but it is not active until
/// startup re-verifies and re-attests it. Set-default publishes an attested
/// identity with one non-fallible pointer exchange only after V2 commits.
#[derive(Clone)]
pub struct ActiveRuntimeSlot {
    inner: Arc<RwLock<ActiveRuntimeSlotState>>,
    /// Excludes activation from new session admission. Activation takes the
    /// write side before checking existing sessions; admissions share the read
    /// side while obtaining their model permits. Readers must not reject each
    /// other as a model switch (for example, the two tracks of a meeting).
    /// Both sides still close the durable-commit versus live-publication race.
    activation_barrier: Arc<RwLock<()>>,
    /// Test-only failpoint honored inside the shipped
    /// [`crate::realtime::probe_native_activation`]. Production leaves this
    /// unset so live warmup runs.
    activation_probe_failpoint: Arc<RwLock<Option<Result<(), String>>>>,
    activation_failpoint: Arc<RwLock<Option<ModelActivationFailpoint>>>,
    #[cfg(test)]
    activation_materialization_gate: Arc<std::sync::Mutex<Option<ActivationMaterializationGate>>>,
    #[cfg(test)]
    forbid_served_pack_resolution: Arc<AtomicBool>,
    /// Set when boot warmup could not attest the launch pack. `/health`
    /// surfaces this as `status != "ok"` so a swallowed log is not the only
    /// signal (`openasr serve --model` with no durable V2 used to do that).
    launch_attestation_failed: Arc<AtomicBool>,
    pending_boot_attestations: Arc<AtomicU64>,
}

#[cfg(test)]
struct ActivationMaterializationGate {
    entered: tokio::sync::oneshot::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
}

/// Covers the entire boot task, including queued work and pack verification,
/// before the inner native warmup lease exists. It is deliberately separate
/// from the activation busy gate so boot cannot block its own transaction.
pub(crate) struct BootAttestationGuard(Arc<AtomicU64>);

impl Drop for BootAttestationGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelActivationFailpoint {
    PackVerification,
    CandidateResolution,
    QuoteObservation,
    BrokerReservation,
    NativeMaterialization,
    FirstComputeAttestation,
    Reconciliation,
    V2StagingWrite,
    V2StagingSync,
    AtomicBeforeReplace,
    AtomicAfterReplace,
    DurableCommitBeforeLivePublish,
}

impl ModelActivationFailpoint {
    const fn label(self) -> &'static str {
        match self {
            Self::PackVerification => "pack-verification",
            Self::CandidateResolution => "candidate-resolution",
            Self::QuoteObservation => "quote-observation",
            Self::BrokerReservation => "broker-reservation",
            Self::NativeMaterialization => "native-materialization",
            Self::FirstComputeAttestation => "first-compute-attestation",
            Self::Reconciliation => "reconciliation",
            Self::V2StagingWrite => "v2-staging-write",
            Self::V2StagingSync => "v2-staging-sync",
            Self::AtomicBeforeReplace => "atomic-before-replace",
            Self::AtomicAfterReplace => "atomic-after-replace",
            Self::DurableCommitBeforeLivePublish => "durable-commit-before-live-publish",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveRuntimeBinding {
    path: PathBuf,
    attested_identity: Option<openasr_core::DefaultModelActivationIdentity>,
}

impl ActiveRuntimeBinding {
    fn residency_key(&self) -> idle_activity::NativeRuntimeResidencyKey {
        self.attested_identity.as_ref().map_or_else(
            || idle_activity::NativeRuntimeResidencyKey::legacy_path(&self.path),
            |identity| {
                idle_activity::NativeRuntimeResidencyKey::attested(identity.pack_content_id())
            },
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveRuntimeSlotState {
    requested_path: Option<PathBuf>,
    active: Option<ActiveRuntimeBinding>,
    /// Monotonic process-local publication generation. A request may inspect
    /// an active path before doing expensive audio/model preparation, but it
    /// may only acquire a native session permit if this generation is still
    /// current while holding `activation_barrier`. This closes the otherwise
    /// possible stale-path admission race across a model activation.
    generation: u64,
    verified_file: Option<ServedPackFileStamp>,
}

/// Cheap generation check for health, not a proof for compute admission.
/// Unix ctime catches in-place changes even when mtime is restored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ServedPackFileStamp {
    #[cfg(unix)]
    inode: (u64, u64),
    #[cfg(unix)]
    change_time: (i64, i64),
    #[cfg(unix)]
    modified_time: (i64, i64),
    #[cfg(unix)]
    len: u64,
    #[cfg(not(unix))]
    identity: openasr_core::StrongFileIdentity,
}

impl ServedPackFileStamp {
    fn read(path: &Path) -> Option<Self> {
        let metadata = std::fs::metadata(path).ok()?;
        if !metadata.is_file() {
            return None;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Some(Self {
                inode: (metadata.dev(), metadata.ino()),
                change_time: (metadata.ctime(), metadata.ctime_nsec()),
                modified_time: (metadata.mtime(), metadata.mtime_nsec()),
                len: metadata.len(),
            })
        }
        #[cfg(not(unix))]
        {
            let file = std::fs::File::open(path).ok()?;
            let metadata = file.metadata().ok()?;
            Some(Self {
                identity: openasr_core::StrongFileIdentity::of_file(&file, &metadata)?,
            })
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ActiveRuntimeSnapshot {
    generation: u64,
    path: PathBuf,
    residency_key: idle_activity::NativeRuntimeResidencyKey,
    verified_file: Option<ServedPackFileStamp>,
}

pub(crate) struct AdmittedNativeExecution {
    permit: ModelSessionPermit,
    activity: NativeActivityGuard,
}

impl AdmittedNativeExecution {
    pub(crate) fn into_parts(self) -> (ModelSessionPermit, NativeActivityGuard) {
        (self.permit, self.activity)
    }
}

impl ActiveRuntimeSnapshot {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn residency_key(&self) -> &idle_activity::NativeRuntimeResidencyKey {
        &self.residency_key
    }
}

/// Served pack whose GGUF metadata currently verifies. Identity surfaces
/// (`/v1/models`, `/v1/models/default`, `/v1/capabilities`,
/// compute admission) read this instead of a raw slot path.
pub(crate) struct ServedNativePack {
    pub snapshot: ActiveRuntimeSnapshot,
    pub identity: openasr_core::NativeRuntimeModelIdentity,
    pub adapter: openasr_core::NativeRuntimeModelAdapter,
}

impl std::fmt::Debug for ActiveRuntimeSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActiveRuntimeSlot")
            .field("requested", &self.requested_path())
            .field("active", &self.current())
            .finish()
    }
}

impl PartialEq for ActiveRuntimeSlot {
    fn eq(&self, other: &Self) -> bool {
        *self.lock_read() == *other.lock_read()
    }
}

impl Eq for ActiveRuntimeSlot {}

impl Default for ActiveRuntimeSlot {
    fn default() -> Self {
        Self::from(None)
    }
}

impl From<Option<PathBuf>> for ActiveRuntimeSlot {
    fn from(path: Option<PathBuf>) -> Self {
        // Existing embedded callers pass an already-bound path. Daemon startup
        // uses `requested` below so durable intent is never mistaken for live
        // process memory.
        let active = path.clone().map(|path| ActiveRuntimeBinding {
            path,
            attested_identity: None,
        });
        Self {
            inner: Arc::new(RwLock::new(ActiveRuntimeSlotState {
                requested_path: path,
                active,
                generation: 0,
                verified_file: None,
            })),
            activation_barrier: Arc::new(RwLock::new(())),
            activation_probe_failpoint: Arc::new(RwLock::new(None)),
            activation_failpoint: Arc::new(RwLock::new(None)),
            #[cfg(test)]
            activation_materialization_gate: Arc::default(),
            #[cfg(test)]
            forbid_served_pack_resolution: Arc::default(),
            launch_attestation_failed: Arc::new(AtomicBool::new(false)),
            pending_boot_attestations: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl ActiveRuntimeSlot {
    /// Constructs the daemon's startup state from durable requested intent.
    ///
    /// [`Self::current`] stays empty until reactivation attests the live
    /// runtime. [`Self::served_pack_path`] still returns this path: served
    /// identity is the verified pack this process will run, not whether
    /// weights are resident. Idle unload must not clear it.
    pub fn requested(path: Option<PathBuf>) -> Self {
        Self {
            inner: Arc::new(RwLock::new(ActiveRuntimeSlotState {
                requested_path: path,
                active: None,
                generation: 0,
                verified_file: None,
            })),
            activation_barrier: Arc::new(RwLock::new(())),
            activation_probe_failpoint: Arc::new(RwLock::new(None)),
            activation_failpoint: Arc::new(RwLock::new(None)),
            #[cfg(test)]
            activation_materialization_gate: Arc::default(),
            #[cfg(test)]
            forbid_served_pack_resolution: Arc::default(),
            launch_attestation_failed: Arc::new(AtomicBool::new(false)),
            pending_boot_attestations: Arc::new(AtomicU64::new(0)),
        }
    }

    pub(crate) fn mark_launch_attestation_failed(&self) {
        self.launch_attestation_failed.store(true, Ordering::SeqCst);
    }

    pub(crate) fn begin_boot_attestation(&self) -> BootAttestationGuard {
        self.pending_boot_attestations
            .fetch_add(1, Ordering::SeqCst);
        BootAttestationGuard(Arc::clone(&self.pending_boot_attestations))
    }

    pub(crate) fn boot_attestation_pending(&self) -> bool {
        self.pending_boot_attestations.load(Ordering::SeqCst) != 0
    }

    pub(crate) fn launch_attestation_failed(&self) -> bool {
        self.launch_attestation_failed.load(Ordering::SeqCst)
    }

    fn lock_read(&self) -> std::sync::RwLockReadGuard<'_, ActiveRuntimeSlotState> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn lock_write(&self) -> std::sync::RwLockWriteGuard<'_, ActiveRuntimeSlotState> {
        self.inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn current(&self) -> Option<PathBuf> {
        self.current_snapshot().map(|snapshot| snapshot.path)
    }

    /// Pack this process is serving. Prefers the attested live binding, then
    /// the launch/durable requested path. Distinct from residency: idle unload
    /// clears warm markers, not this path. Empty only when no pack is bound.
    pub fn served_pack_path(&self) -> Option<PathBuf> {
        self.served_snapshot().map(|snapshot| snapshot.path)
    }

    pub(crate) fn current_snapshot(&self) -> Option<ActiveRuntimeSnapshot> {
        let state = self.lock_read();
        state.active.as_ref().map(|binding| ActiveRuntimeSnapshot {
            generation: state.generation,
            path: binding.path.clone(),
            residency_key: binding.residency_key(),
            verified_file: state.verified_file,
        })
    }

    pub(crate) fn served_snapshot(&self) -> Option<ActiveRuntimeSnapshot> {
        let state = self.lock_read();
        if let Some(binding) = state.active.as_ref() {
            return Some(ActiveRuntimeSnapshot {
                generation: state.generation,
                path: binding.path.clone(),
                residency_key: binding.residency_key(),
                verified_file: state.verified_file,
            });
        }
        state
            .requested_path
            .as_ref()
            .map(|path| ActiveRuntimeSnapshot {
                generation: state.generation,
                path: path.clone(),
                residency_key: idle_activity::NativeRuntimeResidencyKey::legacy_path(path),
                verified_file: state.verified_file,
            })
    }

    fn record_verified_file(&self, snapshot: &ActiveRuntimeSnapshot, stamp: ServedPackFileStamp) {
        let mut state = self.lock_write();
        if state.generation == snapshot.generation && state.verified_file == snapshot.verified_file
        {
            state.verified_file = Some(stamp);
        }
    }

    fn snapshot_is_current(&self, snapshot: &ActiveRuntimeSnapshot) -> bool {
        let state = self.lock_read();
        if state.generation != snapshot.generation {
            return false;
        }
        if let Some(binding) = state.active.as_ref() {
            return binding.path == snapshot.path;
        }
        state.requested_path.as_ref() == Some(&snapshot.path)
    }

    pub fn requested_path(&self) -> Option<PathBuf> {
        self.lock_read().requested_path.clone()
    }

    pub fn is_some(&self) -> bool {
        self.lock_read().active.is_some()
    }

    pub fn is_none(&self) -> bool {
        self.lock_read().active.is_none()
    }

    #[cfg(test)]
    fn set_legacy_binding(
        &self,
        path: Option<PathBuf>,
        verified_file: Option<ServedPackFileStamp>,
    ) {
        let mut state = self.lock_write();
        state.generation = state
            .generation
            .checked_add(1)
            .expect("active runtime generation exhausted");
        state.verified_file = verified_file;
        state.requested_path = path.clone();
        state.active = path.map(|path| ActiveRuntimeBinding {
            path,
            attested_identity: None,
        });
    }

    fn publish_attested(
        &self,
        identity: openasr_core::DefaultModelActivationIdentity,
        verified_file: Option<ServedPackFileStamp>,
    ) {
        let path = identity.path().to_path_buf();
        let mut state = self.lock_write();
        state.generation = state
            .generation
            .checked_add(1)
            .expect("active runtime generation exhausted");
        state.verified_file = verified_file;
        state.requested_path = Some(path.clone());
        state.active = Some(ActiveRuntimeBinding {
            path,
            attested_identity: Some(identity),
        });
    }

    fn clear_active(&self) {
        let mut state = self.lock_write();
        state.generation = state
            .generation
            .checked_add(1)
            .expect("active runtime generation exhausted");
        state.verified_file = None;
        state.requested_path = None;
        state.active = None;
    }

    fn active_identity(&self) -> Option<openasr_core::DefaultModelActivationIdentity> {
        self.lock_read()
            .active
            .as_ref()
            .and_then(|binding| binding.attested_identity.clone())
    }

    /// Inject a result into the shipped activation probe. Production leaves
    /// this unset. Tests use it so set-default still enters
    /// `probe_native_activation` instead of short-circuiting in the caller.
    pub fn set_activation_probe_failpoint(&self, result: Option<Result<(), String>>) {
        *self
            .activation_probe_failpoint
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = result;
    }

    pub(crate) fn activation_probe_failpoint(&self) -> Option<Result<(), String>> {
        self.activation_probe_failpoint
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    #[doc(hidden)]
    pub fn set_activation_failpoint_for_test(&self, failpoint: Option<ModelActivationFailpoint>) {
        *self
            .activation_failpoint
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = failpoint;
    }

    pub(crate) fn inject_activation_failure(
        &self,
        stage: ModelActivationFailpoint,
    ) -> Result<(), ApiError> {
        #[cfg(test)]
        if stage == ModelActivationFailpoint::NativeMaterialization {
            let gate = self.activation_materialization_gate.lock().unwrap().take();
            if let Some(gate) = gate {
                let _ = gate.entered.send(());
                gate.release
                    .recv_timeout(Duration::from_secs(10))
                    .map_err(|error| {
                        ApiError::BadRequest(format!("test activation gate: {error}"))
                    })?;
            }
        }
        let configured = *self
            .activation_failpoint
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if configured == Some(stage) {
            Err(ApiError::BadRequest(format!(
                "injected default model activation failure at {}",
                stage.label()
            )))
        } else {
            Ok(())
        }
    }

    pub(crate) fn selection_write_fault(
        &self,
    ) -> Option<openasr_core::default_selection::DefaultSelectionWriteFault> {
        use openasr_core::default_selection::DefaultSelectionWriteFault;
        match *self
            .activation_failpoint
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            Some(ModelActivationFailpoint::V2StagingWrite) => {
                Some(DefaultSelectionWriteFault::BeforeStagingWrite)
            }
            Some(ModelActivationFailpoint::V2StagingSync) => {
                Some(DefaultSelectionWriteFault::BeforeStagingSync)
            }
            Some(ModelActivationFailpoint::AtomicBeforeReplace) => {
                Some(DefaultSelectionWriteFault::BeforeAtomicReplace)
            }
            Some(ModelActivationFailpoint::AtomicAfterReplace) => {
                Some(DefaultSelectionWriteFault::AfterAtomicReplace)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerRuntime {
    pub backend: BackendKind,
    /// Process-wide native execution supervisor shared by every server entry
    /// point that can allocate or run a ggml model runtime.
    pub native_execution: NativeExecutionSupervisor,
    pub ffmpeg_bin: Option<std::path::PathBuf>,
    /// Whether `ffmpeg_bin` came from an explicit operator choice (CLI flag,
    /// env var, or config) rather than PATH auto-discovery -- see
    /// `AudioPreparationOptions::with_ffmpeg_bin_explicit`. Only an explicit
    /// choice skips the in-process symphonia decode path.
    pub ffmpeg_bin_explicit: bool,
    pub model_pack_path: ActiveRuntimeSlot,
}

impl Default for ServerRuntime {
    fn default() -> Self {
        Self {
            backend: BackendKind::Mock,
            native_execution: NativeExecutionSupervisor::default(),
            ffmpeg_bin: None,
            ffmpeg_bin_explicit: false,
            model_pack_path: ActiveRuntimeSlot::default(),
        }
    }
}

impl ServerRuntime {
    /// Acquires the server-wide native execution permit for the validated
    /// runtime pack. Every ggml ASR execution path enters through this method.
    ///
    /// Admission capacity is **per model identity only**. The optional `route`
    /// is forwarded for API symmetry with worker/backend-handle isolation but
    /// does not split the slot: CPU and accelerated/Exact requests for the same
    /// model share one capacity unit. Route identity isolates streaming workers
    /// and thread-local ggml backend handles instead.
    #[cfg(test)]
    pub(crate) fn acquire_native_execution(
        &self,
        verified_model_identity: &str,
        route: Option<&openasr_core::ResolvedExecutionRoute>,
    ) -> Result<ModelSessionPermit, ApiError> {
        let _activation_gate = self.begin_native_admission()?;
        self.try_acquire_native_execution(
            verified_model_identity,
            route,
            NativeAdmissionKind::Realtime,
            None,
        )
    }

    /// Admits a request only if the active model inspected before preparation
    /// is still the same publication. Reading `current()` and later acquiring
    /// a generic permit is insufficient: an activation can commit between the
    /// two operations and an old adapter would then start after the cutover.
    pub(crate) fn acquire_native_execution_for_snapshot(
        &self,
        snapshot: &ActiveRuntimeSnapshot,
        verified_model_identity: &str,
        route: Option<&openasr_core::ResolvedExecutionRoute>,
        kind: NativeAdmissionKind,
        admitted_file_id: Option<&str>,
    ) -> Result<AdmittedNativeExecution, ApiError> {
        let _activation_gate = self.begin_native_admission()?;
        if self.model_pack_path.boot_attestation_pending() {
            return Err(ApiError::Conflict(
                "The server is still preparing its startup model; retry the request.".to_string(),
            ));
        }
        if !self.model_pack_path.snapshot_is_current(snapshot) {
            return Err(ApiError::Conflict(
                "The active model changed while the native session was being prepared; retry the request."
                    .to_string(),
            ));
        }
        // Enter activity while still holding the activation barrier. The idle
        // reaper's exclusive unload claim and this enter are serialized, so
        // runtime/session construction cannot begin in the gap after the
        // reaper observed zero activity but before it tears owners down.
        let activity = NativeActivityGuard::enter();
        let permit = self.try_acquire_native_execution(
            verified_model_identity,
            route,
            kind,
            admitted_file_id,
        )?;
        Ok(AdmittedNativeExecution { permit, activity })
    }

    /// Auxiliary compute does not depend on the active ASR snapshot, but must
    /// retain native occupancy and serialize entry against model activation.
    pub(crate) fn acquire_native_auxiliary_execution(
        &self,
        identity: &str,
        admitted_file_id: Option<&str>,
    ) -> Result<AdmittedNativeExecution, ApiError> {
        let _activation_gate = self.begin_native_admission()?;
        let activity = NativeActivityGuard::enter();
        let permit = self.try_acquire_native_execution(
            identity,
            None,
            NativeAdmissionKind::File,
            admitted_file_id,
        )?;
        Ok(AdmittedNativeExecution { permit, activity })
    }

    fn try_acquire_native_execution(
        &self,
        verified_model_identity: &str,
        route: Option<&openasr_core::ResolvedExecutionRoute>,
        kind: NativeAdmissionKind,
        admitted_file_id: Option<&str>,
    ) -> Result<ModelSessionPermit, ApiError> {
        let policy = self.native_execution.remote_policy();
        let already_admitted_file =
            admitted_file_id.is_some_and(|id| policy.file_already_admitted(id));
        if !already_admitted_file && !policy.admits_new_tasks() {
            return Err(ApiError::Conflict(PENDING_IDLE_SWITCH_MESSAGE.to_string()));
        }
        if kind == NativeAdmissionKind::Realtime
            && (policy.file_running().is_some() || policy.has_held_realtime())
        {
            return Err(ApiError::Busy(SERVER_BUSY_MESSAGE.to_string()));
        }
        let identity = openasr_core::admission_identity_for_route(verified_model_identity, route);
        self.native_execution
            .try_acquire(identity)
            .map_err(|error| match kind {
                NativeAdmissionKind::Realtime => ApiError::Busy(SERVER_BUSY_MESSAGE.to_string()),
                NativeAdmissionKind::File => ApiError::ModelSessionCapacity(error),
            })
    }

    fn begin_native_admission(&self) -> Result<std::sync::RwLockReadGuard<'_, ()>, ApiError> {
        match self.model_pack_path.activation_barrier.try_read() {
            Ok(guard) => Ok(guard),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => Ok(poisoned.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => Err(ApiError::Conflict(
                "Cannot start a native session while the active model is changing.".to_string(),
            )),
        }
    }

    pub(crate) fn begin_native_activation(
        &self,
    ) -> Result<std::sync::RwLockWriteGuard<'_, ()>, ApiError> {
        match self.model_pack_path.activation_barrier.try_write() {
            Ok(guard) => Ok(guard),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => Ok(poisoned.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => Err(ApiError::Conflict(
                "A native model activation or request admission is already running.".to_string(),
            )),
        }
    }

    /// Validates the runtime is *safe to serve with*, not that a model is
    /// installed: no model bound at all (`model_pack_path` empty) is a normal
    /// state for a fresh install with zero pulled models, and the daemon must
    /// still start and answer `/health` in that state. Only a `model_pack_path`
    /// that is actually set but fails to validate (bad path, corrupt/foreign
    /// pack, ...) is a startup error -- that is a misconfiguration, not "no
    /// model yet". Requests that need a model fail closed at request time
    /// instead (see `validate_native_request_model`).
    pub fn validate(&self) -> Result<(), openasr_core::BackendError> {
        match self.backend {
            BackendKind::Mock => Ok(()),
            BackendKind::Native => {
                let Some(snapshot) = self.model_pack_path.served_snapshot() else {
                    return Ok(());
                };
                let stamp = ServedPackFileStamp::read(snapshot.path());
                let adapter = validate_native_runtime_pack(snapshot.path())?;
                if let Some(stamp) = stamp
                    && resolve_verified_native_runtime_model_identity(&adapter, None).is_ok()
                    && ServedPackFileStamp::read(snapshot.path()) == Some(stamp)
                {
                    self.model_pack_path.record_verified_file(&snapshot, stamp);
                }
                Ok(())
            }
        }
    }

    fn health_model_state(&self) -> (bool, bool) {
        if self.backend == BackendKind::Mock {
            return (true, true);
        }
        let Some(snapshot) = self.model_pack_path.served_snapshot() else {
            return (false, false);
        };
        // Do not launch a verifier or wait for backend discovery on a health
        // probe. A changed/deleted file is unavailable until reverified.
        let installed = snapshot.verified_file.is_some()
            && ServedPackFileStamp::read(snapshot.path()) == snapshot.verified_file;
        let resident =
            installed && idle_activity::native_model_is_resident(snapshot.residency_key());
        (installed, resident)
    }

    /// Single served-identity gate: `Ok(None)` is an unbound daemon, `Err` is a
    /// bound path that no longer verifies (deleted or unreadable GGUF).
    pub(crate) fn resolve_served_native_pack(&self) -> Result<Option<ServedNativePack>, ApiError> {
        if self.backend != BackendKind::Native {
            return Ok(None);
        }
        let Some(snapshot) = self.model_pack_path.served_snapshot() else {
            return Ok(None);
        };
        #[cfg(test)]
        assert!(
            !self
                .model_pack_path
                .forbid_served_pack_resolution
                .load(Ordering::SeqCst),
            "health must not enter served pack verification"
        );
        let stamp = ServedPackFileStamp::read(snapshot.path());
        let adapter = validate_native_runtime_pack(snapshot.path()).map_err(ApiError::Backend)?;
        let identity = resolve_verified_native_runtime_model_identity(&adapter, None)
            .map_err(ApiError::Backend)?;
        if let Some(stamp) = stamp
            && snapshot.verified_file != Some(stamp)
            && ServedPackFileStamp::read(snapshot.path()) == Some(stamp)
        {
            self.model_pack_path.record_verified_file(&snapshot, stamp);
        }
        Ok(Some(ServedNativePack {
            snapshot,
            identity,
            adapter,
        }))
    }

    pub(crate) fn native_rebind_blocked(&self) -> bool {
        self.native_execution.has_active_sessions()
            || idle_activity::native_activity_active_count() > 0
            || realtime::native_streaming_workers_occupy_slot()
            || realtime::native_warmup_in_flight()
    }

    /// Rebinds the single in-process native pack. Fail-closed with 409 when a
    /// native transcription or realtime worker currently occupies a slot so
    /// in-flight work is not torn down. Unloads idle runtime caches so a
    /// same-id reinstall (path unchanged, file replaced) cannot keep serving
    /// the previous bytes. Mock backends never call this.
    #[cfg(test)]
    pub(crate) fn rebind_native_model_pack(
        &self,
        new_path: Option<PathBuf>,
    ) -> Result<(), ApiError> {
        if self.backend != BackendKind::Native {
            return Ok(());
        }
        let _activation_gate = self.begin_native_activation()?;
        if self.native_rebind_blocked() {
            return Err(ApiError::Conflict(
                "Cannot change the default model while a native transcription or realtime session is running."
                    .to_string(),
            ));
        }
        let mut verified_file = None;
        if let Some(path) = new_path.as_deref() {
            let stamp = ServedPackFileStamp::read(path);
            let adapter = validate_native_runtime_pack(path).map_err(ApiError::Backend)?;
            if resolve_verified_native_runtime_model_identity(&adapter, None).is_ok()
                && ServedPackFileStamp::read(path) == stamp
            {
                verified_file = stamp;
            }
        }
        self.model_pack_path
            .set_legacy_binding(new_path, verified_file);
        if !self.native_rebind_blocked() {
            self.native_execution
                .execution_services()
                .unload_idle_native_model_runtime_caches();
            idle_activity::bump_native_unload_generation();
            invalidate_cached_native_realtime_capabilities();
        }
        Ok(())
    }

    /// Non-fallible live clear after the authoritative V2 `Unset` record has
    /// committed. The caller holds the activation barrier and completed every
    /// fallible busy/durable check before entering this pointer exchange.
    pub(crate) fn clear_active_native_model(&self) {
        let previous = self.model_pack_path.active_identity();
        self.model_pack_path.clear_active();
        if self.backend == BackendKind::Native
            && let Some(previous) = previous
        {
            self.native_execution
                .execution_services()
                .evict_prepared_runtime_content_id(previous.pack_content_id());
        }
        idle_activity::bump_native_unload_generation();
        invalidate_cached_native_realtime_capabilities();
    }

    /// Publishes one already-attested identity after durable V2 commit. All
    /// fallible checks happen before this call while the activation barrier is
    /// held, so the live pointer exchange itself cannot return an error.
    pub(crate) fn publish_attested_native_model(
        &self,
        identity: openasr_core::DefaultModelActivationIdentity,
        verified_file: Option<ServedPackFileStamp>,
    ) {
        let previous = self.model_pack_path.active_identity();
        self.model_pack_path
            .publish_attested(identity.clone(), verified_file);
        if self.backend == BackendKind::Native
            && let Some(previous) = previous
            && previous.pack_content_id() != identity.pack_content_id()
        {
            self.native_execution
                .execution_services()
                .evict_prepared_runtime_content_id(previous.pack_content_id());
        }
        // Attestation warmed this identity after advancing the runtime
        // generation. Do not advance again here: that would invalidate the
        // candidate worker's TLS and exact resident marker immediately after
        // the transaction proved them. Old content was evicted explicitly
        // above, and new-session admission remains behind the activation
        // barrier until this non-fallible publication returns.
        invalidate_cached_native_realtime_capabilities();
    }

    pub(crate) fn runtime_receipt_snapshot(
        &self,
    ) -> openasr_core::runtime_receipts::RuntimeReceiptSnapshot {
        self.native_execution
            .execution_services()
            .runtime_receipts()
            .snapshot()
    }

    pub(crate) fn runtime_receipt_reconciliation(
        &self,
    ) -> openasr_core::runtime_receipts::LeaseReceiptShadow {
        let services = self.native_execution.execution_services();
        services
            .runtime_receipts()
            .reconcile_live_leases(services.memory_broker())
    }

    #[cfg(test)]
    fn model_is_resident(&self) -> bool {
        match self.backend {
            BackendKind::Mock => true,
            BackendKind::Native => self
                .model_pack_path
                .served_snapshot()
                .is_some_and(|snapshot| {
                    idle_activity::native_model_is_resident(snapshot.residency_key())
                }),
        }
    }
}

/// Where to load the runtime model catalog from: either a URL/path string
/// used as both fetch source and verification identity (the pre-existing
/// `OPENASR_CATALOG_URL` / `--catalog-url` behavior), or a local file whose
/// bytes and verification identity are supplied separately (the
/// `OPENASR_CATALOG_FILE` + `OPENASR_CATALOG_IDENTITY` pair, resolved by the
/// shared [`openasr_core::resolve_local_catalog_env_override`] and also used
/// by `openasr-cli`'s startup catalog resolution). See
/// [`openasr_core::LocalCatalogEnvOverride`]'s doc comment for why the split
/// exists.
#[derive(Debug, Clone, Copy)]
pub(crate) enum CatalogSource<'a> {
    Url(&'a str),
    LocalFile { path: &'a Path, identity: &'a str },
}

/// Loads the catalog for an explicit [`CatalogSource`], routing a `LocalFile`
/// source through [`load_local_catalog_file_with_identity`] (bytes from
/// `path`, signature checked against `identity`) and a `Url` source through
/// the existing [`load_model_catalog`] (fetch + verify against the same
/// string), unchanged from today's behavior.
pub(crate) fn load_catalog_for_source(
    source: CatalogSource<'_>,
    home: &Path,
) -> Result<ModelCatalog, CatalogError> {
    match source {
        CatalogSource::Url(url) => load_model_catalog(Some(url), home),
        CatalogSource::LocalFile { path, identity } => {
            load_local_catalog_file_with_identity(path, identity, home)
        }
    }
}

/// Same as [`load_catalog_for_source`], but `None` falls back to
/// [`load_model_catalog`]'s own default-catalog resolution (network/cache/
/// embedded) instead of skipping the load -- for call sites that always need
/// *some* catalog, matching the pre-existing `load_model_catalog(catalog_url,
/// home)` behavior when `catalog_url` was `None`.
pub(crate) fn load_catalog_for_optional_source(
    source: Option<CatalogSource<'_>>,
    home: &Path,
) -> Result<ModelCatalog, CatalogError> {
    match source {
        Some(source) => load_catalog_for_source(source, home),
        None => load_model_catalog(None, home),
    }
}

/// Same split as [`load_catalog_for_source`], but for the
/// [`resolve_runtime_catalog`] (network/cache tier + embedded-epoch-max
/// floor) resolution path rather than the plain network/cache
/// [`load_model_catalog`] one. A `LocalFile` override is authoritative on its
/// own -- like an explicit non-default URL override already is in
/// `resolve_runtime_catalog` -- so it is loaded directly without the embedded
/// epoch-max comparison.
pub(crate) fn resolve_runtime_catalog_for_source(
    source: CatalogSource<'_>,
    home: &Path,
) -> Result<ModelCatalog, CatalogError> {
    match source {
        CatalogSource::Url(url) => resolve_runtime_catalog(Some(url), home),
        CatalogSource::LocalFile { path, identity } => {
            load_local_catalog_file_with_identity(path, identity, home)
        }
    }
}

/// Reads the `OPENASR_CATALOG_FILE` + `OPENASR_CATALOG_IDENTITY` env var pair
/// via the shared [`openasr_core::resolve_local_catalog_env_override`],
/// surfacing a half-configured pair as a stderr warning (rather than silently
/// dropping half the config) so the misconfiguration is visible instead of
/// quietly changing trust behavior.
fn catalog_local_override_from_env() -> Option<openasr_core::LocalCatalogEnvOverride> {
    let (override_, warning) = openasr_core::resolve_local_catalog_env_override();
    if let Some(warning) = warning {
        eprintln!("warning: {warning} Falling back to OPENASR_CATALOG_URL / the default catalog.");
    }
    override_
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributionRuntime {
    pub openasr_home: Option<PathBuf>,
    pub catalog_url: Option<String>,
    /// Explicit local-file + declared-identity catalog override; see
    /// [`openasr_core::LocalCatalogEnvOverride`]. Takes precedence over
    /// `catalog_url` when set (see `DistributionContext::catalog_source`);
    /// `catalog_url`'s behavior is otherwise completely unchanged.
    pub catalog_local_override: Option<openasr_core::LocalCatalogEnvOverride>,
}

impl Default for DistributionRuntime {
    fn default() -> Self {
        Self {
            openasr_home: None,
            catalog_url: env::var("OPENASR_CATALOG_URL")
                .ok()
                .filter(|value| !value.trim().is_empty()),
            catalog_local_override: catalog_local_override_from_env(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct DistributionContext {
    runtime: DistributionRuntime,
    native_execution_services: Arc<NativeExecutionServices>,
    jobs: Arc<DistributionJobs>,
    // In-flight file transcriptions that opted into control, keyed by the
    // client-supplied transcription id. The pause/resume/cancel HTTP handlers
    // flip these flags while the blocking decode runs on a `spawn_blocking`
    // worker. In-session only: an entry lives just for one transcription's
    // lifetime and is cleared when the request returns.
    transcriptions: Arc<Mutex<HashMap<String, Arc<openasr_core::TranscriptionControl>>>>,
    transcription_owners: Arc<Mutex<HashMap<String, String>>>,
}

impl DistributionContext {
    fn with_execution_services(
        runtime: DistributionRuntime,
        native_execution_services: Arc<NativeExecutionServices>,
    ) -> Self {
        Self {
            jobs: Arc::new(DistributionJobs::new(load_persisted_pull_jobs(&runtime))),
            transcriptions: Arc::new(Mutex::new(HashMap::new())),
            transcription_owners: Arc::new(Mutex::new(HashMap::new())),
            native_execution_services,
            runtime,
        }
    }

    #[cfg(test)]
    fn new(runtime: DistributionRuntime) -> Self {
        let supervisor = NativeExecutionSupervisor::default();
        Self::with_execution_services(runtime, Arc::clone(supervisor.execution_services()))
    }

    /// Claims one client-supplied request id for the lifetime of a single
    /// transcription. Duplicate live ids fail closed instead of replacing the
    /// first request's control and letting either cleanup guard remove the
    /// other's registry entry.
    fn try_register_transcription(
        &self,
        transcription_id: &str,
        control: Arc<openasr_core::TranscriptionControl>,
    ) -> bool {
        let mut transcriptions = self
            .transcriptions
            .lock()
            .expect("active transcription registry mutex poisoned");
        if transcriptions.contains_key(transcription_id) {
            return false;
        }
        transcriptions.insert(transcription_id.to_string(), control);
        true
    }

    fn set_transcription_owner(&self, transcription_id: &str, owner_device_id: Option<&str>) {
        let mut owners = self
            .transcription_owners
            .lock()
            .expect("active transcription owner registry mutex poisoned");
        if let Some(owner) = owner_device_id.filter(|id| !id.is_empty()) {
            owners.insert(transcription_id.to_string(), owner.to_string());
        } else {
            owners.remove(transcription_id);
        }
    }

    pub(crate) fn transcription_owner(&self, transcription_id: &str) -> Option<String> {
        self.transcription_owners
            .lock()
            .expect("active transcription owner registry mutex poisoned")
            .get(transcription_id)
            .cloned()
    }

    /// Releases an id only when `control` still owns it. The pointer fence is
    /// defensive against future registration changes: a stale guard can never
    /// clear a newer request that reused the same string id.
    fn clear_transcription_if_current(
        &self,
        transcription_id: &str,
        control: &Arc<openasr_core::TranscriptionControl>,
    ) -> bool {
        let mut transcriptions = self
            .transcriptions
            .lock()
            .expect("active transcription registry mutex poisoned");
        let owns_entry = transcriptions
            .get(transcription_id)
            .is_some_and(|registered| Arc::ptr_eq(registered, control));
        if owns_entry {
            transcriptions.remove(transcription_id);
            self.transcription_owners
                .lock()
                .expect("active transcription owner registry mutex poisoned")
                .remove(transcription_id);
        }
        owns_entry
    }

    fn transcription_control(
        &self,
        transcription_id: &str,
    ) -> Option<Arc<openasr_core::TranscriptionControl>> {
        self.transcriptions
            .lock()
            .expect("active transcription registry mutex poisoned")
            .get(transcription_id)
            .cloned()
    }

    fn openasr_home(&self) -> Result<PathBuf, ApiError> {
        self.runtime
            .openasr_home
            .clone()
            .map(Ok)
            .unwrap_or_else(openasr_home)
            .map_err(ApiError::Home)
    }

    pub(crate) fn catalog_source(&self) -> Option<CatalogSource<'_>> {
        if let Some(local) = &self.runtime.catalog_local_override {
            return Some(CatalogSource::LocalFile {
                path: &local.path,
                identity: &local.identity,
            });
        }
        self.runtime.catalog_url.as_deref().map(CatalogSource::Url)
    }

    fn next_job_id(&self) -> String {
        let seq = self.jobs.next.fetch_add(1, Ordering::Relaxed);
        let now_ms = unix_millis_now();
        format!("pull-{now_ms}-{seq}")
    }

    fn pulls_dir(&self) -> Result<PathBuf, ApiError> {
        Ok(self.openasr_home()?.join("pulls"))
    }

    fn insert_job(&self, snapshot: PullJobSnapshot) -> Result<(), ApiError> {
        self.persist_snapshot(&snapshot)?;
        let (sender, _receiver) = watch::channel(snapshot.clone());
        self.jobs
            .snapshots
            .lock()
            .expect("pull job snapshots mutex poisoned")
            .insert(snapshot.job_id.clone(), snapshot.clone());
        self.jobs
            .watchers
            .lock()
            .expect("pull job watchers mutex poisoned")
            .insert(snapshot.job_id.clone(), sender);
        Ok(())
    }

    fn update_job(
        &self,
        job_id: &str,
        update: impl FnOnce(&mut PullJobSnapshot),
    ) -> Result<bool, ApiError> {
        let mut snapshots = self
            .jobs
            .snapshots
            .lock()
            .expect("pull job snapshots mutex poisoned");
        let Some(current) = snapshots.get(job_id) else {
            return Ok(false);
        };
        let mut next = current.clone();
        update(&mut next);
        self.persist_snapshot(&next)?;
        snapshots.insert(job_id.to_string(), next.clone());
        drop(snapshots);
        self.notify_job_snapshot(&next);
        Ok(true)
    }

    fn update_job_best_effort(&self, job_id: &str, update: impl FnOnce(&mut PullJobSnapshot)) {
        if let Err(error) = self.update_job(job_id, update) {
            eprintln!("OpenASR warning: could not persist pull job '{job_id}': {error}");
        }
    }

    fn update_job_in_memory(
        &self,
        job_id: &str,
        update: impl FnOnce(&mut PullJobSnapshot),
    ) -> bool {
        let mut snapshots = self
            .jobs
            .snapshots
            .lock()
            .expect("pull job snapshots mutex poisoned");
        let Some(current) = snapshots.get(job_id) else {
            return false;
        };
        let mut next = current.clone();
        update(&mut next);
        snapshots.insert(job_id.to_string(), next.clone());
        drop(snapshots);
        self.notify_job_snapshot(&next);
        true
    }

    fn notify_job_snapshot(&self, snapshot: &PullJobSnapshot) {
        if let Some(sender) = self
            .jobs
            .watchers
            .lock()
            .expect("pull job watchers mutex poisoned")
            .get(&snapshot.job_id)
        {
            sender.send_replace(snapshot.clone());
        }
    }

    fn snapshot(&self, job_id: &str) -> Option<PullJobSnapshot> {
        self.jobs
            .snapshots
            .lock()
            .expect("pull job snapshots mutex poisoned")
            .get(job_id)
            .cloned()
    }

    fn subscribe_job(&self, job_id: &str) -> Option<watch::Receiver<PullJobSnapshot>> {
        self.jobs
            .watchers
            .lock()
            .expect("pull job watchers mutex poisoned")
            .get(job_id)
            .map(watch::Sender::subscribe)
    }

    fn nonterminal_snapshot_for_pull(
        &self,
        resolved: &ResolvedCatalogPull,
    ) -> Option<PullJobSnapshot> {
        self.jobs
            .snapshots
            .lock()
            .expect("pull job snapshots mutex poisoned")
            .values()
            .filter(|snapshot| {
                !snapshot.state.is_terminal()
                    // A job with a pending cancel is on its way to a terminal
                    // `Canceled` state (the worker unwinds asynchronously). It
                    // must not be handed back as the live job for a fresh pull
                    // of the same pack: doing so silently coalesces the user's
                    // "download again" into the dying job, so no new download
                    // ever starts until the cancel fully settles. Excluding it
                    // here lets `start_pull_job` mint a new job instead (which
                    // then queues on the same pull lock the canceling job still
                    // holds, and proceeds once it releases).
                    && snapshot.control_requested != Some(PullControlRequest::Cancel)
                    && snapshot.model_id == resolved.model_id
                    && snapshot.quant == resolved.quant
                    && snapshot.pull == resolved.pull
                    && snapshot
                        .resolved
                        .as_ref()
                        .is_none_or(|spec| spec.filename == resolved.filename)
            })
            .cloned()
            .max_by(|left, right| left.job_id.cmp(&right.job_id))
    }

    fn restart_resumable_snapshots(&self) -> Vec<PullJobSnapshot> {
        self.jobs
            .snapshots
            .lock()
            .expect("pull job snapshots mutex poisoned")
            .values()
            .filter(|snapshot| snapshot.state.is_restart_resumable())
            .cloned()
            .collect()
    }

    /// All jobs not yet in a terminal state, sorted by `job_id` for a stable
    /// listing order. Read-only: does not touch the restart-resume worker or
    /// persisted files, so calling it has no side effects on job state.
    fn nonterminal_snapshots(&self) -> Vec<PullJobSnapshot> {
        let mut snapshots: Vec<PullJobSnapshot> = self
            .jobs
            .snapshots
            .lock()
            .expect("pull job snapshots mutex poisoned")
            .values()
            .filter(|snapshot| !snapshot.state.is_terminal())
            .cloned()
            .collect();
        snapshots.sort_by(|left, right| left.job_id.cmp(&right.job_id));
        snapshots
    }

    /// Log every pull job a daemon restart interrupted (normalized to
    /// `Queued` by `load_persisted_pull_jobs`) to stderr, which the desktop
    /// sidecar captures into daemon.log. Restart-resume is deliberately NOT
    /// automatic anymore: a download is a user-consented action, so a daemon
    /// that silently re-downloads multi-GB packs on every startup acts
    /// without consent. The jobs stay visible through `GET /v1/models/pulls`
    /// and the client decides -- resume via `POST /v1/models/pull/{id}/resume`
    /// (which `resume_pull_job` extends to these restart-interrupted jobs)
    /// or cancel via the cancel route.
    fn log_restart_pending_pull_jobs(&self) {
        for snapshot in self.restart_resumable_snapshots() {
            eprintln!(
                "openasr-server: pull job '{}' ({}) was interrupted by daemon restart; waiting for the client to resume or cancel it",
                snapshot.job_id, snapshot.pull
            );
        }
    }

    fn spawn_restart_resume_job(&self, snapshot: PullJobSnapshot) -> Result<(), ApiError> {
        let job_id = snapshot.job_id.clone();
        let source_path = snapshot.source_path.clone();
        let resolved = resolved_pull_from_snapshot(&snapshot)?;
        let home = self.openasr_home()?;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let pause_flag = Arc::new(AtomicBool::new(false));
        // Atomic claim: concurrent resumes (UI affordance + an install click
        // coalescing into the same interrupted job) must never spawn two
        // workers for one job.
        if !self.try_register_active_job(&job_id, cancel_flag.clone(), pause_flag.clone()) {
            return Ok(());
        }
        spawn_pull_job_registered(
            self.clone(),
            job_id,
            home,
            resolved,
            source_path,
            cancel_flag,
            pause_flag,
        );
        Ok(())
    }

    fn cancel_job(&self, job_id: &str) -> bool {
        self.jobs
            .active
            .lock()
            .expect("active pull job registry mutex poisoned")
            .get(job_id)
            .map(|job| {
                job.cancel_flag.store(true, Ordering::SeqCst);
            })
            .is_some()
    }

    fn pause_job(&self, job_id: &str) -> bool {
        self.jobs
            .active
            .lock()
            .expect("active pull job registry mutex poisoned")
            .get(job_id)
            .map(|job| {
                job.pause_flag.store(true, Ordering::SeqCst);
            })
            .is_some()
    }

    fn register_active_job(
        &self,
        job_id: &str,
        cancel_flag: Arc<AtomicBool>,
        pause_flag: Arc<AtomicBool>,
    ) {
        self.jobs
            .active
            .lock()
            .expect("active pull job registry mutex poisoned")
            .insert(
                job_id.to_string(),
                ActivePullJob {
                    cancel_flag,
                    pause_flag,
                },
            );
    }

    /// Atomic claim variant of `register_active_job`: returns false (and
    /// leaves the registry untouched) when a worker is already registered
    /// for `job_id`, so two concurrent resume requests for the same
    /// restart-interrupted job can never both spawn a download worker.
    fn try_register_active_job(
        &self,
        job_id: &str,
        cancel_flag: Arc<AtomicBool>,
        pause_flag: Arc<AtomicBool>,
    ) -> bool {
        use std::collections::hash_map::Entry;
        let mut active = self
            .jobs
            .active
            .lock()
            .expect("active pull job registry mutex poisoned");
        match active.entry(job_id.to_string()) {
            Entry::Occupied(_) => false,
            Entry::Vacant(slot) => {
                slot.insert(ActivePullJob {
                    cancel_flag,
                    pause_flag,
                });
                true
            }
        }
    }

    /// True while a pull worker (download task or a task queued on the pull
    /// semaphore) is registered for `job_id`. A non-terminal snapshot with
    /// NO active worker is a restart-interrupted job: nothing is downloading
    /// for it, so resume/cancel must act on the snapshot itself instead of
    /// signaling a worker that no longer exists.
    fn is_job_active(&self, job_id: &str) -> bool {
        self.jobs
            .active
            .lock()
            .expect("active pull job registry mutex poisoned")
            .contains_key(job_id)
    }

    fn clear_active_job(&self, job_id: &str) {
        self.jobs
            .active
            .lock()
            .expect("active pull job registry mutex poisoned")
            .remove(job_id);
    }

    fn persist_snapshot(&self, snapshot: &PullJobSnapshot) -> Result<(), ApiError> {
        let pulls_dir = self.pulls_dir()?;
        fs::create_dir_all(&pulls_dir).map_err(|error| {
            ApiError::JobStore(format!(
                "Could not create pull job directory '{}': {error}",
                pulls_dir.display()
            ))
        })?;
        let path = pulls_dir.join(format!("{}.json", snapshot.job_id));
        let contents = serde_json::to_vec_pretty(snapshot).map_err(|error| {
            ApiError::JobStore(format!(
                "Could not serialize pull job '{}': {error}",
                snapshot.job_id
            ))
        })?;
        write_bytes_atomically(&path, &contents).map_err(|error| {
            ApiError::JobStore(format!(
                "Could not persist pull job '{}': {error}",
                path.display()
            ))
        })?;
        Ok(())
    }
}

fn write_bytes_atomically(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let temp_path = server_atomic_temp_path(path);
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?;
        file.write_all(contents)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp_path, path)?;
        best_effort_sync_parent_dir(path);
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

fn server_atomic_temp_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("openasr.tmp");
    let sequence = ATOMIC_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    path.with_file_name(format!(
        ".{file_name}.{}.{}.{}.tmp",
        std::process::id(),
        now,
        sequence
    ))
}

fn best_effort_sync_parent_dir(path: &Path) {
    let Some(parent) = path.parent() else {
        return;
    };
    let _ = fs::File::open(parent).and_then(|file| file.sync_all());
}

struct DistributionJobs {
    next: AtomicU64,
    snapshots: Mutex<HashMap<String, PullJobSnapshot>>,
    watchers: Mutex<HashMap<String, watch::Sender<PullJobSnapshot>>>,
    active: Mutex<HashMap<String, ActivePullJob>>,
}

struct ActivePullJob {
    cancel_flag: Arc<AtomicBool>,
    pause_flag: Arc<AtomicBool>,
}

impl DistributionJobs {
    fn new(snapshots: HashMap<String, PullJobSnapshot>) -> Self {
        let watchers = snapshots
            .iter()
            .map(|(job_id, snapshot)| {
                let (sender, _receiver) = watch::channel(snapshot.clone());
                (job_id.clone(), sender)
            })
            .collect();
        Self {
            next: AtomicU64::new(0),
            snapshots: Mutex::new(snapshots),
            watchers: Mutex::new(watchers),
            active: Mutex::new(HashMap::new()),
        }
    }
}

fn load_persisted_pull_jobs(runtime: &DistributionRuntime) -> HashMap<String, PullJobSnapshot> {
    let home = runtime
        .openasr_home
        .clone()
        .map(Ok)
        .unwrap_or_else(openasr_home);
    let Ok(home) = home else {
        return HashMap::new();
    };
    let pulls_dir = home.join("pulls");
    let Ok(entries) = fs::read_dir(&pulls_dir) else {
        return HashMap::new();
    };
    let mut jobs = HashMap::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|value| value.to_str()) != Some("json") {
            continue;
        }
        let Ok(contents) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(mut snapshot) = serde_json::from_str::<PullJobSnapshot>(&contents) else {
            continue;
        };
        if snapshot.state.is_restart_resumable() {
            if snapshot.control_requested == Some(PullControlRequest::Cancel) {
                // The user asked to cancel before the daemon died; the worker
                // that was unwinding is gone, so finalize the terminal state
                // here instead of resurrecting the job as a queued download.
                // Reusing `PullControlRequest` + `is_terminal` keeps this on
                // the same semantics the live cancel path writes.
                snapshot.state = PullJobState::Canceled;
                snapshot.control_requested = None;
                snapshot.speed_bps = None;
                snapshot.eta_s = None;
                snapshot.error =
                    Some("Pull job was canceled before the OpenASR daemon restarted.".to_string());
            } else if snapshot.control_requested == Some(PullControlRequest::Pause) {
                // Same survival rule for a pending pause: the user's last act
                // was "stop downloading", so the restart must not silently
                // flip the job back into an active download.
                snapshot.state = PullJobState::Paused;
                snapshot.control_requested = None;
                snapshot.speed_bps = None;
                snapshot.eta_s = None;
                snapshot.error =
                    Some("Pull job was paused before the OpenASR daemon restarted.".to_string());
            } else if snapshot.resolved.is_some() {
                snapshot.state = PullJobState::Queued;
                snapshot.speed_bps = None;
                snapshot.eta_s = None;
                snapshot.error = Some(
                    "OpenASR daemon restarted before this pull completed; resume queued."
                        .to_string(),
                );
            } else {
                snapshot.state = PullJobState::Failed;
                snapshot.speed_bps = None;
                snapshot.eta_s = None;
                snapshot.error = Some(
                    "OpenASR daemon restarted before this pull completed, but the persisted job does not contain an immutable resolved model pack spec. Refusing to re-resolve the mutable catalog."
                        .to_string(),
                );
            }
        }
        jobs.insert(snapshot.job_id.clone(), snapshot);
    }
    jobs
}

async fn health(
    State(runtime): State<ServerRuntime>,
    Extension(identity): Extension<ServerHealthIdentity>,
    Extension(distribution): Extension<DistributionContext>,
) -> Json<HealthResponse> {
    let (model_installed, model_resident) = runtime.health_model_state();
    Json(HealthResponse {
        status: if runtime.model_pack_path.launch_attestation_failed() {
            "error"
        } else {
            "ok"
        },
        server_version: identity.server_version,
        pid: identity.pid,
        instance_token: identity.instance_token.clone(),
        model_installed,
        model_resident,
        native_active_count: idle_activity::native_activity_active_count() as u64,
        idle_seconds: idle_activity::native_activity_idle_seconds(Instant::now()),
        abandoned_worker_count: realtime::abandoned_stuck_worker_count() as u64,
        catalog_degraded: catalog_degraded_reason(&distribution),
        voice_id_min_enrollment_speech_seconds:
            openasr_core::diarize::voice_id::MIN_SAMPLE_SPEECH_SECONDS,
        recognized_audio_extensions: openasr_core::recognized_audio_extensions()
            .iter()
            .map(|extension| (*extension).to_string())
            .collect(),
    })
}

/// Best-effort diagnostic from the current local marker; never load a catalog
/// or read an unbounded file on the health path.
fn catalog_degraded_reason(distribution: &DistributionContext) -> Option<String> {
    use std::io::Read;
    const MAX_MARKER_BYTES: u64 = 1024 * 1024;
    let home = distribution.openasr_home().ok()?;
    let path = openasr_core::default_catalog_degraded_marker_path(home);
    if !std::fs::symlink_metadata(&path).ok()?.is_file() {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    if file
        .take(MAX_MARKER_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()? as u64
        > MAX_MARKER_BYTES
    {
        return None;
    }
    serde_json::from_slice::<openasr_core::CatalogDegradedStatus>(&bytes)
        .ok()
        .map(|status| status.reason)
}

async fn models(
    State(runtime): State<ServerRuntime>,
    Extension(distribution): Extension<DistributionContext>,
) -> Result<Json<ModelsResponse>, ApiError> {
    tokio::task::spawn_blocking(move || served_models(&runtime, &distribution))
        .await
        .map_err(ApiError::BackendJoin)?
}

fn served_models(
    runtime: &ServerRuntime,
    distribution: &DistributionContext,
) -> Result<Json<ModelsResponse>, ApiError> {
    let items: Vec<ModelResponse> = match runtime.backend {
        BackendKind::Mock => runtime_registry(None)
            .map_err(ApiError::from)?
            .into_iter()
            .map(|card| served_model_item(card.id, None))
            .collect(),
        BackendKind::Native => {
            // Empty list is the no-pack state, not an error. Bound-but-unreadable
            // packs fail closed through `resolve_served_native_pack`.
            match runtime.resolve_served_native_pack()? {
                None => Vec::new(),
                Some(served) => {
                    let pull = bound_pack_display_pull(
                        distribution,
                        served.snapshot.path(),
                        &served.identity.model_id,
                    );
                    vec![served_model_item(served.identity.model_id, pull)]
                }
            }
        }
    };
    Ok(Json(ModelsResponse {
        object: "list",
        data: items,
    }))
}

fn served_model_item(id: String, pull: Option<String>) -> ModelResponse {
    ModelResponse {
        pull: pull.filter(|value| !value.is_empty() && value != &id),
        id,
        object: "model",
        owned_by: "openasr",
    }
}

fn bound_pack_display_pull(
    distribution: &DistributionContext,
    pack_path: &Path,
    model_id: &str,
) -> Option<String> {
    let home = distribution.openasr_home().ok()?;
    let packs = list_installed_packs(&home).ok()?;
    packs
        .into_iter()
        .find(|pack| pack.path == pack_path)
        .map(|pack| pack.pull)
        .filter(|pull| pull != model_id)
}

async fn catalog(
    Extension(distribution): Extension<DistributionContext>,
) -> Result<Json<openasr_core::ModelCatalog>, ApiError> {
    let home = distribution.openasr_home()?;
    let catalog = load_catalog_for_optional_source(distribution.catalog_source(), &home)
        .map_err(ApiError::Catalog)?;
    Ok(Json(catalog))
}

async fn capabilities(
    State(runtime): State<ServerRuntime>,
    Extension(distribution): Extension<DistributionContext>,
) -> Result<Json<CapabilitiesResponse>, ApiError> {
    tokio::task::spawn_blocking(move || served_capabilities(&runtime, &distribution))
        .await
        .map_err(ApiError::BackendJoin)?
}

fn served_capabilities(
    runtime: &ServerRuntime,
    distribution: &DistributionContext,
) -> Result<Json<CapabilitiesResponse>, ApiError> {
    let transcription = if runtime.backend == BackendKind::Native {
        match runtime.resolve_served_native_pack()? {
            Some(served) => {
                native_runtime_transcription_capabilities_for_path(served.snapshot.path())
            }
            None => TranscriptionBackendCapabilities::for_backend_kind(runtime.backend),
        }
    } else {
        TranscriptionBackendCapabilities::for_backend_kind(runtime.backend)
    };
    Ok(Json(CapabilitiesResponse {
        object: "capabilities",
        transcription,
        realtime: realtime_capabilities_for_runtime_and_distribution(runtime, distribution),
    }))
}

/// Read-only compute-device enumeration for the local UI's execution-target
/// picker. Derives the device list from *this* (the daemon's) ggml runtime, so
/// a shell built in a different backend shape than the sidecar (e.g. a CPU-only
/// desktop supervising a Vulkan sidecar on Windows) sees the backends inference
/// actually runs on instead of its own. Pure hardware facts, no secrets; sits
/// behind the same local auth layer as `/v1/capabilities`.
async fn devices() -> Json<DevicesResponse> {
    let runtime = openasr_core::GgmlRuntimeInfo::detect();
    let devices = openasr_core::compute_devices_from_runtime(&runtime);
    let default_execution_target = openasr_core::default_execution_target(&devices);
    Json(DevicesResponse {
        object: "devices",
        default_execution_target,
        devices,
    })
}

pub(crate) fn realtime_capabilities_for_runtime(
    runtime: &ServerRuntime,
) -> RealtimeBackendCapabilities {
    let mut capabilities = if runtime.backend == BackendKind::Native {
        match runtime.resolve_served_native_pack() {
            Ok(Some(served)) => {
                cached_native_realtime_capabilities_for_path(served.snapshot.path())
            }
            Ok(None) => RealtimeBackendCapabilities::for_backend_kind(runtime.backend),
            Err(_) => RealtimeBackendCapabilities::for_backend_kind(runtime.backend),
        }
    } else {
        RealtimeBackendCapabilities::for_backend_kind(runtime.backend)
    };
    // Re-derive product policy on every ask instead of trusting a cached pack
    // capability. Realtime Voice ID remains file-only regardless of the active
    // ASR or installed speaker packs.
    capabilities.diarization =
        openasr_core::realtime::realtime_diarization_capability(capabilities.mode);
    capabilities
}

pub(crate) fn realtime_capabilities_for_runtime_and_distribution(
    runtime: &ServerRuntime,
    _distribution: &DistributionContext,
) -> RealtimeBackendCapabilities {
    realtime_capabilities_for_runtime(runtime)
}

/// Deriving realtime capabilities reads GGUF metadata from disk; every session
/// asks 2-3 times, so memoize per pack path. A default-model rebind can replace
/// the file at the same path (same-id reinstall) or switch to another pack, so
/// the cache is dropped on rebind rather than trusted for the process lifetime.
fn cached_native_realtime_capabilities_for_path(path: &Path) -> RealtimeBackendCapabilities {
    let cache = native_realtime_capabilities_cache();
    if let Ok(cache) = cache.lock()
        && let Some(capabilities) = cache.get(path)
    {
        return *capabilities;
    }
    let capabilities = native_runtime_realtime_capabilities_for_path(path);
    if let Ok(mut cache) = cache.lock() {
        cache.insert(path.to_path_buf(), capabilities);
    }
    capabilities
}

fn native_realtime_capabilities_cache()
-> &'static Mutex<HashMap<PathBuf, RealtimeBackendCapabilities>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, RealtimeBackendCapabilities>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn invalidate_cached_native_realtime_capabilities() {
    if let Ok(mut cache) = native_realtime_capabilities_cache().lock() {
        cache.clear();
    }
}

// TS export for the HTTP daemon response wire contract (`/health`,
// `/v1/models`, `/v1/capabilities`, `/v1/devices`): gated to `cfg(test)` so
// ts-rs is a dev-only dependency, never part of the shipped rlib. See
// `src/http_wire_bindings_test.rs` for the golden "regenerate == committed"
// guard, and its module doc for the directory-layout rationale (a few
// openasr-core capability leaf types are legitimately re-exported here,
// alongside their already-committed copy under
// `crates/openasr-core/generated/realtime-wire/`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
#[allow(dead_code)] // rolled-back/fallback are transaction outcomes, not steady-state GET values
pub(crate) enum DefaultModelActivationState {
    Committed,
    RolledBack,
    Unavailable,
    Fallback,
}

/// Wire name for `POST /v1/audio/precise-timeline` JSON bodies. Runtime
/// responses use `openasr_core::Transcription`; this export keeps the
/// committed http-wire set covering the alignment endpoint.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
#[allow(dead_code)]
struct PreciseTimeline {
    text: String,
    language: Option<String>,
    segments: Vec<PreciseTimelineSegment>,
    words: Vec<PreciseTimelineWord>,
}

#[derive(Debug, Clone, Serialize)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
#[allow(dead_code)]
struct PreciseTimelineSegment {
    start: f32,
    end: f32,
    text: String,
    words: Vec<PreciseTimelineWord>,
}

#[derive(Debug, Clone, Serialize)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
#[allow(dead_code)]
struct PreciseTimelineWord {
    word: String,
    start: f32,
    end: f32,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
struct HealthResponse {
    status: &'static str,
    server_version: &'static str,
    pid: u32,
    instance_token: Option<String>,
    /// Whether a model is currently bound and ready to serve transcription
    /// requests. `false` on a fresh install with zero pulled models -- the
    /// daemon is still up and healthy, it just has nothing to transcribe with
    /// yet. Clients should treat this as "go install a model", not "daemon
    /// unreachable".
    model_installed: bool,
    /// Whether the bound model's runtime is currently resident in memory,
    /// i.e. ready to transcribe instantly with no cold-load latency. Added in
    /// 0.1.13 alongside the `idle_unload` reaper actually releasing the
    /// runtime after an idle period: `model_installed: true,
    /// model_resident: false` means a model is bound but its runtime has been
    /// unloaded (idle past the configured `idle_unload` threshold, or never
    /// loaded yet this boot) -- the next transcription request pays a cold
    /// rebuild before it can run, but is not itself an error. Always `false`
    /// when `model_installed` is `false` (nothing to be resident). Additive:
    /// absent in the pre-0.1.13 contract, so an older client that only reads
    /// `model_installed` keeps working unchanged.
    model_resident: bool,
    /// Debug-observability field: the process-wide count of currently active
    /// native requests/sessions (see the `idle_activity` module doc) --
    /// in-flight offline transcriptions/translations and attached realtime
    /// native-streaming sessions both count. Not gated on `model_installed`;
    /// reads `0` on the mock backend and on a fresh install with no model
    /// bound, since nothing ever enters the tracker there. Not a stable
    /// health signal on its own -- a transient nonzero count during a single
    /// request is normal, not a problem -- but useful when diagnosing why
    /// `idle_unload` has not fired ("is a session still counted active?").
    /// Additive: absent in the pre-0.1.14 contract.
    native_active_count: u64,
    /// Debug-observability field: seconds elapsed since the process-wide
    /// native activity count last returned to zero, as of this response
    /// (`0` while `native_active_count` is nonzero -- there is no
    /// meaningful idle duration mid-request). Pairs with
    /// `native_active_count` to diagnose `idle_unload` timing: compare
    /// against the configured `idle_unload` threshold to see how close the
    /// next sweep is. Additive: absent in the pre-0.1.14 contract.
    idle_seconds: u64,
    /// Debug-observability field: the process-wide count of native streaming
    /// decode workers the decode watchdog has abandoned because a decode never
    /// returned within its budget (each presumed a permanently wedged OS
    /// thread pinning a resident model runtime). Normally `0`; a nonzero value
    /// is a strong signal of a GPU/driver-level decode hang. The daemon fails
    /// loud and exits once this reaches its internal threshold (so a
    /// supervisor can restart it with a clean slate), making this the field to
    /// watch for that condition. Reads `0` on the mock backend. Additive:
    /// absent in the pre-0.1.15 contract.
    abandoned_worker_count: u64,
    /// `Some(reason)` when the model catalog most recently loaded on this
    /// machine came from a degraded tier (the on-disk signed cache, or the
    /// embedded offline snapshot) rather than a freshly verified primary
    /// source -- e.g. the primary catalog fetch/bundled resource failed, or a
    /// boot-local candidate's epoch sat below this machine's recorded
    /// anti-rollback floor. `reason` is the human-readable cause, for
    /// operator/shell diagnostics. `None` means either the last load used the
    /// primary source, or no catalog load has recorded a status yet (e.g. a
    /// backend that never touches the catalog). Best-effort: a stale/missing
    /// status file reads as `None`, never as an error -- see
    /// `openasr_core::read_catalog_degraded_status` and
    /// `docs/RELEASING.md#catalog-compatibility`. Additive: absent in the pre-0.1.16
    /// contract.
    catalog_degraded: Option<String>,
    /// Seconds of net speech Voice ID enrollment requires before it accepts a
    /// sample (`openasr_core::diarize::voice_id::MIN_SAMPLE_SPEECH_SECONDS`).
    /// A build constant, not per-request state, but this is the one contract
    /// every client already polls at startup, and it is the single source of
    /// truth for a number a UI would otherwise have to hand-copy (see that
    /// constant's own doc for why registration budgets a margin over
    /// recognition's shorter continuous-speech floor). Additive: absent in
    /// the pre-0.1.25 contract, in which case a client should keep whatever
    /// figure it last shipped with rather than treat the daemon as degraded.
    voice_id_min_enrollment_speech_seconds: f32,
    /// The audio/video file extensions this daemon's decode pipeline
    /// recognizes as media input (`openasr_core::recognized_audio_extensions()`,
    /// lowercase, no leading dot). The single source of truth a UI's file
    /// pickers and drag-and-drop router should read instead of hand-copying a
    /// list that drifts from core -- so the desktop transcribe picker, the
    /// Voice ID enrollment picker, and the window drop router all agree with
    /// exactly what this build can decode. Not per-request state (a build
    /// constant), surfaced here because `/health` is the one contract every
    /// client already polls at startup. Additive: absent in the pre-0.1.26
    /// contract, in which case a client should fall back to the list it last
    /// shipped with rather than treat the daemon as degraded.
    recognized_audio_extensions: Vec<String>,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelResponse>,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
struct ModelResponse {
    id: String,
    object: &'static str,
    owned_by: &'static str,
    /// Catalog pull (`family:quant`) when it differs from handshake `id`.
    /// Clients display this; they must still send `id` on session.start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pull: Option<String>,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
struct CapabilitiesResponse {
    object: &'static str,
    transcription: TranscriptionBackendCapabilities,
    realtime: RealtimeBackendCapabilities,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
struct DevicesResponse {
    object: &'static str,
    /// What the `auto` target resolves to on this daemon (`cpu` or
    /// `accelerated`), so a client can render the default without re-deriving
    /// it from the list.
    default_execution_target: String,
    devices: Vec<openasr_core::ComputeDevice>,
}

#[derive(Serialize)]
pub(crate) struct HistoryListResponse {
    pub(crate) object: &'static str,
    pub(crate) data: Vec<DaemonHistoryEntry>,
    /// Total rows matching the filter, ignoring `limit`/`offset` -- lets
    /// clients render pagination without a second request. Additive: absent
    /// in the pre-SQLite contract, so existing consumers that only read
    /// `data` are unaffected.
    pub(crate) total: usize,
    pub(crate) limit: usize,
    pub(crate) offset: usize,
}

#[derive(Serialize)]
pub(crate) struct DeleteHistoryResponse {
    pub(crate) deleted: bool,
    pub(crate) id: String,
}

#[derive(Serialize)]
struct LocalModelsResponse {
    object: &'static str,
    data: Vec<LocalModelResponse>,
}

#[derive(Serialize)]
struct LocalModelResponse {
    #[serde(flatten)]
    pack: InstalledPack,
    is_default: bool,
}

#[derive(Serialize)]
struct DeleteModelResponse {
    deleted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pack: Option<InstalledPack>,
}

#[derive(Debug, Deserialize)]
struct ImportLocalModelRequest {
    path: PathBuf,
    #[serde(default)]
    accept_license: Option<bool>,
}

#[derive(Debug, Serialize)]
struct ImportLocalModelResponse {
    object: &'static str,
    installed: InstalledPack,
}

#[derive(Debug, Deserialize)]
struct StartPullRequest {
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    from: Option<PathBuf>,
    #[serde(default)]
    accept_license: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct SetDefaultRequest {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    pull: Option<String>,
}

impl SetDefaultRequest {
    fn reference(&self) -> Result<String, ApiError> {
        if let Some(pull) = self
            .pull
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            return Ok(pull.to_string());
        }
        let id = self
            .id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                ApiError::BadRequest(
                    "Set-default request requires either 'pull' or 'id'.".to_string(),
                )
            })?;
        Ok(self
            .quant
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map_or_else(|| id.to_string(), |quant| format!("{id}:{quant}")))
    }

    fn is_auto_request(&self) -> bool {
        self.pull
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .is_none()
            && self
                .quant
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .is_none()
            && self
                .id
                .as_deref()
                .map(str::trim)
                .is_some_and(|value| !value.is_empty() && !value.contains(':'))
    }

    fn quant_preference_for_pack(&self, pack: &InstalledPack) -> QuantPreference {
        if self.is_auto_request() {
            QuantPreference::Auto
        } else {
            QuantPreference::pinned(&pack.quant)
        }
    }
}

#[derive(Serialize)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(export_to = "generated/http-wire/"))]
pub(crate) struct DefaultModelResponse {
    object: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    default_model: Option<String>,
    /// Tri-state read straight off `openasr_core::default_selection::
    /// DefaultModelResolution`: "installed" (`pack`/`default_pull` populated),
    /// "not_installed" (a default is configured but has no matching installed
    /// pack -- `default_model` still names it), or "unset" (nothing configured
    /// at all). Always present, unlike the other fields, so a client can
    /// distinguish "reinstall your default" from "choose a model" without
    /// falling back to null-checking `pack`.
    default_model_status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    default_pull: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pack: Option<InstalledPack>,
    /// Live activation projection. `committed` is returned only when the V2
    /// durable selection resolves to the same pack currently bound by the
    /// daemon; every other state is fail-closed as `unavailable`.
    activation: DefaultModelActivationState,
    /// Operator idle-after-busy ASR switch. Present only while a pending
    /// rebind is waiting for the current tasks to finish.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[cfg_attr(test, ts(optional))]
    idle_switch_pending: Option<String>,
}

#[derive(Debug)]
pub(crate) enum ApiError {
    BadRequest(String),
    NotFound(String),
    Conflict(String),
    Forbidden(String),
    /// HTTP 403 with `error.type = authorization_error`. Distinct from
    /// [`Self::Forbidden`], which stays `openasr_error` (pause/cancel).
    Authorization(String),
    Busy(String),
    Catalog(CatalogError),
    Config(openasr_core::ConfigError),
    Format(String),
    Home(OpenAsrHomeError),
    History(DaemonHistoryStoreError),
    JobStore(String),
    RequestAttemptIdentity(String),
    MultipartRejection(MultipartRejection),
    Multipart(axum::extract::multipart::MultipartError),
    AudioPreparation(AudioPreparationError),
    Backend(openasr_core::BackendError),
    ModelSessionCapacity(ModelSessionAdmissionError),
    BackendJoin(tokio::task::JoinError),
    Pull(PullError),
    Registry(openasr_core::RegistryError),
    Serialize(serde_json::Error),
    TempFile(std::io::Error),
    /// The upload's temp volume ran (or was about to run) low on free space
    /// mid-stream. The message is pre-built at the call site since it needs
    /// the probed byte counts and temp-dir path.
    InsufficientDiskSpace(String),
}

impl From<openasr_core::RuntimeRegistryError> for ApiError {
    fn from(error: openasr_core::RuntimeRegistryError) -> Self {
        match error {
            openasr_core::RuntimeRegistryError::Registry(error) => Self::Registry(error),
            openasr_core::RuntimeRegistryError::Catalog(error) => Self::Catalog(error),
        }
    }
}

impl From<openasr_core::default_selection::DefaultSelectionError> for ApiError {
    fn from(error: openasr_core::default_selection::DefaultSelectionError) -> Self {
        match error {
            openasr_core::default_selection::DefaultSelectionError::Config(error) => {
                Self::Config(error)
            }
            openasr_core::default_selection::DefaultSelectionError::Pull(error) => {
                Self::Pull(error)
            }
            openasr_core::default_selection::DefaultSelectionError::Catalog(error) => {
                Self::Catalog(error)
            }
            openasr_core::default_selection::DefaultSelectionError::NotCommitted { reason } => {
                Self::BadRequest(format!("default selection was not committed: {reason}"))
            }
            openasr_core::default_selection::DefaultSelectionError::Corrupt { path, reason } => {
                Self::BadRequest(format!(
                    "active default selection is corrupt at {}: {reason}",
                    path.display()
                ))
            }
        }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(message) | Self::Format(message) => f.write_str(message),
            Self::NotFound(message) => f.write_str(message),
            Self::Conflict(message)
            | Self::Forbidden(message)
            | Self::Authorization(message)
            | Self::Busy(message) => f.write_str(message),
            Self::Catalog(error) => write!(f, "Could not load model catalog: {error}"),
            Self::Config(error) => write!(f, "Could not read or update OpenASR config: {error}"),
            Self::Home(error) => write!(f, "Could not resolve OpenASR home: {error}"),
            Self::History(error) => write!(f, "Could not update transcription history: {error}"),
            Self::JobStore(message) | Self::RequestAttemptIdentity(message) => f.write_str(message),
            Self::MultipartRejection(error) => write!(f, "Could not read multipart form: {error}"),
            Self::Multipart(error) => write!(f, "{}", multipart_error_message(error)),
            Self::AudioPreparation(error) => {
                write!(
                    f,
                    "Could not prepare uploaded audio for transcription: {error}"
                )
            }
            Self::Backend(error) => write!(f, "Could not transcribe audio: {error}"),
            Self::ModelSessionCapacity(error) => write!(
                f,
                "Model '{}' is at its concurrent native session limit ({}). Retry when an existing request finishes, or increase --max-native-sessions-per-model if this host has enough memory.",
                error.model_identity, error.limit,
            ),
            Self::BackendJoin(error) => {
                write!(
                    f,
                    "Could not transcribe audio: backend task failed: {error}"
                )
            }
            Self::Pull(error) => write!(f, "Could not pull model pack: {error}"),
            Self::Registry(error) => write!(f, "Could not load model registry: {error}"),
            Self::Serialize(error) => write!(f, "Could not render transcription response: {error}"),
            Self::TempFile(error) => {
                write!(
                    f,
                    "Could not prepare uploaded audio for transcription: {error}"
                )
            }
            Self::InsufficientDiskSpace(message) => f.write_str(message),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, message, error_type) = match self {
            Self::Authorization(message) => (StatusCode::FORBIDDEN, message, "authorization_error"),
            other => {
                let (status, message) = match other {
                    Self::BadRequest(message) | Self::Format(message) => {
                        (StatusCode::BAD_REQUEST, message)
                    }
                    Self::NotFound(message) => (StatusCode::NOT_FOUND, message),
                    Self::Conflict(message) => (StatusCode::CONFLICT, message),
                    Self::Forbidden(message) => (StatusCode::FORBIDDEN, message),
                    Self::Busy(message) => (StatusCode::TOO_MANY_REQUESTS, message),
                    Self::Catalog(error) => {
                        let status = if matches!(
                            &error,
                            CatalogError::InvalidPullReference(_)
                                | CatalogError::UnknownModel { .. }
                                | CatalogError::AmbiguousModelRef { .. }
                                | CatalogError::UnknownQuant { .. }
                                | CatalogError::ConflictingQuant { .. }
                        ) {
                            StatusCode::BAD_REQUEST
                        } else {
                            StatusCode::INTERNAL_SERVER_ERROR
                        };
                        (status, format!("Could not load model catalog: {error}"))
                    }
                    Self::Config(error) => (
                        config_error_status(&error),
                        format!("Could not read or update OpenASR config: {error}"),
                    ),
                    Self::Home(error) => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Could not resolve OpenASR home: {error}"),
                    ),
                    Self::History(error) => {
                        let status = if matches!(
                            error,
                            DaemonHistoryStoreError::InvalidId { .. }
                                | DaemonHistoryStoreError::InvalidRecord { .. }
                                | DaemonHistoryStoreError::RevisionOutOfRange { .. }
                        ) {
                            StatusCode::BAD_REQUEST
                        } else {
                            StatusCode::INTERNAL_SERVER_ERROR
                        };
                        (
                            status,
                            format!("Could not update transcription history: {error}"),
                        )
                    }
                    Self::JobStore(message) | Self::RequestAttemptIdentity(message) => {
                        (StatusCode::INTERNAL_SERVER_ERROR, message)
                    }
                    Self::MultipartRejection(error) => (
                        StatusCode::BAD_REQUEST,
                        format!("Could not read multipart form: {error}"),
                    ),
                    Self::Multipart(error) => {
                        let status = error.status();
                        let message = multipart_error_message(&error);
                        (status, message)
                    }
                    Self::AudioPreparation(error) => (
                        StatusCode::BAD_REQUEST,
                        format!("Could not prepare uploaded audio for transcription: {error}"),
                    ),
                    Self::ModelSessionCapacity(error) => (
                        StatusCode::TOO_MANY_REQUESTS,
                        format!(
                            "Model '{}' is at its concurrent native session limit ({}). Retry when an existing request finishes, or increase --max-native-sessions-per-model if this host has enough memory.",
                            error.model_identity, error.limit,
                        ),
                    ),
                    Self::Backend(error) => {
                        let status = match &error {
                    openasr_core::BackendError::VoiceIdUnsupportedForRealtime { .. }
                    | openasr_core::BackendError::DiarizationNotSupported { .. }
                    | openasr_core::BackendError::DiarizationSegmenterUnavailable
                    | openasr_core::BackendError::ExternalDiarizationFailed { .. }
                    | openasr_core::BackendError::VoiceIdIdentityFailed(_)
                    | openasr_core::BackendError::DiarizeSpeakersRequiresDiarization
                    | openasr_core::BackendError::SpeakerEmbeddingsRequireDiarization
                    | openasr_core::BackendError::PhraseBiasNotSupported { .. }
                    | openasr_core::BackendError::PhraseBiasUnsupportedByModel { .. }
                    | openasr_core::BackendError::RequestOptionUnsupportedByModel { .. }
                    | openasr_core::BackendError::NativeUnsupportedInputFormat { .. }
                    | openasr_core::BackendError::NativeModelSelectionMismatch { .. }
                    | openasr_core::BackendError::NativeModelPackPathRequired
                    | openasr_core::BackendError::NativeModelPackPathRejected { .. }
                    | openasr_core::BackendError::WordTimestampAlignmentRequiresWordTimestamps
                    | openasr_core::BackendError::WordTimestampAlignmentPackMissing { .. }
                    | openasr_core::BackendError::WordTimestampAlignmentFailed { .. }
                    | openasr_core::BackendError::ExecutionDeviceNotFound { .. }
                    | openasr_core::BackendError::ExecutionDeviceNotAddressable { .. }
                    | openasr_core::BackendError::ExecutionDeviceInitFailed { .. }
                    | openasr_core::BackendError::NativeInsufficientHostMemory { .. }
                    | openasr_core::BackendError::NativeFailClosed { .. } => {
                        // Native backend "fail-closed" is a deliberate, client-facing
                        // refusal (unexecutable/unsupported request or unusable pack),
                        // not a server fault -- genuine internal panics surface via
                        // BackendJoin. Classify it as 400, matching the fail-closed
                        // contract the api.rs native tests assert.
                        StatusCode::BAD_REQUEST
                    }
                    openasr_core::BackendError::ServeBatchUnavailable { retryable, .. } => {
                        if *retryable {
                            StatusCode::TOO_MANY_REQUESTS
                        } else {
                            StatusCode::SERVICE_UNAVAILABLE
                        }
                    }
                    // A caller-requested cancel is not a fault: the client asked
                    // to stop this in-flight transcription. 409 distinguishes it
                    // from the 400 fail-closed refusals and the 5xx faults.
                    openasr_core::BackendError::TranscriptionCanceled => StatusCode::CONFLICT,
                };
                        (status, format!("Could not transcribe audio: {error}"))
                    }
                    Self::BackendJoin(error) => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Could not transcribe audio: backend task failed: {error}"),
                    ),
                    Self::Pull(error) => {
                        let status = match &error {
                            PullError::InvalidTarget { .. }
                            | PullError::NonHttpsUrl { .. }
                            | PullError::NotInstalled { .. } => StatusCode::BAD_REQUEST,
                            PullError::LockHeld { .. } => StatusCode::CONFLICT,
                            PullError::InsufficientSpace { .. } => StatusCode::INSUFFICIENT_STORAGE,
                            _ => StatusCode::INTERNAL_SERVER_ERROR,
                        };
                        (status, format!("Could not pull model pack: {error}"))
                    }
                    Self::Registry(error) => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Could not load model registry: {error}"),
                    ),
                    Self::Serialize(error) => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Could not render transcription response: {error}"),
                    ),
                    Self::TempFile(error) => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Could not prepare uploaded audio for transcription: {error}"),
                    ),
                    Self::InsufficientDiskSpace(message) => {
                        (StatusCode::INSUFFICIENT_STORAGE, message)
                    }
                    Self::Authorization(_) => unreachable!("Authorization is selected by variant"),
                };
                let error_type = match status {
                    StatusCode::BAD_REQUEST => "invalid_request_error",
                    StatusCode::CONFLICT => "conflict_error",
                    StatusCode::NOT_FOUND => "not_found_error",
                    StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
                    StatusCode::SERVICE_UNAVAILABLE => "service_unavailable_error",
                    StatusCode::INSUFFICIENT_STORAGE => "insufficient_storage_error",
                    _ => "openasr_error",
                };
                (status, message, error_type)
            }
        };

        // Log every failed request to stderr (captured in daemon.log by the
        // desktop sidecar) with the status and message that also went out in
        // the HTTP response body. Before this, a failing request left no
        // trace in the daemon log at all -- only the one-line startup banner
        // -- making field reports impossible to diagnose from logs alone.
        eprintln!("openasr-server: request failed status={status} message={message}");

        (
            status,
            Json(ErrorResponse {
                error: ErrorBody {
                    message,
                    r#type: error_type,
                    param: None,
                    code: None,
                },
            }),
        )
            .into_response()
    }
}

fn config_error_status(error: &openasr_core::ConfigError) -> StatusCode {
    match error {
        openasr_core::ConfigError::UnknownKey(_)
        | openasr_core::ConfigError::UnsupportedBackend(_)
        | openasr_core::ConfigError::UnsupportedDownloadSource(_)
        | openasr_core::ConfigError::UnsupportedDefaultBackend(_)
        | openasr_core::ConfigError::UnsupportedPreferencesVersion { .. }
        | openasr_core::ConfigError::InvalidPreference { .. }
        | openasr_core::ConfigError::UnknownModel(_)
        | openasr_core::ConfigError::ModelResolution(_)
        | openasr_core::ConfigError::RuntimeModelResolution(_) => StatusCode::BAD_REQUEST,
        openasr_core::ConfigError::ReadConfig { .. }
        | openasr_core::ConfigError::ParseConfig { .. }
        | openasr_core::ConfigError::CreateHome { .. }
        | openasr_core::ConfigError::SerializeConfig(_)
        | openasr_core::ConfigError::WriteConfig { .. } => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// `axum::extract::multipart::MultipartError`'s `Display` always renders the
/// generic "Error parsing `multipart/form-data` request", even when the
/// underlying cause is the upload exceeding [`MAX_TRANSCRIPTION_UPLOAD_BYTES`]
/// (`DefaultBodyLimit`). That generic text reads like a malformed-body/encoding
/// bug when the real, actionable cause is "file too large". `MultipartError`'s
/// `status`/`body_text` already classify the underlying `multer` error
/// correctly, so use those instead of the raw `Display` for the client-facing
/// message.
fn multipart_error_message(error: &axum::extract::multipart::MultipartError) -> String {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        format!(
            "Uploaded file is too large. The daemon accepts uploads up to {} GB; \
             split the recording or use a smaller/compressed file.",
            MAX_TRANSCRIPTION_UPLOAD_BYTES / (1024 * 1024 * 1024)
        )
    } else {
        format!("Could not read multipart form: {error}")
    }
}

#[derive(Serialize)]
struct ErrorResponse {
    error: ErrorBody,
}

#[derive(Serialize)]
struct ErrorBody {
    message: String,
    r#type: &'static str,
    /// Always `null` today. Present (not skipped) so clients written against
    /// the OpenAI error envelope find every key they expect: `{"error":
    /// {"message", "type", "param", "code"}}`.
    param: Option<String>,
    code: Option<String>,
}

#[cfg(test)]
#[path = "http_wire_bindings_test.rs"]
mod http_wire_bindings_test;

#[cfg(test)]
mod model_session_capacity_error_tests {
    use std::num::NonZeroUsize;

    use axum::response::IntoResponse;

    use super::{ApiError, ModelSessionAdmissionError, StatusCode};

    #[test]
    fn model_session_capacity_is_a_retryable_http_overload() {
        let response = ApiError::ModelSessionCapacity(ModelSessionAdmissionError {
            model_identity: "native:whisper-small@pack-a".to_string(),
            limit: NonZeroUsize::new(1).unwrap(),
        })
        .into_response();

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    }
}

#[cfg(fuzzing)]
pub mod fuzz {
    pub use super::realtime::fuzz_parse_client_message;
    pub use super::routes::voice_id::{fuzz_parse_enroll_multipart, fuzz_parse_sample_multipart};
}

#[cfg(any(test, feature = "test-support"))]
pub mod testing;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
#[path = "ssot_redteam_tests.rs"]
mod ssot_redteam_tests;
