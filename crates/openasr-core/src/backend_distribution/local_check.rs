//! Compare one installed public ASR pack on CPU and the exact scoped plugin.
//! Only the isolated workers load the model or run native inference.
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
use crate::{
    CatalogBackendVendor, CatalogModel, CatalogModelKind, ExecutionProvider, ExecutionRouteRequest,
    ExecutionTarget, InstalledModelStore, InstalledPack, LicenseClass, LongFormMode,
    LongFormOptions, ModelAvailability, NativeBackend, NativeBackendBatch,
    NativeExecutionReceiptCollector, NativeExecutionServices, OPENASR_CATALOG_FILE_ENV_VAR,
    OPENASR_CATALOG_IDENTITY_ENV_VAR, PhysicalResourceKey, QualificationBackendPack,
    RequestAttemptId, RequestExecutionContext, RequestSource, Transcription, TranscriptionRequest,
    backend_distribution::BACKEND_QUALIFICATION_SCOPE_ENV,
    backend_plugin_activation_status, builtin_model_family_inventory,
    bundled_backend_activation_status, canonical_quant_tag, cer_counts,
    device::{
        execution_policy::ExecutionPlacement,
        execution_route::physical_gpu_identities_from_enumerated,
    },
    enumerate_compute_devices_from_ggml, ggml_available_devices, normalize_text, peak_rss_bytes,
    probe_wav_duration, qualification_backend_from_environment, resolve_execution_route,
    resolve_local_catalog_env_override, wer_counts,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

const CHILD_ARG: &str = "__openasr-local-backend-check-child";
const PROBE_TIMEOUT: Duration = Duration::from_secs(90);
const WIRE_LIMIT: u64 = 16 * 1024;
const WARM_RUNS: usize = 3;

#[derive(Clone, Copy, Serialize, Deserialize)]
pub enum Fixture {
    English,
    Mandarin,
}

impl Fixture {
    pub fn for_model(model: &CatalogModel) -> Option<Self> {
        if model.languages.iter().any(|language| language == "en") {
            Some(Self::English)
        } else if model.languages.iter().any(|language| language == "zh") {
            Some(Self::Mandarin)
        } else {
            None
        }
    }

    pub fn audio(self) -> (&'static str, &'static [u8]) {
        match self {
            Self::English => ("jfk.wav", include_bytes!("../../../../fixtures/jfk.wav")),
            Self::Mandarin => (
                "zh_sample.wav",
                include_bytes!("../../../../fixtures/zh_sample.wav"),
            ),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    pack: Option<InstalledPack>,
    fixture: Option<Fixture>,
    backend: Option<QualificationBackendPack>,
    cached_device: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reading {
    model_sha256: String,
    audio_seconds: f64,
    text_sha256: [u8; 32],
    metrics: Metrics,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Metrics {
    provider: String,
    stable_device_id: String,
    physical_device_key: Option<String>,
    device_fingerprint: Option<String>,
    placement: ExecutionPlacement,
    backend_id: Option<String>,
    device_target: Option<String>,
    driver_version: Option<String>,
    artifact_fingerprint: Option<String>,
    first_seconds: f64,
    median_seconds: f64,
    peak_rss_bytes: Option<u64>,
    dedicated_commit_bytes: Option<u64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum ChildReply {
    CacheHit,
    Completed(Box<Reading>),
    Rejected(String),
}

pub(super) fn confirm_device(
    home: &Path,
    scope: &str,
    backend: QualificationBackendPack,
    fingerprint: &str,
) -> Result<()> {
    let job = Job {
        pack: None,
        fixture: None,
        backend: Some(backend),
        cached_device: Some(fingerprint.to_owned()),
    };
    if run_worker(
        Some((&home.canonicalize()?, scope)),
        &job,
        &tempfile::tempdir()?,
    )?
    .is_some()
    {
        return Err("Unexpected inference during device confirmation".into());
    }
    Ok(())
}

pub(super) fn verify(
    home: &Path,
    scope: &str,
    backend: QualificationBackendPack,
    sample: (InstalledPack, Fixture),
    cached: Option<Value>,
    gpu_dir: &tempfile::TempDir,
) -> Result<Value> {
    let home = home.canonicalize()?;
    let provider = accelerated_provider(backend.vendor)?;
    let (mut pack, fixture) = sample;
    pack.path = pack.path.canonicalize()?;
    let pack_sha256 = pack.sha256.clone();
    let model = pack.pull.clone();
    let cached_device = cached
        .as_ref()
        .and_then(|r| r["accelerated"]["device_fingerprint"].as_str())
        .map(str::to_owned);
    let Some(accelerated) = run_worker(
        Some((&home, scope)),
        &Job {
            pack: Some(pack.clone()),
            fixture: Some(fixture),
            backend: Some(backend.clone()),
            cached_device,
        },
        gpu_dir,
    )?
    else {
        return cached.ok_or_else(|| "Unexpected device cache hit".into());
    };
    validate_reading(&accelerated, &pack_sha256, provider, Some(&backend))?;
    let cpu = run_worker(
        None,
        &Job {
            pack: Some(pack),
            fixture: Some(fixture),
            backend: None,
            cached_device: None,
        },
        &tempfile::tempdir()?,
    )?
    .ok_or("Unexpected CPU cache hit")?;
    validate_reading(&cpu, &pack_sha256, ExecutionProvider::Cpu, None)?;
    if !(cpu.audio_seconds == accelerated.audio_seconds
        && cpu.text_sha256 == accelerated.text_sha256)
    {
        return Err("Local CPU and accelerated transcripts differ on the bundled recording".into());
    }

    let speedup = cpu.metrics.median_seconds / accelerated.metrics.median_seconds;
    if !(speedup.is_finite() && speedup > 0.0) {
        return Err("Invalid local speedup".into());
    }
    Ok(json!({
        "schema_version": 1,
        "model": model,
        "model_sha256": pack_sha256,
        "audio_fixture": fixture.audio().0,
        "audio_seconds": cpu.audio_seconds,
        "cpu": cpu.metrics,
        "accelerated": accelerated.metrics,
        "speedup": speedup,
    }))
}

fn accelerated_provider(vendor: CatalogBackendVendor) -> Result<ExecutionProvider> {
    match vendor {
        CatalogBackendVendor::Cuda => Ok(ExecutionProvider::Cuda),
        CatalogBackendVendor::Hip => Ok(ExecutionProvider::Hip),
        CatalogBackendVendor::Vulkan => Ok(ExecutionProvider::Vulkan),
        _ => Err("This backend does not have an accelerated local check".into()),
    }
}

pub(super) fn sample(
    home: &Path,
    catalog: &crate::ModelCatalog,
    vendor: CatalogBackendVendor,
) -> std::result::Result<(InstalledPack, Fixture), super::BackendActivationError> {
    use super::BackendActivationError as Error;
    let provider =
        accelerated_provider(vendor).map_err(|e| Error::LocalVerification(e.to_string()))?;
    let packs = InstalledModelStore::read(home)
        .map_err(|e| Error::Store(e.to_string()))?
        .into_packs();
    let models = &catalog.models;
    let inventory = builtin_model_family_inventory();
    packs
        .into_iter()
        .filter_map(|pack| {
            let model = models.iter().find(|model| {
                model.id == pack.model_id
                    && model.public
                    && !model.experimental
                    && model.kind == CatalogModelKind::AsrModel
                    && model.license_class == LicenseClass::Permissive
                    && model.availability() == ModelAvailability::Available
            })?;
            let fixture = Fixture::for_model(model)?;
            let caps = &inventory
                .families
                .iter()
                .find(|family| family.catalog_family_id == model.family)?
                .execution
                .execution_capabilities;
            let exact_quant = model.quants.iter().any(|quant| {
                pack.sha256 == quant.sha256
                    && pack.size_bytes == quant.size_bytes
                    && canonical_quant_tag(&pack.quant) == canonical_quant_tag(&quant.quant)
            });
            let supports_both = caps.cpu
                && caps.providers.iter().any(|row| {
                    row.provider == provider.as_str() && (row.full_device || row.hybrid)
                });
            (exact_quant && supports_both).then_some((pack, fixture))
        })
        .min_by(|(left, _), (right, _)| {
            (left.size_bytes, left.pull.as_str()).cmp(&(right.size_bytes, right.pull.as_str()))
        })
        .ok_or(Error::LocalModelRequired)
}

// One cold and three warm passes can exceed a single driver timeout (#505).
// A marker only extends the CPU deadline. It cannot stand in for a receipt.
struct WorkerDeadline {
    cpu: bool,
    completed: usize,
    deadline: Duration,
}

impl WorkerDeadline {
    fn new(cpu: bool) -> Self {
        Self {
            cpu,
            completed: 0,
            deadline: PROBE_TIMEOUT,
        }
    }

    fn pending(&mut self, scratch: &Path, elapsed: Duration) -> bool {
        if elapsed >= self.deadline {
            return false;
        }
        if self.cpu && self.completed < WARM_RUNS && pass_marker(scratch, self.completed).is_file()
        {
            self.completed += 1;
            self.deadline = (elapsed + PROBE_TIMEOUT).min(PROBE_TIMEOUT * (WARM_RUNS as u32 + 1));
        }
        true
    }
}

fn pass_marker(scratch: &Path, index: usize) -> PathBuf {
    scratch.join(format!("cpu-pass-{index}"))
}

fn forward_thread_limit(command: &mut Command, raw: Option<&str>, available: usize) {
    use crate::GgmlCpuGraphConfig;
    if let Some(count) = GgmlCpuGraphConfig::parse_thread_count_env(raw) {
        command.env(
            GgmlCpuGraphConfig::THREADS_ENV,
            count.min(available).to_string(),
        );
    }
}

// AMD's Vulkan driver skips its archive for extended-length profile paths.
// Keep the worker and its wire files on canonical paths. Only expose an
// ordinary drive path to profile consumers if Windows resolves it identically.
#[cfg(windows)]
fn driver_profile(scratch: &Path) -> &Path {
    if let Some(raw) = scratch.to_str().and_then(|p| p.strip_prefix(r"\\?\")) {
        let path = Path::new(raw);
        if matches!(path.components().next(), Some(std::path::Component::Prefix(p))
            if matches!(p.kind(), std::path::Prefix::Disk(_)))
            && path.is_absolute()
            && path
                .canonicalize()
                .is_ok_and(|resolved| resolved == scratch)
        {
            return path;
        }
    }
    scratch
}

fn run_worker(
    scoped_home: Option<(&Path, &str)>,
    job: &Job,
    temp: &tempfile::TempDir,
) -> Result<Option<Reading>> {
    let route = if scoped_home.is_some() {
        "accelerated"
    } else {
        "CPU"
    };
    let scratch = temp.path().canonicalize()?;
    write_wire(&scratch.join("job.json"), job)?;
    let mut command = Command::new(std::env::current_exe()?);
    command
        .arg(CHILD_ARG)
        .arg(&scratch)
        .current_dir(&scratch)
        .env_clear()
        .env("OPENASR_OFFLINE", "1")
        .env("HOME", &scratch)
        .env("USERPROFILE", &scratch)
        .env("APPDATA", &scratch)
        .env("LOCALAPPDATA", &scratch)
        .env("TMPDIR", &scratch)
        .env("TMP", &scratch)
        .env("TEMP", &scratch)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // Keep the environment isolated. Apply the same explicit GGML limit to
    // CPU-only work and the CPU portions of a hybrid graph.
    if let Ok(raw) = std::env::var(crate::GgmlCpuGraphConfig::THREADS_ENV) {
        forward_thread_limit(
            &mut command,
            Some(&raw),
            thread::available_parallelism().map_or(1, usize::from),
        );
    }
    #[cfg(windows)]
    if let Some(root) = std::env::var_os("SystemRoot") {
        command.env("SystemRoot", root);
    }
    if let Some((home, scope)) = scoped_home {
        #[cfg(windows)]
        if job.backend.as_ref().is_some_and(|b| {
            b.vendor == CatalogBackendVendor::Vulkan
                && b.device_target.starts_with("vk_caps_00001002_")
        }) {
            let profile = driver_profile(&scratch);
            for name in ["HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"] {
                command.env(name, profile);
            }
        }
        // Preserve adapter visibility, never search paths or driver overrides.
        for key in [
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
            "GGML_VK_VISIBLE_DEVICES",
        ] {
            if let Some(value) = std::env::var_os(key) {
                command.env(key, value);
            }
        }
        command
            .env("OPENASR_HOME", home)
            .env(BACKEND_QUALIFICATION_SCOPE_ENV, scope);
        let (local, warning) = resolve_local_catalog_env_override();
        if let Some(message) = warning {
            return Err(message.into());
        }
        if let Some(local) = local {
            command
                .env(
                    OPENASR_CATALOG_FILE_ENV_VAR,
                    std::path::absolute(local.path)?,
                )
                .env(OPENASR_CATALOG_IDENTITY_ENV_VAR, local.identity);
        } else if let Some(origin) = std::env::var_os("OPENASR_CATALOG_URL") {
            command.env("OPENASR_CATALOG_URL", origin);
        }
    } else {
        command.env("OPENASR_HOME", &scratch);
    }

    let mut child = command
        .spawn()
        .map_err(|e| format!("Could not start {route} local check: {e}"))?;
    let started = Instant::now();
    let mut deadline = WorkerDeadline::new(scoped_home.is_none());
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return Err(
                        format!("{route} local check crashed or exited with {status}").into(),
                    );
                }
                break;
            }
            Ok(None) if deadline.pending(&scratch, started.elapsed()) => {
                thread::sleep(Duration::from_millis(20))
            }
            state => {
                let _ = child.kill();
                child
                    .wait()
                    .map_err(|e| format!("Could not reap {route} local check: {e}"))?;
                state.map_err(|e| format!("Could not wait for {route} local check: {e}"))?;
                return Err(format!("{route} local check timed out").into());
            }
        }
    }
    match read_wire(&scratch.join("reply.json"))
        .map_err(|e| format!("Invalid {route} local check result: {e}"))?
    {
        ChildReply::Completed(reading) => Ok(Some(*reading)),
        ChildReply::CacheHit => Ok(None),
        ChildReply::Rejected(reason) => {
            Err(format!("{route} local check rejected: {reason}").into())
        }
    }
}

fn read_wire<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(WIRE_LIMIT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > WIRE_LIMIT {
        return Err("Local check message is too large".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn write_wire(path: &Path, value: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec(value)?;
    if bytes.len() as u64 > WIRE_LIMIT {
        return Err("Local check message is too large".into());
    }
    Ok(File::create_new(path)?.write_all(&bytes)?)
}

pub fn maybe_run_local_check_child(configure_threads: impl FnOnce()) -> Option<Result<()>> {
    let mut args = std::env::args_os().skip(1);
    if args.next()?.as_os_str() != CHILD_ARG {
        return None;
    }
    Some((|| {
        let scratch = PathBuf::from(args.next().ok_or("Missing local check workspace")?);
        if args.next().is_some() {
            return Err("Unexpected local check worker arguments".into());
        }
        if !(std::env::var("OPENASR_OFFLINE").as_deref() == Ok("1")
            && scratch.is_absolute()
            && scratch == std::env::current_dir()?.canonicalize()?
            && std::env::var_os("TMPDIR").as_deref() == Some(scratch.as_os_str()))
        {
            return Err("Local check worker requires an isolated offline workspace".into());
        }
        let job: Job = read_wire(&scratch.join("job.json"))?;
        configure_threads();
        let reply = match measure(&scratch, &job) {
            Ok(reply) => reply,
            Err(error) => ChildReply::Rejected(format!("{error:#}").chars().take(2048).collect()),
        };
        write_wire(&scratch.join("reply.json"), &reply)
    })())
}

fn measure(scratch: &Path, job: &Job) -> Result<ChildReply> {
    let home = crate::openasr_home()?;
    let selected = qualification_backend_from_environment(&home)?;
    if selected != job.backend {
        return Err("Worker qualification selector changed".into());
    }
    if let Some(expected) = &selected {
        if backend_plugin_activation_status()?.as_deref() != Some(expected.backend_id.as_str()) {
            return Err("Process did not load exactly the expected optional backend".into());
        }
    } else {
        if home != scratch {
            return Err("CPU check requires an empty OpenASR home".into());
        }
        bundled_backend_activation_status()?;
    }
    let raw_devices = ggml_available_devices();
    let devices = enumerate_compute_devices_from_ggml(&raw_devices);
    let (provider, target, stable_id, physical_key) = if let Some(backend) = &selected {
        let provider = accelerated_provider(backend.vendor)?;
        let mut matching = devices.iter().filter(|device| device.provider == provider);
        let device = matching
            .next()
            .ok_or("Selected GPU backend has no live device")?;
        // The scope attests a GPU target and driver, not an adapter ordinal.
        // With multiple provider devices we cannot bind the scope to one GPU.
        if matching.next().is_some() {
            return Err("Selected backend exposes multiple GPUs".into());
        }
        let id = physical_gpu_identities_from_enumerated(&devices)
            .into_iter()
            .find(|gpu| gpu.provider == provider && gpu.registry_ordinal == device.registry_ordinal)
            .ok_or("Selected GPU is not explicitly addressable")?;
        let key = device.addressability.physical_key().cloned();
        (
            provider,
            ExecutionTarget::Device(id.public_id),
            device.stable_id.clone(),
            key,
        )
    } else {
        let route = resolve_execution_route(&ExecutionRouteRequest::Cpu, &devices)?;
        (
            ExecutionProvider::Cpu,
            ExecutionTarget::Cpu,
            route.stable_id,
            None,
        )
    };

    let device_fingerprint = if selected.is_some() {
        Some(
            crate::local_device_fingerprint(&raw_devices, provider)
                .ok_or("Selected GPU does not expose a stable physical identity")?,
        )
    } else {
        None
    };
    if cached_device_matches(job.cached_device.as_deref(), device_fingerprint.as_deref()) {
        if let Some(pack) = &job.pack {
            let (size, digest) = super::sha256_file(&pack.path)?;
            if size != pack.size_bytes || digest != pack.sha256 {
                return Err("Verification model has changed".into());
            }
        }
        return Ok(ChildReply::CacheHit);
    }
    let (Some(pack), Some(fixture)) = (&job.pack, job.fixture) else {
        return Err("GPU changed after verification".into());
    };
    let services = Arc::new(NativeExecutionServices::for_local_process()?);
    let backend = NativeBackend::new(Arc::clone(&services));
    let mut batch = NativeBackendBatch::default();
    let (name, recording) = fixture.audio();
    let audio = scratch.join(name);
    File::create_new(&audio)?.write_all(recording)?;
    let audio_seconds = probe_wav_duration(&audio).ok_or("Invalid bundled local check audio")?;
    let pack_content_id = format!("sha256:{}", pack.sha256);

    let dedicated_peak = AtomicU64::new(0);
    thread::scope(|scope| -> Result<ChildReply> {
        let (_stop, sample) = mpsc::channel::<()>();
        let peak = &dedicated_peak;
        let broker = services.memory_broker();
        if selected.is_some() {
            scope.spawn(move || {
                while let Err(mpsc::RecvTimeoutError::Timeout) =
                    sample.recv_timeout(Duration::from_millis(10))
                {
                    peak.fetch_max(broker.committed_dedicated_bytes(), Ordering::Relaxed);
                }
            });
        }

        let mut warm = [0.0; WARM_RUNS];
        let mut first: Option<(f64, [u8; 32], ExecutionPlacement)> = None;
        for (index, sample) in std::iter::once(None)
            .chain(warm.iter_mut().map(Some))
            .enumerate()
        {
            let receipt = NativeExecutionReceiptCollector::new();
            let attempt =
                RequestAttemptId::generate().map_err(|_| "Missing local check request identity")?;
            let request = TranscriptionRequest::new(&audio, &pack.pull)
                .with_source(RequestSource::CliTranscribe)
                .with_model_pack_path(Some(pack.path.clone()))
                .with_execution_target(Some(target.clone()))
                .with_punctuation(false)
                .with_longform(Some(LongFormOptions {
                    mode: LongFormMode::Off,
                    ..Default::default()
                }))
                .with_execution_context(Arc::new(
                    RequestExecutionContext::uncancellable("local backend check")
                        .with_request_attempt_id(attempt)
                        .with_native_execution_receipt(receipt.clone()),
                ));
            let start = Instant::now();
            let result = backend.transcribe_batch_item(&mut batch, request)?;
            let seconds = start.elapsed().as_secs_f64();
            let text_sha256 = transcript_digest(&result, fixture, audio_seconds)?;
            let snapshot = receipt.snapshot();
            let facts = snapshot
                .facts
                .as_ref()
                .ok_or("Native execution did not return a receipt")?;
            let placement = facts.placement;
            snapshot.attest_activation(
                &pack_content_id,
                facts.resolved_runtime,
                provider,
                &stable_id,
                placement,
            )?;
            if facts.pack_size_bytes != pack.size_bytes {
                return Err("ASR pack size changed".into());
            }
            let actual_key = facts
                .actual_device
                .as_ref()
                .and_then(|device| device.provider_device_id.as_deref())
                .and_then(PhysicalResourceKey::new);
            if let Some(expected) = &physical_key
                && actual_key.as_ref() != Some(expected)
            {
                return Err("Local check ran on another physical GPU".into());
            }
            if let Some(expected) = &selected {
                if !(placement != ExecutionPlacement::CpuOnly
                    && facts.backend_id.as_deref() == Some(expected.backend_id.as_str())
                    && facts.device_target.as_deref() == Some(expected.device_target.as_str())
                    && facts.backend_driver_version.as_deref()
                        == Some(expected.driver_version.as_str())
                    && facts.backend_artifact_fingerprint.as_deref()
                        == Some(expected.artifact_fingerprint.as_str()))
                {
                    return Err(
                        "Accelerated execution fell back or used another backend binding".into(),
                    );
                }
                if !(snapshot
                    .placement
                    .observed_compute_nodes_by_backend
                    .iter()
                    .any(|(name, &count)| {
                        ExecutionProvider::from_backend_name(name) == provider && count > 0
                    }))
                {
                    return Err(
                        "No transcription graph compute was observed on the selected GPU".into(),
                    );
                }
            } else {
                if placement != ExecutionPlacement::CpuOnly || facts.backend_id.is_some() {
                    return Err("CPU check ran with an unexpected backend".into());
                }
            }
            match first {
                Some((_, digest, previous_placement)) => {
                    if text_sha256 != digest || placement != previous_placement {
                        return Err(
                            "Replaying the local check changed the transcript or placement".into(),
                        );
                    }
                }
                None => first = Some((seconds, text_sha256, placement)),
            }
            if selected.is_none() && index < WARM_RUNS {
                File::create_new(pass_marker(scratch, index))?;
            }
            if let Some(sample) = sample {
                *sample = seconds;
            }
        }

        let (first_seconds, text_sha256, placement) =
            first.ok_or("Missing first local check run")?;
        warm.sort_by(f64::total_cmp);
        peak.fetch_max(broker.committed_dedicated_bytes(), Ordering::Relaxed);
        let dedicated = peak.load(Ordering::Relaxed);

        Ok(ChildReply::Completed(Box::new(Reading {
            model_sha256: pack.sha256.clone(),
            audio_seconds,
            text_sha256,
            metrics: Metrics {
                provider: provider.as_str().to_owned(),
                stable_device_id: stable_id,
                physical_device_key: physical_key.map(|key| key.to_string()),
                device_fingerprint,
                placement,
                backend_id: selected.as_ref().map(|backend| backend.backend_id.clone()),
                device_target: selected
                    .as_ref()
                    .map(|backend| backend.device_target.clone()),
                driver_version: selected
                    .as_ref()
                    .map(|backend| backend.driver_version.clone()),
                artifact_fingerprint: selected.map(|backend| backend.artifact_fingerprint),
                first_seconds,
                median_seconds: warm[WARM_RUNS / 2],
                peak_rss_bytes: peak_rss_bytes(),
                dedicated_commit_bytes: (dedicated > 0).then_some(dedicated),
            },
        })))
    })
}

fn cached_device_matches(cached: Option<&str>, live: Option<&str>) -> bool {
    live.is_some() && cached == live
}

#[test]
fn only_a_live_matching_gpu_can_skip_inference() {
    assert!(cached_device_matches(Some("a"), Some("a")));
    assert!(!cached_device_matches(Some("a"), Some("b")));
    assert!(!cached_device_matches(None, None));
}

fn transcript_digest(
    result: &Transcription,
    fixture: Fixture,
    audio_seconds: f64,
) -> Result<[u8; 32]> {
    if !result.truncated_decodes.is_empty() {
        return Err("Bundled audio produced a truncated transcript".into());
    }
    let mut text = normalize_text(&result.text);
    let errors = match fixture {
        Fixture::English => wer_counts(
            &text,
            "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
        ),
        Fixture::Mandarin => {
            text.retain(|character| !character.is_whitespace());
            cer_counts(
                &text,
                "今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我通常会读书或者看一部电影放松一下",
            )
        }
    };
    // A loose public-reference floor catches matching garbage or severe
    // truncation. CPU/GPU parity still requires identical normalized text.
    if errors.errors > errors.ref_units / 2 {
        return Err("Bundled audio transcription did not match the known speech".into());
    }
    let mut previous = (0.0, 0.0);
    for segment in &result.segments {
        if !(segment.start.is_finite()
            && segment.end.is_finite()
            && segment.start >= previous.0
            && segment.end >= previous.1
            && segment.end >= segment.start
            && f64::from(segment.end) <= audio_seconds + 0.25)
        {
            return Err("Bundled audio produced invalid segment timestamps".into());
        }
        previous = (segment.start, segment.end);
    }
    Ok(Sha256::digest(text.as_bytes()).into())
}

fn validate_reading(
    reading: &Reading,
    expected_sha256: &str,
    provider: ExecutionProvider,
    expected: Option<&QualificationBackendPack>,
) -> Result<()> {
    if reading.model_sha256 != expected_sha256 {
        return Err("Local check result did not match the requested model".into());
    }
    validate_metrics(
        &reading.metrics,
        reading.audio_seconds,
        provider,
        expected.map(|backend| {
            (
                backend.backend_id.as_str(),
                backend.device_target.as_str(),
                backend.driver_version.as_str(),
                backend.artifact_fingerprint.as_str(),
            )
        }),
    )
}

fn validate_metrics(
    metrics: &Metrics,
    audio_seconds: f64,
    provider: ExecutionProvider,
    expected: Option<(&str, &str, &str, &str)>,
) -> Result<()> {
    if !(metrics.provider == provider.as_str()
        && !metrics.stable_device_id.trim().is_empty()
        && [audio_seconds, metrics.first_seconds, metrics.median_seconds]
            .iter()
            .all(|value| value.is_finite() && *value > 0.0))
    {
        return Err("Local check result did not match the requested route or measurements".into());
    }
    let valid_binding = match expected {
        Some((id, target, driver, artifact)) => {
            metrics.placement != ExecutionPlacement::CpuOnly
                && metrics.device_fingerprint.as_ref().is_some_and(|digest| {
                    super::require_sha256("device_fingerprint", digest).is_ok()
                })
                && metrics.backend_id.as_deref() == Some(id)
                && metrics.device_target.as_deref() == Some(target)
                && metrics.driver_version.as_deref() == Some(driver)
                && metrics.artifact_fingerprint.as_deref() == Some(artifact)
        }
        None => {
            metrics.placement == ExecutionPlacement::CpuOnly
                && metrics.device_fingerprint.is_none()
                && metrics.backend_id.is_none()
                && metrics.device_target.is_none()
                && metrics.driver_version.is_none()
                && metrics.artifact_fingerprint.is_none()
        }
    };
    if !valid_binding {
        return Err("Local check result has a different backend binding".into());
    }
    Ok(())
}

// Schema 1 stores both sets of metrics but no transcripts. Check consistency
// on every read, including activation without a new verification worker.
pub(super) fn validate_report(
    report: &Value,
    pack: &crate::ResolvedCatalogBackendPull,
    target: &str,
    driver: &str,
) -> Result<()> {
    #[derive(Deserialize)]
    struct Report {
        schema_version: u32,
        model: String,
        model_sha256: String,
        audio_fixture: String,
        audio_seconds: f64,
        cpu: Metrics,
        accelerated: Metrics,
        speedup: f64,
    }
    let r = Report::deserialize(report)?;
    if r.schema_version != 1
        || r.model.trim().is_empty()
        || super::require_sha256("model_sha256", &r.model_sha256).is_err()
        || ![Fixture::English, Fixture::Mandarin]
            .iter()
            .any(|fixture| fixture.audio().0 == r.audio_fixture)
    {
        return Err("Invalid local check sample".into());
    }
    validate_metrics(&r.cpu, r.audio_seconds, ExecutionProvider::Cpu, None)?;
    validate_metrics(
        &r.accelerated,
        r.audio_seconds,
        accelerated_provider(pack.vendor)?,
        Some((
            &pack.backend_id,
            target,
            driver,
            &super::backend_artifact_fingerprint(pack),
        )),
    )?;
    // Allow for rounding when all three floating point values pass through JSON.
    let ratio = r.cpu.median_seconds / r.accelerated.median_seconds;
    if !(ratio.is_finite() && ratio > 0.0 && (r.speedup / ratio - 1.0).abs() <= 1e-12) {
        return Err("Inconsistent local speedup".into());
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn sample_report(
    pack: &crate::ResolvedCatalogBackendPull,
    target: &str,
    driver: &str,
) -> Value {
    json!({
        "schema_version": 1, "model": "test:q8", "model_sha256": "a".repeat(64),
        "audio_fixture": "jfk.wav", "audio_seconds": 11.0, "speedup": 1.2,
        "cpu": {
            "provider": "cpu", "stable_device_id": "CPU", "placement": "CpuOnly",
            "first_seconds": 1.0, "median_seconds": 0.6
        },
        "accelerated": {
            "provider": accelerated_provider(pack.vendor).unwrap().as_str(),
            "stable_device_id": "GPU0", "placement": "FullDevice",
            "first_seconds": 0.8, "median_seconds": 0.5,
            "device_fingerprint": "c".repeat(64), "device_target": target, "driver_version": driver,
            "artifact_fingerprint": super::backend_artifact_fingerprint(pack), "backend_id": pack.backend_id
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn driver_profile_preserves_the_isolated_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let scratch = tmp.path().canonicalize().unwrap();
        let profile = driver_profile(&scratch);
        assert_eq!(profile.canonicalize().unwrap(), scratch);
        if let Some(raw) = scratch.to_str().and_then(|s| s.strip_prefix(r"\\?\"))
            && Path::new(raw).is_absolute()
            && Path::new(raw).canonicalize().as_ref().ok() == Some(&scratch)
        {
            assert_eq!(profile, Path::new(raw));
        }
        let missing = scratch.join("absent");
        assert_eq!(driver_profile(&missing), missing);
    }

    #[test]
    fn cpu_passes_can_outlive_the_original_timeout_without_extending_gpu_checks() {
        let scratch = tempfile::tempdir().unwrap();
        let mut cpu = WorkerDeadline::new(true);
        let mut gpu = WorkerDeadline::new(false);
        for index in 0..WARM_RUNS {
            File::create_new(pass_marker(scratch.path(), index)).unwrap();
            let elapsed = Duration::from_secs(37 * (index as u64 + 1));
            assert!(cpu.pending(scratch.path(), elapsed));
            assert_eq!(
                gpu.pending(scratch.path(), elapsed),
                elapsed < PROBE_TIMEOUT
            );
        }
        assert!(cpu.pending(scratch.path(), Duration::from_secs(148)));
        // A fourth marker cannot buy another extension.
        File::create_new(pass_marker(scratch.path(), WARM_RUNS)).unwrap();
        assert!(!cpu.pending(scratch.path(), Duration::from_secs(201)));
    }

    #[test]
    fn stalled_cpu_cannot_reuse_a_marker_or_skip_a_pass() {
        let scratch = tempfile::tempdir().unwrap();
        let mut cpu = WorkerDeadline::new(true);
        assert!(!cpu.pending(scratch.path(), PROBE_TIMEOUT));
        let mut cpu = WorkerDeadline::new(true);
        File::create_new(pass_marker(scratch.path(), 0)).unwrap();
        assert!(cpu.pending(scratch.path(), Duration::from_secs(10)));
        File::create_new(pass_marker(scratch.path(), 2)).unwrap();
        assert!(cpu.pending(scratch.path(), Duration::from_secs(99)));
        assert!(!cpu.pending(scratch.path(), Duration::from_secs(100)));
    }

    #[test]
    fn late_progress_cannot_revive_an_expired_cpu_check() {
        let scratch = tempfile::tempdir().unwrap();
        File::create_new(pass_marker(scratch.path(), 0)).unwrap();
        assert!(!WorkerDeadline::new(true).pending(scratch.path(), PROBE_TIMEOUT));
        let mut cpu = WorkerDeadline::new(true);
        for index in 0..WARM_RUNS {
            if index > 0 {
                File::create_new(pass_marker(scratch.path(), index)).unwrap();
            }
            assert!(cpu.pending(scratch.path(), Duration::from_secs(89 * (index as u64 + 1))));
        }
        assert!(!cpu.pending(scratch.path(), Duration::from_secs(360)));
    }

    #[test]
    fn only_forward_bounded_numeric_ggml_threads() {
        for (raw, expected) in [
            (" 4 ", Some("4")),
            ("24", Some("8")),
            ("0", None),
            ("-2", None),
            ("4;extra", None),
            ("2147483648", None),
        ] {
            let mut command = Command::new("unused");
            command.env_clear();
            forward_thread_limit(&mut command, Some(raw), 8);
            assert_eq!(
                command.get_envs().collect::<Vec<_>>(),
                expected
                    .map(|value| (
                        std::ffi::OsStr::new(crate::GgmlCpuGraphConfig::THREADS_ENV),
                        Some(std::ffi::OsStr::new(value))
                    ))
                    .into_iter()
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn smallest_eligible_installed_pack_wins_regardless_of_default() {
        let vendor = CatalogBackendVendor::Cuda;
        let mut catalog = super::super::tests::provider_catalog(vendor);
        let home = tempfile::tempdir().unwrap();
        let large = "moss-transcribe-diarize";
        let small = "moonshine-tiny";
        // Match catalog metadata to tiny local objects, without downloading weights.
        for (id, size) in [(large, 64), (small, 16)] {
            let model = catalog.models.iter_mut().find(|m| m.id == id).unwrap();
            let quant = model.quants.iter_mut().find(|q| q.quant == "q8_0").unwrap();
            quant.size_bytes = size;
            crate::installed_model_store::tests::write_ref(
                home.path(),
                id,
                &quant.quant,
                &quant.sha256,
                size,
            );
            let pack = sample(home.path(), &catalog, vendor).unwrap().0;
            assert_eq!(pack.model_id, id);
        }
        for pack in InstalledModelStore::read(home.path()).unwrap().packs() {
            crate::default_selection::persist(home.path(), pack, crate::QuantPreference::Auto)
                .unwrap();
            assert_eq!(
                sample(home.path(), &catalog, vendor).unwrap().0.model_id,
                small
            );
        }
        catalog
            .models
            .iter_mut()
            .find(|m| m.id == small)
            .unwrap()
            .experimental = true;
        assert_eq!(
            sample(home.path(), &catalog, vendor).unwrap().0.model_id,
            large
        );
    }

    #[test]
    fn transcript_parity_ignores_case_and_punctuation_but_rejects_missing_speech() {
        let transcript = |text: &str| Transcription {
            text: text.to_string(),
            ..Default::default()
        };
        let reference = transcript_digest(
            &transcript("And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."),
            Fixture::English,
            11.0,
        ).unwrap();
        assert_eq!(
            reference,
            transcript_digest(&transcript("and so my fellow americans ask not what your country can do for you ask what you can do for your country"), Fixture::English, 11.0).unwrap()
        );
        assert_ne!(
            reference,
            transcript_digest(&transcript("and so my fellow americans ask not what your planet can do for you ask what you can do for your country"), Fixture::English, 11.0).unwrap()
        );
        assert!(
            transcript_digest(&transcript("Some unrelated text"), Fixture::English, 11.0).is_err()
        );
    }

    #[test]
    fn rejects_wrong_pack_invalid_timing_and_unexpected_backend() {
        let mut reading = Reading {
            model_sha256: "model-digest".into(),
            audio_seconds: 11.0,
            text_sha256: [1; 32],
            metrics: Metrics {
                provider: "cpu".into(),
                stable_device_id: "CPU".into(),
                physical_device_key: None,
                device_fingerprint: None,
                placement: ExecutionPlacement::CpuOnly,
                backend_id: None,
                device_target: None,
                driver_version: None,
                artifact_fingerprint: None,
                first_seconds: 0.5,
                median_seconds: 0.25,
                peak_rss_bytes: None,
                dedicated_commit_bytes: None,
            },
        };
        let validate = |reading: &Reading, sha: &str| {
            validate_reading(reading, sha, ExecutionProvider::Cpu, None)
        };
        assert!(validate(&reading, "model-digest").is_ok());
        assert!(validate(&reading, "another-digest").is_err());
        reading.metrics.median_seconds = 0.0;
        assert!(validate(&reading, "model-digest").is_err());
        reading.metrics.median_seconds = 0.25;
        reading.metrics.backend_id = Some("unexpected-plugin".into());
        assert!(validate(&reading, "model-digest").is_err());
    }

    #[test]
    fn accelerated_result_requires_the_prepared_driver_and_physical_device() {
        let binding = QualificationBackendPack {
            schema_version: 1,
            catalog_sha256: "c".repeat(64),
            scope_sha256: "a".repeat(64),
            backend_id: "vulkan-checked".into(),
            vendor: CatalogBackendVendor::Vulkan,
            version: "1".into(),
            artifact_fingerprint: "e".repeat(64),
            host_abi_fingerprint: "b".repeat(64),
            device_target: "tested-device".into(),
            driver_version: "1.2.3".into(),
            prepared_at_unix_seconds: 0,
        };
        let mut reading = Reading {
            model_sha256: "model-digest".into(),
            audio_seconds: 11.0,
            text_sha256: [1; 32],
            metrics: Metrics {
                provider: "vulkan".into(),
                stable_device_id: "Vulkan0".into(),
                physical_device_key: None,
                device_fingerprint: Some("d".repeat(64)),
                placement: ExecutionPlacement::FullDevice,
                backend_id: Some(binding.backend_id.clone()),
                device_target: Some(binding.device_target.clone()),
                driver_version: Some(binding.driver_version.clone()),
                artifact_fingerprint: Some(binding.artifact_fingerprint.clone()),
                first_seconds: 0.5,
                median_seconds: 0.25,
                peak_rss_bytes: None,
                dedicated_commit_bytes: None,
            },
        };
        let validate = |reading: &Reading| {
            validate_reading(
                reading,
                "model-digest",
                ExecutionProvider::Vulkan,
                Some(&binding),
            )
        };
        assert!(validate(&reading).is_ok());
        reading.metrics.driver_version = Some("1.2.4".into());
        assert!(validate(&reading).is_err());
        reading.metrics.driver_version = Some(binding.driver_version.clone());
        reading.metrics.device_fingerprint = None;
        assert!(validate(&reading).is_err());
    }

    #[test]
    fn rejects_malformed_oversized_and_already_written_wire_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("reply.json");
        write_wire(&path, &ChildReply::Rejected("test".into())).unwrap();
        assert!(
            matches!(read_wire(&path).unwrap(), ChildReply::Rejected(message) if message == "test")
        );
        assert!(write_wire(&path, &ChildReply::Rejected("overwritten".into())).is_err());
        std::fs::write(&path, b"{}").unwrap();
        assert!(read_wire::<ChildReply>(&path).is_err());
        std::fs::write(&path, vec![b' '; WIRE_LIMIT as usize + 1]).unwrap();
        assert!(read_wire::<ChildReply>(&path).is_err());
    }
}
