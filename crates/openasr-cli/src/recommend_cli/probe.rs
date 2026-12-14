//! Run a short public clip in a fresh process per policy-approved route.
//! A device cannot inherit a previous probe's resident pack or peak RSS.
use super::profile::{Trial, Window};
use super::*;
use openasr_core::{
    ExecutionTarget, NativeBackend, NativeBackendBatch, NativeExecutionReceiptCollector,
    RequestAttemptId, RequestExecutionContext, RequestSource, Transcription, TranscriptionRequest,
    peak_rss_bytes,
};
use sha2::{Digest, Sha256};
use std::{
    process::{Command, Stdio},
    time::{Duration, Instant},
};

const ZH_CLIP: (&str, &[u8]) = (
    "zh_sample.wav",
    include_bytes!("../../../../fixtures/zh_sample.wav"),
);

pub(super) fn fixture(model: &CatalogModel) -> Result<(&'static str, &'static [u8])> {
    if model.languages.iter().any(|l| l == "en") {
        Ok(("jfk.wav", include_bytes!("../../../../fixtures/jfk.wav")))
    } else if model.languages.iter().any(|l| l == "zh") {
        Ok(ZH_CLIP)
    } else {
        anyhow::bail!("No compatible local calibration audio for this model")
    }
}

// The digest compares the public fixture across the two children. It is
// discarded before the numerical observations are saved.
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Reading {
    device: usize,
    placement: ExecutionPlacement,
    text_digest: [u8; 32],
    seconds: f64,
    rss: Option<u64>,
    dedicated: Option<u64>,
    trial: Option<Trial>,
}

pub(super) fn isolated(
    pull: &str,
    device: usize,
    key: &str,
    sha: &str,
    secondary_cpu: bool,
    repeat_start: bool,
) -> Result<Option<Trial>> {
    let start = Instant::now();
    let deadline = start + Duration::from_secs(if secondary_cpu { 25 } else { 75 });
    let Some(first) = read_once(pull, device, key, sha, deadline, false)? else {
        return Ok(None);
    };
    let mut trial = first.trial.context("Missing timing samples")?;
    ensure!(
        trial.device == device && trial.placement == first.placement,
        "Probe route changed"
    );
    // Leave the first observation intact when another process might exceed
    // the remaining per-device budget. Never extend the original deadline.
    if repeat_start && start.elapsed() < deadline.saturating_duration_since(Instant::now()) {
        let next = read_once(pull, device, key, sha, deadline, true)?;
        merge_restart(&mut trial, first.text_digest, next)?;
    }
    Ok(Some(trial))
}

fn merge_restart(trial: &mut Trial, digest: [u8; 32], next: Option<Reading>) -> Result<()> {
    // This second timing is optional. A timeout leaves a complete, verified
    // first comparison. A conflicting result invalidates the comparison.
    let Some(restart) = next else {
        return Ok(());
    };
    ensure!(
        restart.trial.is_none()
            && restart.device == trial.device
            && restart.placement == trial.placement
            && restart.text_digest == digest,
        "Inconsistent restart probe"
    );
    // A missing original peak must stay unknown. Keep any higher observed
    // floor, but only use the new timing if both readings covered memory.
    let peak = |original: Option<u64>, additional: Option<u64>| {
        original.map(|bytes| bytes.max(additional.unwrap_or(0)))
    };
    trial.serial_peak_rss_bytes = peak(trial.serial_peak_rss_bytes, restart.rss);
    trial.serial_dedicated_commit_bytes =
        peak(trial.serial_dedicated_commit_bytes, restart.dedicated);
    if trial.serial_peak_rss_bytes.is_some()
        && trial.serial_dedicated_commit_bytes.is_some()
        && restart.rss.is_some()
        && restart.dedicated.is_some()
    {
        trial.restart_seconds = Some(restart.seconds);
    }
    Ok(())
}

fn read_once(
    pull: &str,
    device: usize,
    key: &str,
    sha: &str,
    deadline: Instant,
    restart: bool,
) -> Result<Option<Reading>> {
    // A timed-out child cannot drop its own temporary recording. Keep the
    // enclosing directory alive in the parent until the child has exited.
    let scratch = tempfile::tempdir()?;
    let mut child = Command::new(std::env::current_exe()?)
        .env("TMPDIR", scratch.path())
        .env("TEMP", scratch.path())
        .env("TMP", scratch.path())
        .args([
            "recommend",
            "--model",
            pull,
            "--calibrate",
            "--json",
            "--probe-device",
        ])
        .arg(device.to_string())
        .args(restart.then_some("--probe-restart"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()?;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                ensure!(status.success(), "Local probe exited with {status}");
                break;
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            state => {
                let _ = child.kill();
                let _ = child.wait();
                state.context("Waiting for the local probe failed")?;
                return Ok(None);
            }
        }
    }
    let output = child.wait_with_output()?;
    let (child_key, child_sha, trial): (String, String, Reading) =
        serde_json::from_slice(&output.stdout).context("Invalid local probe result")?;
    ensure!(
        child_key == key && child_sha == sha && trial.device == device,
        "Device inventory or model changed during the probe"
    );
    Ok(Some(trial))
}

fn checked_text(result: Transcription) -> Result<String> {
    ensure!(
        !result.text.trim().is_empty() && result.truncated_decodes.is_empty(),
        "Incomplete calibration transcript"
    );
    Ok(result.text)
}

const WINDOW_SECONDS: f64 = 20.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowPass {
    Warmup,
    Repeated,
    Mixed,
}

impl WindowPass {
    fn sequence(warmup: bool) -> &'static [Self] {
        use WindowPass::*;
        if warmup {
            &[Warmup, Repeated, Mixed]
        } else {
            &[Repeated, Mixed]
        }
    }

    fn serial_seconds(self, pairs: f64, unit: f64, other: f64) -> f64 {
        pairs * (unit + if self == Self::Mixed { other } else { unit })
    }

    fn fits(remaining: &[Self], elapsed: Duration, pairs: f64, unit: f64, other: f64) -> bool {
        let estimate = remaining
            .iter()
            .map(|pass| pass.serial_seconds(pairs, unit, other))
            .sum::<f64>();
        elapsed.as_secs_f64() + estimate <= WINDOW_SECONDS
    }
}

pub(super) fn measure(
    services: &Arc<NativeExecutionServices>,
    candidate: &Pack<'_>,
    devices: &[EnumeratedComputeDevice],
    index: usize,
    placement: ExecutionPlacement,
    fixture: (&str, &[u8]),
    restart: bool,
) -> Result<Reading> {
    let pack = candidate.installed.context("No installed model")?;
    crate::native_segment_cli::configure_native_cpu_inference_threads();
    let backend = NativeBackend::new(Arc::clone(services));
    let device = &devices[index];
    let target = target(devices, device)?;
    let peak = std::sync::atomic::AtomicU64::new(0);
    let dedicated = || {
        let bytes = peak.load(std::sync::atomic::Ordering::Relaxed);
        (bytes > 0).then_some(bytes)
    };
    std::thread::scope(|scope| {
        let (_stop, rx) = std::sync::mpsc::channel::<()>();
        if discrete(device) {
            let value = &peak;
            scope.spawn(move || {
                while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                    rx.recv_timeout(Duration::from_millis(10))
                {
                    value.fetch_max(
                        services.memory_broker().committed_dedicated_bytes(),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
            });
        }
        let dir = tempfile::tempdir()?;
        let audio = dir.path().join(fixture.0);
        std::fs::write(&audio, fixture.1)?;
        let audio_seconds = openasr_core::probe_wav_duration(&audio)
            .filter(|duration| duration.is_finite() && *duration > 0.0)
            .context("Invalid bundled calibration recording")?;
        let request = |path: &Path| {
            TranscriptionRequest::new(path, pack.pull.clone())
                .with_source(RequestSource::CliTranscribe)
                .with_model_pack_path(Some(pack.path.clone()))
                .with_execution_target(Some(target.clone()))
                .with_punctuation(false)
        };
        let mut batch = NativeBackendBatch::default();
        let receipt = NativeExecutionReceiptCollector::new();
        let attempt =
            RequestAttemptId::generate().map_err(|_| anyhow::anyhow!("Missing probe identity"))?;
        let first = request(&audio).with_execution_context(Arc::new(
            RequestExecutionContext::uncancellable("local CLI calibration")
                .with_request_attempt_id(attempt)
                .with_native_execution_receipt(receipt.clone()),
        ));
        let start = Instant::now();
        let expected = checked_text(backend.transcribe_batch_item(&mut batch, first)?)?;
        let first_seconds = start.elapsed().as_secs_f64();
        let snapshot = receipt.snapshot();
        let facts = snapshot
            .facts
            .as_ref()
            .context("No probe device evidence")?;
        snapshot
            .attest_activation(
                &format!("sha256:{}", pack.sha256),
                facts.resolved_runtime,
                device.provider,
                &device.stable_id,
                placement,
            )
            .context("Probe ran on a different device or pack")?;
        if let Some(key) = device.addressability.physical_key() {
            let actual = facts
                .actual_device
                .as_ref()
                .and_then(|d| d.provider_device_id.as_deref())
                .and_then(openasr_core::PhysicalResourceKey::new);
            ensure!(
                actual.as_ref() == Some(key),
                "Physical GPU changed during calibration"
            );
        }

        let reading = |trial| Reading {
            device: index,
            placement,
            text_digest: Sha256::digest(expected.as_bytes()).into(),
            seconds: first_seconds,
            rss: peak_rss_bytes(),
            dedicated: dedicated(),
            trial,
        };
        if restart {
            return Ok(reading(None));
        }
        let mut runs = Vec::with_capacity(3);
        for _ in 0..3 {
            let start = Instant::now();
            let text = checked_text(backend.transcribe_batch_item(&mut batch, request(&audio))?)?;
            ensure!(text == expected, "Unstable serial calibration transcript");
            let seconds = start.elapsed().as_secs_f64();
            runs.push(seconds / audio_seconds);
            if runs.len() == 1 && seconds > 2.5 {
                break;
            }
        }
        runs.sort_by(f64::total_cmp);
        let mut trial = Trial {
            device: index,
            placement,
            first_seconds,
            restart_seconds: None,
            probe_seconds: audio_seconds,
            serial_dedicated_commit_bytes: dedicated(),
            serial_rtf: runs[runs.len() / 2],
            serial_samples: runs.len() as u8,
            serial_peak_rss_bytes: peak_rss_bytes(),
            windows: Vec::new(),
        };
        let unit = trial.serial_rtf * audio_seconds;
        // On discrete Windows Vulkan, the first use of each file count can
        // take longer than the entire warm batch. Charge that run to the
        // window budget and check its outputs, but time the next use. The
        // outer device deadline still covers initial loading and all passes.
        let warmup = windows_discrete_vulkan(device);
        let passes = WindowPass::sequence(warmup);
        if candidate.limit < 2 || !WindowPass::fits(passes, start.elapsed(), 1.0, unit, unit) {
            return Ok(reading(Some(trial)));
        }
        let window_clock = if warmup { Instant::now() } else { start };
        // A homogeneous replay can hide errors between lanes and overstate
        // speed on clips with different lengths. Check an interleaved second
        // run against each clip's own serial transcript when both are supported.
        let (other, other_text, other_length, other_time) =
            if fixture.0 != ZH_CLIP.0 && candidate.model.languages.iter().any(|l| l == "zh") {
                let path = dir.path().join(ZH_CLIP.0);
                std::fs::write(&path, ZH_CLIP.1)?;
                let length = openasr_core::probe_wav_duration(&path)
                    .filter(|d| d.is_finite() && *d > 0.0)
                    .context("Invalid secondary calibration recording")?;
                let clock = Instant::now();
                let result = backend.transcribe_batch_item(&mut batch, request(&path))?;
                let Ok(text) = checked_text(result) else {
                    return Ok(reading(Some(trial)));
                };
                (path, text, length, clock.elapsed().as_secs_f64())
            } else {
                (audio.clone(), expected.clone(), audio_seconds, unit)
            };
        'window: for jobs in [2_u8, 4, 8] {
            let count = usize::from(jobs);
            let pairs = f64::from(jobs) / 2.0;
            if count > candidate.limit {
                break;
            }
            let mut rtf = 0.0_f64;
            for (i, &pass) in passes.iter().enumerate() {
                if !WindowPass::fits(
                    &passes[i..],
                    window_clock.elapsed(),
                    pairs,
                    unit,
                    other_time,
                ) {
                    break 'window;
                }
                let mixed = pass == WindowPass::Mixed;
                let alternate = |i: usize| mixed && i % 2 == 1;
                let inputs = (0..count)
                    .map(|i| request(if alternate(i) { &other } else { &audio }))
                    .collect();
                let start = Instant::now();
                let texts = backend
                    .transcribe_batch_items(&mut batch, inputs)
                    .map(|x| checked_text(x?))
                    .collect::<Result<Vec<_>>>()?;
                let elapsed = start.elapsed().as_secs_f64();
                if batch.last_file_window() != count
                    || texts.len() != count
                    || texts
                        .iter()
                        .enumerate()
                        .any(|(i, text)| text != if alternate(i) { &other_text } else { &expected })
                {
                    return Ok(reading(Some(trial)));
                }
                if pass == WindowPass::Warmup {
                    continue;
                }
                let audio_span = pass.serial_seconds(pairs, audio_seconds, other_length);
                let serial_time = pass.serial_seconds(pairs, unit, other_time);
                if !profile::improves_throughput(elapsed, serial_time) {
                    continue 'window;
                }
                rtf = rtf.max(elapsed / audio_span);
                if !profile::improves_throughput(rtf, trial.choose(count).rtf) {
                    continue 'window;
                }
            }
            let peak = peak_rss_bytes();
            let committed = dedicated();
            if excessive_growth(trial.serial_peak_rss_bytes, peak)
                || (discrete(device)
                    && excessive_growth(trial.serial_dedicated_commit_bytes, committed))
            {
                break;
            }
            trial.windows.push(Window {
                jobs,
                rtf,
                peak_rss_bytes: peak,
                dedicated_commit_bytes: committed,
            });
        }
        Ok(reading(Some(trial)))
    })
}

pub(super) fn excessive_growth(before: Option<u64>, after: Option<u64>) -> bool {
    before
        .zip(after)
        .is_none_or(|(base, peak)| peak > base.saturating_add((base / 4).max(128 * 1024 * 1024)))
}

pub(super) fn target(
    devices: &[EnumeratedComputeDevice],
    device: &EnumeratedComputeDevice,
) -> Result<ExecutionTarget> {
    if device.provider == ExecutionProvider::Cpu {
        return Ok(ExecutionTarget::Cpu);
    }
    ensure!(
        openasr_core::device::execution_policy::has_file_device_identity(devices, device),
        "No stable physical device identity"
    );
    let identity =
        openasr_core::device::execution_route::physical_gpu_identities_from_enumerated(devices)
            .into_iter()
            .find(|gpu| {
                gpu.registry_ordinal == device.registry_ordinal
                    && gpu.provider == device.provider
                    && gpu.ggml_name == device.stable_id
            })
            .context("No unambiguous public GPU id")?;
    Ok(ExecutionTarget::Device(identity.public_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warmup_is_budgeted_separately_from_both_timed_groups() {
        use WindowPass::*;
        let timed = WindowPass::sequence(false);
        assert_eq!(timed, &[Repeated, Mixed]);
        let warm = WindowPass::sequence(true);
        assert_eq!(warm, &[Warmup, Repeated, Mixed]);
        // Two pairs of clips per group. The alternating group is longer.
        let fits = |passes: &[WindowPass], elapsed| {
            WindowPass::fits(passes, Duration::from_secs(elapsed), 2.0, 1.0, 3.0)
        };
        assert!(fits(timed, 8));
        assert!(!fits(timed, 9));
        assert!(fits(warm, 4));
        assert!(!fits(warm, 5));
        // A slow warmup must prevent further work on this and larger windows.
        assert!(fits(&warm[1..], 8));
        assert!(!fits(&warm[1..], 21));
    }

    #[test]
    fn optional_restart_keeps_the_verified_trial_on_timeout_but_rejects_conflicts() {
        let mut trial = super::super::tests::trial();
        trial.placement = ExecutionPlacement::FullDevice;
        trial.serial_dedicated_commit_bytes = Some(400);
        let restart = || Reading {
            device: 0,
            placement: ExecutionPlacement::FullDevice,
            text_digest: [3; 32],
            seconds: 0.9,
            rss: Some(600),
            dedicated: Some(450),
            trial: None,
        };
        let before = serde_json::to_string(&trial).unwrap();
        merge_restart(&mut trial, [3; 32], None).unwrap();
        assert!(merge_restart(&mut trial, [4; 32], Some(restart())).is_err());
        let wrong = Reading {
            device: 1,
            ..restart()
        };
        assert!(merge_restart(&mut trial, [3; 32], Some(wrong)).is_err());
        assert_eq!(serde_json::to_string(&trial).unwrap(), before);

        let mut missing = trial.clone();
        missing.serial_dedicated_commit_bytes = None;
        merge_restart(&mut missing, [3; 32], Some(restart())).unwrap();
        assert_eq!(missing.serial_dedicated_commit_bytes, None);
        assert_eq!(missing.restart_seconds, None);
        let partial = Reading {
            rss: None,
            ..restart()
        };
        merge_restart(&mut trial, [3; 32], Some(partial)).unwrap();
        assert_eq!(trial.restart_seconds, None);
        assert_eq!(trial.serial_dedicated_commit_bytes, Some(450));

        merge_restart(&mut trial, [3; 32], Some(restart())).unwrap();
        assert_eq!(trial.restart_seconds, Some(0.9));
        assert_eq!(trial.serial_peak_rss_bytes, Some(600));
        assert_eq!(trial.serial_dedicated_commit_bytes, Some(450));
        assert_eq!(trial.first_seconds, 1.5);
    }
}
