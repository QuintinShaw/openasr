//! Controlled performance, cancellation, and mixed-budget concurrency probe
//! used by `tooling/modelbench/perf_gate.py`.
//!
//! Exercises the real `NativeBackend` + `NativeExecutionServices` request path
//! without modifying production runtime code or mutating environment thread
//! overrides (`--threads` passes request-level `inference_threads`).

use std::collections::BTreeMap;
use std::env;
use std::error::Error;
#[cfg(target_os = "linux")]
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use openasr_core::{
    AudioPreparationOptions, BackendError, BackendKind, ExecutionTarget, NativeBackend,
    NativeExecutionServices, RequestExecutionContext, RequestSource, TranscriptionBackend,
    TranscriptionControl, TranscriptionRequest, current_rss_bytes, peak_rss_bytes,
    prepare_audio_input,
};
use serde_json::json;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProbeMode {
    Serial,
    Cancel,
    Concurrent,
    ColdConcurrent,
}

#[derive(Debug)]
struct CliConfig {
    model: String,
    pack: PathBuf,
    wavs: Vec<PathBuf>,
    mode: ProbeMode,
    language: Option<String>,
    threads: u16,
    backend: ExecutionTarget,
    plain: bool,
    warmup: usize,
    runs: usize,
    reset_hwm_after_warmup: bool,
    cancel_ms: Vec<u64>,
    concurrent_budgets: Vec<u16>,
    concurrent_cycles: usize,
}

fn parse_backend(raw: &str) -> Result<ExecutionTarget, String> {
    ExecutionTarget::parse(raw)
}

fn parse_mode(raw: &str) -> Result<ProbeMode, String> {
    match raw.to_ascii_lowercase().as_str() {
        "serial" => Ok(ProbeMode::Serial),
        "cancel" => Ok(ProbeMode::Cancel),
        "concurrent" => Ok(ProbeMode::Concurrent),
        "cold-concurrent" => Ok(ProbeMode::ColdConcurrent),
        other => Err(format!(
            "unsupported --mode '{other}' (expected serial|cancel|concurrent|cold-concurrent)"
        )),
    }
}

fn parse_csv_u16(raw: &str) -> Result<Vec<u16>, String> {
    let mut values = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = trimmed
            .parse::<u16>()
            .map_err(|err| format!("invalid u16 '{trimmed}' in '{raw}': {err}"))?;
        values.push(parsed);
    }
    if values.is_empty() {
        return Err("expected at least one budget value".to_string());
    }
    Ok(values)
}

fn parse_args() -> Result<CliConfig, Box<dyn Error>> {
    let mut model: Option<String> = None;
    let mut pack: Option<PathBuf> = None;
    let mut wavs: Vec<PathBuf> = Vec::new();
    let mut mode = ProbeMode::Serial;
    let mut language: Option<String> = None;
    let mut threads: u16 = 0;
    let mut backend = ExecutionTarget::Cpu;
    let mut plain = false;
    let mut warmup: usize = 1;
    let mut runs: usize = 3;
    let mut reset_hwm_after_warmup = false;
    let mut cancel_ms: Vec<u64> = Vec::new();
    let mut concurrent_budgets: Vec<u16> = vec![8, 2, 0, 4];
    let mut concurrent_cycles: usize = 2;

    let mut args = env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--model" => model = Some(args.next().ok_or("--model requires a value")?),
            "--pack" => pack = Some(PathBuf::from(args.next().ok_or("--pack requires a value")?)),
            "--wav" => wavs.push(PathBuf::from(args.next().ok_or("--wav requires a value")?)),
            "--mode" => mode = parse_mode(&args.next().ok_or("--mode requires a value")?)?,
            "--language" => {
                let value = args.next().ok_or("--language requires a value")?;
                if !value.is_empty() {
                    language = Some(value);
                }
            }
            "--threads" => {
                threads = args
                    .next()
                    .ok_or("--threads requires a value")?
                    .parse::<u16>()?;
            }
            "--backend" => {
                backend = parse_backend(&args.next().ok_or("--backend requires a value")?)?;
            }
            "--plain" => plain = true,
            "--warmup" => {
                warmup = args
                    .next()
                    .ok_or("--warmup requires a value")?
                    .parse::<usize>()?;
            }
            "--runs" => {
                runs = args
                    .next()
                    .ok_or("--runs requires a value")?
                    .parse::<usize>()?;
            }
            "--reset-hwm-after-warmup" => reset_hwm_after_warmup = true,
            "--cancel-ms" => {
                let raw = args.next().ok_or("--cancel-ms requires a value")?;
                for part in raw.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        cancel_ms.push(trimmed.parse::<u64>()?);
                    }
                }
            }
            "--concurrent-budgets" => {
                let raw = args.next().ok_or("--concurrent-budgets requires a value")?;
                concurrent_budgets = parse_csv_u16(&raw)?;
            }
            "--concurrent-cycles" => {
                concurrent_cycles = args
                    .next()
                    .ok_or("--concurrent-cycles requires a value")?
                    .parse::<usize>()?;
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let model = model.ok_or("--model is required")?;
    let pack = pack.ok_or("--pack is required")?;
    if wavs.is_empty() {
        return Err("at least one --wav is required".into());
    }
    if mode == ProbeMode::Serial && runs == 0 {
        return Err("--runs must be >= 1 in serial mode".into());
    }
    if mode == ProbeMode::Cancel && cancel_ms.is_empty() {
        cancel_ms.push(130);
    }
    if mode == ProbeMode::Concurrent && concurrent_cycles == 0 {
        return Err("--concurrent-cycles must be >= 1 in concurrent mode".into());
    }

    Ok(CliConfig {
        model,
        pack,
        wavs,
        mode,
        language,
        threads,
        backend,
        plain,
        warmup,
        runs,
        reset_hwm_after_warmup,
        cancel_ms,
        concurrent_budgets,
        concurrent_cycles,
    })
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn sha256_hex(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    hex::encode(digest)
}

#[cfg(target_os = "linux")]
fn read_proc_self_vm_kib() -> Option<(Option<u64>, Option<u64>)> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let mut rss = None;
    let mut hwm = None;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest.split_whitespace().next()?.parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    Some((rss, hwm))
}

fn current_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    if let Some((Some(rss), _)) = read_proc_self_vm_kib() {
        return Some(rss);
    }
    current_rss_bytes().map(|bytes| bytes / 1024)
}

fn peak_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    if let Some((_, Some(hwm))) = read_proc_self_vm_kib() {
        return Some(hwm);
    }
    peak_rss_bytes().map(|bytes| bytes / 1024)
}

#[cfg(target_os = "linux")]
const LINUX_HWM_RESET_TOLERANCE_KIB: u64 = 2048;

#[cfg(target_os = "linux")]
fn emit_post_warmup_hwm_reset() -> Result<(), Box<dyn Error>> {
    let (pre_rss, pre_hwm) = read_proc_self_vm_kib().unwrap_or((None, None));
    fs::write("/proc/self/clear_refs", "5\n")
        .map_err(|err| format!("failed to reset Linux VmHWM via /proc/self/clear_refs: {err}"))?;
    let (post_rss, post_hwm) = read_proc_self_vm_kib().unwrap_or((None, None));
    // Allow minor page/percpu_counter RSS batch jitter (Linux 6.2+) around steady-state
    // VmHWM == VmRSS, while still proving a real drop whenever warmup exceeded steady RSS.
    let verified = match (pre_hwm, post_rss, post_hwm) {
        (Some(before), Some(rss), Some(after)) => {
            let close_to_rss = after.saturating_sub(rss) <= LINUX_HWM_RESET_TOLERANCE_KIB;
            let reset_dropped = if before > rss.saturating_add(LINUX_HWM_RESET_TOLERANCE_KIB) {
                after < before
            } else {
                after <= before.saturating_add(LINUX_HWM_RESET_TOLERANCE_KIB)
            };
            close_to_rss && reset_dropped
        }
        _ => false,
    };
    println!(
        "{}",
        json!({
            "event": "hwm_reset",
            "supported": true,
            "verified": verified,
            "pre_reset_rss_kib": pre_rss,
            "pre_reset_hwm_kib": pre_hwm,
            "post_reset_rss_kib": post_rss,
            "post_reset_hwm_kib": post_hwm,
        })
    );
    if !verified {
        return Err(format!(
            "Linux VmHWM reset verification failed (pre_hwm={pre_hwm:?}, post_rss={post_rss:?}, post_hwm={post_hwm:?})"
        )
        .into());
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn emit_post_warmup_hwm_reset() -> Result<(), Box<dyn Error>> {
    println!(
        "{}",
        json!({
            "event": "hwm_reset",
            "supported": false,
            "verified": false,
            "pre_reset_rss_kib": current_rss_kib(),
            "pre_reset_hwm_kib": peak_rss_kib(),
            "post_reset_rss_kib": current_rss_kib(),
            "post_reset_hwm_kib": peak_rss_kib(),
        })
    );
    Ok(())
}

#[cfg(target_os = "linux")]
fn caller_tid() -> Option<String> {
    let target = fs::read_link("/proc/thread-self").ok()?;
    target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
}

#[cfg(target_os = "linux")]
fn read_task_voluntary_switches() -> Option<BTreeMap<String, u64>> {
    let mut map = BTreeMap::new();
    for entry in fs::read_dir("/proc/self/task").ok()? {
        let entry = entry.ok()?;
        let tid = entry.file_name().to_string_lossy().into_owned();
        let status_path = entry.path().join("status");
        let Ok(status) = fs::read_to_string(status_path) else {
            continue;
        };
        if let Some(count) = status.lines().find_map(|line| {
            line.strip_prefix("voluntary_ctxt_switches:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        }) {
            map.insert(tid, count);
        }
    }
    Some(map)
}

#[cfg(not(target_os = "linux"))]
fn read_task_voluntary_switches() -> Option<BTreeMap<String, u64>> {
    None
}

#[cfg(target_os = "linux")]
fn delta_non_caller_switches(
    before: Option<&BTreeMap<String, u64>>,
    after: Option<&BTreeMap<String, u64>>,
) -> Option<u64> {
    let (Some(before), Some(after)) = (before, after) else {
        return None;
    };
    let caller = caller_tid();
    let mut total: u64 = 0;
    for (tid, after_val) in after {
        if caller.as_deref() == Some(tid.as_str()) {
            continue;
        }
        let prev = before.get(tid).copied().unwrap_or(0);
        total = total.saturating_add(after_val.saturating_sub(prev));
    }
    Some(total)
}

#[cfg(not(target_os = "linux"))]
fn delta_non_caller_switches(
    _before: Option<&BTreeMap<String, u64>>,
    _after: Option<&BTreeMap<String, u64>>,
) -> Option<u64> {
    None
}

struct RunSpec<'a> {
    run_id: usize,
    lane: usize,
    cycle: usize,
    phase: &'a str,
    wav: &'a PathBuf,
    budget: u16,
    cancel_delay_ms: Option<u64>,
    sample_switches: bool,
}

fn execute_one(
    backend: &NativeBackend,
    cfg: &CliConfig,
    opts: &AudioPreparationOptions,
    spec: RunSpec<'_>,
) -> Result<(), Box<dyn Error>> {
    let request_started = Instant::now();
    let prepared = prepare_audio_input(spec.wav, opts)?;
    let samples = prepared.shared_samples();
    let frames = samples
        .as_ref()
        .map(|pcm| pcm.len())
        .or_else(|| {
            prepared
                .duration_seconds()
                .map(|seconds| (seconds * 16_000.0).round() as usize)
        })
        .ok_or("WAV frame count unavailable")?;

    let mut request = TranscriptionRequest::new(prepared.path(), cfg.model.as_str())
        .with_language(cfg.language.clone())
        .with_inference_threads((spec.budget > 0).then_some(spec.budget))
        .with_model_pack_path(Some(cfg.pack.clone()))
        .with_source(RequestSource::CliTranscribe)
        .with_execution_target(Some(cfg.backend.clone()))
        .with_punctuation(false)
        .with_prepared_samples(samples);

    let controlled = spec.cancel_delay_ms.is_some() || !cfg.plain;
    if spec.cancel_delay_ms.is_none() && controlled {
        request = request.with_execution_context(Arc::new(RequestExecutionContext::new(
            None,
            Arc::new(TranscriptionControl::new()),
        )));
    }

    let switches_before = if spec.sample_switches {
        read_task_voluntary_switches()
    } else {
        None
    };

    let started = Instant::now();
    let cancel_worker = if let Some(delay_ms) = spec.cancel_delay_ms {
        let control = Arc::new(TranscriptionControl::new());
        request = request.with_execution_context(Arc::new(RequestExecutionContext::new(
            None,
            control.clone(),
        )));
        Some(thread::spawn(move || {
            thread::sleep(Duration::from_millis(delay_ms));
            let issued = Instant::now();
            control.request_cancel();
            issued
        }))
    } else {
        None
    };

    let result = backend.transcribe(request);
    let ended = Instant::now();

    let switches_after = if spec.sample_switches {
        read_task_voluntary_switches()
    } else {
        None
    };
    let non_caller_switches =
        delta_non_caller_switches(switches_before.as_ref(), switches_after.as_ref());

    let e2e_ms = ms(ended.duration_since(request_started));
    let engine_ms = ms(ended.duration_since(started));
    let input_ms = ms(started.duration_since(request_started));
    let rss_kib = current_rss_kib();
    let hwm_kib = peak_rss_kib();

    if let Some(worker) = cancel_worker {
        let issued = worker
            .join()
            .map_err(|_| "cancellation timer thread panicked")?;
        let did_cancel = matches!(result, Err(BackendError::TranscriptionCanceled));
        let cancel_latency_ms = ended.checked_duration_since(issued).map(ms);
        let cancel_at_ms = ms(issued.duration_since(started));
        let error_text = match &result {
            Ok(_) => Some("completed instead of canceling".to_string()),
            Err(BackendError::TranscriptionCanceled) => None,
            Err(other) => Some(other.to_string()),
        };
        println!(
            "{}",
            json!({
                "event": "run",
                "run": spec.run_id,
                "lane": spec.lane,
                "cycle": spec.cycle,
                "phase": spec.phase,
                "wav": spec.wav.to_string_lossy(),
                "frames": frames,
                "budget": spec.budget,
                "controlled": controlled,
                "engine_ms": engine_ms,
                "e2e_ms": e2e_ms,
                "input_ms": input_ms,
                "cancel_delay_ms": spec.cancel_delay_ms,
                "cancel_at_ms": cancel_at_ms,
                "cancel_latency_ms": cancel_latency_ms,
                "canceled": did_cancel,
                "error": error_text,
                "rss_kib": rss_kib,
                "hwm_kib": hwm_kib,
                "non_caller_voluntary_switches": non_caller_switches,
            })
        );
        if !did_cancel {
            return Err(format!(
                "expected typed BackendError::TranscriptionCanceled for run {} (delay={}ms): {:?}",
                spec.run_id,
                spec.cancel_delay_ms.unwrap_or_default(),
                error_text
            )
            .into());
        }
    } else {
        let output = result?;
        let digest = sha256_hex(&output.text);
        println!(
            "{}",
            json!({
                "event": "run",
                "run": spec.run_id,
                "lane": spec.lane,
                "cycle": spec.cycle,
                "phase": spec.phase,
                "wav": spec.wav.to_string_lossy(),
                "frames": frames,
                "budget": spec.budget,
                "controlled": controlled,
                "engine_ms": engine_ms,
                "e2e_ms": e2e_ms,
                "input_ms": input_ms,
                "canceled": false,
                "rss_kib": rss_kib,
                "hwm_kib": hwm_kib,
                "non_caller_voluntary_switches": non_caller_switches,
                "truncated": output.truncated_decodes.len(),
                "text_sha256": digest,
                "text": output.text,
            })
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let cfg = parse_args()?;
    let service_started = Instant::now();
    let backend = NativeBackend::new(Arc::new(NativeExecutionServices::for_local_process()?));
    println!(
        "{}",
        json!({
            "event": "service",
            "service_ms": ms(service_started.elapsed()),
            "model": cfg.model,
            "mode": format!("{:?}", cfg.mode).to_ascii_lowercase(),
            "threads": cfg.threads,
            "controlled": !cfg.plain,
            "rss_kib": current_rss_kib(),
            "hwm_kib": peak_rss_kib(),
        })
    );
    let opts = AudioPreparationOptions::new(BackendKind::Native);
    let mut run_id: usize = 0;

    match cfg.mode {
        ProbeMode::Serial => {
            for _ in 0..cfg.warmup {
                execute_one(
                    &backend,
                    &cfg,
                    &opts,
                    RunSpec {
                        run_id,
                        lane: 0,
                        cycle: 0,
                        phase: "warmup",
                        wav: &cfg.wavs[0],
                        budget: cfg.threads,
                        cancel_delay_ms: None,
                        sample_switches: false,
                    },
                )?;
                run_id += 1;
            }
            if cfg.reset_hwm_after_warmup && cfg.warmup > 0 {
                emit_post_warmup_hwm_reset()?;
            }
            for i in 0..cfg.runs {
                execute_one(
                    &backend,
                    &cfg,
                    &opts,
                    RunSpec {
                        run_id,
                        lane: 0,
                        cycle: i + 1,
                        phase: "warm",
                        wav: &cfg.wavs[0],
                        budget: cfg.threads,
                        cancel_delay_ms: None,
                        sample_switches: true,
                    },
                )?;
                run_id += 1;
            }
        }
        ProbeMode::Cancel => {
            for _ in 0..cfg.warmup {
                execute_one(
                    &backend,
                    &cfg,
                    &opts,
                    RunSpec {
                        run_id,
                        lane: 0,
                        cycle: 0,
                        phase: "warmup",
                        wav: &cfg.wavs[0],
                        budget: cfg.threads,
                        cancel_delay_ms: None,
                        sample_switches: false,
                    },
                )?;
                run_id += 1;
            }
            for (idx, &delay_ms) in cfg.cancel_ms.iter().enumerate() {
                execute_one(
                    &backend,
                    &cfg,
                    &opts,
                    RunSpec {
                        run_id,
                        lane: 0,
                        cycle: idx + 1,
                        phase: "cancel",
                        wav: &cfg.wavs[0],
                        budget: cfg.threads,
                        cancel_delay_ms: Some(delay_ms),
                        sample_switches: false,
                    },
                )?;
                run_id += 1;
                execute_one(
                    &backend,
                    &cfg,
                    &opts,
                    RunSpec {
                        run_id,
                        lane: 0,
                        cycle: idx + 1,
                        phase: "recovery",
                        wav: &cfg.wavs[0],
                        budget: cfg.threads,
                        cancel_delay_ms: None,
                        sample_switches: false,
                    },
                )?;
                run_id += 1;
            }
        }
        ProbeMode::Concurrent | ProbeMode::ColdConcurrent => {
            let cold = cfg.mode == ProbeMode::ColdConcurrent;
            if cold && (cfg.concurrent_cycles != 1 || !cfg.cancel_ms.is_empty()) {
                return Err("cold-concurrent requires one cycle and no cancellation".into());
            }
            let lane_count = cfg.concurrent_budgets.len();
            // Serial reference pass per lane establishes exact expected transcripts and warms pools.
            for (lane, &budget) in cfg.concurrent_budgets.iter().enumerate().filter(|_| !cold) {
                let wav = &cfg.wavs[lane % cfg.wavs.len()];
                execute_one(
                    &backend,
                    &cfg,
                    &opts,
                    RunSpec {
                        run_id,
                        lane,
                        cycle: 0,
                        phase: "serial_ref",
                        wav,
                        budget,
                        cancel_delay_ms: None,
                        sample_switches: false,
                    },
                )?;
                run_id += 1;
            }
            let cancel_delay = cfg.cancel_ms.first().copied();
            for cycle in 1..=cfg.concurrent_cycles {
                let cancel_lane0 = cancel_delay.filter(|_| cycle % 2 == 1);
                let barrier = Barrier::new(lane_count);
                let base_id = run_id;
                let mut errors: Vec<String> = Vec::new();
                thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(lane_count);
                    for (lane, &budget) in cfg.concurrent_budgets.iter().enumerate() {
                        let wav = &cfg.wavs[lane % cfg.wavs.len()];
                        let delay = if lane == 0 { cancel_lane0 } else { None };
                        let phase = if delay.is_some() {
                            "concurrent_cancel"
                        } else if cancel_lane0.is_some() {
                            "concurrent_sibling"
                        } else {
                            "concurrent_normal"
                        };
                        let backend_ref = &backend;
                        let cfg_ref = &cfg;
                        let opts_ref = &opts;
                        let barrier_ref = &barrier;
                        handles.push(scope.spawn(move || {
                            barrier_ref.wait();
                            execute_one(
                                backend_ref,
                                cfg_ref,
                                opts_ref,
                                RunSpec {
                                    run_id: base_id + lane,
                                    lane,
                                    cycle,
                                    phase,
                                    wav,
                                    budget,
                                    cancel_delay_ms: delay,
                                    sample_switches: false,
                                },
                            )
                            .map_err(|err| format!("cycle {cycle} lane {lane}: {err}"))
                        }));
                    }
                    for handle in handles {
                        match handle.join() {
                            Ok(Ok(())) => {}
                            Ok(Err(msg)) => errors.push(msg),
                            Err(_) => errors.push(format!("cycle {cycle}: worker thread panicked")),
                        }
                    }
                });
                run_id += lane_count;
                if !errors.is_empty() {
                    return Err(errors.join("; ").into());
                }
            }
            if cold {
                return Ok(());
            }
            // Final serial recovery check on lane 0.
            execute_one(
                &backend,
                &cfg,
                &opts,
                RunSpec {
                    run_id,
                    lane: 0,
                    cycle: cfg.concurrent_cycles + 1,
                    phase: "recovery",
                    wav: &cfg.wavs[0],
                    budget: cfg.concurrent_budgets[0],
                    cancel_delay_ms: None,
                    sample_switches: false,
                },
            )?;
        }
    }

    Ok(())
}
