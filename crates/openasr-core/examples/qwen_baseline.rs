//! Local model-backed correctness and process-isolated timing probe.
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use openasr_core::{
    BackendError, ExecutionTarget, LongFormMode, LongFormOptions, NativeAsrHardwareTarget,
    NativeBackend, NativeExecutionReceiptCollector, NativeExecutionServices,
    NativeExecutionTraceMode, PhraseBiasConfig, RequestExecutionContext, RequestSource,
    StreamingConfig, StreamingSession, Transcription, TranscriptionBackend, TranscriptionControl,
    TranscriptionRequest, align_plain_transcript_to_audio, load_native_wav_16khz_mono_f32_v0,
    peak_rss_bytes,
};
use serde_json::{Value, json};

fn transcript(t: Transcription) -> Value {
    json!({
        "text": t.text, "language": t.language, "segments": t.segments,
        "chunks": t.longform.map(|m| m.chunk_count),
        "truncated": t.truncated_decodes.iter().map(|d| json!({
            "slice": d.slice_index, "reason": d.truncation.reason.as_str(),
            "covered_seconds": d.truncation.transcript_covers_up_to_seconds,
        })).collect::<Vec<_>>()
    })
}

fn elapsed(start: Option<Instant>) -> Option<f64> {
    start.map(|t| t.elapsed().as_secs_f64() * 1_000.0)
}

fn stream(
    services: Arc<NativeExecutionServices>,
    pack: &Path,
    audio: &Path,
    metal: bool,
    measure: bool,
) -> Result<Value, Box<dyn Error>> {
    let pcm = load_native_wav_16khz_mono_f32_v0(audio, "Qwen baseline", "fixture")?;
    let mut session = StreamingSession::new(
        services,
        pack,
        StreamingConfig {
            partial_results: true,
            word_timestamps: true,
            vad: None,
            inference_threads: Some(4),
            hardware_target: if metal {
                NativeAsrHardwareTarget::AppleSilicon
            } else {
                NativeAsrHardwareTarget::Cpu
            },
            ..StreamingConfig::default()
        },
    )?;
    let start = measure.then(Instant::now);
    let mut events = Vec::new();
    let mut first = None;
    for pcm in pcm.chunks(8_000) {
        for event in session.feed(pcm)? {
            if first.is_none() && !event.text.is_empty() {
                first = elapsed(start);
            }
            events.push(
                json!({"kind": format!("{:?}", event.kind), "text": event.text,
                "start_ms": event.start_ms, "end_ms": event.end_ms}),
            );
        }
    }
    let final_result = transcript(session.finish()?);
    if first.is_none() && final_result["text"].as_str().is_some_and(|s| !s.is_empty()) {
        first = elapsed(start);
    }
    Ok(json!({"result": final_result, "events": events,
        "first_visible_ms": first, "wall_ms": elapsed(start)}))
}

fn wave(
    backend: &NativeBackend,
    request: &TranscriptionRequest,
    width: usize,
    trace: bool,
    cancel: bool,
    measure: bool,
) -> Value {
    let barrier = Barrier::new(width + 1);
    thread::scope(|scope| {
        let workers = (0..width).map(|slot| {
            let receipt = NativeExecutionReceiptCollector::new();
            let control = Arc::new(TranscriptionControl::new());
            let mut ctx = RequestExecutionContext::new(Some(format!("qwen-baseline-{slot}")), Arc::clone(&control));
            if cancel && slot == 0 {
                control.request_cancel();
            }
            if trace {
                receipt.set_trace_mode(NativeExecutionTraceMode::Cold);
                ctx = ctx.with_native_execution_receipt(receipt.clone());
            }
            let req = request.clone().with_execution_context(Arc::new(ctx));
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                let start = measure.then(Instant::now);
                let result = match backend.transcribe(req) {
                    Ok(t) => json!({"result": transcript(t)}),
                    Err(e) => json!({
                        "error": e.to_string(),
                        "canceled": matches!(e, BackendError::TranscriptionCanceled),
                        "unsupported_option": match e {
                            BackendError::RequestOptionUnsupportedByModel { option, .. } => Some(option),
                            _ => None,
                        },
                    }),
                };
                let wall = elapsed(start);
                let evidence = trace.then(|| {
                    let snap = receipt.snapshot();
                    json!({
                        "token_steps": snap.token_steps.iter().map(|step| json!([step.step_index, step.token_id, step.is_eot])).collect::<Vec<_>>(),
                        "invalid_trace": snap.trace.overflowed || snap.trace.invalid_binding,
                        "facts": format!("{:?}", snap.facts),
                        "placement": format!("{:?}", snap.placement),
                        "graph_lifecycle": format!("{:?}", snap.graph_lifecycle),
                    })
                });
                json!({"outcome": result, "evidence": evidence, "wall_ms": wall})
            })
        }).collect::<Vec<_>>();
        let start = measure.then(Instant::now);
        barrier.wait();
        let requests = workers
            .into_iter()
            .map(|worker| worker.join().expect("request worker"))
            .collect::<Vec<_>>();
        json!({"requests": requests, "wall_ms": elapsed(start)})
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let [model, pack, audio, device, scenario, width, mode, rounds]: [String; 8] = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "expected MODEL PACK WAV cpu|metal SCENARIO WIDTH evidence|measure ROUNDS")?;
    let width: usize = width.parse()?;
    let rounds: usize = rounds.parse()?;
    if !matches!(width, 1 | 2 | 4)
        || rounds == 0
        || !matches!(mode.as_str(), "evidence" | "measure")
    {
        return Err("invalid width, rounds, or mode".into());
    }
    let measure = mode == "measure";
    let metal = match device.as_str() {
        "cpu" => false,
        "metal" => true,
        _ => return Err("invalid device".into()),
    };
    let target = if metal {
        ExecutionTarget::Accelerated
    } else {
        ExecutionTarget::Cpu
    };
    let home =
        PathBuf::from(std::env::var_os("OPENASR_HOME").ok_or("isolated OPENASR_HOME required")?);
    if !home.join(".qwen-baseline-sandbox").is_file() {
        return Err("run this probe with the baseline driver's isolated home".into());
    }
    let audio = PathBuf::from(audio);
    let pack = PathBuf::from(pack);
    let services = Arc::new(NativeExecutionServices::for_local_process()?);
    let backend = NativeBackend::new(Arc::clone(&services));
    let mut req = TranscriptionRequest::new(&audio, model)
        .with_model_pack_path(Some(pack.clone()))
        .with_source(if width > 1 {
            RequestSource::ServerTranscribe
        } else {
            RequestSource::CliTranscribe
        })
        .with_serve_batch_max_native_sessions((width > 1).then_some(width))
        .with_execution_target(Some(target.clone()))
        .with_inference_threads(Some(4));
    match scenario.as_str() {
        "file" | "stream" | "align" | "rumble" | "cancel" => (),
        "words" => req = req.with_word_timestamps(true),
        "reject-language" => req = req.with_language(Some("en".into())),
        "prompt" => req = req.with_prompt(Some("Presidential address.".into())),
        "hotwords" => {
            req = req.with_phrase_bias(Some(PhraseBiasConfig::from_phrases([(
                "fellow Americans",
                6.0,
            )])?))
        }
        "sliced" => {
            req = req.with_longform(Some(LongFormOptions {
                mode: LongFormMode::Fixed,
                chunk_seconds: 15.0,
                max_chunk_seconds: 15.0,
                overlap_seconds: 1.0,
                ..LongFormOptions::default()
            }))
        }
        _ => return Err("unknown scenario".into()),
    }
    let mut rows = Vec::new();
    for _ in 0..rounds {
        let row = match scenario.as_str() {
            "stream" => stream(Arc::clone(&services), &pack, &audio, metal, measure)?,
            "align" => {
                let pcm = load_native_wav_16khz_mono_f32_v0(&audio, "Qwen baseline", "fixture")?;
                let t = align_plain_transcript_to_audio(
                    "And so my fellow Americans ask not what your country can do for you ask what you can do for your country".into(),
                    &pcm, &services, target.clone(), Some("en"), true,
                    &RequestExecutionContext::uncancellable("alignment fixture"),
                )?;
                json!({"result": transcript(t)})
            }
            "cancel" => json!({"canceled_wave": wave(&backend, &req, width, false, true, false),
                "recovery_wave": wave(&backend, &req, width, true, false, false)}),
            _ => wave(&backend, &req, width, !measure, false, measure),
        };
        rows.push(row);
    }
    println!(
        "QWEN_BASELINE {}",
        json!({"rows": rows,
        "peak_rss_bytes": measure.then(peak_rss_bytes).flatten()})
    );
    Ok(())
}
