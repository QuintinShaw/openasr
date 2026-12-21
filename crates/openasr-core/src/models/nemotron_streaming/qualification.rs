//! Opt-in qualification with a local checkpoint and 16 kHz mono f32 LE fixture.
use super::*;
use crate::ExecutionProvider;
use crate::ggml_runtime::GgmlCpuGraphBackend;
use crate::models::pack_verifier::{PackCandidate, PackVerifier};
use std::{env, path::PathBuf, time::Instant};

fn path(key: &str) -> PathBuf {
    env::var_os(key).expect("missing fixture path").into()
}

#[test]
#[ignore = "requires local NVIDIA checkpoint"]
fn real_import() {
    use crate::models::pack_quant::PackQuant::*;
    let quantization = match env::var("NEMOTRON_QUANT").unwrap().as_str() {
        "fp16" => Fp16,
        "q8_0" => Q8_0,
        "q4_k" => Q4_K,
        _ => panic!("unknown quant"),
    };
    let result =
        convert_local_nemotron_streaming_source_to_runtime_pack(&NemotronStreamingImportRequest {
            source_root: path("NEMOTRON_SOURCE"),
            output_root: path("NEMOTRON_PACK"),
            model_id: "nemotron-3.5-asr-streaming-0.6b".into(),
            quantization,
        })
        .unwrap();
    assert_eq!(result.tensor_count, 655);
}

#[test]
#[ignore = "requires local .oasr pack and speech fixture"]
fn real_stream() {
    check_stream(GgmlCpuGraphBackend::Cpu);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Metal, local .oasr pack and speech fixture"]
fn real_stream_metal() {
    check_stream(GgmlCpuGraphBackend::Metal);
}

#[cfg(any(
    all(target_os = "windows", target_arch = "x86_64"),
    feature = "cuda",
    feature = "vulkan",
    feature = "hip"
))]
#[test]
#[ignore = "requires a discrete GPU, local .oasr pack and speech fixture"]
fn real_stream_gpu() {
    check_stream(GgmlCpuGraphBackend::Gpu);
}

fn requested_provider() -> ExecutionProvider {
    match env::var("NEMOTRON_PROVIDER").unwrap().as_str() {
        "cpu" => ExecutionProvider::Cpu,
        "metal" => ExecutionProvider::Metal,
        "cuda" => ExecutionProvider::Cuda,
        "hip" => ExecutionProvider::Hip,
        "vulkan" => ExecutionProvider::Vulkan,
        _ => panic!("unknown test backend"),
    }
}

fn check_placement(
    telemetry: &crate::GgmlExecutionTelemetryCollector,
    provider: ExecutionProvider,
) {
    let placement = telemetry.snapshot();
    eprintln!("placement={placement:?}");
    assert!(!placement.observed_compute_nodes_by_backend.is_empty());
    for name in placement.observed_compute_nodes_by_backend.keys() {
        let observed = ExecutionProvider::from_backend_name(name);
        if provider == ExecutionProvider::Cpu && observed == ExecutionProvider::Accelerator {
            // The CPU runner can schedule matrix products on the host BLAS library.
            continue;
        }
        assert_eq!(observed, provider);
    }
    if provider != ExecutionProvider::Cpu {
        assert!(placement.fallback_node_samples_by_backend.is_empty());
    }
}

fn samples(key: &str) -> Vec<f32> {
    let pcm = std::fs::read(path(key)).unwrap();
    assert!(!pcm.is_empty());
    assert_eq!(pcm.len() % 4, 0);
    pcm.chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect()
}

fn check_stream(backend: GgmlCpuGraphBackend) {
    let telemetry = crate::GgmlExecutionTelemetryCollector::new();
    let _guard = telemetry.install();
    let audio = samples("NEMOTRON_PCM");
    let start = Instant::now();
    let pack = PackVerifier
        .verify_candidate(PackCandidate::new(path("NEMOTRON_PACK")))
        .unwrap();
    let verified = start.elapsed();
    let mut model = runtime::Runtime::new(pack.preflight(), backend, Some(4)).unwrap();
    let loaded = start.elapsed();
    model.check_backend(backend);
    eprintln!("verify={verified:?} runtime={:?}", loaded - verified);
    eprintln!("load={loaded:?}");
    let mut reference = None;
    for size in [5120, 5120, 997] {
        let mut stream = runtime::Stream::new(None).unwrap();
        let t = Instant::now();
        let mut first = None;
        let mut visible = None;
        for chunk in audio.chunks(size) {
            stream.push(&mut model, chunk, false, &|| false).unwrap();
            if !stream.ids.is_empty() && first.is_none() {
                first = Some(t.elapsed());
            }
            if visible.is_none()
                && !tokenizer::decode(&model.tokens, &stream.ids)
                    .unwrap()
                    .is_empty()
            {
                visible = Some(t.elapsed());
            }
        }
        let end = Instant::now();
        stream.push(&mut model, &[], true, &|| false).unwrap();
        let text = tokenizer::decode(&model.tokens, &stream.ids).unwrap();
        eprintln!(
            "chunk={size} seconds={:.6} first={first:?} visible={visible:?} finish={:?} text={text}",
            t.elapsed().as_secs_f64(),
            end.elapsed()
        );
        assert!(!text.is_empty());
        assert_eq!(stream.ids.len(), stream.frames.len());
        assert!(stream.frames.is_sorted());
        assert!(stream.probabilities.iter().all(|p| (0.0..=1.0).contains(p)));
        if let Some(prev) = &reference {
            assert_eq!(prev, &(stream.ids.clone(), stream.frames.clone()));
        }
        reference = Some((stream.ids, stream.frames));
    }
    let provider = match backend {
        GgmlCpuGraphBackend::Cpu => ExecutionProvider::Cpu,
        GgmlCpuGraphBackend::Metal => ExecutionProvider::Metal,
        GgmlCpuGraphBackend::Gpu => requested_provider(),
    };
    check_placement(&telemetry, provider);
}

#[test]
#[ignore = "requires local .oasr pack and speech fixture"]
fn real_session_reset() {
    check_session_reset(crate::NativeAsrHardwareTarget::Cpu);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Metal, local .oasr pack and speech fixture"]
fn real_metal_session_reset() {
    check_session_reset(crate::NativeAsrHardwareTarget::AppleSilicon);
}

#[cfg(any(
    all(target_os = "windows", target_arch = "x86_64"),
    feature = "cuda",
    feature = "vulkan",
    feature = "hip"
))]
#[test]
#[ignore = "requires a discrete GPU, local .oasr pack and speech fixture"]
fn real_gpu_session_reset() {
    assert!(matches!(
        requested_provider(),
        ExecutionProvider::Cuda | ExecutionProvider::Vulkan | ExecutionProvider::Hip
    ));
    check_session_reset(crate::NativeAsrHardwareTarget::Accelerated);
}

fn check_session_reset(target: crate::NativeAsrHardwareTarget) {
    use crate::{
        NativeAsrExecutor, NativeAsrRequestOptions, NativeAsrSessionContext,
        NativeAsrStreamingSessionConfig, NativeBackendExecutor, RealtimeAudioFormat,
        RealtimeAudioFrame, RealtimeEvent, RealtimeTranscriptEvent,
        native_runtime_model_adapter_for_path,
    };
    let samples: Vec<i16> = samples("NEMOTRON_PCM")
        .into_iter()
        .map(|sample| (sample * 32768.).round() as i16)
        .collect();
    // Enter through the same candidate selection and memory admission as
    // the public streaming API, including the scope propagated to the worker.
    let adapter = native_runtime_model_adapter_for_path(&path("NEMOTRON_PACK")).unwrap();
    let pack = adapter.model_pack_ref("nemotron-session-test").unwrap();
    let executor = NativeBackendExecutor::new(
        crate::models::native_execution_services::test_native_execution_services(),
    );
    let mut targets = vec![(1, target), (4, target)];
    if target != crate::NativeAsrHardwareTarget::Cpu {
        // Reuse the same executor and pack across a placement change.
        targets.push((4, crate::NativeAsrHardwareTarget::Cpu));
        targets.push((4, target));
    }
    for (threads, target) in targets {
        let options = NativeAsrRequestOptions::new()
            .with_inference_threads(Some(threads))
            .with_partial_results(true);
        let cfg = NativeAsrStreamingSessionConfig::new()
            .with_audio_format(RealtimeAudioFormat::pcm16_mono_16khz())
            .with_partial_results(true);
        let telemetry = crate::GgmlExecutionTelemetryCollector::new();
        let _guard = telemetry.install();
        let mut session = NativeAsrExecutor::start_streaming_session(
            &executor,
            &adapter,
            &pack,
            target,
            NativeAsrSessionContext::new("nemotron-session-test"),
            options,
            cfg,
        )
        .unwrap();
        session.warm_up().unwrap();
        let mut seq = 0;
        let mut results = vec![];
        for pass in 0..2 {
            let mut partial = false;
            for part in samples.chunks(320) {
                let mut pcm = vec![0; 320];
                pcm[..part.len()].copy_from_slice(part);
                let frame = RealtimeAudioFrame::new(
                    seq,
                    seq * 20,
                    RealtimeAudioFormat::pcm16_mono_16khz(),
                    pcm,
                )
                .unwrap();
                seq += 1;
                for event in session.push_audio(frame).unwrap() {
                    if let RealtimeEvent::Transcript(RealtimeTranscriptEvent::Partial(p)) =
                        event.event
                    {
                        partial |= !p.text.is_empty();
                    }
                }
            }
            assert!(partial);
            let events = if pass == 0 {
                session.finalize_utterance()
            } else {
                session.finish()
            }
            .unwrap();
            let text = events
                .into_iter()
                .find_map(|e| {
                    if let RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(f)) = e.event {
                        Some(f.text)
                    } else {
                        None
                    }
                })
                .unwrap();
            assert!(!text.is_empty());
            results.push(text);
        }
        assert_eq!(results[0], results[1]);
        eprintln!("target={target:?} threads={threads} output={}", results[0]);
        if target == crate::NativeAsrHardwareTarget::AppleSilicon {
            check_placement(&telemetry, ExecutionProvider::Metal);
        } else if target == crate::NativeAsrHardwareTarget::Cpu {
            check_placement(&telemetry, ExecutionProvider::Cpu);
        } else {
            check_placement(&telemetry, requested_provider());
        }
    }
}

#[test]
#[ignore = "requires local .oasr pack and speech fixture"]
fn real_quiet_tail() {
    let pack = PackVerifier
        .verify_candidate(PackCandidate::new(path("NEMOTRON_PACK")))
        .unwrap();
    let mut r = runtime::Runtime::new(pack.preflight(), GgmlCpuGraphBackend::Cpu, Some(4)).unwrap();
    let mut stream = runtime::Stream::new(None).unwrap();
    let input: Vec<_> = std::fs::read(path("NEMOTRON_PCM"))
        .unwrap()
        .chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect();
    stream.push(&mut r, &input, false, &|| false).unwrap();
    for _ in 0..8 {
        stream.push(&mut r, &[0.; 5120], false, &|| false).unwrap();
    }
    let before = tokenizer::decode(&r.tokens, &stream.ids).unwrap();
    for _ in 0..12 {
        stream.push(&mut r, &[0.; 5120], false, &|| false).unwrap();
    }
    stream.push(&mut r, &[], true, &|| false).unwrap();
    assert_eq!(tokenizer::decode(&r.tokens, &stream.ids).unwrap(), before);
    assert!(stream.push(&mut r, &[], true, &|| false).is_err());
    let mut canceled = runtime::Stream::new(None).unwrap();
    assert!(canceled.push(&mut r, &input, false, &|| true).is_err());
    assert!(canceled.push(&mut r, &input, false, &|| false).is_err());
}

#[test]
#[ignore = "requires a local pack and two different speech fixtures"]
fn real_interleaved_streams() {
    let audio = [samples("NEMOTRON_PCM"), samples("NEMOTRON_SECOND_PCM")];
    let pack = PackVerifier
        .verify_candidate(PackCandidate::new(path("NEMOTRON_PACK")))
        .unwrap();
    let telemetry = crate::GgmlExecutionTelemetryCollector::new();
    let _guard = telemetry.install();
    let provider = requested_provider();
    let backend = match provider {
        ExecutionProvider::Cpu => GgmlCpuGraphBackend::Cpu,
        ExecutionProvider::Metal => GgmlCpuGraphBackend::Metal,
        _ => GgmlCpuGraphBackend::Gpu,
    };
    let mut model = runtime::Runtime::new(pack.preflight(), backend, Some(4)).unwrap();
    model.check_backend(backend);
    let expected = audio.each_ref().map(|pcm| {
        let mut stream = runtime::Stream::new(None).unwrap();
        stream.push(&mut model, pcm, true, &|| false).unwrap();
        assert!(!stream.ids.is_empty());
        (stream.ids, stream.frames)
    });
    assert_ne!(expected[0].0, expected[1].0);
    // Alternate unequal packets on one resident model. One stream can finish
    // while the other is still consuming acoustic frames.
    for pass in 0..3 {
        let start = Instant::now();
        let mut streams = audio
            .each_ref()
            .map(|_| runtime::Stream::new(None).unwrap());
        let mut packets = [
            audio[0].chunks(5120).peekable(),
            audio[1].chunks(997).peekable(),
        ];
        while packets.iter_mut().any(|p| p.peek().is_some()) {
            for (stream, input) in streams.iter_mut().zip(&mut packets) {
                if let Some(chunk) = input.next() {
                    stream
                        .push(&mut model, chunk, input.peek().is_none(), &|| false)
                        .unwrap();
                }
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        for (stream, (ids, frames)) in streams.iter().zip(&expected) {
            assert_eq!(&stream.ids, ids);
            assert_eq!(&stream.frames, frames);
        }
        let duration = (audio[0].len() + audio[1].len()) as f64 / 16000.;
        eprintln!(
            "pass={pass} streams=2 seconds={seconds} audio={duration} rtf={} files_per_second={}",
            seconds / duration,
            2. / seconds
        );
    }
    check_placement(&telemetry, provider);
}

#[test]
#[ignore = "requires a local Nemotron pack and selected backend"]
fn real_encoder_rebind() {
    let backend = match requested_provider() {
        ExecutionProvider::Cpu => GgmlCpuGraphBackend::Cpu,
        ExecutionProvider::Metal => GgmlCpuGraphBackend::Metal,
        _ => GgmlCpuGraphBackend::Gpu,
    };
    let pack = PackVerifier
        .verify_candidate(PackCandidate::new(path("NEMOTRON_PACK")))
        .unwrap();
    let mut model = runtime::Runtime::new(pack.preflight(), backend, Some(4)).unwrap();
    model.check_backend(backend);
    model.check_encoder_rebind();
}
