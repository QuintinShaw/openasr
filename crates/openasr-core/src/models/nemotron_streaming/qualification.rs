//! Opt-in qualification with a local checkpoint and 16 kHz mono f32 LE fixture.
use super::*;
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
            model_id: "nemotron-streaming".into(),
            quantization,
        })
        .unwrap();
    assert_eq!(result.tensor_count, 655);
}

#[test]
#[ignore = "requires local .oasr pack and speech fixture"]
fn real_stream() {
    let pcm = std::fs::read(path("NEMOTRON_PCM")).unwrap();
    assert_eq!(pcm.len() % 4, 0);
    let audio: Vec<_> = pcm
        .chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect();
    let start = Instant::now();
    let pack = PackVerifier
        .verify_candidate(PackCandidate::new(path("NEMOTRON_PACK")))
        .unwrap();
    let mut model =
        runtime::Runtime::new(pack.preflight(), GgmlCpuGraphBackend::Cpu, Some(4)).unwrap();
    eprintln!("load={:?}", start.elapsed());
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
}

#[test]
#[ignore = "requires local .oasr pack and speech fixture"]
fn real_session_reset() {
    use crate::{
        NativeAsrExecutor, NativeAsrHardwareTarget, NativeAsrRequestOptions,
        NativeAsrSessionContext, NativeAsrStreamingSessionConfig, NativeBackendExecutor,
        RealtimeAudioFormat, RealtimeAudioFrame, RealtimeEvent, RealtimeTranscriptEvent,
        native_runtime_model_adapter_for_path,
    };
    let samples: Vec<i16> = std::fs::read(path("NEMOTRON_PCM"))
        .unwrap()
        .chunks_exact(4)
        .map(|b| (f32::from_le_bytes(b.try_into().unwrap()) * 32768.).round() as i16)
        .collect();
    // Enter through the same candidate selection and memory admission as
    // the public streaming API, including the scope propagated to the worker.
    let adapter = native_runtime_model_adapter_for_path(&path("NEMOTRON_PACK")).unwrap();
    let pack = adapter.model_pack_ref("nemotron-session-test").unwrap();
    let executor = NativeBackendExecutor::new(
        crate::models::native_execution_services::test_native_execution_services(),
    );
    for threads in [1, 4] {
        let options = NativeAsrRequestOptions::new()
            .with_inference_threads(Some(threads))
            .with_partial_results(true);
        let cfg = NativeAsrStreamingSessionConfig::new()
            .with_audio_format(RealtimeAudioFormat::pcm16_mono_16khz())
            .with_partial_results(true);
        let mut session = NativeAsrExecutor::start_streaming_session(
            &executor,
            &adapter,
            &pack,
            NativeAsrHardwareTarget::Cpu,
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
