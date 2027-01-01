//! Real-pack checks use the existing request and allocation witnesses. No
//! production counters, per-step logging or timing thresholds are required.
use super::*;
use crate::ggml_runtime::{GgmlDecodeOutputPlan, GgmlDecodeReuseMode};
use crate::{
    ExecutionTarget, GgmlGraphLifecycleEventKind, NativeAsrHardwareTarget, NativeBackend,
    NativeExecutionServices, StreamingConfig, StreamingSession, TranscriptionBackend,
    TranscriptionRequest,
};
use std::path::PathBuf;

fn check_step_graphs(snapshot: &NativeExecutionReceiptSnapshot) {
    let facts = snapshot.facts.as_ref().unwrap();
    assert_eq!(facts.actual_provider, Some(ExecutionProvider::Metal));
    assert_eq!(
        facts.resolved_runtime.output_plan(),
        GgmlDecodeOutputPlan::FullLogits
    );
    assert_eq!(
        facts.resolved_runtime.reuse_mode(),
        GgmlDecodeReuseMode::ReusableGraph
    );
    let placement = &snapshot.placement;
    assert_eq!(placement.scheduler_graph_computes, 0);
    let compute = &placement.observed_compute_nodes_by_backend;
    assert_eq!(compute.len(), 1);
    assert!(compute[facts.actual_stable_device_id.as_ref().unwrap()] > 0);
    assert!(!snapshot.graph_lifecycle.overflowed);
    let builds = snapshot
        .graph_lifecycle
        .events
        .iter()
        .filter(|event| {
            matches!(
                event.kind,
                GgmlGraphLifecycleEventKind::Created { .. }
                    | GgmlGraphLifecycleEventKind::Rebuilt { .. }
            )
        })
        .count();
    // One JFK window: encoder, prefix, optional language probe and head,
    // then a single incremental graph regardless of the transcript length.
    assert!(
        (1..=8).contains(&builds),
        "unexpected graph builds: {builds}"
    );
    assert!(snapshot.token_steps.len() > 8);
    let graphs: BTreeSet<_> = snapshot
        .token_steps
        .iter()
        .skip(1)
        .map(|step| {
            let (instance, generation, ..) = step.compute.as_ref().unwrap().compute_identity();
            (instance, generation)
        })
        .collect();
    assert_eq!(graphs.len(), 1);
}

#[test]
#[ignore = "set OPENASR_GPU_TEST_MODEL and OPENASR_GPU_TEST_PACK to a Qwen or Whisper pack on Metal"]
fn metal_decode_graphs_and_pack_owners_survive_warm_requests() {
    let model = std::env::var("OPENASR_GPU_TEST_MODEL").unwrap();
    let pack = PathBuf::from(std::env::var_os("OPENASR_GPU_TEST_PACK").unwrap());
    let wav = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav");
    let services = Arc::new(NativeExecutionServices::for_local_process().unwrap());
    let backend = NativeBackend::new(Arc::clone(&services));
    let receipts = services.runtime_receipts();
    let import = receipts
        .owner_descriptor(
            "native-memory-owner",
            None,
            Some("weight-host-import"),
            None,
        )
        .unwrap();
    let mappings = || {
        receipts
            .snapshot()
            .live_owners
            .into_iter()
            .filter(|owner| {
                owner.descriptor.component == import.component
                    && owner.descriptor.source == import.source
            })
            .map(|owner| owner.id)
            .collect::<Vec<_>>()
    };
    let qwen = model.starts_with("qwen3-asr-");
    let mut reference = None;
    if qwen {
        let mut session = StreamingSession::new(
            Arc::clone(&services),
            &pack,
            StreamingConfig {
                vad: None,
                partial_results: false,
                hardware_target: NativeAsrHardwareTarget::Accelerated,
                inference_threads: Some(4),
                ..Default::default()
            },
        )
        .unwrap();
        let pcm = crate::load_native_wav_16khz_mono_f32_v0(&wav, "gpu", "stream").unwrap();
        for chunk in pcm.chunks(3200) {
            session.feed(chunk).unwrap();
        }
        reference = Some(session.finish().unwrap().text);
    }
    let original = mappings();
    if qwen {
        assert_eq!(original.len(), 1);
    }
    let request = TranscriptionRequest::new(&wav, model.as_str())
        .with_model_pack_path(Some(pack.clone()))
        .with_execution_target(Some(ExecutionTarget::parse("accelerated").unwrap()))
        .with_inference_threads(Some(4))
        .with_punctuation(false);
    for pass in 0..2 {
        if qwen && pass == 1 {
            // Concurrent file requests share weights, not decoder history.
            std::thread::scope(|scope| {
                let peer = scope.spawn(|| backend.transcribe(request.clone()).unwrap());
                for result in [
                    backend.transcribe(request.clone()).unwrap(),
                    peer.join().unwrap(),
                ] {
                    assert!(result.truncated_decodes.is_empty());
                    assert_eq!(Some(&result.text), reference.as_ref());
                }
            });
            assert_eq!(mappings(), original);
        }
        let receipt = NativeExecutionReceiptCollector::new();
        receipt.enable_full_graph_trace();
        let context = crate::RequestExecutionContext::uncancellable("GPU graph test")
            .with_native_execution_receipt(receipt.clone());
        let output = backend
            .transcribe(request.clone().with_execution_context(Arc::new(context)))
            .unwrap();
        assert!(!output.text.is_empty() && output.truncated_decodes.is_empty());
        assert_eq!(
            &output.text,
            reference.get_or_insert_with(|| output.text.clone())
        );
        check_step_graphs(&receipt.snapshot());
        if qwen {
            assert_eq!(mappings(), original);
        }
    }
    if model.starts_with("whisper-") {
        for aligned in [false, true] {
            let serial = request
                .clone()
                .with_word_timestamps(aligned)
                .with_language(aligned.then(|| "en".to_owned()));
            let expected = backend.transcribe(serial.clone()).unwrap();
            let actual = std::thread::scope(|scope| {
                let peer = scope.spawn(|| backend.transcribe(request.clone()).unwrap());
                let aligned_result = backend.transcribe(serial).unwrap();
                assert_eq!(Some(&peer.join().unwrap().text), reference.as_ref());
                aligned_result
            });
            assert_eq!(actual.language, expected.language);
            assert_eq!(actual.text, expected.text);
            assert_eq!(actual.segments, expected.segments);
        }
    }
    if qwen {
        use crate::api::backend::UnstableDecodeTextObserver;
        use crate::models::native_execution_services::session::NEXT_SUBMISSION;
        use std::sync::mpsc;
        use std::time::Duration;

        let (started, decoding) = mpsc::channel();
        let (queued, submitted) = mpsc::channel();
        let submitted = Mutex::new(submitted);
        let control = Arc::new(crate::TranscriptionControl::new());
        let cancel = Arc::clone(&control);
        let timeout = Duration::from_secs(30);
        let observer = UnstableDecodeTextObserver::new(move |_| {
            if !cancel.is_canceled() {
                started.send(()).unwrap();
                let peer_owner = submitted.lock().unwrap().recv_timeout(timeout).unwrap();
                assert_eq!(peer_owner, std::thread::current().id());
                cancel.request_cancel();
            }
        });
        let context = crate::RequestExecutionContext::new(None, control)
            .with_unstable_decode_text_observer(observer);
        let first = request.clone().with_execution_context(Arc::new(context));
        std::thread::scope(|scope| {
            let active = scope.spawn(|| backend.transcribe(first));
            decoding.recv_timeout(timeout).unwrap();
            NEXT_SUBMISSION.set(Some(queued));
            let peer = backend.transcribe(request).unwrap();
            assert_eq!(Some(peer.text), reference);
            assert!(matches!(
                active.join().unwrap(),
                Err(crate::BackendError::TranscriptionCanceled)
            ));
        });
    }
    services.unload_idle_native_model_runtime_caches();
    assert!(mappings().is_empty());
}
