use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn streaming_floor_matches_the_first_unmasked_encoder_frame() {
    let minimum = FIRERED_AED_STREAMING_TUNING
        .minimum_encodable_samples()
        .unwrap();
    let frontend = FireRedFbankFrontend::new();
    let features = frontend.compute(&vec![0.0; minimum]).unwrap();
    assert_eq!(
        super::super::firered_encoder_support::graph::valid_encoder_time_frames(features.n_frames)
            .unwrap(),
        1
    );
    let below = frontend.compute(&vec![0.0; minimum - 1]).unwrap();
    assert!(
        super::super::firered_encoder_support::graph::valid_encoder_time_frames(below.n_frames)
            .is_err()
    );
    assert!(
        super::super::capacity::firered_aed_encoder_frame_count_for_samples(
            minimum,
            super::super::firered_encoder_support::frontend::SAMPLE_RATE_HZ
        )
        .unwrap()
            > 0
    );
}

#[test]
fn streaming_short_tail_skips_decode_until_the_encoder_can_accept_it() {
    use crate::models::ggml_streaming_session::GgmlAsrStreamingTranscriptDriver;
    use crate::models::incremental_streaming_driver::IncrementalStreamingTranscriptDriver;
    use crate::{RealtimeAudioFormat, RealtimeAudioFrame};

    // Real capture delivers 20 ms frames. One through four frames cannot
    // produce an unmasked encoder position; five frames can. Use the
    // production family policy, not a duplicate test-only minimum.
    for frame_count in 1..=5 {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            FIRERED_AED_STREAMING_EXECUTOR_ID,
            FIRERED_AED_GGML_ADAPTER_ID,
            "short-tail-utterance",
            "short-tail-segment",
            0,
            Box::new(move |audio, _, _| {
                observed.fetch_add(1, Ordering::SeqCst);
                let features = FireRedFbankFrontend::new()
                    .compute(&audio.samples_f32)
                    .unwrap();
                super::super::firered_encoder_support::graph::valid_encoder_time_frames(
                    features.n_frames,
                )
                .expect("the streaming policy must keep invalid tails out of the encoder");
                Err(GgmlAsrExecutionError::ExecutorFailed {
                    executor_id: FIRERED_AED_STREAMING_EXECUTOR_ID,
                    adapter_id: FIRERED_AED_GGML_ADAPTER_ID,
                    reason: "encodable input reached decoder".into(),
                })
            }),
        )
        .with_partial_results(false)
        .with_minimum_encodable_samples(
            FIRERED_AED_STREAMING_TUNING
                .minimum_encodable_samples()
                .unwrap(),
        );
        for index in 0..frame_count {
            driver
                .push_audio(
                    RealtimeAudioFrame::new(
                        index,
                        index * 20,
                        RealtimeAudioFormat::pcm16_mono_16khz(),
                        vec![1; 320],
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let finished = driver.finish_updates();
        if frame_count < 5 {
            assert!(
                finished
                    .expect("short capture tail must finish cleanly")
                    .is_empty()
            );
        } else {
            assert!(
                matches!(finished, Err(GgmlAsrExecutionError::ExecutorFailed { reason, .. })
                    if reason == "encodable input reached decoder")
            );
        }
        assert_eq!(calls.load(Ordering::SeqCst), usize::from(frame_count == 5));
    }
}

#[test]
fn oversized_window_is_rejected_by_shared_dispatch_planner() {
    use crate::ggml_runtime::GgmlCpuGraphBackend;
    use crate::models::ggml_asr_executor::{
        GgmlAsrDecoderStatePlanningError, GgmlAsrDecoderStatePlanningInput,
        GgmlAsrExecutionDispatch, GgmlAsrExecutionOptions, GgmlAsrPreparedAudio,
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("aed.gguf");
    let spec =
        crate::testing::TinyGgufFixtureSpec::firered_aed_oasr_v1_runtime_ready("firered-aed");
    crate::testing::write_tiny_gguf_runtime_source(&path, &spec).unwrap();
    let proof = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&path).unwrap();
    let audio = GgmlAsrPreparedAudio::mono_16khz(vec![0.0; 210 * 16_000]);
    let options = GgmlAsrExecutionOptions::default();
    let input = GgmlAsrDecoderStatePlanningInput::for_offline_request(
        &proof,
        &audio,
        &options,
        GgmlCpuGraphBackend::Cpu,
    )
    .unwrap();
    let dispatch = GgmlAsrExecutionDispatch::default().with_view_executor_for_adapter(
        FIRERED_AED_GGML_ADAPTER_ID,
        Arc::new(FireRedAedGgmlExecutor::default()),
    );
    let family =
        crate::arch::builtin_adapter_descriptor(crate::arch::FIRERED_AED_GGML_ARCHITECTURE_ID);
    assert!(matches!(
        dispatch.plan_decoder_state(&family, &input),
        Err(GgmlAsrExecutionError::DecoderStatePlanning(
            GgmlAsrDecoderStatePlanningError::Topology { .. }
        ))
    ));
}
