//! Real-pack parity for typed serial and concurrent slice widths, plus file windows.
//! Carry is disabled on both slice runs so concurrency is the sole variable.
//! Set OPENASR_SLICE_PIPELINE_REAL_PACK to an isolated Moonshine Tiny Q8_0 pack.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::{
    BackendError, ExecutionTarget, LongFormMode, LongFormOptions, NativeBackend,
    NativeBackendBatch, NativeExecutionServices, RequestSource, TranscriptionBackend,
    TranscriptionRequest,
};

const MODEL_ID: &str = "moonshine-tiny";
const REAL_PACK_ENV: &str = "OPENASR_SLICE_PIPELINE_REAL_PACK";
fn resolve_real_pack() -> PathBuf {
    let path = std::env::var_os(REAL_PACK_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!("{REAL_PACK_ENV} must point to an isolated Moonshine Tiny Q8_0 pack")
        });
    assert!(path.is_file(), "no real pack at {}", path.display());
    path
}

fn fixture_audio(name: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("openasr-core lives under crates/openasr-core")
        .join("fixtures")
        .join(name);
    assert!(
        path.is_file(),
        "audio fixture missing at {}",
        path.display()
    );
    path
}

/// Carry-light long-form options that force several fixed 10s slices, so both
/// the serial and the concurrent run see the SAME multi-slice plan with NO
/// cross-slice prompt carry.
fn carry_light_multi_slice_options() -> LongFormOptions {
    LongFormOptions {
        mode: LongFormMode::Fixed,
        chunk_seconds: 10.0,
        carry_prompt_across_slices: false,
        ..LongFormOptions::default()
    }
}

fn transcribe_with_width(
    backend: &NativeBackend,
    pack: &Path,
    audio: &Path,
    width: Option<NonZeroUsize>,
) -> String {
    let mut request = TranscriptionRequest::new(audio, MODEL_ID)
        .with_model_pack_path(Some(pack.to_path_buf()))
        .with_execution_target(Some(ExecutionTarget::Cpu))
        .with_longform(Some(carry_light_multi_slice_options()));
    request.test_slice_pipeline_width = width;
    let result = backend.transcribe(request);
    result
        .unwrap_or_else(|error| {
            panic!("real native transcription failed at width {width:?}: {error}")
        })
        .text
}

#[test]
#[ignore = "real-pack P1 pipeline: needs OPENASR_SLICE_PIPELINE_REAL_PACK (Moonshine Tiny Q8_0); runs the real ggml decode three times on \
            fixtures/longform_en_zh.wav"]
fn concurrent_width_matches_serial_width_byte_for_byte() {
    let pack = resolve_real_pack();
    let audio = fixture_audio("longform_en_zh.wav");
    let backend = NativeBackend::new(Arc::new(
        NativeExecutionServices::for_local_process().expect("test execution services"),
    ));

    // Width 1: serial path, carry disabled -> carry-light serial reference.
    let serial = transcribe_with_width(&backend, &pack, &audio, NonZeroUsize::new(1));
    assert!(
        !serial.trim().is_empty(),
        "the ~69s recording must produce a non-empty transcript"
    );

    // Width 4: concurrent carry-light path over the SAME plan.
    let concurrent = transcribe_with_width(&backend, &pack, &audio, NonZeroUsize::new(4));

    assert_eq!(
        serial, concurrent,
        "concurrent (width=4) and serial (width=1) carry-light transcripts must be \
         byte-identical; the only difference between the runs is concurrency"
    );

    // An unset width must still match the explicit serial reference.
    let default_run = transcribe_with_width(&backend, &pack, &audio, None);

    assert_eq!(
        serial, default_run,
        "the default must stay byte-identical to the explicit serial run"
    );
}

#[test]
#[ignore = "requires OPENASR_SLICE_PIPELINE_REAL_PACK (Moonshine Tiny Q8_0) and RAM for two lanes"]
fn file_windows_preserve_order_and_tail_controls() {
    let pack = resolve_real_pack();
    let backend = NativeBackend::new(Arc::new(
        NativeExecutionServices::for_local_process().expect("test execution services"),
    ));
    let clips = ["jfk.wav", "en_zh_mixed.wav"].map(fixture_audio);
    let request = |index: usize| {
        TranscriptionRequest::new(&clips[index % clips.len()], MODEL_ID)
            .with_source(RequestSource::CliTranscribe)
            .with_model_pack_path(Some(pack.clone()))
            .with_execution_target(Some(ExecutionTarget::Cpu))
            .with_punctuation(false)
    };
    let serial = [0, 1].map(|index| backend.transcribe(request(index)).unwrap().text);
    assert_ne!(serial[0], serial[1]);

    let mut batch = NativeBackendBatch::default();
    let limit = NativeBackendBatch::MAX_FILES;
    for count in [limit + 1, 2 * limit + 1] {
        let files = (0..count).map(request).collect();
        let texts: Vec<_> = backend
            .transcribe_batch_items(&mut batch, files)
            .map(|result| result.unwrap().text)
            .collect();
        assert!((2..=limit).contains(&batch.last_file_window()));
        assert_eq!(texts.len(), count);
        for (index, text) in texts.iter().enumerate() {
            assert_eq!(text, &serial[index % serial.len()], "file {index}");
        }
    }

    let files: Vec<_> = (0..=limit).map(request).collect();
    files[limit].execution_context.control.request_cancel();
    let mut results = backend.transcribe_batch_items(&mut batch, files);
    for index in 0..limit {
        assert_eq!(
            results.next().unwrap().unwrap().text,
            serial[index % serial.len()]
        );
    }
    assert!(matches!(
        results.next(),
        Some(Err(BackendError::TranscriptionCanceled))
    ));
    assert!(results.next().is_none());
    drop(results);
    assert_eq!(batch.last_file_window(), 1);
}
